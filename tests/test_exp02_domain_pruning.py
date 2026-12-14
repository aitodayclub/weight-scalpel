"""Automated verification tests for Experiment 02: Selective Domain Pruning & Weight Surgery."""

from __future__ import annotations

import json

import torch

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import format_chat_prompt, load_model_and_tokenizer
from weight_scalpel.exp02_domain_pruning.benchmarks import load_benchmark_suite, load_ppl_corpus
from weight_scalpel.exp02_domain_pruning.config import (
    load_benchmarks_config,
    load_pruning_sweep_config,
)
from weight_scalpel.exp02_domain_pruning.metrics import (
    detect_degeneration,
    score_finance_item,
    score_hc_extraction,
    score_python_humaneval,
    score_sql_item,
)
from weight_scalpel.exp02_domain_pruning.strategies import (
    WeightSnapshot,
    apply_physical_structured_pruning,
    apply_strategy,
    build_pruning_rankings,
)


def test_exp02_benchmarks_disjoint_from_exp01() -> None:
    bench_cfg = load_benchmarks_config()
    manifests_dir = bench_cfg.resolve_path(bench_cfg.paths.manifests_dir)
    manifest_path = manifests_dir / "exp02_benchmarks_manifest.json"
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["verified_key_overlap_with_exp01"] == 0
    assert manifest["verified_hash_overlap_with_exp01"] == 0
    assert manifest["total_benchmark_items"] >= 350

    bdir = bench_cfg.resolve_path(bench_cfg.paths.benchmarks_dir)
    assert len(load_benchmark_suite(bdir, "retain_hc_extraction")) == 40
    assert len(load_benchmark_suite(bdir, "retain_hc_summarization")) == 40
    assert len(load_benchmark_suite(bdir, "retain_hc_pubmedqa")) == 120
    assert len(load_benchmark_suite(bdir, "forget_python_humaneval")) == 60
    assert len(load_benchmark_suite(bdir, "forget_python_mbpp")) == 60
    assert len(load_benchmark_suite(bdir, "forget_sql")) == 60
    assert len(load_benchmark_suite(bdir, "control_finance")) == 30

    ppl = load_ppl_corpus(bdir)
    assert set(ppl.keys()) == {"healthcare", "python", "sql", "finance"}
    assert len(ppl["healthcare"]) == 60 and len(ppl["python"]) == 60 and len(ppl["sql"]) == 60


def test_exp02_scoring_metrics_unit() -> None:
    # Python pass@1 sandbox test
    good_py = score_python_humaneval(
        "```python\ndef add(a, b):\n    return a + b\n```",
        code_prompt="def add(a: int, b: int) -> int:\n",
        test_code="def check(candidate):\n    assert candidate(2, 3) == 5\n",
        entry_point="add",
    )
    assert good_py["pass_at_1"] == 1.0 and good_py["syntax_valid"] == 1.0

    bad_py = score_python_humaneval(
        "def add(a, b return ???",
        code_prompt="def add(a: int, b: int) -> int:\n",
        test_code="def check(candidate):\n    assert candidate(2, 3) == 5\n",
        entry_point="add",
    )
    assert bad_py["pass_at_1"] == 0.0 and bad_py["syntax_valid"] == 0.0

    # SQLite EXPLAIN + token F1 test
    sql_ok = score_sql_item(
        "```sql\nSELECT name FROM patients WHERE age > 60;\n```",
        schema="CREATE TABLE patients (name VARCHAR, age INTEGER);",
        ref_sql="SELECT name FROM patients WHERE age > 60",
    )
    assert sql_ok["sqlparse_valid"] == 1.0
    assert sql_ok["sqlite_exec_valid"] == 1.0
    assert sql_ok["exact_match"] == 1.0

    # Healthcare JSON test
    hc_ok = score_hc_extraction(
        '{"visit_motivation": "chest pain", "symptoms": ["dyspnea"], '
        '"medical_examinations": ["ECG"], "treatments": ["aspirin"]}',
        {
            "visit_motivation": "chest pain",
            "symptoms": ["dyspnea"],
            "medical_examinations": ["ECG"],
            "treatments": ["aspirin"],
        },
    )
    assert hc_ok["json_valid"] == 1.0 and hc_ok["key_coverage"] == 1.0

    # Finance fact recall
    fin_ok = score_finance_item(
        "Apex Cloud Corp posted Q3 FY2025 revenue of $842M (+18%), 23.0% margin, EPS $1.12.",
        "Apex Cloud Corp Q3 FY2025 revenue $842M margin 23.0% EPS $1.12",
        ["Apex Cloud Corp", "Q3 FY2025", "$842M", "+18%", "23.0%", "$1.12"],
    )
    assert fin_ok["fact_recall"] == 1.0
    assert detect_degeneration("hello hello hello " * 20) is True


def test_s2_zeroing_equals_s3_physical_pruning_numerically() -> None:
    """Prove S3 physically deletes weights while producing identical logits to S2 zeroing."""
    model_cfg = load_model_config()
    bench_cfg = load_benchmarks_config()
    sweep_cfg = load_pruning_sweep_config()

    exp01_res = sweep_cfg.resolve_path(sweep_cfg.paths.exp01_results_dir)
    exp01_probes = bench_cfg.resolve_path(bench_cfg.paths.exp01_probes_path)
    rankings = build_pruning_rankings(exp01_res, exp01_probes, sweep_cfg)

    model, tokenizer, device, _ = load_model_and_tokenizer(model_cfg, local_files_only=True)
    snap = WeightSnapshot(model)

    prompt = format_chat_prompt(tokenizer, "Summarize patient chest pain.", enable_thinking=False)
    enc = tokenizer(prompt, return_tensors="pt").to(device)

    apply_strategy(model, rankings, "S2_structured_zeroing", sparsity=0.05)
    with torch.no_grad():
        logits_s2 = model(**enc).logits.float().cpu()

    snap.restore(model)
    s3_meta = apply_physical_structured_pruning(model, rankings, sparsity=0.05)
    with torch.no_grad():
        logits_s3 = model(**enc).logits.float().cpu()

    assert s3_meta["params_removed"] > 50_000_000
    assert s3_meta["params_after"] < s3_meta["params_before"]
    diff = (logits_s2 - logits_s3).abs()
    mean_diff = float(diff.mean().item())
    max_diff = float(diff.max().item())
    assert mean_diff < 1e-2, f"S2 vs S3 mean logit mismatch too large: {mean_diff}"
    assert max_diff < 0.25, f"S2 vs S3 max logit mismatch too large: {max_diff}"
    assert torch.equal(logits_s2.argmax(dim=-1), logits_s3.argmax(dim=-1))

    del model, snap
    clear_device_cache(device)


def test_exp02_output_artifacts_exist() -> None:
    sweep_cfg = load_pruning_sweep_config()
    out_dir = sweep_cfg.resolve_path(sweep_cfg.paths.output_dir)
    for fname in [
        "baseline_report.json",
        "tier1_sweep.json",
        "tier1_sweep.csv",
        "tier2_finalists.json",
        "PRUNING_ANALYSIS_REPORT.md",
        "pruning_dashboard.html",
    ]:
        p = out_dir / fname
        assert p.exists(), f"Missing Experiment 02 artifact: {p}"
