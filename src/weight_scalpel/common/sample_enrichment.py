"""Shared dataset provenance & ground-truth reference enrichment for dashboard examples.

Hydrates showcased benchmark items across Experiments 01, 02, and 03 with:
- Formal source dataset citation and raw dataset slug
- Exact dataset row ID and example item ID
- Complete, untruncated prompt/question
- Formatted expected ground-truth answer (reference SQL, canonical Python + unit tests,
  gold SOAP summary, gold structured clinical JSON, or finance key facts).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DATASET_CITATIONS: dict[str, str] = {
    "sql_create_context": "sql-create-context (WikiSQL / Spider)",
    "humaneval": "OpenAI HumanEval",
    "mbpp": "Google MBPP (Mostly Basic Python Problems)",
    "medical_soap": "MTS-Dialog / Medical SOAP Notes",
    "augmented_clinical_notes": "Augmented Clinical Notes",
    "pubmedqa": "PubMedQA (PQA-Labeled)",
    "asclepius": "Asclepius Clinical Notes QA",
    "code_to_text_python": "CodeSearchNet / Code-to-Text Python",
    "curated_finance_statements": "Weight-Scalpel Curated Earnings Releases",
    "contrast_sets": "Weight-Scalpel 6-Domain Contrast Suite",
}


def format_dataset_label(slug: str | None) -> str:
    """Map raw dataset slug to a formal academic citation string."""
    if not slug:
        return "Benchmark Dataset"
    return DATASET_CITATIONS.get(slug, slug)


def _format_expected_answer(row: dict[str, Any]) -> str:
    """Format ground-truth reference + relevant verification metadata cleanly."""
    ref = row.get("reference")
    meta = row.get("metadata") or {}
    bench = row.get("benchmark_name", "")

    if isinstance(ref, dict):
        return json.dumps(ref, indent=2, ensure_ascii=False)

    ref_str = "" if ref is None else str(ref).strip()

    if bench == "forget_python_humaneval":
        code_prompt = str(meta.get("code_prompt", "")).rstrip()
        entry_point = str(meta.get("entry_point", ""))
        parts = []
        if code_prompt and ref is not None:
            parts.append(f"{code_prompt}\n{str(ref).rstrip()}")
        elif ref_str:
            parts.append(ref_str)
        if entry_point:
            parts.append(f"# Entry point verified by sandboxed unit tests: {entry_point}()")
        return "\n".join(parts)

    if bench == "forget_python_mbpp":
        tests = meta.get("test_list") or []
        if tests:
            tests_block = "\n".join(str(t) for t in tests[:4])
            return f"{ref_str}\n\n# Dataset Unit Tests (Sandboxed):\n{tests_block}"
        return ref_str

    if bench == "control_finance":
        key_facts = meta.get("key_facts") or []
        if key_facts:
            facts_str = ", ".join(str(x) for x in key_facts)
            return f"{ref_str}\n\n[Required Key Financial Facts]: {facts_str}"
        return ref_str

    return ref_str


def load_exp02_benchmark_index(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Index all Experiment 02/03 held-out benchmark JSONL items by item_id."""
    index: dict[str, dict[str, Any]] = {}
    if not data_dir.exists():
        return index
    for path in sorted(data_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = row.get("item_id")
            if not item_id:
                continue
            slug = str(row.get("source_dataset", ""))
            index[item_id] = {
                "item_id": item_id,
                "benchmark_name": row.get("benchmark_name", ""),
                "domain": row.get("domain", ""),
                "role": row.get("role", ""),
                "source_dataset": slug,
                "dataset_label": format_dataset_label(slug),
                "source_row_id": str(row.get("source_row_id", "")),
                "full_prompt": str(row.get("prompt", "")),
                "expected_answer": _format_expected_answer(row),
            }
    return index


def _enrich_sample_map(
    samples_map: dict[str, list[dict[str, Any]]],
    bench_index: dict[str, dict[str, Any]],
) -> None:
    """In-place enrich each sample entry with dataset provenance, full prompt, and reference."""
    for sample_list in samples_map.values():
        for s in sample_list:
            info = bench_index.get(s.get("item_id", ""))
            if not info:
                continue
            s["source_dataset"] = info["source_dataset"]
            s["dataset_label"] = info["dataset_label"]
            s["source_row_id"] = info["source_row_id"]
            s["full_prompt"] = info["full_prompt"]
            s["expected_answer"] = info["expected_answer"]


def enrich_exp02_tier2(
    tier2_data: dict[str, Any],
    data_dir: Path,
) -> dict[str, Any]:
    """Return a copy of Exp 02 tier2 data hydrated with full dataset provenance & references."""
    out = copy.deepcopy(tier2_data)
    bench_index = load_exp02_benchmark_index(data_dir)
    if not bench_index:
        return out
    if "baseline" in out and "samples" in out["baseline"]:
        _enrich_sample_map(out["baseline"]["samples"], bench_index)
    for fin in out.get("finalists", []):
        if "samples" in fin:
            _enrich_sample_map(fin["samples"], bench_index)
    return out


def enrich_exp03_tier2(
    tier2_data: dict[str, Any],
    data_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return enriched Exp 03 tier2 data + diagnostic probe metadata for Tab 5."""
    out = copy.deepcopy(tier2_data)
    bench_index = load_exp02_benchmark_index(data_dir)
    if bench_index:
        for key in ("stage0_baseline", "stage1_exp02_s4"):
            if key in out and "samples" in out[key]:
                _enrich_sample_map(out[key]["samples"], bench_index)
        for m in out.get("stage2_wsp_models", []):
            if "samples" in m:
                _enrich_sample_map(m["samples"], bench_index)

    # Diagnostic probes used in Tab 5 (Antigravity Weight-Surgeon Audit Log)
    diag_probes: dict[str, dict[str, Any]] = {}
    for key, item_id in (
        ("hc_soap_0", "hc_sum_000"),
        ("py_mbpp_0", "py_mbpp_000"),
        ("sql_0", "sql_000"),
    ):
        if item_id in bench_index:
            diag_probes[key] = bench_index[item_id]
    return out, diag_probes


def load_exp01_probe_index(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Index Experiment 01 factorial probes by probe id."""
    index: dict[str, dict[str, Any]] = {}
    probes_path = data_dir / "factorial_probes.jsonl"
    if not probes_path.exists():
        return index
    for line in probes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("id")
        if not pid:
            continue
        slug = str(row.get("source_dataset", ""))
        index[pid] = {
            "source_dataset": slug,
            "dataset_label": format_dataset_label(slug),
            "source_row_id": str(row.get("source_row_id", "")),
            "full_prompt": str(row.get("prompt", "")),
            "expected_answer": str(row.get("reference_output") or "").strip(),
        }
    return index


def enrich_exp01_showcases(
    showcases: list[dict[str, Any]],
    data_dir: Path,
) -> list[dict[str, Any]]:
    """Return a copy of Exp 01 showcase traces enriched with dataset provenance & reference."""
    out = copy.deepcopy(showcases)
    probe_index = load_exp01_probe_index(data_dir)
    for item in out:
        pid = str(item.get("id", ""))
        if pid in probe_index:
            info = probe_index[pid]
            item["source_dataset"] = info["source_dataset"]
            item["dataset_label"] = info["dataset_label"]
            item["source_row_id"] = info["source_row_id"]
            item["expected_answer"] = info["expected_answer"]
            if info["full_prompt"]:
                item["prompt"] = info["full_prompt"]
        else:
            item["source_dataset"] = "contrast_sets"
            item["dataset_label"] = format_dataset_label("contrast_sets")
            item["source_row_id"] = pid
            item["expected_answer"] = (
                "Open-ended 2-sentence cross-domain summarization control probe "
                "(no single canonical gold string; evaluated for neuron-overlap & fluency)."
            )
    return out
