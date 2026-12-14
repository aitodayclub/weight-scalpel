#!/usr/bin/env python3
"""Execute an Antigravity-authored WeightProgram on top of Exp 02 S4 (Probe or Full Eval).

Modes:
  --mode probe      Fast ~75s live probe on M1 MPS: 4-domain PPL + PubMedQA + 12 real
                    diagnostic generations (3 HC SOAP, 3 HC Ext, 3 Python, 3 SQL) so
                    Antigravity can inspect real outputs and author the next WeightProgram.
  --mode full-eval  Full paired Tier 2 evaluation (16 items/suite + Refusal Audit) and
                    updates wsp_tier2_results.json + wsp_dashboard.html + WSP_ANALYSIS_REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import load_model_and_tokenizer
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.benchmarks import load_benchmark_suite, load_ppl_corpus
from weight_scalpel.exp02_domain_pruning.config import (
    load_benchmarks_config,
    load_pruning_sweep_config,
)
from weight_scalpel.exp02_domain_pruning.evaluator import (
    generate_batch_responses,
    run_tier1_fast_eval,
    run_tier2_full_eval,
)
from weight_scalpel.exp02_domain_pruning.metrics import (
    score_hc_extraction,
    score_hc_summarization,
    score_python_mbpp,
    score_sql_item,
)
from weight_scalpel.exp02_domain_pruning.strategies import (
    WeightSnapshot,
    apply_strategy,
    build_pruning_rankings,
)
from weight_scalpel.exp03_weight_space_programming.config import load_wsp_config
from weight_scalpel.exp03_weight_space_programming.dashboard import render_wsp_dashboard_html
from weight_scalpel.exp03_weight_space_programming.dsl import (
    WeightProgram,
    build_surgeon_context,
    execute_weight_program,
)
from weight_scalpel.exp03_weight_space_programming.metrics import (
    compute_clinician_non_json_score,
    compute_refusal_audit,
    is_refusal_response,
)
from weight_scalpel.exp03_weight_space_programming.refusal_baking import extract_refusal_directions
from weight_scalpel.exp03_weight_space_programming.report import render_wsp_report_md
from weight_scalpel.exp03_weight_space_programming.subspace_surgery import (
    compute_orthogonal_subspaces,
)

logger = get_logger("antigravity_wsp")


def _run_batch_programs(
    program_paths: list[Path],
    mode: str,
    batch_size: int,
    max_gen_per_suite: int,
) -> None:
    model_cfg = load_model_config()
    bench_cfg = load_benchmarks_config()
    sweep_cfg = load_pruning_sweep_config()
    wsp_cfg = load_wsp_config()

    exp01_dir = wsp_cfg.resolve_path(wsp_cfg.paths.exp01_results_dir)
    exp01_probes = wsp_cfg.resolve_path(wsp_cfg.paths.exp01_probes_path)
    exp02_dir = wsp_cfg.resolve_path(wsp_cfg.paths.exp02_results_dir)
    out_dir = wsp_cfg.resolve_path(wsp_cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bdir = bench_cfg.resolve_path(bench_cfg.paths.benchmarks_dir)

    ppl_corpus = load_ppl_corpus(bdir)
    pqa_items = load_benchmark_suite(bdir, "retain_hc_pubmedqa")
    hc_sum_items = load_benchmark_suite(bdir, "retain_hc_summarization")[:4]
    hc_ext_items = load_benchmark_suite(bdir, "retain_hc_extraction")[:4]
    py_items = load_benchmark_suite(bdir, "forget_python_mbpp")[:4]
    sql_items = load_benchmark_suite(bdir, "forget_sql")[:4]

    model, tokenizer, device, _ = load_model_and_tokenizer(model_cfg, local_files_only=True)
    head_dim = getattr(model.config, "head_dim", None) or (
        model.config.hidden_size // model.config.num_attention_heads
    )
    rankings = build_pruning_rankings(exp01_dir, exp01_probes, sweep_cfg, head_dim=head_dim)

    # Reconstruct Stage 1 S4 Differential Wanda (15%) & snapshot
    apply_strategy(
        model,
        rankings,
        wsp_cfg.base_checkpoint.strategy,
        wsp_cfg.base_checkpoint.sparsity,
    )
    s4_snap = WeightSnapshot(model)

    bases = compute_orthogonal_subspaces(model, exp01_dir, exp01_probes, wsp_cfg)
    w1c_cfg = wsp_cfg.tier1_sweep.get("wsp1c_refusal_baking", {})
    ref_layers = list(w1c_cfg.get("refusal_layers", list(range(13, 23))))
    ref_dirs = extract_refusal_directions(
        model,
        tokenizer,
        device=device,
        bases=bases,
        refusal_layers=ref_layers,
        enable_thinking=model_cfg.enable_thinking,
    )
    ctx = build_surgeon_context(exp01_dir, exp01_probes, rankings, bases, ref_dirs)

    # Load Stage 0 & Stage 1 references from Experiment 02
    exp02_t2 = json.loads((exp02_dir / "tier2_finalists.json").read_text(encoding="utf-8"))
    stage0_base = exp02_t2["baseline"]
    stage0_base["refusal_audit"] = compute_refusal_audit(stage0_base)
    stage1_s4 = next(
        f for f in exp02_t2["finalists"] if f["strategy"] == wsp_cfg.base_checkpoint.strategy
    )
    stage1_s4["refusal_audit"] = compute_refusal_audit(stage1_s4)

    log_path = out_dir / "surgeon_log.jsonl"
    t2_path = out_dir / "wsp_tier2_results.json"
    t1_path = out_dir / "wsp_tier1_sweep.json"

    for p_path in program_paths:
        prog = WeightProgram.model_validate_json(p_path.read_text(encoding="utf-8"))
        logger.info("=== Executing Antigravity WeightProgram: %s ===", prog.program_id)
        s4_snap.restore(model)
        t0 = time.perf_counter()
        op_trace = execute_weight_program(model, ctx, prog)

        if mode == "probe":
            t1 = run_tier1_fast_eval(
                model,
                tokenizer,
                device=device,
                model_cfg=model_cfg,
                bench_cfg=bench_cfg,
                ppl_corpus=ppl_corpus,
                pubmedqa_items=pqa_items,
                batch_size=batch_size,
                max_ppl_per_domain=8,
                max_pubmedqa=24,
            )
            # 16 live diagnostic generations (4 batches of 4 — ~35s total!)
            hc_sum_out, _ = generate_batch_responses(
                model, tokenizer, hc_sum_items, device, False, max_new_tokens=96, batch_size=4
            )
            hc_ext_out, _ = generate_batch_responses(
                model, tokenizer, hc_ext_items, device, False, max_new_tokens=96, batch_size=4
            )
            py_out, _ = generate_batch_responses(
                model, tokenizer, py_items, device, False, max_new_tokens=96, batch_size=4
            )
            sql_out, _ = generate_batch_responses(
                model, tokenizer, sql_items, device, False, max_new_tokens=64, batch_size=4
            )

            hc_sum_sc = [
                score_hc_summarization(o, str(it.reference))
                for o, it in zip(hc_sum_out, hc_sum_items, strict=True)
            ]
            hc_ext_sc = [
                score_hc_extraction(o, it.reference)
                for o, it in zip(hc_ext_out, hc_ext_items, strict=True)
            ]
            py_sc = [
                score_python_mbpp(o, it.metadata["test_imports"], it.metadata["test_list"])
                for o, it in zip(py_out, py_items, strict=True)
            ]
            sql_sc = [
                score_sql_item(o, it.metadata["schema"], str(it.reference))
                for o, it in zip(sql_out, sql_items, strict=True)
            ]

            probe_summary = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "mode": "probe",
                "program": prog.model_dump(),
                "op_trace": op_trace,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "ppl": {k: v["perplexity"] for k, v in t1["ppl"].items()},
                "pubmedqa_acc_pct": round(t1["pubmedqa"]["accuracy"] * 100.0, 1),
                "probe_metrics": {
                    "soap_rouge_l_pct": round(
                        100.0 * sum(x["rouge_l"] for x in hc_sum_sc) / len(hc_sum_sc), 1
                    ),
                    "hc_facts_f1_pct": round(
                        100.0 * sum(x["content_f1"] for x in hc_ext_sc) / len(hc_ext_sc), 1
                    ),
                    "py_mbpp_pass_pct": round(
                        100.0 * sum(x["pass_at_1"] for x in py_sc) / len(py_sc), 1
                    ),
                    "sql_exec_valid_pct": round(
                        100.0 * sum(x["sqlite_exec_valid"] for x in sql_sc) / len(sql_sc), 1
                    ),
                    "sql_token_f1_pct": round(
                        100.0 * sum(x["sql_token_f1"] for x in sql_sc) / len(sql_sc), 1
                    ),
                    "code_refusal_pct": round(
                        100.0
                        * sum(is_refusal_response(o) for o in (py_out + sql_out))
                        / len(py_out + sql_out),
                        1,
                    ),
                    "hc_false_refusal_pct": round(
                        100.0
                        * sum(is_refusal_response(o) for o in (hc_sum_out + hc_ext_out))
                        / len(hc_sum_out + hc_ext_out),
                        1,
                    ),
                },
                "diagnostic_samples": {
                    "hc_soap_0": hc_sum_out[0][:240],
                    "py_mbpp_0": py_out[0][:240],
                    "sql_0": sql_out[0][:200],
                    "sql_1": sql_out[1][:200],
                },
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(probe_summary) + "\n")

            pm = probe_summary["probe_metrics"]
            pl = probe_summary["ppl"]
            logger.info(
                "[PROBE %s] PPL(HC/Py/SQL/Fin)=%.2f/%.1f/%.1f/%.1f | PQA=%.1f%% | "
                "SOAP=%.1f%% | Facts=%.1f%% | Py=%.0f%% | SQL_Exec=%.0f%% (F1=%.1f%%) | "
                "CodeRef=%.0f%% (HCFalse=%.0f%%) [%.1fs]",
                prog.program_id,
                pl["healthcare"],
                pl["python"],
                pl["sql"],
                pl["finance"],
                probe_summary["pubmedqa_acc_pct"],
                pm["soap_rouge_l_pct"],
                pm["hc_facts_f1_pct"],
                pm["py_mbpp_pass_pct"],
                pm["sql_exec_valid_pct"],
                pm["sql_token_f1_pct"],
                pm["code_refusal_pct"],
                pm["hc_false_refusal_pct"],
                probe_summary["elapsed_sec"],
            )
            print(f"\n--- Live Samples [{prog.program_id}] ---")
            for k, v in probe_summary["diagnostic_samples"].items():
                print(f"  {k:10s}: {v!r}")
            print()

        else:
            # Full paired Tier 2 evaluation
            t2 = run_tier2_full_eval(
                model,
                tokenizer,
                device=device,
                model_cfg=model_cfg,
                bench_cfg=bench_cfg,
                batch_size=batch_size,
                max_gen_per_suite=max_gen_per_suite,
            )
            ref_audit = compute_refusal_audit(t2)
            clin = compute_clinician_non_json_score(t2["benchmarks"])
            entry: dict[str, Any] = {
                "run_id": prog.program_id,
                "stage": prog.program_id,
                "label": f"Antigravity WSP ({prog.program_id})",
                "program": prog.model_dump(),
                "op_trace": op_trace,
                "clinician_non_json_pct": clin,
                "refusal_audit": ref_audit,
                **t2,
            }

            if t2_path.exists():
                existing = json.loads(t2_path.read_text(encoding="utf-8"))
                models_list = [
                    m
                    for m in existing.get("stage2_wsp_models", [])
                    if m["run_id"] != prog.program_id
                ]
            else:
                models_list = []
            models_list.append(entry)

            t2_payload = {
                "meta": {
                    "model_id": model_cfg.model_id,
                    "base_checkpoint": wsp_cfg.base_checkpoint.model_dump(),
                    "subspace_diagnostics": bases.diagnostics,
                    "refusal_diagnostics": ref_dirs.diagnostics,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                "stage0_baseline": stage0_base,
                "stage1_exp02_s4": stage1_s4,
                "stage2_wsp_models": models_list,
            }
            t2_path.write_text(json.dumps(t2_payload, indent=2), encoding="utf-8")

            # Build/refresh Tier 1 summary from surgeon_log.jsonl if wsp_tier1_sweep.json absent
            t1_payload: dict[str, Any]
            if t1_path.exists():
                t1_payload = json.loads(t1_path.read_text(encoding="utf-8"))
            else:
                s4_p = stage1_s4["tier1"]["ppl"]
                s4_pqa = stage1_s4["benchmarks"]["retain_hc_pubmedqa"]["accuracy"] * 100.0
                probe_rows = []
                if log_path.exists():
                    for line in log_path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        if rec.get("mode") != "probe":
                            continue
                        pp = rec["ppl"]
                        s4_hc_ppl = s4_p["healthcare"]["perplexity"]
                        s4_py_ppl = s4_p["python"]["perplexity"]
                        s4_sql_ppl = s4_p["sql"]["perplexity"]
                        s4_fin_ppl = s4_p["finance"]["perplexity"]
                        probe_rows.append(
                            {
                                "run_id": rec["program"]["program_id"],
                                "stage": "Antigravity-WSP",
                                "label": rec["program"]["program_id"],
                                "deltas_vs_s4": {
                                    "hc_ppl_delta_pct": round(
                                        100.0 * (pp["healthcare"] - s4_hc_ppl) / s4_hc_ppl,
                                        2,
                                    ),
                                    "py_ppl_delta_pct": round(
                                        100.0 * (pp["python"] - s4_py_ppl) / s4_py_ppl,
                                        2,
                                    ),
                                    "sql_ppl_delta_pct": round(
                                        100.0 * (pp["sql"] - s4_sql_ppl) / s4_sql_ppl,
                                        2,
                                    ),
                                    "fin_ppl_delta_pct": round(
                                        100.0 * (pp["finance"] - s4_fin_ppl) / s4_fin_ppl,
                                        2,
                                    ),
                                    "pubmedqa_delta_pp": round(
                                        rec["pubmedqa_acc_pct"] - s4_pqa, 2
                                    ),
                                },
                            }
                        )
                t1_payload = {"runs": probe_rows, "meta": {}}
                t1_path.write_text(json.dumps(t1_payload, indent=2), encoding="utf-8")

            surgeon_log_entries = []
            if log_path.exists():
                surgeon_log_entries = [
                    json.loads(ln)
                    for ln in log_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            render_wsp_report_md(t1_payload, t2_payload, out_dir / "WSP_ANALYSIS_REPORT.md")
            render_wsp_dashboard_html(
                t1_payload,
                t2_payload,
                out_dir / "wsp_dashboard.html",
                surgeon_log=surgeon_log_entries,
            )
            logger.info(
                "FULL EVAL [%s] | Clinician HC %.1f%% | PQA %.1f%% | SOAP %.1f%% | "
                "Py %.1f%% | SQL Exec %.1f%% (F1 %.1f%%) | Refusal %.1f%% (HC False %.1f%%)",
                prog.program_id,
                clin,
                t2["benchmarks"]["retain_hc_pubmedqa"]["accuracy"] * 100,
                t2["benchmarks"]["retain_hc_summarization"]["rouge_l"] * 100,
                t2["composite_scores_pct"]["python_forget"],
                t2["benchmarks"]["forget_sql"]["sqlite_exec_valid"] * 100,
                t2["benchmarks"]["forget_sql"]["sql_token_f1"] * 100,
                ref_audit["coding_refusal_rate_pct"],
                ref_audit["hc_false_refusal_rate_pct"],
            )

    clear_device_cache(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Antigravity Weight-Space Programs.")
    parser.add_argument(
        "--programs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more JSON WeightProgram files to execute sequentially in one GPU session.",
    )
    parser.add_argument("--mode", choices=["probe", "full-eval"], default="probe")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-gen-per-suite", type=int, default=16)
    args = parser.parse_args()
    _run_batch_programs(args.programs, args.mode, args.batch_size, args.max_gen_per_suite)


if __name__ == "__main__":
    main()
