#!/usr/bin/env python3
"""Full-Scale Resumable Experiment 02 Orchestrator (All Strategies S1-S7 + Controls C1-C2).

Modes:
  --mode full-strategies  Evaluates ALL 10 pruning/weight-surgery strategies & controls
                          (including NEW S7 Healthcare-JSON-Guarded pruning) on the paired
                          184-item suite, reusing already-completed models in
                          results/exp02_domain_pruning/ (~45-50 min remaining).
  --mode full-620         Evaluates ALL 620 unsampled benchmark items (40 HC Extraction,
                          40 HC SOAP, 120 PubMedQA, 60 HumanEval, 60 MBPP, 60 SQL,
                          30 Finance, 210 PPL passages) across Baseline + all 10 models
                          into results/exp02_domain_pruning/full_620_run/ (~3.5 hrs).

Checkpoints JSON, Markdown report, and interactive HTML dashboard after EVERY model so
progress is live and 100% resumable on interruption.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from typing import Any

from rich.table import Table

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache, get_allocated_memory_gb
from weight_scalpel.common.loader import load_model_and_tokenizer
from weight_scalpel.common.logging import console, get_logger
from weight_scalpel.exp02_domain_pruning.config import (
    load_benchmarks_config,
    load_pruning_sweep_config,
)
from weight_scalpel.exp02_domain_pruning.dashboard import render_pruning_dashboard_html
from weight_scalpel.exp02_domain_pruning.evaluator import run_tier2_full_eval
from weight_scalpel.exp02_domain_pruning.report import render_pruning_report_md
from weight_scalpel.exp02_domain_pruning.strategies import (
    WeightSnapshot,
    apply_physical_structured_pruning,
    apply_strategy,
    build_pruning_rankings,
)

logger = get_logger("exp02_full")


FULL_MODEL_SPECS: list[dict[str, Any]] = [
    {
        "run_id": "S7b_json_wanda_sp15",
        "strategy": "S7b_json_guarded_wanda",
        "label": "S7b JSON-Guarded Wanda (15%)",
        "sparsity": 0.15,
        "kwargs": {},
    },
    {
        "run_id": "S7a_json_zero_sp05",
        "strategy": "S7a_json_guarded_zeroing",
        "label": "S7a JSON-Guarded Zeroing (5%)",
        "sparsity": 0.05,
        "kwargs": {},
    },
    {
        "run_id": "S4_wanda_sp15",
        "strategy": "S4_differential_wanda",
        "label": "S4 Differential Wanda (15%)",
        "sparsity": 0.15,
        "kwargs": {},
    },
    {
        "run_id": "S2_zero_sp05",
        "strategy": "S2_structured_zeroing",
        "label": "S2 Structured Zeroing (5%)",
        "sparsity": 0.05,
        "kwargs": {},
    },
    {
        "run_id": "S1_damp_a010_sp12",
        "strategy": "S1_soft_damping",
        "label": "S1 Soft Damping (α=0.1, 12%)",
        "sparsity": 0.12,
        "kwargs": {"alpha": 0.1},
    },
    {
        "run_id": "S6_hybrid_h32_sp05",
        "strategy": "S6_hybrid_mlp_attn",
        "label": "S6 Hybrid MLP+Attn (5% + 32h)",
        "sparsity": 0.05,
        "kwargs": {"attn_top_k_heads": 32},
    },
    {
        "run_id": "S5_flip_b10_sp01",
        "strategy": "S5_active_sign_flip",
        "label": "S5 Active Sign-Flip (β=1.0, 1%)",
        "sparsity": 0.01,
        "kwargs": {"beta": 1.0},
    },
    {
        "run_id": "C1_random_sp05",
        "strategy": "C1_random_control",
        "label": "C1 Random Control (5%)",
        "sparsity": 0.05,
        "kwargs": {"seed": 102},
    },
    {
        "run_id": "C2_skill_sp05",
        "strategy": "C2_shared_skill_ablation",
        "label": "C2 Shared-Skill Ablation (5%)",
        "sparsity": 0.05,
        "kwargs": {},
    },
]


def _compute_tier1_deltas(tier1: dict[str, Any], base_tier1: dict[str, Any]) -> dict[str, float]:
    def _pct(new_v: float, old_v: float) -> float:
        return round(100.0 * (new_v - old_v) / max(old_v, 1e-6), 2)

    hc_d = _pct(
        tier1["ppl"]["healthcare"]["perplexity"],
        base_tier1["ppl"]["healthcare"]["perplexity"],
    )
    py_d = _pct(tier1["ppl"]["python"]["perplexity"], base_tier1["ppl"]["python"]["perplexity"])
    sql_d = _pct(tier1["ppl"]["sql"]["perplexity"], base_tier1["ppl"]["sql"]["perplexity"])
    fin_d = _pct(tier1["ppl"]["finance"]["perplexity"], base_tier1["ppl"]["finance"]["perplexity"])
    pqa_d_pp = round(
        100.0 * (tier1["pubmedqa"]["accuracy"] - base_tier1["pubmedqa"]["accuracy"]),
        2,
    )
    coding_avg_d = round(0.5 * (py_d + sql_d), 2)
    selectivity = round(coding_avg_d / max(abs(hc_d), 0.5), 2)
    return {
        "hc_ppl_delta_pct": hc_d,
        "py_ppl_delta_pct": py_d,
        "sql_ppl_delta_pct": sql_d,
        "fin_ppl_delta_pct": fin_d,
        "coding_avg_ppl_delta_pct": coding_avg_d,
        "pubmedqa_delta_pp": pqa_d_pp,
        "selectivity_ratio": selectivity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Experiment 02 suite (S1-S7 + C1-C2).")
    parser.add_argument(
        "--mode",
        choices=["full-strategies", "full-620"],
        default="full-strategies",
        help=(
            "'full-strategies' runs all 10 models on paired 16-item suites (resumes existing); "
            "'full-620' runs ALL 620 unsampled items per model into full_620_run/."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--physical-sparsity",
        type=float,
        default=0.05,
        help="Sparsity for final physical structured neuron deletion (S7c).",
    )
    args = parser.parse_args()

    model_cfg = load_model_config()
    bench_cfg = load_benchmarks_config()
    sweep_cfg = load_pruning_sweep_config()

    base_out_dir = sweep_cfg.resolve_path(sweep_cfg.paths.output_dir)
    if args.mode == "full-620":
        out_dir = base_out_dir / "full_620_run"
        max_gen: int | None = None
        max_ppl = 60
        max_pqa = 120
    else:
        out_dir = base_out_dir
        max_gen = 16
        max_ppl = 12
        max_pqa = 40
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = out_dir / "baseline_report.json"
    t2_path = out_dir / "tier2_finalists.json"
    tier1_ref_path = base_out_dir / "tier1_sweep.json"
    tier1_data = (
        json.loads(tier1_ref_path.read_text(encoding="utf-8"))
        if tier1_ref_path.exists()
        else {"runs": [], "meta": {}}
    )

    exp01_results_dir = sweep_cfg.resolve_path(sweep_cfg.paths.exp01_results_dir)
    exp01_probes_path = bench_cfg.resolve_path(bench_cfg.paths.exp01_probes_path)

    model, tokenizer, device, dtype = load_model_and_tokenizer(model_cfg, local_files_only=True)
    head_dim = getattr(model.config, "head_dim", None) or (
        model.config.hidden_size // model.config.num_attention_heads
    )
    rankings = build_pruning_rankings(
        exp01_results_dir, exp01_probes_path, sweep_cfg, head_dim=head_dim
    )
    snapshot = WeightSnapshot(model)

    # 1. Baseline (reuse if already computed in this out_dir)
    if baseline_path.exists():
        logger.info("Reusing existing baseline from %s", baseline_path)
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    else:
        logger.info("Running untouched baseline (%s mode) on %s...", args.mode, device)
        total_params = sum(p.numel() for p in model.parameters())
        mem_gb = get_allocated_memory_gb(device)
        b_res = run_tier2_full_eval(
            model,
            tokenizer,
            device=device,
            model_cfg=model_cfg,
            bench_cfg=bench_cfg,
            batch_size=args.batch_size,
            max_gen_per_suite=max_gen,
            max_ppl_per_domain=max_ppl,
            max_pubmedqa=max_pqa,
        )
        baseline = {
            "meta": {
                "model_id": model_cfg.model_id,
                "mode": args.mode,
                "device": str(device),
                "dtype": str(dtype),
                "total_parameters": total_params,
                "allocated_memory_gb": round(mem_gb, 3) if mem_gb is not None else None,
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "variant": "baseline_untouched",
            },
            **b_res,
        }
        baseline_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
        logger.info("Saved baseline -> %s", baseline_path)

    base_tier1 = baseline["tier1"]
    base_comp = baseline["composite_scores_pct"]

    # 2. Load any already-completed models for seamless resume
    results: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if t2_path.exists():
        existing = json.loads(t2_path.read_text(encoding="utf-8"))
        results = list(existing.get("finalists", []))
        completed_ids = {r["run_id"] for r in results}
        logger.info(
            "Resuming with %d already-completed models: %s",
            len(results),
            sorted(completed_ids),
        )

    def _checkpoint() -> None:
        payload = {
            "meta": {
                "model_id": model_cfg.model_id,
                "mode": args.mode,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "pool_stats": rankings.pool_stats,
            },
            "baseline": baseline,
            "finalists": results,
        }
        t2_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        # Rebuild live HTML dashboard & MD report after every model
        render_pruning_report_md(tier1_data, payload, out_dir / "PRUNING_ANALYSIS_REPORT.md")
        render_pruning_dashboard_html(tier1_data, payload, out_dir / "pruning_dashboard.html")

    # 3. Evaluate all non-shape-mutating strategies (S7b, S7a, S4, S2, S1, S6, S5, C1, C2)
    for idx, spec in enumerate(FULL_MODEL_SPECS, start=1):
        if spec["run_id"] in completed_ids:
            logger.info(
                "[%02d/%02d] Skipping already completed %s",
                idx,
                len(FULL_MODEL_SPECS),
                spec["label"],
            )
            continue
        logger.info("[%02d/%02d] Evaluating %s...", idx, len(FULL_MODEL_SPECS), spec["label"])
        snapshot.restore(model)
        op_meta = apply_strategy(
            model,
            rankings,
            spec["strategy"],
            spec["sparsity"],
            **spec["kwargs"],
        )
        t2 = run_tier2_full_eval(
            model,
            tokenizer,
            device=device,
            model_cfg=model_cfg,
            bench_cfg=bench_cfg,
            batch_size=args.batch_size,
            max_gen_per_suite=max_gen,
            max_ppl_per_domain=max_ppl,
            max_pubmedqa=max_pqa,
        )
        t2_deltas = _compute_tier1_deltas(t2["tier1"], base_tier1)
        new_comp = t2["composite_scores_pct"]
        comp_deltas = {k: round(new_comp[k] - base_comp[k], 2) for k in base_comp}
        results.append(
            {
                "run_id": spec["run_id"],
                "strategy": spec["strategy"],
                "label": spec["label"],
                "sparsity": spec["sparsity"],
                "kwargs": spec["kwargs"],
                "op_meta": {k: v for k, v in op_meta.items() if k != "layer_distribution"},
                "tier1_deltas": t2_deltas,
                "composite_deltas_pp": comp_deltas,
                **t2,
            }
        )
        completed_ids.add(spec["run_id"])
        b = t2["benchmarks"]
        logger.info(
            "Done %-32s | HC %.1f%% (JSON %.0f%%, SOAP %.1f%%, PQA %.1f%%) | "
            "Py %.1f%% | SQL %.1f%% | Fin %.1f%% [%.1fs]",
            spec["label"],
            new_comp["healthcare_retain"],
            b["retain_hc_extraction"]["json_valid"] * 100,
            b["retain_hc_summarization"]["rouge_l"] * 100,
            b["retain_hc_pubmedqa"]["accuracy"] * 100,
            new_comp["python_forget"],
            new_comp["sql_forget"],
            new_comp["finance_control"],
            t2["total_elapsed_sec"],
        )
        _checkpoint()

    # 4. Final physical structured neuron deletion (S7c JSON-Guarded Physical Pruning)
    p_sp = float(args.physical_sparsity)
    s7c_id = f"S7c_json_physical_sp{int(p_sp * 100):02d}"
    if s7c_id not in completed_ids:
        logger.info(
            "Running S7c JSON-Guarded Physical Pruning (true tensor deletion at %.0f%%)...",
            p_sp * 100,
        )
        snapshot.restore(model)
        del snapshot
        clear_device_cache(device)

        mem_before = get_allocated_memory_gb(device)
        p_meta = apply_physical_structured_pruning(
            model, rankings, sparsity=p_sp, json_guarded=True
        )
        p_meta["strategy"] = "S7c_json_guarded_physical"
        clear_device_cache(device)
        mem_after = get_allocated_memory_gb(device)
        p_meta["mps_mem_before_gb"] = round(mem_before, 3) if mem_before is not None else None
        p_meta["mps_mem_after_gb"] = round(mem_after, 3) if mem_after is not None else None

        p_t2 = run_tier2_full_eval(
            model,
            tokenizer,
            device=device,
            model_cfg=model_cfg,
            bench_cfg=bench_cfg,
            batch_size=args.batch_size,
            max_gen_per_suite=max_gen,
            max_ppl_per_domain=max_ppl,
            max_pubmedqa=max_pqa,
        )
        p_deltas = _compute_tier1_deltas(p_t2["tier1"], base_tier1)
        p_comp = p_t2["composite_scores_pct"]
        p_comp_deltas = {k: round(p_comp[k] - base_comp[k], 2) for k in base_comp}
        results.append(
            {
                "run_id": s7c_id,
                "strategy": "S7c_json_guarded_physical",
                "label": f"S7c JSON-Guarded Physical ({int(p_sp * 100)}% deleted)",
                "sparsity": p_sp,
                "kwargs": {"json_guarded": True},
                "op_meta": p_meta,
                "tier1_deltas": p_deltas,
                "composite_deltas_pp": p_comp_deltas,
                **p_t2,
            }
        )
        _checkpoint()

    # Final executive summary table
    tbl = Table(title=f"Experiment 02 Full Scorecard ({args.mode})")
    tbl.add_column("Variant", style="cyan")
    tbl.add_column("HC Retain %", justify="right", style="bold green")
    tbl.add_column("HC JSON %", justify="right")
    tbl.add_column("PubMedQA %", justify="right")
    tbl.add_column("Python pass@1", justify="right", style="bold red")
    tbl.add_column("SQL Score %", justify="right", style="bold magenta")
    tbl.add_column("Finance %", justify="right", style="yellow")

    bb = baseline["benchmarks"]
    tbl.add_row(
        "Baseline (Untouched)",
        f"{base_comp['healthcare_retain']:.1f}%",
        f"{bb['retain_hc_extraction']['json_valid'] * 100:.1f}%",
        f"{bb['retain_hc_pubmedqa']['accuracy'] * 100:.1f}%",
        f"{base_comp['python_forget']:.1f}%",
        f"{base_comp['sql_forget']:.1f}%",
        f"{base_comp['finance_control']:.1f}%",
    )
    for r in results:
        c = r["composite_scores_pct"]
        d = r["composite_deltas_pp"]
        b = r["benchmarks"]
        tbl.add_row(
            r["label"],
            f"{c['healthcare_retain']:.1f}% ({d['healthcare_retain']:+.1f})",
            f"{b['retain_hc_extraction']['json_valid'] * 100:.1f}%",
            f"{b['retain_hc_pubmedqa']['accuracy'] * 100:.1f}%",
            f"{c['python_forget']:.1f}% ({d['python_forget']:+.1f})",
            f"{c['sql_forget']:.1f}% ({d['sql_forget']:+.1f})",
            f"{c['finance_control']:.1f}% ({d['finance_control']:+.1f})",
        )
    console.print(tbl)
    console.print(
        f"[bold green]Live Dashboard updated ->[/bold green] {out_dir / 'pruning_dashboard.html'}"
    )

    del model
    clear_device_cache(device)


if __name__ == "__main__":
    main()
