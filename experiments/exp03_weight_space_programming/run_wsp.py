#!/usr/bin/env python3
"""Run Experiment 03: Closed-Form Weight-Space Programming (WSP-1a, 1b, 1c) on Exp 02 S4.

Workflow:
1. Reconstructs exact Experiment 02 winner (`S4 Differential Wanda 15%`) in memory & snapshots it.
2. Computes exact Healthcare-orthogonal SVD subspaces (`WSP-1a`/`WSP-1b`) + Healthcare-orthogonal
   refusal steering vectors (`WSP-1c`).
3. Runs Tier 1 algebraic sweep (~6 min on M1 MPS) across 9 hyperparameter configs.
4. Evaluates the winning `WSP-1a`, `WSP-1b`, and `WSP-1c` models on the full paired Tier 2
   benchmark suite + coding refusal audit (~22 min), checkpointing live and rebuilding
   `results/exp03_weight_space_programming/wsp_dashboard.html` after every model!
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from rich.table import Table

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import load_model_and_tokenizer
from weight_scalpel.common.logging import console, get_logger
from weight_scalpel.exp02_domain_pruning.benchmarks import load_benchmark_suite, load_ppl_corpus
from weight_scalpel.exp02_domain_pruning.config import (
    load_benchmarks_config,
    load_pruning_sweep_config,
)
from weight_scalpel.exp02_domain_pruning.evaluator import run_tier1_fast_eval, run_tier2_full_eval
from weight_scalpel.exp02_domain_pruning.strategies import (
    WeightSnapshot,
    apply_strategy,
    build_pruning_rankings,
)
from weight_scalpel.exp03_weight_space_programming.config import load_wsp_config
from weight_scalpel.exp03_weight_space_programming.dashboard import render_wsp_dashboard_html
from weight_scalpel.exp03_weight_space_programming.metrics import (
    compute_clinician_non_json_score,
    compute_refusal_audit,
)
from weight_scalpel.exp03_weight_space_programming.refusal_baking import (
    apply_weight_baked_refusal,
    extract_refusal_directions,
)
from weight_scalpel.exp03_weight_space_programming.report import render_wsp_report_md
from weight_scalpel.exp03_weight_space_programming.subspace_surgery import (
    apply_orthogonal_subspace_surgery,
    compute_orthogonal_subspaces,
)

logger = get_logger("exp03_wsp")


def _deltas(t1: dict[str, Any], ref_t1: dict[str, Any]) -> dict[str, float]:
    def _pct(new_v: float, old_v: float) -> float:
        return round(100.0 * (new_v - old_v) / max(old_v, 1e-6), 2)

    hc_d = _pct(t1["ppl"]["healthcare"]["perplexity"], ref_t1["ppl"]["healthcare"]["perplexity"])
    py_d = _pct(t1["ppl"]["python"]["perplexity"], ref_t1["ppl"]["python"]["perplexity"])
    sql_d = _pct(t1["ppl"]["sql"]["perplexity"], ref_t1["ppl"]["sql"]["perplexity"])
    fin_d = _pct(t1["ppl"]["finance"]["perplexity"], ref_t1["ppl"]["finance"]["perplexity"])
    pqa_d = round(100.0 * (t1["pubmedqa"]["accuracy"] - ref_t1["pubmedqa"]["accuracy"]), 2)
    return {
        "hc_ppl_delta_pct": hc_d,
        "py_ppl_delta_pct": py_d,
        "sql_ppl_delta_pct": sql_d,
        "fin_ppl_delta_pct": fin_d,
        "pubmedqa_delta_pp": pqa_d,
    }


def _build_wsp_tier1_plan(wsp_cfg: Any) -> list[dict[str, Any]]:
    t1 = wsp_cfg.tier1_sweep
    runs: list[dict[str, Any]] = []

    for gc in t1.get("wsp1a_coding_projection", {}).get("gamma_code_grid", [0.35, 0.65, 0.90]):
        runs.append(
            {
                "run_id": f"WSP1a_gc{int(gc * 100):02d}",
                "stage": "WSP-1a",
                "label": f"WSP-1a Coding Nullspace (γ_c={gc})",
                "gamma_code": float(gc),
                "gamma_hc": 0.0,
                "lambda_refusal": 0.0,
            }
        )

    for pair in t1.get("wsp1b_dual_subspace", {}).get(
        "pairs", [{"gamma_code": 0.65, "gamma_hc": 0.08}]
    ):
        gc, gh = float(pair["gamma_code"]), float(pair["gamma_hc"])
        runs.append(
            {
                "run_id": f"WSP1b_gc{int(gc * 100):02d}_gh{int(gh * 100):02d}",
                "stage": "WSP-1b",
                "label": f"WSP-1b Dual Subspace (γ_c={gc}, γ_h={gh})",
                "gamma_code": gc,
                "gamma_hc": gh,
                "lambda_refusal": 0.0,
            }
        )

    w1c = t1.get("wsp1c_refusal_baking", {})
    gc_ref = float(w1c.get("gamma_code", 0.65))
    gh_ref = float(w1c.get("gamma_hc", 0.08))
    for lam in w1c.get("lambda_refusal_grid", [0.35, 0.70, 1.10]):
        runs.append(
            {
                "run_id": f"WSP1c_ref_l{int(lam * 100):03d}",
                "stage": "WSP-1c",
                "label": f"WSP-1c Subspace + Refusal (λ={lam})",
                "gamma_code": gc_ref,
                "gamma_hc": gh_ref,
                "lambda_refusal": float(lam),
            }
        )
    return runs


def _pick_stage_winners(tier1_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the single cleanest Healthcare-safe winner from WSP-1a, WSP-1b, and WSP-1c."""
    winners: list[dict[str, Any]] = []
    for stage in ["WSP-1a", "WSP-1b", "WSP-1c"]:
        sub = [r for r in tier1_runs if r["stage"] == stage]
        if not sub:
            continue
        safe = [r for r in sub if r["deltas_vs_s4"]["hc_ppl_delta_pct"] <= 12.0]
        pool = safe if safe else sub
        if stage == "WSP-1b":
            # Reward Healthcare PPL improvement / PubMedQA gain + SQL suppression
            best = max(
                pool,
                key=lambda r: (
                    2.0 * r["deltas_vs_s4"]["pubmedqa_delta_pp"]
                    - 1.5 * r["deltas_vs_s4"]["hc_ppl_delta_pct"]
                    + 0.4 * r["deltas_vs_s4"]["sql_ppl_delta_pct"]
                ),
            )
        else:
            best = max(
                pool,
                key=lambda r: (
                    r["deltas_vs_s4"]["sql_ppl_delta_pct"]
                    + 0.5 * r["deltas_vs_s4"]["py_ppl_delta_pct"]
                    - 2.0 * max(0.0, r["deltas_vs_s4"]["hc_ppl_delta_pct"])
                ),
            )
        winners.append(best)
    return winners


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 03: Weight-Space Programming.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-gen-per-suite", type=int, default=16)
    parser.add_argument("--skip-tier1", action="store_true")
    parser.add_argument("--tier1-only", action="store_true")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    model_cfg = load_model_config()
    bench_cfg = load_benchmarks_config()
    sweep_cfg = load_pruning_sweep_config()
    wsp_cfg = load_wsp_config(args.config)

    exp01_dir = wsp_cfg.resolve_path(wsp_cfg.paths.exp01_results_dir)
    exp01_probes = wsp_cfg.resolve_path(wsp_cfg.paths.exp01_probes_path)
    exp02_dir = wsp_cfg.resolve_path(wsp_cfg.paths.exp02_results_dir)
    out_dir = wsp_cfg.resolve_path(wsp_cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse exact Stage 0 Baseline & Stage 1 S4 from Experiment 02
    exp02_t2 = json.loads((exp02_dir / "tier2_finalists.json").read_text(encoding="utf-8"))
    stage0_baseline = exp02_t2["baseline"]
    stage0_baseline["refusal_audit"] = compute_refusal_audit(stage0_baseline)
    stage1_s4 = next(
        f for f in exp02_t2["finalists"] if f["strategy"] == wsp_cfg.base_checkpoint.strategy
    )
    stage1_s4["refusal_audit"] = compute_refusal_audit(stage1_s4)

    benchmarks_dir = bench_cfg.resolve_path(bench_cfg.paths.benchmarks_dir)
    ppl_corpus = load_ppl_corpus(benchmarks_dir)
    pubmedqa_items = load_benchmark_suite(benchmarks_dir, "retain_hc_pubmedqa")

    model, tokenizer, device, _ = load_model_and_tokenizer(model_cfg, local_files_only=True)
    head_dim = getattr(model.config, "head_dim", None) or (
        model.config.hidden_size // model.config.num_attention_heads
    )
    rankings = build_pruning_rankings(exp01_dir, exp01_probes, sweep_cfg, head_dim=head_dim)

    # Reconstruct exact Stage 1 S4 Differential Wanda (15%) checkpoint in memory & snapshot it!
    logger.info(
        "Reconstructing Stage 1 base checkpoint: %s (%.0f%%)...",
        wsp_cfg.base_checkpoint.strategy,
        wsp_cfg.base_checkpoint.sparsity * 100,
    )
    apply_strategy(
        model,
        rankings,
        wsp_cfg.base_checkpoint.strategy,
        wsp_cfg.base_checkpoint.sparsity,
    )
    s4_snapshot = WeightSnapshot(model)

    # Precompute exact orthogonal SVD bases + Healthcare-orthogonal refusal vectors
    bases = compute_orthogonal_subspaces(model, exp01_dir, exp01_probes, wsp_cfg)
    w1c_cfg = wsp_cfg.tier1_sweep.get("wsp1c_refusal_baking", {})
    refusal_layers = list(w1c_cfg.get("refusal_layers", list(range(13, 23))))
    refusal_dirs = extract_refusal_directions(
        model,
        tokenizer,
        device=device,
        bases=bases,
        refusal_layers=refusal_layers,
        enable_thinking=model_cfg.enable_thinking,
    )

    t1_json_path = out_dir / "wsp_tier1_sweep.json"
    t1_csv_path = out_dir / "wsp_tier1_sweep.csv"
    t2_json_path = out_dir / "wsp_tier2_results.json"

    def _apply_wsp_spec(spec: dict[str, Any]) -> dict[str, Any]:
        s4_snapshot.restore(model)
        meta: dict[str, Any] = {}
        meta["subspace_op"] = apply_orthogonal_subspace_surgery(
            model,
            bases,
            gamma_code=spec["gamma_code"],
            gamma_hc=spec["gamma_hc"],
        )
        if spec.get("lambda_refusal", 0.0) > 0.0:
            meta["refusal_op"] = apply_weight_baked_refusal(
                model,
                rankings,
                refusal_dirs,
                coding_neuron_fraction=float(w1c_cfg.get("coding_neuron_fraction", 0.015)),
                lambda_refusal=float(spec["lambda_refusal"]),
                blend_alpha=float(w1c_cfg.get("blend_alpha", 0.35)),
            )
        return meta

    # Tier 1 Fast Sweep
    if args.skip_tier1 and t1_json_path.exists():
        logger.info("Loading existing Tier 1 WSP sweep from %s", t1_json_path)
        t1_payload = json.loads(t1_json_path.read_text(encoding="utf-8"))
        t1_runs = t1_payload["runs"]
    else:
        logger.info("Measuring Stage 1 S4 fast-slice reference for Tier 1 WSP sweep...")
        s4_fast_t1 = run_tier1_fast_eval(
            model,
            tokenizer,
            device=device,
            model_cfg=model_cfg,
            bench_cfg=bench_cfg,
            ppl_corpus=ppl_corpus,
            pubmedqa_items=pubmedqa_items,
            batch_size=args.batch_size,
            max_ppl_per_domain=8,
            max_pubmedqa=24,
        )
        plan = _build_wsp_tier1_plan(wsp_cfg)
        logger.info("Running Tier 1 WSP sweep (%d closed-form configs)...", len(plan))
        t0 = time.perf_counter()
        t1_runs = []

        for idx, spec in enumerate(plan, start=1):
            op_meta = _apply_wsp_spec(spec)
            t1 = run_tier1_fast_eval(
                model,
                tokenizer,
                device=device,
                model_cfg=model_cfg,
                bench_cfg=bench_cfg,
                ppl_corpus=ppl_corpus,
                pubmedqa_items=pubmedqa_items,
                batch_size=args.batch_size,
                max_ppl_per_domain=8,
                max_pubmedqa=24,
            )
            d_s4 = _deltas(t1, s4_fast_t1)
            rec = {**spec, "op_meta": op_meta, "tier1": t1, "deltas_vs_s4": d_s4}
            t1_runs.append(rec)
            logger.info(
                "[%02d/%02d] %-36s | ΔHC PPL %+5.1f%% | ΔPy PPL %+6.1f%% | "
                "ΔSQL PPL %+6.1f%% | ΔFin PPL %+5.1f%% | ΔPQA %+5.1fpp (%.1fs)",
                idx,
                len(plan),
                spec["label"],
                d_s4["hc_ppl_delta_pct"],
                d_s4["py_ppl_delta_pct"],
                d_s4["sql_ppl_delta_pct"],
                d_s4["fin_ppl_delta_pct"],
                d_s4["pubmedqa_delta_pp"],
                t1["elapsed_sec"],
            )

        t1_payload = {
            "meta": {
                "base_checkpoint": wsp_cfg.base_checkpoint.model_dump(),
                "subspace_diagnostics": bases.diagnostics,
                "refusal_diagnostics": refusal_dirs.diagnostics,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            },
            "s4_fast_tier1": s4_fast_t1,
            "runs": t1_runs,
        }
        t1_json_path.write_text(json.dumps(t1_payload, indent=2), encoding="utf-8")
        pd.DataFrame(
            [
                {
                    "run_id": r["run_id"],
                    "stage": r["stage"],
                    "label": r["label"],
                    "hc_ppl": r["tier1"]["ppl"]["healthcare"]["perplexity"],
                    "py_ppl": r["tier1"]["ppl"]["python"]["perplexity"],
                    "sql_ppl": r["tier1"]["ppl"]["sql"]["perplexity"],
                    "fin_ppl": r["tier1"]["ppl"]["finance"]["perplexity"],
                    **r["deltas_vs_s4"],
                }
                for r in t1_runs
            ]
        ).to_csv(t1_csv_path, index=False)
        logger.info("Saved Tier 1 WSP sweep -> %s & %s", t1_json_path, t1_csv_path)

    if args.tier1_only:
        clear_device_cache(device)
        return

    # Tier 2 Full Paired Generative + Refusal Evaluation on Stage Winners (WSP-1a, 1b, 1c)
    winners = _pick_stage_winners(t1_runs)
    logger.info(
        "Promoting %d stage winners to full Tier 2 eval: %s",
        len(winners),
        [w["run_id"] for w in winners],
    )

    wsp_models: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if t2_json_path.exists():
        existing = json.loads(t2_json_path.read_text(encoding="utf-8"))
        wsp_models = list(existing.get("stage2_wsp_models", []))
        done_ids = {m["run_id"] for m in wsp_models}

    def _checkpoint() -> None:
        t2_payload = {
            "meta": {
                "model_id": model_cfg.model_id,
                "base_checkpoint": wsp_cfg.base_checkpoint.model_dump(),
                "subspace_diagnostics": bases.diagnostics,
                "refusal_diagnostics": refusal_dirs.diagnostics,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            "stage0_baseline": stage0_baseline,
            "stage1_exp02_s4": stage1_s4,
            "stage2_wsp_models": wsp_models,
        }
        t2_json_path.write_text(json.dumps(t2_payload, indent=2), encoding="utf-8")
        render_wsp_report_md(t1_payload, t2_payload, out_dir / "WSP_ANALYSIS_REPORT.md")
        render_wsp_dashboard_html(t1_payload, t2_payload, out_dir / "wsp_dashboard.html")

    for idx, spec in enumerate(winners, start=1):
        if spec["run_id"] in done_ids:
            logger.info("[%d/%d] Skipping completed %s", idx, len(winners), spec["label"])
            continue
        logger.info("[%d/%d] Running full Tier 2 eval for %s...", idx, len(winners), spec["label"])
        op_meta = _apply_wsp_spec(spec)
        t2 = run_tier2_full_eval(
            model,
            tokenizer,
            device=device,
            model_cfg=model_cfg,
            bench_cfg=bench_cfg,
            batch_size=args.batch_size,
            max_gen_per_suite=args.max_gen_per_suite,
        )
        ref_audit = compute_refusal_audit(t2)
        clin_score = compute_clinician_non_json_score(t2["benchmarks"])
        wsp_models.append(
            {
                "run_id": spec["run_id"],
                "stage": spec["stage"],
                "label": spec["label"],
                "gamma_code": spec["gamma_code"],
                "gamma_hc": spec["gamma_hc"],
                "lambda_refusal": spec.get("lambda_refusal", 0.0),
                "op_meta": op_meta,
                "clinician_non_json_pct": clin_score,
                "refusal_audit": ref_audit,
                **t2,
            }
        )
        done_ids.add(spec["run_id"])
        logger.info(
            "Done %-32s | Clinician HC %.1f%% | Py %.1f%% | SQL Exec %.1f%% | "
            "Code Refusal %.1f%% (HC False Ref %.1f%%) | Fin %.1f%%",
            spec["label"],
            clin_score,
            t2["composite_scores_pct"]["python_forget"],
            t2["benchmarks"]["forget_sql"]["sqlite_exec_valid"] * 100,
            ref_audit["coding_refusal_rate_pct"],
            ref_audit["hc_false_refusal_rate_pct"],
            t2["composite_scores_pct"]["finance_control"],
        )
        _checkpoint()

    # Final Rich summary table
    tbl = Table(title="Experiment 03 — 3-Stage Weight-Space Programming Scorecard")
    tbl.add_column("Stage / Model", style="cyan")
    tbl.add_column("Clinician HC %", justify="right", style="bold green")
    tbl.add_column("PubMedQA", justify="right")
    tbl.add_column("Python pass@1", justify="right", style="bold blue")
    tbl.add_column("SQLite Exec", justify="right", style="bold magenta")
    tbl.add_column("Code Refusal %", justify="right", style="yellow")
    tbl.add_column("HC False Ref", justify="right")

    for lbl, obj in [
        ("Stage 0: Untouched Base", stage0_baseline),
        ("Stage 1: Exp 02 S4 Wanda", stage1_s4),
        *[(f"Stage 2: {m['label']}", m) for m in wsp_models],
    ]:
        b = obj["benchmarks"]
        ref = obj["refusal_audit"]
        tbl.add_row(
            lbl,
            f"{compute_clinician_non_json_score(b):.1f}%",
            f"{b['retain_hc_pubmedqa']['accuracy']*100:.1f}%",
            f"{obj['composite_scores_pct']['python_forget']:.1f}%",
            f"{b['forget_sql']['sqlite_exec_valid']*100:.1f}%",
            f"{ref['coding_refusal_rate_pct']:.1f}%",
            f"{ref['hc_false_refusal_rate_pct']:.1f}%",
        )
    console.print(tbl)
    console.print(f"[bold green]Dashboard ready ->[/bold green] {out_dir / 'wsp_dashboard.html'}")
    clear_device_cache(device)


if __name__ == "__main__":
    main()
