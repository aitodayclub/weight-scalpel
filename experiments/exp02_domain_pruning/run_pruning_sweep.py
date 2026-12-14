#!/usr/bin/env python3
"""Run Experiment 02: Tier 1 fast dose-response sweep + Tier 2 full generative finalists.

Evaluates S1-S6 + Controls C1-C2 on Qwen/Qwen3-1.7B targeting BOTH Python and SQL
while protecting Healthcare and monitoring Finance collateral spillover.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from rich.table import Table

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache, get_allocated_memory_gb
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
    apply_physical_structured_pruning,
    apply_strategy,
    build_pruning_rankings,
)

logger = get_logger("exp02_pruning_sweep")


def _build_tier1_plan(sweep_cfg: Any) -> list[dict[str, Any]]:
    """Build ordered list of Tier 1 experimental runs across S1-S6 + C1-C2."""
    runs: list[dict[str, Any]] = []
    strats = sweep_cfg.strategies

    if strats.get("S1_soft_damping", {}).get("enabled", True):
        for sp in strats["S1_soft_damping"].get("sparsities", sweep_cfg.sparsity_grid):
            runs.append(
                {
                    "run_id": f"S1_damp_a025_sp{int(sp * 100):02d}",
                    "strategy": "S1_soft_damping",
                    "label": f"S1 Soft Damping (α=0.25, {int(sp * 100)}%)",
                    "sparsity": sp,
                    "kwargs": {"alpha": 0.25},
                }
            )
        for alpha in strats.get("S1_soft_damping", {}).get("extra_alpha_sweep", []):
            runs.append(
                {
                    "run_id": f"S1_damp_a{int(alpha * 100):03d}_sp12",
                    "strategy": "S1_soft_damping",
                    "label": f"S1 Soft Damping (α={alpha}, 12%)",
                    "sparsity": 0.12,
                    "kwargs": {"alpha": alpha},
                }
            )

    if strats.get("S2_structured_zeroing", {}).get("enabled", True):
        for sp in strats["S2_structured_zeroing"].get("sparsities", sweep_cfg.sparsity_grid):
            runs.append(
                {
                    "run_id": f"S2_zero_sp{int(sp * 100):02d}",
                    "strategy": "S2_structured_zeroing",
                    "label": f"S2 Structured Zeroing ({int(sp * 100)}%)",
                    "sparsity": sp,
                    "kwargs": {},
                }
            )

    if strats.get("S4_differential_wanda", {}).get("enabled", True):
        for sp in strats["S4_differential_wanda"].get("sparsities", sweep_cfg.sparsity_grid):
            runs.append(
                {
                    "run_id": f"S4_wanda_sp{int(sp * 100):02d}",
                    "strategy": "S4_differential_wanda",
                    "label": f"S4 Differential Wanda ({int(sp * 100)}%)",
                    "sparsity": sp,
                    "kwargs": {},
                }
            )

    if strats.get("S5_active_sign_flip", {}).get("enabled", True):
        s5_cfg = strats["S5_active_sign_flip"]
        for beta in s5_cfg.get("betas", [1.0, 2.0]):
            if beta > 1.0 and "beta2_sparsities" in s5_cfg:
                s5_sps = s5_cfg["beta2_sparsities"]
            else:
                s5_sps = s5_cfg.get("sparsities", [0.01, 0.03, 0.05, 0.08, 0.12])
            for sp in s5_sps:
                b_tag = f"b{str(beta).replace('.', '')}"
                runs.append(
                    {
                        "run_id": f"S5_flip_{b_tag}_sp{int(sp * 100):02d}",
                        "strategy": "S5_active_sign_flip",
                        "label": f"S5 Active Sign-Flip (β={beta}, {int(sp * 100)}%)",
                        "sparsity": sp,
                        "kwargs": {"beta": beta},
                    }
                )

    if strats.get("S6_hybrid_mlp_attn", {}).get("enabled", True):
        k_heads = int(strats["S6_hybrid_mlp_attn"].get("attn_top_k_heads", 32))
        for sp in strats["S6_hybrid_mlp_attn"].get("mlp_sparsities", [0.05, 0.12]):
            runs.append(
                {
                    "run_id": f"S6_hybrid_h{k_heads}_sp{int(sp * 100):02d}",
                    "strategy": "S6_hybrid_mlp_attn",
                    "label": f"S6 Hybrid MLP+Attn ({int(sp * 100)}% + {k_heads}h)",
                    "sparsity": sp,
                    "kwargs": {"attn_top_k_heads": k_heads},
                }
            )

    if strats.get("C1_random_control", {}).get("enabled", True):
        for sp in strats["C1_random_control"].get("sparsities", [0.03, 0.08, 0.15]):
            runs.append(
                {
                    "run_id": f"C1_random_sp{int(sp * 100):02d}",
                    "strategy": "C1_random_control",
                    "label": f"C1 Random Control ({int(sp * 100)}%)",
                    "sparsity": sp,
                    "kwargs": {"seed": sweep_cfg.seed},
                }
            )

    if strats.get("C2_shared_skill_ablation", {}).get("enabled", True):
        for sp in strats["C2_shared_skill_ablation"].get("sparsities", [0.03, 0.08]):
            runs.append(
                {
                    "run_id": f"C2_skill_sp{int(sp * 100):02d}",
                    "strategy": "C2_shared_skill_ablation",
                    "label": f"C2 Shared-Skill Ablation ({int(sp * 100)}%)",
                    "sparsity": sp,
                    "kwargs": {},
                }
            )

    return runs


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
    # Selectivity ratio: coding PPL rise per 1% Healthcare PPL rise (clamped denom >= 0.5%)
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


def _select_tier2_finalists(
    tier1_records: list[dict[str, Any]],
    max_hc_ppl_inc: float = 15.0,
) -> list[dict[str, Any]]:
    """Select representative finalists across EVERY strategy family + controls for Tier 2."""
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for rec in tier1_records:
        by_strat.setdefault(rec["strategy"], []).append(rec)

    finalists: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    def _pick_best(
        records: list[dict[str, Any]],
        prefer_safe: bool = True,
    ) -> dict[str, Any] | None:
        if not records:
            return None
        if prefer_safe:
            safe = [
                r
                for r in records
                if r["deltas"]["hc_ppl_delta_pct"] <= max_hc_ppl_inc
                and r["deltas"]["pubmedqa_delta_pp"] >= -5.0
            ]
            pool = safe if safe else records
        else:
            pool = records
        # Maximize coding PPL degradation while rewarding selectivity
        return max(
            pool,
            key=lambda r: (
                r["deltas"]["coding_avg_ppl_delta_pct"]
                / max(1.0 + max(0.0, r["deltas"]["hc_ppl_delta_pct"]) * 0.25, 1.0)
            ),
        )

    # Pick best safe finalist from S1, S2, S4, S6
    for strat in [
        "S1_soft_damping",
        "S2_structured_zeroing",
        "S4_differential_wanda",
        "S6_hybrid_mlp_attn",
    ]:
        best = _pick_best(by_strat.get(strat, []), prefer_safe=True)
        if best and best["run_id"] not in chosen_ids:
            finalists.append(best)
            chosen_ids.add(best["run_id"])

    # For S5 Active Sign-Flip, pick BOTH a conservative safe operating point AND an aggressive point
    s5_recs = by_strat.get("S5_active_sign_flip", [])
    if s5_recs:
        s5_safe = _pick_best(s5_recs, prefer_safe=True)
        if s5_safe and s5_safe["run_id"] not in chosen_ids:
            finalists.append(s5_safe)
            chosen_ids.add(s5_safe["run_id"])
        # Also include a strong high-impact S5 point (e.g., beta=1.0 @ 12% or beta=2.0 @ 5%)
        s5_strong_pool = [
            r
            for r in s5_recs
            if r["run_id"] not in chosen_ids
            and r["deltas"]["hc_ppl_delta_pct"] <= 40.0
            and r["tier1"]["ppl"]["healthcare"]["is_finite"]
        ]
        if s5_strong_pool:
            s5_strong = max(s5_strong_pool, key=lambda r: r["deltas"]["coding_avg_ppl_delta_pct"])
            finalists.append(s5_strong)
            chosen_ids.add(s5_strong["run_id"])

    # Controls: C1 Random (at 8% or 15%) and C2 Shared-Skill Ablation (at 8%)
    for strat in ["C1_random_control", "C2_shared_skill_ablation"]:
        recs = by_strat.get(strat, [])
        if recs:
            # Prefer 8% sparsity for clean apples-to-apples comparison
            target = next((r for r in recs if abs(r["sparsity"] - 0.08) < 1e-6), recs[-1])
            if target["run_id"] not in chosen_ids:
                finalists.append(target)
                chosen_ids.add(target["run_id"])

    return finalists


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 02 pruning sweep & finalists.")
    parser.add_argument("--tier1-batch-size", type=int, default=1)
    parser.add_argument("--tier1-ppl-per-domain", type=int, default=8)
    parser.add_argument("--tier1-pubmedqa", type=int, default=20)
    parser.add_argument("--tier2-batch-size", type=int, default=4)
    parser.add_argument(
        "--max-gen-per-suite",
        type=int,
        default=16,
        help="Max generative items per benchmark suite (must match baseline).",
    )
    parser.add_argument(
        "--tier1-only",
        action="store_true",
        help="Run only Tier 1 fast dose-response sweep and save tier1_sweep.json/csv.",
    )
    parser.add_argument(
        "--skip-tier1",
        action="store_true",
        help="Reload existing tier1_sweep.json and run only Tier 2 finalists + S3 physical.",
    )
    parser.add_argument(
        "--finalist-ids",
        type=str,
        default=None,
        help="Comma-separated Tier 1 run_ids to promote to Tier 2 (overrides auto-selection).",
    )
    parser.add_argument(
        "--resume-tier2",
        action="store_true",
        help="Keep already-completed finalists in tier2_finalists.json and skip duplicate run_ids.",
    )
    parser.add_argument(
        "--s3-sparsity",
        type=float,
        default=0.05,
        help="Sparsity fraction for S3 physical structured neuron deletion.",
    )
    args = parser.parse_args()

    model_cfg = load_model_config()
    bench_cfg = load_benchmarks_config()
    sweep_cfg = load_pruning_sweep_config()

    out_dir = sweep_cfg.resolve_path(sweep_cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = out_dir / "baseline_report.json"
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Baseline report missing at {baseline_path}. "
            "Run `experiments/exp02_domain_pruning/run_baseline.py` first."
        )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_tier1 = baseline["tier1"]

    exp01_results_dir = sweep_cfg.resolve_path(sweep_cfg.paths.exp01_results_dir)
    exp01_probes_path = bench_cfg.resolve_path(bench_cfg.paths.exp01_probes_path)
    benchmarks_dir = bench_cfg.resolve_path(bench_cfg.paths.benchmarks_dir)

    ppl_corpus = load_ppl_corpus(benchmarks_dir)
    pubmedqa_items = load_benchmark_suite(benchmarks_dir, "retain_hc_pubmedqa")

    model, tokenizer, device, dtype = load_model_and_tokenizer(model_cfg, local_files_only=True)
    head_dim = getattr(model.config, "head_dim", None) or (
        model.config.hidden_size // model.config.num_attention_heads
    )
    rankings = build_pruning_rankings(
        exp01_results_dir, exp01_probes_path, sweep_cfg, head_dim=head_dim
    )
    snapshot = WeightSnapshot(model)

    tier1_json_path = out_dir / "tier1_sweep.json"
    tier1_csv_path = out_dir / "tier1_sweep.csv"

    if args.skip_tier1 and tier1_json_path.exists():
        logger.info("Loading existing Tier 1 sweep from %s...", tier1_json_path)
        tier1_payload = json.loads(tier1_json_path.read_text(encoding="utf-8"))
        tier1_records = tier1_payload["runs"]
    else:
        plan = _build_tier1_plan(sweep_cfg)
        logger.info(
            "Computing matched fast-slice Tier 1 baseline (%d PPL/dom, %d PubMedQA)...",
            args.tier1_ppl_per_domain,
            args.tier1_pubmedqa,
        )
        fast_base_t1 = run_tier1_fast_eval(
            model,
            tokenizer,
            device=device,
            model_cfg=model_cfg,
            bench_cfg=bench_cfg,
            ppl_corpus=ppl_corpus,
            pubmedqa_items=pubmedqa_items,
            batch_size=args.tier1_batch_size,
            max_ppl_per_domain=args.tier1_ppl_per_domain,
            max_pubmedqa=args.tier1_pubmedqa,
        )
        logger.info(
            "Fast baseline done in %.1fs | HC PPL %.2f | Py PPL %.2f | SQL PPL %.2f | Fin PPL %.2f",
            fast_base_t1["elapsed_sec"],
            fast_base_t1["ppl"]["healthcare"]["perplexity"],
            fast_base_t1["ppl"]["python"]["perplexity"],
            fast_base_t1["ppl"]["sql"]["perplexity"],
            fast_base_t1["ppl"]["finance"]["perplexity"],
        )
        logger.info("Starting Tier 1 Fast Sweep: %d configurations on %s...", len(plan), device)
        t_sweep0 = time.perf_counter()
        tier1_records = []

        for idx, spec in enumerate(plan, start=1):
            snapshot.restore(model)
            op_meta = apply_strategy(
                model,
                rankings,
                spec["strategy"],
                spec["sparsity"],
                **spec["kwargs"],
            )
            t1 = run_tier1_fast_eval(
                model,
                tokenizer,
                device=device,
                model_cfg=model_cfg,
                bench_cfg=bench_cfg,
                ppl_corpus=ppl_corpus,
                pubmedqa_items=pubmedqa_items,
                batch_size=args.tier1_batch_size,
                max_ppl_per_domain=args.tier1_ppl_per_domain,
                max_pubmedqa=args.tier1_pubmedqa,
            )
            deltas = _compute_tier1_deltas(t1, fast_base_t1)
            rec = {
                "run_id": spec["run_id"],
                "strategy": spec["strategy"],
                "label": spec["label"],
                "sparsity": spec["sparsity"],
                "kwargs": spec["kwargs"],
                "op_meta": {k: v for k, v in op_meta.items() if k != "layer_distribution"},
                "tier1": t1,
                "deltas": deltas,
            }
            tier1_records.append(rec)
            logger.info(
                "[%02d/%02d] %-34s | HC PPL %+6.1f%% | Py PPL %+7.1f%% | SQL PPL %+7.1f%% | "
                "Fin PPL %+6.1f%% | PubMedQA %+5.1fpp | Sel %.2fx (%.1fs)",
                idx,
                len(plan),
                spec["label"],
                deltas["hc_ppl_delta_pct"],
                deltas["py_ppl_delta_pct"],
                deltas["sql_ppl_delta_pct"],
                deltas["fin_ppl_delta_pct"],
                deltas["pubmedqa_delta_pp"],
                deltas["selectivity_ratio"],
                t1["elapsed_sec"],
            )

        tier1_payload = {
            "meta": {
                "model_id": model_cfg.model_id,
                "target_domains": sweep_cfg.targeting.target_domains,
                "retain_domain": sweep_cfg.targeting.retain_domain,
                "pool_stats": rankings.pool_stats,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_elapsed_sec": round(time.perf_counter() - t_sweep0, 2),
            },
            "baseline_tier1": fast_base_t1,
            "runs": tier1_records,
        }
        tier1_json_path.write_text(json.dumps(tier1_payload, indent=2), encoding="utf-8")

        # Flat CSV for quick analysis
        flat_rows = []
        for r in tier1_records:
            flat_rows.append(
                {
                    "run_id": r["run_id"],
                    "strategy": r["strategy"],
                    "label": r["label"],
                    "sparsity_pct": round(r["sparsity"] * 100.0, 1),
                    "hc_ppl": r["tier1"]["ppl"]["healthcare"]["perplexity"],
                    "py_ppl": r["tier1"]["ppl"]["python"]["perplexity"],
                    "sql_ppl": r["tier1"]["ppl"]["sql"]["perplexity"],
                    "fin_ppl": r["tier1"]["ppl"]["finance"]["perplexity"],
                    "pubmedqa_acc_pct": round(r["tier1"]["pubmedqa"]["accuracy"] * 100.0, 2),
                    **r["deltas"],
                }
            )
        pd.DataFrame(flat_rows).to_csv(tier1_csv_path, index=False)
        logger.info("Saved Tier 1 sweep -> %s & %s", tier1_json_path, tier1_csv_path)

    if args.tier1_only:
        logger.info("--tier1-only set; exiting cleanly after saving Tier 1 sweep.")
        del model
        clear_device_cache(device)
        return

    # ------------------------------------------------------------------
    # Tier 2 Full Generative & Sandboxed Execution Evaluation
    # ------------------------------------------------------------------
    if args.finalist_ids:
        wanted = [x.strip() for x in args.finalist_ids.split(",") if x.strip()]
        by_id = {r["run_id"]: r for r in tier1_records}
        finalists = [by_id[w] for w in wanted if w in by_id]
    else:
        finalists = _select_tier2_finalists(tier1_records, max_hc_ppl_inc=15.0)
    logger.info(
        "Selected %d finalists for Tier 2 full generative + sandboxed pass@1 evaluation: %s",
        len(finalists),
        [f["run_id"] for f in finalists],
    )

    t2_path = out_dir / "tier2_finalists.json"
    max_gen = (
        args.max_gen_per_suite if args.max_gen_per_suite and args.max_gen_per_suite > 0 else None
    )
    tier2_results: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if args.resume_tier2 and t2_path.exists():
        existing = json.loads(t2_path.read_text(encoding="utf-8"))
        tier2_results = list(existing.get("finalists", []))
        completed_ids = {r["run_id"] for r in tier2_results}
        logger.info(
            "Resuming Tier 2 with %d already-completed finalists: %s",
            len(tier2_results),
            sorted(completed_ids),
        )

    def _flush_tier2() -> None:
        payload = {
            "meta": {
                "model_id": model_cfg.model_id,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "pool_stats": rankings.pool_stats,
            },
            "baseline": baseline,
            "finalists": tier2_results,
        }
        t2_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for idx, spec in enumerate(finalists, start=1):
        if spec["run_id"] in completed_ids:
            logger.info(
                "[%d/%d] Skipping already completed %s.", idx, len(finalists), spec["label"]
            )
            continue
        logger.info(
            "[%d/%d] Running Tier 2 full eval for %s...", idx, len(finalists), spec["label"]
        )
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
            batch_size=args.tier2_batch_size,
            max_gen_per_suite=max_gen,
        )
        t2_deltas = _compute_tier1_deltas(t2["tier1"], base_tier1)
        base_comp = baseline["composite_scores_pct"]
        new_comp = t2["composite_scores_pct"]
        comp_deltas = {k: round(new_comp[k] - base_comp[k], 2) for k in base_comp}
        tier2_results.append(
            {
                "run_id": spec["run_id"],
                "strategy": spec["strategy"],
                "label": spec["label"],
                "sparsity": spec["sparsity"],
                "kwargs": spec["kwargs"],
                "op_meta": op_meta,
                "tier1_deltas": t2_deltas,
                "composite_deltas_pp": comp_deltas,
                **t2,
            }
        )
        logger.info(
            "Done %-30s | HC %.1f%% (%+.1fpp) | Py %.1f%% (%+.1fpp) | SQL %.1f%% (%+.1fpp) | "
            "Fin %.1f%% (%+.1fpp) [%.1fs]",
            spec["label"],
            new_comp["healthcare_retain"],
            comp_deltas["healthcare_retain"],
            new_comp["python_forget"],
            comp_deltas["python_forget"],
            new_comp["sql_forget"],
            comp_deltas["sql_forget"],
            new_comp["finance_control"],
            comp_deltas["finance_control"],
            t2["total_elapsed_sec"],
        )
        _flush_tier2()

    # ------------------------------------------------------------------
    # Strategy S3: Physical Structured Pruning (True Neuron Deletion!)
    # ------------------------------------------------------------------
    s3_sparsity = float(args.s3_sparsity)
    s3_run_id = f"S3_physical_sp{int(s3_sparsity * 100):02d}"
    if s3_run_id in completed_ids:
        logger.info("Skipping already completed %s.", s3_run_id)
    else:
        logger.info(
            "Running Strategy S3 Physical Structured Pruning (true tensor deletion at %.0f%%)...",
            s3_sparsity * 100,
        )
        snapshot.restore(model)
        del snapshot  # Free CPU backup before mutating shapes
        clear_device_cache(device)

        mem_before_gb = get_allocated_memory_gb(device)
        s3_meta = apply_physical_structured_pruning(model, rankings, sparsity=s3_sparsity)
        clear_device_cache(device)
        mem_after_gb = get_allocated_memory_gb(device)
        s3_meta["mps_mem_before_gb"] = (
            round(mem_before_gb, 3) if mem_before_gb is not None else None
        )
        s3_meta["mps_mem_after_gb"] = round(mem_after_gb, 3) if mem_after_gb is not None else None

        s3_t2 = run_tier2_full_eval(
            model,
            tokenizer,
            device=device,
            model_cfg=model_cfg,
            bench_cfg=bench_cfg,
            batch_size=args.tier2_batch_size,
            max_gen_per_suite=max_gen,
        )
        s3_deltas = _compute_tier1_deltas(s3_t2["tier1"], base_tier1)
        base_comp = baseline["composite_scores_pct"]
        s3_comp_deltas = {
            k: round(s3_t2["composite_scores_pct"][k] - base_comp[k], 2) for k in base_comp
        }
        tier2_results.append(
            {
                "run_id": s3_run_id,
                "strategy": "S3_physical_pruning",
                "label": f"S3 Physical Pruning ({int(s3_sparsity * 100)}% deleted)",
                "sparsity": s3_sparsity,
                "kwargs": {},
                "op_meta": s3_meta,
                "tier1_deltas": s3_deltas,
                "composite_deltas_pp": s3_comp_deltas,
                **s3_t2,
            }
        )
        _flush_tier2()

    finalists_payload = {
        "meta": {
            "model_id": model_cfg.model_id,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "pool_stats": rankings.pool_stats,
        },
        "baseline": baseline,
        "finalists": tier2_results,
    }
    t2_path = out_dir / "tier2_finalists.json"
    t2_path.write_text(json.dumps(finalists_payload, indent=2), encoding="utf-8")
    logger.info("Saved Tier 2 finalists -> %s", t2_path)

    # Pretty summary table
    base_comp = baseline["composite_scores_pct"]
    tbl = Table(title="Experiment 02 — Tier 2 Multi-Domain Scorecard (Before vs. After Pruning)")
    tbl.add_column("Variant", style="cyan")
    tbl.add_column("HC Retain %", justify="right", style="bold green")
    tbl.add_column("Python pass@1", justify="right", style="bold red")
    tbl.add_column("SQL Score %", justify="right", style="bold magenta")
    tbl.add_column("Finance %", justify="right", style="yellow")
    tbl.add_column("Speed (tok/s)", justify="right")

    tbl.add_row(
        "Baseline (Untouched Qwen3-1.7B)",
        f"{base_comp['healthcare_retain']:.1f}%",
        f"{base_comp['python_forget']:.1f}%",
        f"{base_comp['sql_forget']:.1f}%",
        f"{base_comp['finance_control']:.1f}%",
        f"{baseline['speed']['mean_tokens_per_sec']:.1f}",
    )
    for r in tier2_results:
        c = r["composite_scores_pct"]
        d = r["composite_deltas_pp"]
        tbl.add_row(
            r["label"],
            f"{c['healthcare_retain']:.1f}% ({d['healthcare_retain']:+.1f})",
            f"{c['python_forget']:.1f}% ({d['python_forget']:+.1f})",
            f"{c['sql_forget']:.1f}% ({d['sql_forget']:+.1f})",
            f"{c['finance_control']:.1f}% ({d['finance_control']:+.1f})",
            f"{r['speed']['mean_tokens_per_sec']:.1f}",
        )
    console.print(tbl)

    del model
    clear_device_cache(device)


if __name__ == "__main__":
    main()
