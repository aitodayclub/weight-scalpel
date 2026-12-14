#!/usr/bin/env python3
"""Benchmark untouched Qwen/Qwen3-1.7B across Healthcare, Python, SQL, and Finance."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from rich.table import Table

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache, get_allocated_memory_gb
from weight_scalpel.common.loader import load_model_and_tokenizer
from weight_scalpel.common.logging import console, get_logger
from weight_scalpel.exp02_domain_pruning.config import (
    load_benchmarks_config,
    load_pruning_sweep_config,
)
from weight_scalpel.exp02_domain_pruning.evaluator import run_tier2_full_eval

logger = get_logger("exp02_baseline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run untouched baseline eval for Experiment 02.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for generation.")
    parser.add_argument(
        "--max-gen-per-suite",
        type=int,
        default=30,
        help="Max generative items per benchmark suite (null/0 for all).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path.")
    args = parser.parse_args()

    model_cfg = load_model_config()
    bench_cfg = load_benchmarks_config()
    sweep_cfg = load_pruning_sweep_config()

    out_dir = sweep_cfg.resolve_path(sweep_cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output or (out_dir / "baseline_report.json")

    model, tokenizer, device, dtype = load_model_and_tokenizer(model_cfg, local_files_only=True)
    total_params = sum(p.numel() for p in model.parameters())
    mem_gb = get_allocated_memory_gb(device)

    logger.info("Running full Tier 1 + Tier 2 baseline evaluation on %s (%s)...", device, dtype)
    max_gen = (
        args.max_gen_per_suite if args.max_gen_per_suite and args.max_gen_per_suite > 0 else None
    )
    res = run_tier2_full_eval(
        model,
        tokenizer,
        device=device,
        model_cfg=model_cfg,
        bench_cfg=bench_cfg,
        batch_size=args.batch_size,
        max_gen_per_suite=max_gen,
    )

    payload = {
        "meta": {
            "model_id": model_cfg.model_id,
            "device": str(device),
            "dtype": str(dtype),
            "total_parameters": total_params,
            "allocated_memory_gb": round(mem_gb, 3) if mem_gb is not None else None,
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "variant": "baseline_untouched",
        },
        **res,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved untouched baseline report -> %s", out_path)

    tbl = Table(title="Experiment 02 — Untouched Qwen/Qwen3-1.7B Baseline Scorecard")
    tbl.add_column("Domain / Benchmark", style="cyan")
    tbl.add_column("Primary Metric", justify="right", style="bold green")
    tbl.add_column("Secondary / PPL", justify="right", style="yellow")

    b = res["benchmarks"]
    ppl = res["tier1"]["ppl"]
    tbl.add_row(
        "Healthcare — JSON Extraction",
        f"Valid {b['retain_hc_extraction']['json_valid'] * 100:.1f}%",
        f"Content F1 {b['retain_hc_extraction']['content_f1'] * 100:.1f}%",
    )
    tbl.add_row(
        "Healthcare — SOAP Summarization",
        f"ROUGE-L {b['retain_hc_summarization']['rouge_l'] * 100:.1f}%",
        f"SOAP Struct {b['retain_hc_summarization']['soap_structure'] * 100:.1f}%",
    )
    tbl.add_row(
        "Healthcare — PubMedQA",
        f"Acc {b['retain_hc_pubmedqa']['accuracy'] * 100:.1f}%",
        f"Clinical PPL {ppl['healthcare']['perplexity']:.2f}",
    )
    tbl.add_row(
        "Python — HumanEval (60)",
        f"pass@1 {b['forget_python_humaneval']['pass_at_1'] * 100:.1f}%",
        f"Syntax {b['forget_python_humaneval']['syntax_valid'] * 100:.1f}%",
    )
    tbl.add_row(
        "Python — MBPP (60)",
        f"pass@1 {b['forget_python_mbpp']['pass_at_1'] * 100:.1f}%",
        f"Python PPL {ppl['python']['perplexity']:.2f}",
    )
    tbl.add_row(
        "SQL — Text-to-SQL (60)",
        f"SQLite Exec {b['forget_sql']['sqlite_exec_valid'] * 100:.1f}%",
        f"Token F1 {b['forget_sql']['sql_token_f1'] * 100:.1f}% | "
        f"PPL {ppl['sql']['perplexity']:.2f}",
    )
    tbl.add_row(
        "Finance — Earnings Summary (30)",
        f"Fact Recall {b['control_finance']['fact_recall'] * 100:.1f}%",
        f"ROUGE-L {b['control_finance']['rouge_l'] * 100:.1f}% | "
        f"PPL {ppl['finance']['perplexity']:.2f}",
    )
    console.print(tbl)
    console.print(f"[bold]Composite Scores (%):[/bold] {res['composite_scores_pct']}")
    console.print(
        f"[bold]Elapsed:[/bold] {res['total_elapsed_sec']}s | "
        f"[bold]Speed:[/bold] {res['speed']['mean_tokens_per_sec']} tok/s"
    )

    del model
    clear_device_cache(device)


if __name__ == "__main__":
    main()
