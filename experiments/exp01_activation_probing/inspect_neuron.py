#!/usr/bin/env python3
"""Instant CLI inspector for the 172,032-neuron Soft Domain & Task Classification Atlas.

Examples:
  uv run python experiments/exp01_activation_probing/inspect_neuron.py --layer 17 --neuron 1042
  uv run python experiments/exp01_activation_probing/inspect_neuron.py \
      --top 15 --domain python --min-purity 0.6
  uv run python experiments/exp01_activation_probing/inspect_neuron.py \
      --top 15 --task summarization --min-purity 0.35
  uv run python experiments/exp01_activation_probing/inspect_neuron.py --layer 13 --buckets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rich.table import Table

from weight_scalpel.common.logging import console
from weight_scalpel.exp01_activation_probing.config import load_probing_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Query per-neuron soft Domain & Task atlas.")
    parser.add_argument("--layer", type=int, default=None, help="Filter to layer 0..27")
    parser.add_argument("--neuron", type=int, default=None, help="Inspect one neuron ID 0..6143")
    parser.add_argument(
        "--domain",
        choices=["healthcare", "python", "sql", "finance", "retail_ops", "shakespeare"],
        default=None,
        help="Rank neurons by soft probability for this domain",
    )
    parser.add_argument(
        "--task",
        choices=["summarization", "extraction", "qa_inference", "generation"],
        default=None,
        help="Rank neurons by soft probability for this task (decision boundary)",
    )
    parser.add_argument("--min-purity", type=float, default=0.0, help="Minimum purity threshold")
    parser.add_argument("--top", type=int, default=15, help="Number of top neurons to display")
    parser.add_argument(
        "--buckets",
        action="store_true",
        help="Show within-layer soft functional buckets for --layer",
    )
    parser.add_argument("--atlas-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.atlas_dir or load_probing_config().resolved_output_dir()
    parquet_path = out_dir / "neuron_soft_atlas.parquet"
    report_path = out_dir / "probing_report.json"

    if args.buckets:
        if args.layer is None:
            raise SystemExit("Please pass --layer <0..27> with --buckets.")
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        layer_info = rep["soft_atlas"]["layers"][args.layer]
        tbl = Table(title=f"Layer {args.layer} — Within-Layer Soft Functional Buckets")
        tbl.add_column("Bucket", style="cyan")
        tbl.add_column("Auto Label", style="bold")
        tbl.add_column("Neurons", justify="right")
        tbl.add_column("Weights (M)", justify="right")
        tbl.add_column("Domain Soft % (HC/Py/SQL)")
        tbl.add_column("Task Soft % (Sum/Ext/QA/Gen)")
        tbl.add_column("Dom Pur", justify="right")
        tbl.add_column("Task Pur", justify="right")
        for b in layer_info["buckets"]:
            dp = b["domain_probs"]
            tp = b["task_probs_decision"]
            tbl.add_row(
                f"L{args.layer}-B{b['bucket_id']:02d}",
                b["label"],
                str(b["neuron_count"]),
                f"{b['weight_count_millions']:.2f}M",
                f"{dp['healthcare']:.0f} / {dp['python']:.0f} / {dp['sql']:.0f}",
                f"{tp['summarization']:.0f} / {tp['extraction']:.0f} / "
                f"{tp['qa_inference']:.0f} / {tp['generation']:.0f}",
                f"{b['domain_purity']:.3f}",
                f"{b['task_purity_decision']:.3f}",
            )
        console.print(tbl)
        return

    if not parquet_path.exists():
        raise SystemExit(
            f"Soft atlas not found at {parquet_path}. "
            "Run `uv run python experiments/exp01_activation_probing/run_probing.py`."
        )
    df = pd.read_parquet(parquet_path)

    if args.layer is not None:
        df = df[df["layer"] == args.layer]

    if args.neuron is not None:
        if args.layer is None:
            raise SystemExit("Please provide --layer <0..27> along with --neuron <0..6143>.")
        sub = df[df["neuron"] == args.neuron]
        if sub.empty:
            raise SystemExit(f"Neuron L{args.layer}:#{args.neuron} not found.")
        row = sub.iloc[0]
        tbl = Table(title=f"Exact Soft Classification — Layer {args.layer}, Neuron #{args.neuron}")
        tbl.add_column("Metric", style="cyan")
        tbl.add_column("Value", style="bold")
        tbl.add_row(
            "Owned MLP Weights",
            f"{int(row['weight_count']):,} (||W_down||={row['w_down_norm']:.3f})",
        )
        tbl.add_row(
            "Within-Layer Soft Bucket",
            f"L{args.layer}-B{int(row['bucket_id']):02d} "
            f"(membership={row['bucket_soft_prob'] * 100:.1f}%)",
        )
        tbl.add_row(
            "3-Domain Soft Posterior (sums to 100%)",
            f"Healthcare={row['p_dom_healthcare'] * 100:.1f}% | "
            f"Python={row['p_dom_python'] * 100:.1f}% | SQL={row['p_dom_sql'] * 100:.1f}% "
            f"(Purity={row['domain_purity']:.3f})",
        )
        tbl.add_row(
            "6-Domain Summarization Soft Posterior",
            f"HC={row['p_sum6_healthcare'] * 100:.1f}% | Py={row['p_sum6_python'] * 100:.1f}% | "
            f"SQL={row['p_sum6_sql'] * 100:.1f}% | Fin={row['p_sum6_finance'] * 100:.1f}% | "
            f"Retail={row['p_sum6_retail_ops'] * 100:.1f}% | "
            f"Shak={row['p_sum6_shakespeare'] * 100:.1f}%",
        )
        tbl.add_row(
            "4-Task Soft Posterior (Decision Last-3)",
            f"Sum={row['p_task_d_summarization'] * 100:.1f}% | "
            f"Ext={row['p_task_d_extraction'] * 100:.1f}% | "
            f"QA={row['p_task_d_qa_inference'] * 100:.1f}% | "
            f"Gen={row['p_task_d_generation'] * 100:.1f}% "
            f"(Purity={row['task_purity_decision']:.3f})",
        )
        tbl.add_row(
            "Conditional Firing Rates P(fires | Domain)",
            f"HC={row['fire_prob_healthcare'] * 100:.1f}% | "
            f"Py={row['fire_prob_python'] * 100:.1f}% | "
            f"SQL={row['fire_prob_sql'] * 100:.1f}%",
        )
        tbl.add_row(
            "Soft Role Probabilities (ANOVA)",
            f"Domain={row['role_prob_domain'] * 100:.1f}% | "
            f"Task={row['role_prob_task'] * 100:.1f}% | "
            f"Interaction={row['role_prob_interaction'] * 100:.1f}% | "
            f"General={row['role_prob_general'] * 100:.1f}%",
        )
        console.print(tbl)
        return

    # Ranked search mode
    if args.domain:
        col = (
            f"p_dom_{args.domain}"
            if args.domain in {"healthcare", "python", "sql"}
            else f"p_sum6_{args.domain}"
        )
        pur_col = (
            "domain_purity" if args.domain in {"healthcare", "python", "sql"} else "sum6_purity"
        )
        df = df[df[pur_col] >= args.min_purity].sort_values(by=[col, pur_col], ascending=False)
        title = f"Top {args.top} Soft-Classified Neurons — Domain: {args.domain.upper()}"
    elif args.task:
        col = f"p_task_d_{args.task}"
        df = df[df["task_purity_decision"] >= args.min_purity].sort_values(
            by=[col, "task_purity_decision"], ascending=False
        )
        title = f"Top {args.top} Soft-Classified Neurons — Task: {args.task} (Decision Boundary)"
    else:
        df = df.sort_values(by="domain_purity", ascending=False)
        title = f"Top {args.top} Highest-Purity Neurons"

    tbl = Table(title=title)
    tbl.add_column("Layer:Neuron", style="cyan")
    tbl.add_column("Bucket", style="magenta")
    tbl.add_column("Domain Soft % (HC/Py/SQL)")
    tbl.add_column("Task Soft % (Sum/Ext/QA/Gen)")
    tbl.add_column("Fire % (HC/Py/SQL)")
    tbl.add_column("Dom Pur", justify="right")
    tbl.add_column("Task Pur", justify="right")

    for _, r in df.head(args.top).iterrows():
        dom_str = (
            f"{r['p_dom_healthcare'] * 100:.1f} / "
            f"{r['p_dom_python'] * 100:.1f} / "
            f"{r['p_dom_sql'] * 100:.1f}"
        )
        task_str = (
            f"{r['p_task_d_summarization'] * 100:.1f} / "
            f"{r['p_task_d_extraction'] * 100:.1f} / "
            f"{r['p_task_d_qa_inference'] * 100:.1f} / "
            f"{r['p_task_d_generation'] * 100:.1f}"
        )
        fire_str = (
            f"{r['fire_prob_healthcare'] * 100:.0f} / "
            f"{r['fire_prob_python'] * 100:.0f} / "
            f"{r['fire_prob_sql'] * 100:.0f}"
        )
        tbl.add_row(
            f"L{int(r['layer']):02d}:#{int(r['neuron']):04d}",
            f"B{int(r['bucket_id']):02d} ({r['bucket_soft_prob'] * 100:.0f}%)",
            dom_str,
            task_str,
            fire_str,
            f"{r['domain_purity']:.3f}",
            f"{r['task_purity_decision']:.3f}",
        )
    console.print(tbl)


if __name__ == "__main__":
    main()
