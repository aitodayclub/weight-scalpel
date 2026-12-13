#!/usr/bin/env python3
"""Download open-access HF datasets and construct Layer 1 Probes + Layer 2 Benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.table import Table

from slm_unlearn.config import load_datasets_config, load_model_config
from slm_unlearn.data.builder import build_datasets
from slm_unlearn.utils.logging import console, get_logger

logger = get_logger("prepare_datasets")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and build 2-layer dataset suite.")
    parser.add_argument("--datasets-config", type=Path, default=None, help="Path to datasets.yaml")
    parser.add_argument("--model-config", type=Path, default=None, help="Path to model.yaml")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Build processed splits using already cached data/raw/",
    )
    parser.add_argument("--force-download", action="store_true", help="Force re-download raw data")
    args = parser.parse_args()

    ds_cfg = load_datasets_config(args.datasets_config)
    model_cfg = load_model_config(args.model_config)
    manifest = build_datasets(
        config=ds_cfg,
        model_config=model_cfg,
        download=not args.skip_download,
        force_download=args.force_download,
    )

    # Pretty-print Layer 1 3x4 Factorial Probe summary
    probe_table = Table(title="Layer 1: 3x4 Factorial Activation Probes")
    probe_table.add_column("Cell (Domain x Task)", style="cyan")
    probe_table.add_column("Count", justify="right")
    probe_table.add_column("Mean Chars", justify="right")
    probe_table.add_column("Mean Tokens", justify="right")
    probe_table.add_column("Max Tokens", justify="right")
    for cell, stats in manifest["layer1_probes"]["cells"].items():
        probe_table.add_row(
            cell,
            str(stats["count"]),
            str(stats["mean_chars"]),
            str(stats["mean_tokens"]),
            str(stats["max_tokens"]),
        )
    console.print(probe_table)

    # Pretty-print Layer 2 Disjoint Benchmarks summary
    bench_table = Table(title="Layer 2: Strictly Disjoint Evaluation Benchmarks")
    bench_table.add_column("Benchmark", style="magenta")
    bench_table.add_column("Group", style="bold")
    bench_table.add_column("Domain")
    bench_table.add_column("Task")
    bench_table.add_column("Count", justify="right")
    for name, info in manifest["layer2_benchmarks"]["splits"].items():
        bench_table.add_row(
            name,
            str(info["split_group"]),
            str(info["domain"]),
            str(info["task"]),
            str(info["count"]),
        )
    console.print(bench_table)


if __name__ == "__main__":
    main()
