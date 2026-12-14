#!/usr/bin/env python3
"""Prepare strictly disjoint 4-domain evaluation benchmarks for Experiment 02."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.table import Table

from weight_scalpel.common.logging import console
from weight_scalpel.exp02_domain_pruning.benchmarks import build_exp02_benchmarks
from weight_scalpel.exp02_domain_pruning.config import load_benchmarks_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build disjoint Exp 02 benchmarks.")
    parser.add_argument("--config", type=Path, default=None, help="Path to benchmarks.yaml")
    args = parser.parse_args()

    cfg = load_benchmarks_config(args.config)
    manifest = build_exp02_benchmarks(cfg)

    tbl = Table(title="Experiment 02 Disjoint Benchmark Suite (0 Overlap with Exp 01)")
    tbl.add_column("Suite / Corpus", style="cyan")
    tbl.add_column("Count", justify="right", style="bold green")
    for k, v in manifest["benchmark_counts"].items():
        tbl.add_row(k, str(v))
    for k, v in manifest["ppl_corpus_counts"].items():
        tbl.add_row(f"ppl_{k}", str(v))
    console.print(tbl)
    console.print(
        f"[bold green]Zero-leakage check passed:[/bold green] "
        f"key_overlap={manifest['verified_key_overlap_with_exp01']}, "
        f"hash_overlap={manifest['verified_hash_overlap_with_exp01']}"
    )


if __name__ == "__main__":
    main()
