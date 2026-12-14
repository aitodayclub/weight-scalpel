#!/usr/bin/env python3
"""Download open-access source datasets and build the controlled 3x4 activation probe suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.table import Table

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.logging import console
from weight_scalpel.exp01_activation_probing.builder import build_probe_suite
from weight_scalpel.exp01_activation_probing.config import load_probes_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3x4 Domain x Task activation probe suite.")
    parser.add_argument("--probes-config", type=Path, default=None, help="Path to probes.yaml")
    parser.add_argument("--model-config", type=Path, default=None, help="Path to model.yaml")
    parser.add_argument("--skip-download", action="store_true", help="Reuse cached data/raw/")
    parser.add_argument("--force-download", action="store_true", help="Force re-download raw data")
    args = parser.parse_args()

    probes_cfg = load_probes_config(args.probes_config)
    model_cfg = load_model_config(args.model_config)
    manifest = build_probe_suite(
        config=probes_cfg,
        model_config=model_cfg,
        download=not args.skip_download,
        force_download=args.force_download,
    )

    table = Table(title="Controlled 3x4 Domain x Task Activation Probes")
    table.add_column("Cell (Domain x Task)", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Mean Chars", justify="right")
    table.add_column("Mean Tokens", justify="right")
    table.add_column("Max Tokens", justify="right")
    for cell, stats in manifest["factorial_probes"]["cells"].items():
        table.add_row(
            cell,
            str(stats["count"]),
            str(stats["mean_chars"]),
            str(stats["mean_tokens"]),
            str(stats["max_tokens"]),
        )
    console.print(table)


if __name__ == "__main__":
    main()
