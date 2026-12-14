#!/usr/bin/env python3
"""Build interactive Pareto & Before/After HTML dashboard + Markdown report for Experiment 02."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.config import load_pruning_sweep_config
from weight_scalpel.exp02_domain_pruning.dashboard import render_pruning_dashboard_html
from weight_scalpel.exp02_domain_pruning.report import render_pruning_report_md

logger = get_logger("exp02_report")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Experiment 02 HTML dashboard & MD report.")
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()

    sweep_cfg = load_pruning_sweep_config()
    out_dir = args.results_dir or sweep_cfg.resolve_path(sweep_cfg.paths.output_dir)

    t1_path = out_dir / "tier1_sweep.json"
    t2_path = out_dir / "tier2_finalists.json"
    if not t1_path.exists() or not t2_path.exists():
        raise FileNotFoundError(
            f"Missing sweep outputs in {out_dir}. "
            "Run `experiments/exp02_domain_pruning/run_pruning_sweep.py` first."
        )

    tier1_data = json.loads(t1_path.read_text(encoding="utf-8"))
    tier2_data = json.loads(t2_path.read_text(encoding="utf-8"))

    md_path = render_pruning_report_md(
        tier1_data, tier2_data, out_dir / "PRUNING_ANALYSIS_REPORT.md"
    )
    html_path = render_pruning_dashboard_html(
        tier1_data, tier2_data, out_dir / "pruning_dashboard.html"
    )
    logger.info("Generated Experiment 02 Markdown report -> %s", md_path)
    logger.info("Generated Experiment 02 Interactive HTML -> %s", html_path)


if __name__ == "__main__":
    main()
