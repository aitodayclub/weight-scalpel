#!/usr/bin/env python3
"""Rebuild Experiment 03 Weight-Space Programming HTML dashboard & Markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp03_weight_space_programming.config import load_wsp_config
from weight_scalpel.exp03_weight_space_programming.dashboard import render_wsp_dashboard_html
from weight_scalpel.exp03_weight_space_programming.report import render_wsp_report_md

logger = get_logger("exp03_report")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Experiment 03 WSP HTML & MD report.")
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()

    wsp_cfg = load_wsp_config()
    out_dir = args.results_dir or wsp_cfg.resolve_path(wsp_cfg.paths.output_dir)

    t1 = json.loads((out_dir / "wsp_tier1_sweep.json").read_text(encoding="utf-8"))
    t2 = json.loads((out_dir / "wsp_tier2_results.json").read_text(encoding="utf-8"))
    log_path = out_dir / "surgeon_log.jsonl"
    surgeon_log = (
        [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if log_path.exists()
        else []
    )

    md = render_wsp_report_md(t1, t2, out_dir / "WSP_ANALYSIS_REPORT.md")
    html = render_wsp_dashboard_html(
        t1, t2, out_dir / "wsp_dashboard.html", surgeon_log=surgeon_log
    )
    logger.info("Rebuilt Exp 03 Markdown -> %s", md)
    logger.info("Rebuilt Exp 03 HTML     -> %s", html)


if __name__ == "__main__":
    main()
