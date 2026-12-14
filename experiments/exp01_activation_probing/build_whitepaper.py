#!/usr/bin/env python3
"""Generate 6 high-DPI figures and compile the Exp 01 Word white paper (.docx)."""

from __future__ import annotations

import argparse
from pathlib import Path

from weight_scalpel.common.config import get_project_root
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp01_activation_probing.config import load_probing_config
from weight_scalpel.exp01_activation_probing.whitepaper import build_whitepaper

logger = get_logger("build_whitepaper")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build IEEE-grade white paper DOCX & 300-DPI figures."
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-docx", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args()

    root = get_project_root()
    results_dir = args.results_dir or load_probing_config().resolved_output_dir(root)
    output_docx = args.output_docx or (
        root
        / "docs"
        / "experiments"
        / "exp01_activation_probing"
        / "weight_scalpel_whitepaper.docx"
    )
    figures_dir = args.figures_dir or (
        root / "docs" / "experiments" / "exp01_activation_probing" / "whitepaper_figures"
    )

    docx_path, fig_paths = build_whitepaper(
        results_dir=results_dir,
        output_docx=output_docx,
        figures_dir=figures_dir,
    )
    logger.info("Generated %d publication figures in [bold]%s[/bold]", len(fig_paths), figures_dir)
    logger.info("Compiled IEEE white paper -> [bold]%s[/bold]", docx_path)


if __name__ == "__main__":
    main()
