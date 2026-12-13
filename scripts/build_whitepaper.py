#!/usr/bin/env python3
"""Generate 6 high-DPI publication figures and compile docs/weight_scalpel_whitepaper.docx."""

from __future__ import annotations

import argparse
from pathlib import Path

from weight_scalpel.config import get_project_root, load_probing_config
from weight_scalpel.probing.whitepaper import build_whitepaper
from weight_scalpel.utils.logging import get_logger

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
    output_docx = args.output_docx or (root / "docs" / "weight_scalpel_whitepaper.docx")
    figures_dir = args.figures_dir or (root / "docs" / "whitepaper_figures")

    docx_path, fig_paths = build_whitepaper(
        results_dir=results_dir,
        output_docx=output_docx,
        figures_dir=figures_dir,
    )
    logger.info("Generated %d publication figures in [bold]%s[/bold]", len(fig_paths), figures_dir)
    logger.info("Compiled IEEE white paper -> [bold]%s[/bold]", docx_path)


if __name__ == "__main__":
    main()
