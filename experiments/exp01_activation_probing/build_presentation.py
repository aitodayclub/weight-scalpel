#!/usr/bin/env python3
"""Generate the 12-slide 16:9 widescreen video presentation PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

from weight_scalpel.common.config import get_project_root
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp01_activation_probing.config import load_probing_config
from weight_scalpel.exp01_activation_probing.presentation import build_presentation_pdf

logger = get_logger("build_presentation")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 12-slide 16:9 presentation PDF.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--output-pdf", type=Path, default=None)
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to dump per-slide PNG previews for visual QA",
    )
    args = parser.parse_args()

    root = get_project_root()
    results_dir = args.results_dir or load_probing_config().resolved_output_dir(root)
    figures_dir = args.figures_dir or (
        root / "docs" / "experiments" / "exp01_activation_probing" / "whitepaper_figures"
    )
    output_pdf = args.output_pdf or (
        root
        / "docs"
        / "experiments"
        / "exp01_activation_probing"
        / "weight_scalpel_presentation.pdf"
    )

    pdf_path = build_presentation_pdf(
        results_dir=results_dir,
        figures_dir=figures_dir,
        output_pdf=output_pdf,
        preview_dir=args.preview_dir,
    )
    logger.info("Compiled 12-slide 16:9 presentation PDF -> [bold]%s[/bold]", pdf_path)


if __name__ == "__main__":
    main()
