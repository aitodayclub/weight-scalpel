#!/usr/bin/env python3
"""Generate the Unified 16-Slide 16:9 Widescreen Video Presentation Deck PDF (Exp 01-03)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ws_mplcache")

from weight_scalpel.common.config import get_project_root
from weight_scalpel.common.logging import get_logger
from weight_scalpel.common.presentation import build_unified_presentation_pdf

logger = get_logger("build_unified_presentation")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 16-slide 16:9 unified video presentation PDF (Experiments 01-03)."
    )
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--output-pdf", type=Path, default=None)
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to save per-slide PNG previews for visual QA",
    )
    args = parser.parse_args()

    root = get_project_root()
    pdf_path = build_unified_presentation_pdf(
        root=root,
        figures_dir=args.figures_dir,
        output_pdf=args.output_pdf,
        preview_dir=args.preview_dir,
    )
    logger.info("Compiled Unified 16-Slide 16:9 Presentation PDF -> %s", pdf_path)


if __name__ == "__main__":
    main()
