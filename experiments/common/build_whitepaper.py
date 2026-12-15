#!/usr/bin/env python3
"""Generate 10 high-DPI figures and compile the Unified 3-Experiment White Paper (.docx)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ws_mplcache")

from weight_scalpel.common.config import get_project_root
from weight_scalpel.common.logging import get_logger
from weight_scalpel.common.whitepaper import build_unified_whitepaper

logger = get_logger("build_unified_whitepaper")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Unified 3-Experiment IEEE-grade White Paper DOCX & 10 300-DPI figures."
    )
    parser.add_argument("--output-docx", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args()

    root = get_project_root()
    docx_path, fig_paths = build_unified_whitepaper(
        root=root,
        output_docx=args.output_docx,
        figures_dir=args.figures_dir,
    )
    logger.info("Generated %d 300-DPI figures -> %s", len(fig_paths), fig_paths[0].parent)
    logger.info("Compiled Unified 3-Experiment White Paper -> %s", docx_path)


if __name__ == "__main__":
    main()
