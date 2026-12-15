#!/usr/bin/env python3
"""Build the Consolidated Central Control Center HTML & Canonical Experiment Registry JSON."""

from __future__ import annotations

from weight_scalpel.common.central_dashboard import (
    build_experiment_registry,
    render_central_dashboard_html,
)
from weight_scalpel.common.config import get_project_root
from weight_scalpel.common.logging import get_logger

logger = get_logger("build_central_dashboard")


def main() -> None:
    root = get_project_root()
    registry = build_experiment_registry(root)
    html_path = render_central_dashboard_html(
        registry, root / "results" / "weight_scalpel_central_dashboard.html"
    )
    logger.info(
        "Built canonical registry (%d models, %d surgeon iters, %d audit entries) -> %s",
        len(registry["models"]),
        len(registry["exp03_surgeon_log"]),
        len(registry["mapping_history"]),
        root / "results" / "experiment_registry.json",
    )
    logger.info("Built Unified Central Control Center HTML -> %s", html_path)


if __name__ == "__main__":
    main()
