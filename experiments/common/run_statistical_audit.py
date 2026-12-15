#!/usr/bin/env python3
"""Compute exact Wilson 95% CIs, Fisher exact p-values & power analysis for Exp 02 & Exp 03."""

from __future__ import annotations

from weight_scalpel.common.config import get_project_root
from weight_scalpel.common.logging import get_logger
from weight_scalpel.common.stats import run_statistical_rigor_audit

logger = get_logger("statistical_audit")


def main() -> None:
    root = get_project_root()
    report = run_statistical_rigor_audit(root)
    logger.info(
        "Saved statistical rigor audit -> "
        "results/exp03_weight_space_programming/statistical_rigor.json"
    )
    for model, metrics in report["comparisons_vs_base"].items():
        py = metrics["python_combined"]
        sql = metrics["sql_exec"]
        pqa = metrics["pubmedqa"]
        js = metrics["hc_json"]
        logger.info(
            "%-35s | Py: %5.1f%% (%s, p=%s) | SQL: %5.1f%% (p=%s) "
            "| PubMedQA: %5.1f%% (%+5.1fpp, p=%s) | JSON: %5.1f%% (p=%s)",
            model,
            py["treat_pct"],
            py["significance"],
            py["fisher_p"],
            sql["treat_pct"],
            sql["fisher_p"],
            pqa["treat_pct"],
            pqa["delta_pp"],
            pqa["fisher_p"],
            js["treat_pct"],
            js["fisher_p"],
        )


if __name__ == "__main__":
    main()
