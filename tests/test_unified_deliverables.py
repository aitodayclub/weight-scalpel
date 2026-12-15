"""Automated verification tests for Unified Exp 01-03 Deliverables, Statistics & Repo Hygiene."""

from __future__ import annotations

import json
import re

from docx import Document

from weight_scalpel.common.config import get_project_root
from weight_scalpel.common.stats import (
    exact_fisher_comparison,
    newcombe_diff_ci,
    two_proportion_mde_pp,
    wilson_ci,
)


def test_statistical_rigor_math_invariants() -> None:
    lo, hi = wilson_ci(20, 32)
    assert 0.44 < lo < 0.625 < hi < 0.79

    d_lo, d_hi = newcombe_diff_ci(0, 32, 20, 32)
    assert d_lo < -0.625 < d_hi < -0.35

    res = exact_fisher_comparison(0, 32, 20, 32)
    assert res["delta_pp"] == -62.5
    assert res["fisher_p"] < 1e-6
    assert "p < 0.001" in res["significance"]

    mde = two_proportion_mde_pp(0.575, 40)
    assert 25.0 < mde < 36.0


def test_statistical_rigor_artifact_exists_and_valid() -> None:
    root = get_project_root()
    stats_path = root / "results/exp03_weight_space_programming/statistical_rigor.json"
    assert stats_path.exists(), "statistical_rigor.json missing"
    data = json.loads(stats_path.read_text(encoding="utf-8"))

    comps = data["comparisons_vs_base"]
    assert "Exp 02 S4 Wanda (15%)" in comps
    assert "Exp 03 prog_v02 (Clinical Champion)" in comps
    assert "Exp 03 prog_v06 (0% Lock + Refusal)" in comps
    assert comps["Exp 03 prog_v06 (0% Lock + Refusal)"]["sql_exec"]["fisher_p"] < 1e-7
    assert comps["Exp 03 prog_v06 (0% Lock + Refusal)"]["python_combined"]["fisher_p"] < 1e-7
    assert comps["Exp 02 C1 Random Control"]["sql_exec"]["fisher_p"] > 0.5


def test_unified_whitepaper_and_16slide_video_deck_integrity() -> None:
    root = get_project_root()
    docx_path = root / "docs/weight_scalpel_whitepaper.docx"
    pdf_path = root / "docs/weight_scalpel_presentation.pdf"
    figs_dir = root / "docs/whitepaper_figures"

    assert docx_path.exists() and docx_path.stat().st_size > 500_000
    assert pdf_path.exists() and pdf_path.stat().st_size > 500_000

    # Verify all 10 high-DPI figures exist
    pngs = sorted(figs_dir.glob("fig*.png"))
    assert len(pngs) == 10, f"Expected 10 figures, found {len(pngs)}"
    for p in pngs:
        assert p.stat().st_size > 20_000

    # Open DOCX and verify key sections across Exp 01, Exp 02, Exp 03 & Statistical Rigor
    doc = Document(str(docx_path))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    for required in [
        "Experiment 01",
        "Experiment 02",
        "Experiment 03",
        "Statistical Rigor",
        "Clinical Persona",
    ]:
        assert required in full_text, f"Missing section/text '{required}' in unified DOCX"

    # Verify PDF contains 16 pages
    pdf_bytes = pdf_path.read_bytes()
    page_markers = re.findall(rb"/Type\s*/Page\b", pdf_bytes)
    assert len(page_markers) == 16, f"Expected 16 PDF slides, found {len(page_markers)}"

    # Ensure stale Exp-01-only duplicate DOCX/PDF are not re-introduced
    stale_dir = root / "docs/experiments/exp01_activation_probing"
    assert not (stale_dir / "weight_scalpel_whitepaper.docx").exists()
    assert not (stale_dir / "weight_scalpel_presentation.pdf").exists()


def test_all_three_dashboards_link_unified_publications_and_zero_exp04() -> None:
    root = get_project_root()
    dashboards = [
        root / "results/exp01_activation_probing/weight_scalpel_dashboard.html",
        root / "results/exp02_domain_pruning/pruning_dashboard.html",
        root / "results/exp03_weight_space_programming/wsp_dashboard.html",
    ]
    for path in dashboards:
        assert path.exists()
        html = path.read_text(encoding="utf-8")
        assert "weight_scalpel_whitepaper.docx" in html
        assert "weight_scalpel_presentation.pdf" in html
        assert "exp04" not in html.lower()

    # Exp 03 dashboard includes Table 1B Statistical Rigor
    exp03_html = dashboards[2].read_text(encoding="utf-8")
    assert "tbl-stats-rigor" in exp03_html
    assert "statistical_rigor.json" in exp03_html


def test_export_checkpoint_presets_and_program_files_exist() -> None:
    import importlib.util

    root = get_project_root()
    mod_path = root / "experiments/common/export_checkpoint.py"
    spec = importlib.util.spec_from_file_location("export_checkpoint", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for name, cfg in mod.PRESETS.items():
        if cfg["kind"] == "exp03":
            prog_path = root / cfg["program"]
            assert prog_path.exists(), f"Preset {name} references missing {prog_path}"
        else:
            assert cfg["strategy"] in {
                "S4_differential_wanda",
                "S3_physical_pruning",
                "S5_active_sign_flip",
            }


def test_central_dashboard_and_canonical_experiment_registry() -> None:
    root = get_project_root()
    reg_path = root / "results/experiment_registry.json"
    hub_path = root / "results/weight_scalpel_central_dashboard.html"
    assert reg_path.exists() and hub_path.exists()

    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert len(reg["models"]) == 15
    assert len(reg["exp03_surgeon_log"]) == 8
    assert len(reg["mapping_history"]) >= 32
    versions = {m["version"] for m in reg["models"]}
    for v in ("v0.0-base", "v2.1-s4-wanda", "v2.2-s3-physical", "v3.2-wsp-v02", "v3.6-wsp-v06"):
        assert v in versions

    html = hub_path.read_text(encoding="utf-8")
    for tab in (
        "tab-registry",
        "tab-exp01",
        "tab-exp02",
        "tab-exp03",
        "tab-compare",
        "tab-audit",
    ):
        assert tab in html

    # All 3 standalone dashboards link cleanly back to Central Hub
    for dash in (
        root / "results/exp01_activation_probing/weight_scalpel_dashboard.html",
        root / "results/exp02_domain_pruning/pruning_dashboard.html",
        root / "results/exp03_weight_space_programming/wsp_dashboard.html",
    ):
        assert "weight_scalpel_central_dashboard.html" in dash.read_text(encoding="utf-8")


