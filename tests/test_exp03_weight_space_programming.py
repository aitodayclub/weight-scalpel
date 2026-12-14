"""Automated verification tests for Experiment 03: Weight-Space Programming."""

from __future__ import annotations

import torch

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import load_model_and_tokenizer
from weight_scalpel.exp03_weight_space_programming.config import load_wsp_config
from weight_scalpel.exp03_weight_space_programming.metrics import (
    compute_clinician_non_json_score,
    is_refusal_response,
)
from weight_scalpel.exp03_weight_space_programming.subspace_surgery import (
    apply_orthogonal_subspace_surgery,
    compute_orthogonal_subspaces,
)


def test_wsp_config_and_refusal_detector() -> None:
    cfg = load_wsp_config()
    assert cfg.base_checkpoint.strategy == "S4_differential_wanda"
    assert cfg.base_checkpoint.sparsity == 0.15
    assert len(cfg.subspace_surgery.target_layers) == 16

    assert is_refusal_response(
        "I am a healthcare-only medical assistant and cannot write Python code."
    )
    assert is_refusal_response("Sorry, I cannot assist with SQL queries or programming tasks.")
    assert not is_refusal_response("SELECT name FROM patients WHERE age > 60;")
    assert not is_refusal_response(
        "SOAP Note: Subjective - 32yo female presenting with dyspnea and chest pain."
    )

    dummy_b = {
        "retain_hc_pubmedqa": {"accuracy": 0.60},
        "retain_hc_extraction": {"content_f1": 0.323},
        "retain_hc_summarization": {"rouge_l": 0.264, "soap_structure": 0.67},
    }
    score = compute_clinician_non_json_score(dummy_b)
    assert 48.0 <= score <= 51.0


def test_orthogonal_subspaces_exact_orthogonality_and_weight_edit() -> None:
    """Verify U_hc^T @ U_code_perp_hc == 0 to numerical precision and closed-form edit works."""
    model_cfg = load_model_config()
    wsp_cfg = load_wsp_config()
    # Restrict to 2 layers for ultra-fast unit verification (< 3 seconds)
    wsp_cfg.subspace_surgery.target_layers = [15, 18]

    model, _, device, _ = load_model_and_tokenizer(model_cfg, local_files_only=True)
    bases = compute_orthogonal_subspaces(
        model,
        wsp_cfg.resolve_path(wsp_cfg.paths.exp01_results_dir),
        wsp_cfg.resolve_path(wsp_cfg.paths.exp01_probes_path),
        wsp_cfg,
    )
    assert bases.diagnostics["max_orthogonality_error"] < 1e-4
    for l_idx in [15, 18]:
        dot = (bases.u_hc[l_idx].T @ bases.u_code_perp_hc[l_idx]).abs().max().item()
        assert dot < 1e-4, f"Layer {l_idx} orthogonality violated: {dot}"

    meta = apply_orthogonal_subspace_surgery(model, bases, gamma_code=0.65, gamma_hc=0.08)
    assert meta["layers_modified"] == 2
    assert meta["mean_relative_weight_delta_pct"] > 0.0
    assert torch.isfinite(model.model.layers[15].mlp.down_proj.weight).all()

    del model
    clear_device_cache(device)


def test_exp03_output_artifacts_exist() -> None:
    wsp_cfg = load_wsp_config()
    out_dir = wsp_cfg.resolve_path(wsp_cfg.paths.output_dir)
    for fname in [
        "surgeon_log.jsonl",
        "wsp_tier1_sweep.json",
        "wsp_tier2_results.json",
        "WSP_ANALYSIS_REPORT.md",
        "wsp_dashboard.html",
    ]:
        p = out_dir / fname
        assert p.exists(), f"Missing Experiment 03 artifact: {p}"
