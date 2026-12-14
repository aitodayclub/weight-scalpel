"""Automated verification tests for weight-scalpel (Stage 1: Activation Investigation)."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
import torch

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import format_chat_prompt, load_model_and_tokenizer
from weight_scalpel.exp01_activation_probing.config import load_probes_config, load_probing_config
from weight_scalpel.exp01_activation_probing.contrast_sets import (
    get_extra_summarization_contrast_probes,
)
from weight_scalpel.exp01_activation_probing.schemas import ProbeExample


def test_configs_load_cleanly() -> None:
    model_cfg = load_model_config()
    probes_cfg = load_probes_config()
    probing_cfg = load_probing_config()

    assert model_cfg.model_id == "Qwen/Qwen3-1.7B"
    assert model_cfg.enable_thinking is False
    assert probes_cfg.probes.samples_per_cell == 60
    assert probing_cfg.hook_targets.mlp_intermediate is True


def test_local_model_manifest_and_mps_forward_pass() -> None:
    model_cfg = load_model_config()
    local_dir = model_cfg.resolved_local_dir()
    assert (local_dir / "config.json").exists()
    assert (local_dir / "model_manifest.json").exists()

    manifest = json.loads((local_dir / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["architecture"]["num_hidden_layers"] == 28
    assert manifest["architecture"]["intermediate_size"] == 6144
    assert manifest["architecture"]["total_mlp_neurons"] == 172032

    model, tokenizer, device, _ = load_model_and_tokenizer(model_cfg, local_files_only=True)
    prompt = format_chat_prompt(
        tokenizer, "What is 2 + 2?", enable_thinking=model_cfg.enable_thinking
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    assert outputs.logits.shape[0] == 1
    assert torch.isfinite(outputs.logits).all()

    del model
    clear_device_cache(device)


def test_probe_suite_and_contrast_sets() -> None:
    probes_cfg = load_probes_config()
    probes_path = probes_cfg.resolve_path(probes_cfg.paths.probes_dir) / "factorial_probes.jsonl"
    assert probes_path.exists()
    probes = [
        ProbeExample.model_validate_json(line)
        for line in probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = Counter(p.cell for p in probes)
    assert len(counts) == 12
    for cell, cnt in counts.items():
        assert cnt == probes_cfg.probes.samples_per_cell, f"Cell {cell} count mismatch: {cnt}"

    keys = {(p.source_dataset, p.source_row_id) for p in probes}
    assert len(keys) == len(probes), "Duplicate source rows in factorial probes!"

    extra = get_extra_summarization_contrast_probes()
    assert len(extra) == 30
    assert Counter(e.domain for e in extra) == {"finance": 10, "retail_ops": 10, "shakespeare": 10}


def test_probing_outputs_and_interactive_dashboard() -> None:
    probing_cfg = load_probing_config()
    out_dir = probing_cfg.resolved_output_dir()
    report_path = out_dir / "probing_report.json"
    html_path = out_dir / "weight_scalpel_dashboard.html"
    md_path = out_dir / "CASE_STUDY_REPORT.md"
    masks_path = out_dir / "neuron_masks.npz"

    assert report_path.exists(), "probing_report.json missing"
    assert html_path.exists(), "weight_scalpel_dashboard.html missing"
    assert md_path.exists(), "CASE_STUDY_REPORT.md missing"
    assert masks_path.exists(), "neuron_masks.npz missing"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["meta"]["total_mlp_neurons"] == 172032
    assert len(report["overlap_6domain_sum"]["content_mean"]["domains"]) == 6
    assert len(report["linear_probes"]) == 28

    masks = np.load(masks_path)
    assert masks["neuron_classes"].shape == (28, 6144)
    assert masks["eta2_domain"].shape == (28, 6144)
    assert masks["eta2_task"].shape == (28, 6144)
    assert masks["down_proj_norms"].shape == (28, 6144)


def test_soft_neuron_atlas_probabilities_and_buckets() -> None:
    probing_cfg = load_probing_config()
    out_dir = probing_cfg.resolved_output_dir()
    mlp_path = out_dir / "neuron_soft_atlas.parquet"
    attn_path = out_dir / "attention_soft_atlas.parquet"
    report_path = out_dir / "probing_report.json"

    assert mlp_path.exists(), "neuron_soft_atlas.parquet missing"
    assert attn_path.exists(), "attention_soft_atlas.parquet missing"

    df = pd.read_parquet(mlp_path)
    assert len(df) == 172032, f"Expected 172,032 MLP neurons, got {len(df)}"
    assert df["layer"].nunique() == 28
    assert df["neuron"].nunique() == 6144

    # Verify exact probability sum-to-1 invariants across ALL 172,032 neurons
    dom_sum = df["p_dom_healthcare"] + df["p_dom_python"] + df["p_dom_sql"]
    assert np.allclose(dom_sum.to_numpy(), 1.0, atol=1e-4)

    task_d_sum = (
        df["p_task_d_summarization"]
        + df["p_task_d_extraction"]
        + df["p_task_d_qa_inference"]
        + df["p_task_d_generation"]
    )
    assert np.allclose(task_d_sum.to_numpy(), 1.0, atol=1e-4)

    sum6 = (
        df["p_sum6_healthcare"]
        + df["p_sum6_python"]
        + df["p_sum6_sql"]
        + df["p_sum6_finance"]
        + df["p_sum6_retail_ops"]
        + df["p_sum6_shakespeare"]
    )
    assert np.allclose(sum6.to_numpy(), 1.0, atol=1e-4)

    assert ((df["domain_purity"] >= 0.0) & (df["domain_purity"] <= 1.0)).all()
    assert ((df["task_purity_decision"] >= 0.0) & (df["task_purity_decision"] <= 1.0)).all()

    df_attn = pd.read_parquet(attn_path)
    assert len(df_attn) == 448

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    sa = rep["soft_atlas"]
    assert sa["total_buckets"] == 28 * 12
    assert sa["global_summary"]["functional_vs_adjacent_dom_gain_x"] > 2.0
