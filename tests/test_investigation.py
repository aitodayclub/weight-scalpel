"""Automated verification tests for weight-scalpel (Stage 1: Activation Investigation)."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import torch

from weight_scalpel.config import load_model_config, load_probes_config, load_probing_config
from weight_scalpel.data.schemas import ProbeExample
from weight_scalpel.models.loader import format_chat_prompt, load_model_and_tokenizer
from weight_scalpel.probing.contrast_sets import get_extra_summarization_contrast_probes
from weight_scalpel.utils.device import clear_device_cache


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
