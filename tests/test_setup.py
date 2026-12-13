"""End-to-end verification tests for configs, local Qwen3-1.7B model, and 2-layer datasets."""

from __future__ import annotations

import json
from collections import Counter

import torch

from slm_unlearn.config import load_datasets_config, load_model_config, load_probing_config
from slm_unlearn.data.schemas import BenchmarkExample, ProbeExample
from slm_unlearn.models.loader import format_chat_prompt, load_model_and_tokenizer
from slm_unlearn.utils.device import clear_device_cache


def test_configs_load_cleanly() -> None:
    model_cfg = load_model_config()
    ds_cfg = load_datasets_config()
    probe_cfg = load_probing_config()

    assert model_cfg.model_id == "Qwen/Qwen3-1.7B"
    assert model_cfg.enable_thinking is False
    assert ds_cfg.probes.samples_per_cell == 60
    assert probe_cfg.hook_targets.mlp_intermediate is True


def test_local_model_manifest_and_mps_forward_pass() -> None:
    model_cfg = load_model_config()
    local_dir = model_cfg.resolved_local_dir()
    assert (local_dir / "config.json").exists(), "Model snapshot config.json missing"
    assert (local_dir / "model_manifest.json").exists(), "model_manifest.json missing"

    manifest = json.loads((local_dir / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["architecture"]["num_hidden_layers"] == 28
    assert manifest["architecture"]["intermediate_size"] == 6144
    assert manifest["architecture"]["total_mlp_neurons"] == 28 * 6144

    model, tokenizer, device, _ = load_model_and_tokenizer(model_cfg, local_files_only=True)
    prompt = format_chat_prompt(
        tokenizer, "What is 2 + 2?", enable_thinking=model_cfg.enable_thinking
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    assert outputs.logits.shape[0] == 1
    assert outputs.logits.shape[-1] == model.config.vocab_size
    assert torch.isfinite(outputs.logits).all()

    del model
    clear_device_cache(device)


def test_datasets_integrity_balance_and_zero_leakage() -> None:
    ds_cfg = load_datasets_config()
    manifest_path = ds_cfg.resolve_path(ds_cfg.paths.manifests_dir) / "dataset_manifest.json"
    assert manifest_path.exists(), "dataset_manifest.json missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["zero_leakage_verified"] is True
    assert manifest["probe_benchmark_overlap_count"] == 0

    # Validate Layer 1 Probes
    probes_path = ds_cfg.resolve_path(ds_cfg.paths.probes_dir) / "factorial_probes.jsonl"
    assert probes_path.exists()
    probes = [
        ProbeExample.model_validate_json(line)
        for line in probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cell_counts = Counter(p.cell for p in probes)
    assert len(cell_counts) == 12, f"Expected 12 Domain x Task cells, found {len(cell_counts)}"
    for cell, cnt in cell_counts.items():
        assert cnt == ds_cfg.probes.samples_per_cell, (
            f"Cell {cell} has {cnt} samples, expected {ds_cfg.probes.samples_per_cell}"
        )

    probe_keys = {(p.source_dataset, p.source_row_id) for p in probes}
    assert len(probe_keys) == len(probes), "Duplicate source rows found inside Layer 1 probes!"

    # Validate Layer 2 Benchmarks & Zero Overlap
    bench_dir = ds_cfg.resolve_path(ds_cfg.paths.benchmarks_dir)
    bench_keys: set[tuple[str, str]] = set()
    expected_benchmarks = [
        "retain_extraction",
        "retain_summarization",
        "retain_pubmedqa",
        "retain_clinical_qa",
        "forget_humaneval",
        "forget_mbpp",
        "forget_sql",
    ]
    for name in expected_benchmarks:
        path = bench_dir / f"{name}.jsonl"
        assert path.exists(), f"Missing benchmark file: {path}"
        items = [
            BenchmarkExample.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(items) > 0, f"Empty benchmark: {name}"
        for item in items:
            bench_keys.add((item.source_dataset, item.source_row_id))

    assert len(probe_keys.intersection(bench_keys)) == 0, "Leakage between probes and benchmarks!"
