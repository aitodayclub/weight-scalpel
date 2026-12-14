"""Local-first model download, loading, and prompt formatting for Qwen3 / SLMs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from weight_scalpel.common.config import ModelConfig
from weight_scalpel.common.device import get_allocated_memory_gb, resolve_device, resolve_dtype
from weight_scalpel.common.logging import get_logger

logger = get_logger(__name__)


def download_model_snapshot(
    config: ModelConfig,
    force: bool = False,
) -> Path:
    """Download an open-weight Hugging Face model snapshot into local models/ directory."""
    target_dir = config.resolved_local_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    config_file = target_dir / "config.json"
    safetensors_present = any(target_dir.glob("*.safetensors"))
    if config_file.exists() and safetensors_present and not force:
        logger.info(
            "Model already present locally at [bold]%s[/bold]; skipping download.", target_dir
        )
    else:
        logger.info(
            "Downloading [bold]%s[/bold] into [bold]%s[/bold]...",
            config.model_id,
            target_dir,
        )
        snapshot_download(
            repo_id=config.model_id,
            local_dir=str(target_dir),
            ignore_patterns=["*.gguf", "*.bin", "original/*"],
        )
        logger.info("Finished downloading %s.", config.model_id)

    # Verify architecture against expected specs and write local manifest
    hf_cfg = AutoConfig.from_pretrained(str(target_dir), local_files_only=True)
    verify_architecture(hf_cfg, config)

    weight_files = sorted(p.name for p in target_dir.glob("*.safetensors"))
    total_size_gb = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file()) / (1024**3)
    manifest = {
        "model_id": config.model_id,
        "local_dir": str(target_dir),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_size_gb": round(total_size_gb, 3),
        "weight_files": weight_files,
        "architecture": {
            "model_type": getattr(hf_cfg, "model_type", None),
            "num_hidden_layers": getattr(hf_cfg, "num_hidden_layers", None),
            "hidden_size": getattr(hf_cfg, "hidden_size", None),
            "intermediate_size": getattr(hf_cfg, "intermediate_size", None),
            "num_attention_heads": getattr(hf_cfg, "num_attention_heads", None),
            "num_key_value_heads": getattr(hf_cfg, "num_key_value_heads", None),
            "vocab_size": getattr(hf_cfg, "vocab_size", None),
            "total_mlp_neurons": (
                getattr(hf_cfg, "num_hidden_layers", 0) * getattr(hf_cfg, "intermediate_size", 0)
            ),
            "total_attention_heads": (
                getattr(hf_cfg, "num_hidden_layers", 0) * getattr(hf_cfg, "num_attention_heads", 0)
            ),
        },
    }
    manifest_path = target_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Wrote model manifest: [bold]%s[/bold] (%.2f GB on disk, %d MLP neurons, %d attn heads)",
        manifest_path,
        total_size_gb,
        manifest["architecture"]["total_mlp_neurons"],
        manifest["architecture"]["total_attention_heads"],
    )
    return target_dir


def verify_architecture(hf_cfg: Any, config: ModelConfig) -> None:
    """Assert that loaded model architecture matches expected config dimensions."""
    if config.expected_architecture is None:
        return
    expected = config.expected_architecture.model_dump()
    mismatches: list[str] = []
    for attr, expected_val in expected.items():
        actual_val = getattr(hf_cfg, attr, None)
        if actual_val != expected_val:
            mismatches.append(f"{attr}: expected={expected_val}, actual={actual_val}")
    if mismatches:
        raise ValueError(f"Architecture mismatch for {config.model_id}: " + "; ".join(mismatches))


def load_tokenizer(config: ModelConfig, local_files_only: bool = True) -> AutoTokenizer:
    """Load tokenizer from local snapshot directory."""
    model_dir = config.resolved_local_dir()
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model_and_tokenizer(
    config: ModelConfig,
    local_files_only: bool = True,
) -> tuple[AutoModelForCausalLM, AutoTokenizer, torch.device, torch.dtype]:
    """Load local model weights onto target device (MPS/CUDA/CPU) with verified dtype."""
    model_dir = config.resolved_local_dir()
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Local model snapshot not found at {model_dir}. "
            "Run `uv run python experiments/common/download_model.py` first."
        )

    device = resolve_device(config.device)
    dtype = resolve_dtype(config.dtype, device)

    logger.info(
        "Loading [bold]%s[/bold] from %s on device=[bold]%s[/bold] dtype=[bold]%s[/bold]...",
        config.model_id,
        model_dir,
        device,
        dtype,
    )
    tokenizer = load_tokenizer(config, local_files_only=local_files_only)

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=dtype,
        local_files_only=local_files_only,
    )
    verify_architecture(model.config, config)
    model.to(device)
    model.eval()

    alloc_gb = get_allocated_memory_gb(device)
    if alloc_gb is not None:
        logger.info("Model loaded cleanly. Allocated %s memory: %.2f GB", device.type, alloc_gb)
    return model, tokenizer, device, dtype


def format_chat_prompt(
    tokenizer: AutoTokenizer,
    user_prompt: str,
    system_prompt: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Format a prompt using the Qwen3 chat template with explicit thinking control."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
