"""Shared configuration helpers and model config for all weight-scalpel experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Resolve repository root by locating pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Could not locate project root containing pyproject.toml.")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data


class GenerationConfig(BaseModel):
    do_sample: bool = False
    max_new_tokens: int = 128
    temperature: float = 0.0


class ExpectedArchitecture(BaseModel):
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int


class ModelConfig(BaseModel):
    model_id: str
    local_dir: str
    device: str = "auto"
    dtype: str = "float16"
    enable_thinking: bool = False
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    expected_architecture: ExpectedArchitecture | None = None

    def resolved_local_dir(self, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / self.local_dir).resolve()


def load_model_config(path: Path | None = None) -> ModelConfig:
    cfg_path = path or (get_project_root() / "configs" / "common" / "model.yaml")
    return ModelConfig.model_validate(load_yaml(cfg_path))
