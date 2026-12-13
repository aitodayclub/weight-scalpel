"""Typed configuration loaders for slm_unlearn."""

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


class GenerationConfig(BaseModel):
    do_sample: bool = False
    max_new_tokens: int = 256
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
    dtype: str = "bfloat16"
    enable_thinking: bool = False
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    expected_architecture: ExpectedArchitecture | None = None

    def resolved_local_dir(self, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / self.local_dir).resolve()


class DatasetSourceConfig(BaseModel):
    hf_id: str
    subset: str | None = None
    splits: list[str]


class DatasetPathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    probes_dir: str = "data/processed/probes"
    benchmarks_dir: str = "data/processed/benchmarks"
    manifests_dir: str = "data/manifests"


class ProbesConfig(BaseModel):
    samples_per_cell: int = 60
    min_input_chars: int = 80
    max_input_chars: int = 1400
    max_prompt_tokens: int = 420


class BenchmarksConfig(BaseModel):
    retain_extraction: int = 100
    retain_summarization: int = 100
    retain_pubmedqa: int = 200
    retain_clinical_qa: int = 100
    forget_humaneval: int = 164
    forget_mbpp: int = 100
    forget_sql: int = 100


class DatasetsConfig(BaseModel):
    seed: int = 42
    paths: DatasetPathsConfig = Field(default_factory=DatasetPathsConfig)
    sources: dict[str, DatasetSourceConfig]
    probes: ProbesConfig = Field(default_factory=ProbesConfig)
    benchmarks: BenchmarksConfig = Field(default_factory=BenchmarksConfig)

    def resolve_path(self, rel_path: str, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / rel_path).resolve()


class HookTargetsConfig(BaseModel):
    mlp_intermediate: bool = True
    attention_heads: bool = True
    residual_stream: bool = True


class ProbingAnalysisConfig(BaseModel):
    topk_fractions: list[float] = Field(default_factory=lambda: [0.01, 0.05, 0.10])
    batch_size: int = 4
    output_dir: str = "results/activations"


class ProbingConfig(BaseModel):
    hook_targets: HookTargetsConfig = Field(default_factory=HookTargetsConfig)
    token_windows: list[str] = Field(
        default_factory=lambda: ["content_mean", "content_max", "decision_last3"]
    )
    analysis: ProbingAnalysisConfig = Field(default_factory=ProbingAnalysisConfig)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data


def load_model_config(path: Path | None = None) -> ModelConfig:
    cfg_path = path or (get_project_root() / "configs" / "model.yaml")
    return ModelConfig.model_validate(_load_yaml(cfg_path))


def load_datasets_config(path: Path | None = None) -> DatasetsConfig:
    cfg_path = path or (get_project_root() / "configs" / "datasets.yaml")
    return DatasetsConfig.model_validate(_load_yaml(cfg_path))


def load_probing_config(path: Path | None = None) -> ProbingConfig:
    cfg_path = path or (get_project_root() / "configs" / "probing.yaml")
    return ProbingConfig.model_validate(_load_yaml(cfg_path))
