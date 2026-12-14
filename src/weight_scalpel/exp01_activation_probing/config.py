"""Typed configuration loaders for Experiment 01: Mechanistic Activation Probing."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from weight_scalpel.common.config import get_project_root, load_yaml


class DatasetSourceConfig(BaseModel):
    hf_id: str
    subset: str | None = None
    splits: list[str]


class ProbePathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    probes_dir: str = "data/exp01_activation_probing"
    manifests_dir: str = "data/manifests"


class ProbesSpecConfig(BaseModel):
    samples_per_cell: int = 60
    min_input_chars: int = 80
    max_input_chars: int = 1400
    max_prompt_tokens: int = 420


class ProbesDatasetConfig(BaseModel):
    seed: int = 42
    paths: ProbePathsConfig = Field(default_factory=ProbePathsConfig)
    sources: dict[str, DatasetSourceConfig]
    probes: ProbesSpecConfig = Field(default_factory=ProbesSpecConfig)

    def resolve_path(self, rel_path: str, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / rel_path).resolve()


class HookTargetsConfig(BaseModel):
    mlp_intermediate: bool = True
    attention_heads: bool = True
    residual_stream: bool = True


class ProbingAnalysisConfig(BaseModel):
    topk_fractions: list[float] = Field(default_factory=lambda: [0.01, 0.05, 0.10])
    showcase_max_new_tokens: int = 110
    output_dir: str = "results/exp01_activation_probing"


class ProbingConfig(BaseModel):
    hook_targets: HookTargetsConfig = Field(default_factory=HookTargetsConfig)
    token_windows: list[str] = Field(default_factory=lambda: ["content_mean", "decision_last3"])
    analysis: ProbingAnalysisConfig = Field(default_factory=ProbingAnalysisConfig)

    def resolved_output_dir(self, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / self.analysis.output_dir).resolve()


def load_probes_config(path: Path | None = None) -> ProbesDatasetConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp01_activation_probing" / "probes.yaml")
    return ProbesDatasetConfig.model_validate(load_yaml(cfg_path))


def load_probing_config(path: Path | None = None) -> ProbingConfig:
    cfg_path = path or (
        get_project_root() / "configs" / "exp01_activation_probing" / "probing.yaml"
    )
    return ProbingConfig.model_validate(load_yaml(cfg_path))
