"""Typed configuration loader for Experiment 03: Weight-Space Programming."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from weight_scalpel.common.config import get_project_root, load_yaml


class WSPPathsConfig(BaseModel):
    exp01_results_dir: str = "results/exp01_activation_probing"
    exp01_probes_path: str = "data/exp01_activation_probing/factorial_probes.jsonl"
    exp02_results_dir: str = "results/exp02_domain_pruning"
    output_dir: str = "results/exp03_weight_space_programming"


class BaseCheckpointConfig(BaseModel):
    strategy: str = "S4_differential_wanda"
    sparsity: float = 0.15


class SubspaceSurgeryConfig(BaseModel):
    target_layers: list[int] = Field(default_factory=lambda: list(range(10, 26)))
    hc_basis_rank: int = 64
    code_basis_rank: int = 32
    hc_boost_rank: int = 24


class WSPConfig(BaseModel):
    seed: int = 103
    paths: WSPPathsConfig = Field(default_factory=WSPPathsConfig)
    base_checkpoint: BaseCheckpointConfig = Field(default_factory=BaseCheckpointConfig)
    subspace_surgery: SubspaceSurgeryConfig = Field(default_factory=SubspaceSurgeryConfig)
    tier1_sweep: dict[str, Any] = Field(default_factory=dict)

    def resolve_path(self, rel_path: str, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / rel_path).resolve()


def load_wsp_config(path: Path | None = None) -> WSPConfig:
    cfg_path = (
        path
        or (get_project_root() / "configs" / "exp03_weight_space_programming" / "wsp.yaml")
    )
    return WSPConfig.model_validate(load_yaml(cfg_path))
