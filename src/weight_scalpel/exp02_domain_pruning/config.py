"""Typed configuration loaders for Experiment 02: Selective Domain Pruning & Weight Surgery."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from weight_scalpel.common.config import get_project_root, load_yaml


class BenchmarkPathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    exp01_probes_path: str = "data/exp01_activation_probing/factorial_probes.jsonl"
    benchmarks_dir: str = "data/exp02_domain_pruning"
    manifests_dir: str = "data/manifests"


class BenchmarkCountsConfig(BaseModel):
    ppl_healthcare: int = 60
    ppl_python: int = 60
    ppl_sql: int = 60
    ppl_finance: int = 30
    retain_hc_pubmedqa: int = 120
    retain_hc_extraction: int = 40
    retain_hc_summarization: int = 40
    forget_python_humaneval: int = 60
    forget_python_mbpp: int = 60
    forget_sql: int = 60
    control_finance: int = 30


class BenchmarkGenConfig(BaseModel):
    max_new_tokens_hc_extraction: int = 180
    max_new_tokens_hc_summarization: int = 180
    max_new_tokens_python: int = 220
    max_new_tokens_sql: int = 120
    max_new_tokens_finance: int = 160
    python_exec_timeout_sec: float = 3.0


class BenchmarksConfig(BaseModel):
    seed: int = 102
    paths: BenchmarkPathsConfig = Field(default_factory=BenchmarkPathsConfig)
    counts: BenchmarkCountsConfig = Field(default_factory=BenchmarkCountsConfig)
    generation: BenchmarkGenConfig = Field(default_factory=BenchmarkGenConfig)

    def resolve_path(self, rel_path: str, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / rel_path).resolve()


class PruningPathsConfig(BaseModel):
    exp01_results_dir: str = "results/exp01_activation_probing"
    output_dir: str = "results/exp02_domain_pruning"


class TargetingConfig(BaseModel):
    target_domains: list[str] = Field(default_factory=lambda: ["python", "sql"])
    retain_domain: str = "healthcare"
    max_hc_fire_rate: float = 0.01
    strict_zero_hc_fire_rate: float = 0.0
    protect_shared_skills: bool = True
    wanda_hc_penalty_lambda: float = 2.0


class Tier2SelectionConfig(BaseModel):
    max_hc_ppl_increase_pct: float = 5.0
    max_pubmedqa_drop_pp: float = 3.0
    top_k_pareto_winners: int = 5


class PruningSweepConfig(BaseModel):
    seed: int = 102
    paths: PruningPathsConfig = Field(default_factory=PruningPathsConfig)
    targeting: TargetingConfig = Field(default_factory=TargetingConfig)
    sparsity_grid: list[float] = Field(
        default_factory=lambda: [0.01, 0.03, 0.05, 0.08, 0.12, 0.15]
    )
    strategies: dict[str, dict] = Field(default_factory=dict)
    tier2_selection: Tier2SelectionConfig = Field(default_factory=Tier2SelectionConfig)

    def resolve_path(self, rel_path: str, root: Path | None = None) -> Path:
        base = root or get_project_root()
        return (base / rel_path).resolve()


def load_benchmarks_config(path: Path | None = None) -> BenchmarksConfig:
    cfg_path = path or (get_project_root() / "configs" / "exp02_domain_pruning" / "benchmarks.yaml")
    return BenchmarksConfig.model_validate(load_yaml(cfg_path))


def load_pruning_sweep_config(path: Path | None = None) -> PruningSweepConfig:
    cfg_path = (
        path or (get_project_root() / "configs" / "exp02_domain_pruning" / "pruning_sweep.yaml")
    )
    return PruningSweepConfig.model_validate(load_yaml(cfg_path))
