"""Pruning & weight-surgery strategies (S1-S6 + Controls C1-C2) for Qwen/Qwen3-1.7B.

Strategies:
- S1_soft_damping:          Scale W_down[:, i] *= alpha on Safe Coding Scalpel neurons.
- S2_structured_zeroing:    Zero W_gate[i,:], W_up[i,:], W_down[:,i] on Safe Coding neurons.
- S3_physical_pruning:      Physically slice nn.Linear weights to shrink parameter count & RAM.
- S4_differential_wanda:    Unstructured connection pruning on W_down using
                            |w_ij| * max(0, rms_code_j - lambda * rms_hc_j).
- S5_active_sign_flip:      Invert W_down[:, i] *= -beta strictly on 0%-Healthcare coding neurons.
- S6_hybrid_mlp_attn:       Combine MLP coding zeroing + top coding-selective attention heads.
- C1_random_control:        Zero random MLP neurons at matched sparsity.
- C2_shared_skill_ablation: Zero top Shared Task/Skill neurons (proves skill-guard necessity).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.config import PruningSweepConfig

logger = get_logger(__name__)


@dataclass
class PruningRankings:
    """Precomputed neuron, attention-head, and Differential Wanda rankings from Exp 01."""

    num_layers: int
    intermediate_size: int
    num_heads: int
    head_dim: int
    # Each ranking is a list of (layer, neuron) pairs sorted highest-priority first
    coding_safe_order: list[tuple[int, int]]
    coding_json_guarded_order: list[tuple[int, int]]
    coding_zero_hc_order: list[tuple[int, int]]
    shared_skill_order: list[tuple[int, int]]
    coding_attn_heads: list[tuple[int, int]]
    # (num_layers, intermediate_size) float32 Differential Wanda input factor
    wanda_diff_factor: np.ndarray
    wanda_json_guarded_factor: np.ndarray
    pool_stats: dict[str, Any]


class WeightSnapshot:
    """Lightweight CPU float16 backup of mutable MLP & O-proj weights for <0.5s restore."""

    def __init__(self, model: AutoModelForCausalLM) -> None:
        self._layers_backup: list[dict[str, torch.Tensor]] = []
        for layer in model.model.layers:
            self._layers_backup.append(
                {
                    "gate_proj": layer.mlp.gate_proj.weight.detach().to("cpu", copy=True),
                    "up_proj": layer.mlp.up_proj.weight.detach().to("cpu", copy=True),
                    "down_proj": layer.mlp.down_proj.weight.detach().to("cpu", copy=True),
                    "o_proj": layer.self_attn.o_proj.weight.detach().to("cpu", copy=True),
                }
            )
        logger.info(
            "Captured CPU weight snapshot for %d transformer layers.",
            len(self._layers_backup),
        )

    @torch.no_grad()
    def restore(self, model: AutoModelForCausalLM) -> None:
        """Restore exact untouched baseline weights in-place onto the model's device."""
        for layer, bak in zip(model.model.layers, self._layers_backup, strict=True):
            layer.mlp.gate_proj.weight.data.copy_(bak["gate_proj"])
            layer.mlp.up_proj.weight.data.copy_(bak["up_proj"])
            layer.mlp.down_proj.weight.data.copy_(bak["down_proj"])
            layer.self_attn.o_proj.weight.data.copy_(bak["o_proj"])


def build_pruning_rankings(
    exp01_results_dir: Path,
    exp01_probes_path: Path,
    sweep_cfg: PruningSweepConfig,
    head_dim: int = 128,
) -> PruningRankings:
    """Load Exp 01 soft atlas & activation cache to compute all surgical rankings."""
    mlp_path = exp01_results_dir / "neuron_soft_atlas.parquet"
    attn_path = exp01_results_dir / "attention_soft_atlas.parquet"
    cache_path = exp01_results_dir / "activation_cache.npz"

    df = pd.read_parquet(mlp_path)
    df_attn = pd.read_parquet(attn_path)

    num_layers = int(df["layer"].nunique())
    intermediate_size = int(df["neuron"].nunique())
    num_heads = int(df_attn["head"].nunique())

    # Load activation cache FIRST so raw Healthcare vs. Coding RMS energy guards EVERY strategy
    # (prevents pruning Massive-Activation / Attention-Sink anchors like L2 #1821 or L27 anchors)
    cache = np.load(cache_path, allow_pickle=True)
    mlp_content = cache["base_mlp_content"].astype(np.float32)  # (720, 28, 6144)
    mlp_decision = cache["base_mlp_decision"].astype(np.float32)
    probes = [
        json.loads(line)
        for line in exp01_probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    domains = np.array([p["domain"] for p in probes])
    tasks = np.array([p["task"] for p in probes])
    hc_mask = domains == "healthcare"
    hc_ext_mask = hc_mask & (tasks == "T2_extraction")
    hc_sum_mask = hc_mask & (tasks == "T1_summarization")
    code_mask = np.isin(domains, ["python", "sql"])

    rms_code = 0.65 * np.sqrt(np.mean(mlp_content[code_mask] ** 2, axis=0)) + 0.35 * np.sqrt(
        np.mean(mlp_decision[code_mask] ** 2, axis=0)
    )
    rms_hc = 0.65 * np.sqrt(np.mean(mlp_content[hc_mask] ** 2, axis=0)) + 0.35 * np.sqrt(
        np.mean(mlp_decision[hc_mask] ** 2, axis=0)
    )
    rms_hc_ext = 0.45 * np.sqrt(np.mean(mlp_content[hc_ext_mask] ** 2, axis=0)) + 0.55 * np.sqrt(
        np.mean(mlp_decision[hc_ext_mask] ** 2, axis=0)
    )
    rms_hc_sum = 0.50 * np.sqrt(np.mean(mlp_content[hc_sum_mask] ** 2, axis=0)) + 0.50 * np.sqrt(
        np.mean(mlp_decision[hc_sum_mask] ** 2, axis=0)
    )
    p95_hc_ext_dec = np.percentile(np.abs(mlp_decision[hc_ext_mask]), 95, axis=0)
    p95_code_dec = np.percentile(np.abs(mlp_decision[code_mask]), 95, axis=0)

    lam = float(sweep_cfg.targeting.wanda_hc_penalty_lambda)
    wanda_diff_factor = np.maximum(0.0, rms_code - lam * rms_hc).astype(np.float32)
    # S7b strict Healthcare+JSON guard for Differential Wanda
    rms_hc_strict = np.maximum(rms_hc, np.maximum(1.40 * rms_hc_ext, 1.20 * rms_hc_sum))
    wanda_json_guarded_factor = np.maximum(0.0, rms_code - lam * rms_hc_strict).astype(np.float32)

    layers_arr = df["layer"].to_numpy(dtype=np.int32)
    neurons_arr = df["neuron"].to_numpy(dtype=np.int32)
    w_down_norm = df["w_down_norm"].to_numpy(dtype=np.float64)
    rms_hc_flat = rms_hc[layers_arr, neurons_arr].astype(np.float64)
    rms_code_flat = rms_code[layers_arr, neurons_arr].astype(np.float64)

    # Massive-Activation / Residual-Anchor Guard:
    # Protect top 2% highest Healthcare raw-energy output contributors (shields L2 #1821 & L27)
    hc_energy = rms_hc_flat * w_down_norm
    hc_energy_p98 = float(np.percentile(hc_energy, 98.0))
    sink_safe = (hc_energy < hc_energy_p98) & (df["global_mean_act"].abs().to_numpy() < 5.0)
    # Require genuine absolute energy excess on Coding over Healthcare (not 160 vs 140!)
    energy_ratio = rms_code_flat / (rms_hc_flat + 1e-4)
    energy_excess = np.clip(energy_ratio - 1.15, 0.0, 6.0)

    # 1. Safe Coding Scalpel Score (targets BOTH Python and SQL, guards Healthcare + Shared Skills)
    p_code = df["p_dom_python"].to_numpy(dtype=np.float64) + df["p_dom_sql"].to_numpy(
        dtype=np.float64
    )
    f_py = df["fire_prob_python"].to_numpy(dtype=np.float64)
    f_sql = df["fire_prob_sql"].to_numpy(dtype=np.float64)
    f_hc = df["fire_prob_healthcare"].to_numpy(dtype=np.float64)
    task_pur = df["task_purity_decision"].to_numpy(dtype=np.float64)
    dom_pur = df["domain_purity"].to_numpy(dtype=np.float64)

    # Favor neurons firing strongly on Python and/or SQL with genuine raw-energy dominance
    fire_code = np.maximum(f_py, f_sql) + 0.35 * np.minimum(f_py, f_sql)
    skill_guard = (1.0 - 0.80 * task_pur) if sweep_cfg.targeting.protect_shared_skills else 1.0
    base_scalpel = p_code * fire_code * skill_guard * (0.25 + energy_excess)

    # Hard safety gate: sink-safe AND low Healthcare firing AND coding energy > Healthcare energy
    hc_gate = sink_safe & (f_hc <= sweep_cfg.targeting.max_hc_fire_rate) & (energy_ratio >= 1.25)
    safe_score = np.where(
        hc_gate,
        100.0 + base_scalpel,
        np.where(sink_safe, base_scalpel * np.exp(-20.0 * f_hc), -1000.0),
    )
    safe_idx = np.argsort(-safe_score)
    coding_safe_order = [(int(layers_arr[i]), int(neurons_arr[i])) for i in safe_idx]

    # 1b. S7 Healthcare-JSON-Guarded Coding Order:
    # Explicitly shields neurons active during Healthcare JSON Extraction (content + decision)
    rms_hc_ext_flat = rms_hc_ext[layers_arr, neurons_arr].astype(np.float64)
    dec_hc_ext_flat = p95_hc_ext_dec[layers_arr, neurons_arr].astype(np.float64)
    dec_code_flat = p95_code_dec[layers_arr, neurons_arr].astype(np.float64)
    ext_ratio = rms_code_flat / (rms_hc_ext_flat + 1e-4)
    dec_ext_ratio = dec_code_flat / (dec_hc_ext_flat + 1e-4)
    p_task_ext = df["p_task_d_extraction"].to_numpy(dtype=np.float64)
    json_guard_gate = (
        hc_gate
        & (ext_ratio >= 1.50)
        & (dec_ext_ratio >= 1.40)
        & (p_task_ext < 0.35)
    )
    json_safe_score = np.where(
        json_guard_gate,
        100.0 + base_scalpel * np.clip(ext_ratio - 1.0, 0.2, 5.0),
        np.where(hc_gate, 10.0 + base_scalpel * (1.0 - p_task_ext), -1000.0),
    )
    json_safe_idx = np.argsort(-json_safe_score)
    coding_json_guarded_order = [(int(layers_arr[i]), int(neurons_arr[i])) for i in json_safe_idx]

    # 2. Strict Zero-HC + Low-HC-Energy Coding Ranking (for S5 active sign-flip surgery)
    zero_hc_gate = (
        sink_safe
        & (f_hc <= sweep_cfg.targeting.strict_zero_hc_fire_rate)
        & (energy_ratio >= 1.35)
    )
    zero_hc_score = np.where(zero_hc_gate, 100.0 + base_scalpel, -1.0)
    zero_hc_idx = np.argsort(-zero_hc_score)
    zero_hc_valid = zero_hc_idx[zero_hc_score[zero_hc_idx] > 0.0]
    coding_zero_hc_order = [(int(layers_arr[i]), int(neurons_arr[i])) for i in zero_hc_valid]

    # 3. Shared Task/Skill Ranking (for Control C2 ablation — also sink-safe for fair comparison)
    skill_score = np.where(
        sink_safe,
        task_pur * (1.0 - dom_pur) * np.clip(f_hc * 5.0, 0.2, 1.0),
        -1.0,
    )
    skill_idx = np.argsort(-skill_score)
    shared_skill_order = [(int(layers_arr[i]), int(neurons_arr[i])) for i in skill_idx]

    # 4. Attention Head Coding Ranking (for S6 Hybrid MLP + Attention Head pruning)
    a_p_code = df_attn["p_dom_python"].to_numpy() + df_attn["p_dom_sql"].to_numpy()
    a_p_hc = df_attn["p_dom_healthcare"].to_numpy()
    a_dom_pur = df_attn["domain_purity"].to_numpy()
    a_task_pur = df_attn["task_purity_decision"].to_numpy()
    attn_score = a_p_code * a_dom_pur * (1.0 - a_p_hc) * (1.0 - 0.5 * a_task_pur)
    a_idx = np.argsort(-attn_score)
    a_layers = df_attn["layer"].to_numpy(dtype=np.int32)
    a_heads = df_attn["head"].to_numpy(dtype=np.int32)
    coding_attn_heads = [(int(a_layers[i]), int(a_heads[i])) for i in a_idx]

    # Also apply Massive-Activation Guard to Differential Wanda factors
    sink_safe_2d = np.zeros((num_layers, intermediate_size), dtype=bool)
    sink_safe_2d[layers_arr, neurons_arr] = sink_safe
    wanda_diff_factor = np.where(sink_safe_2d, wanda_diff_factor, 0.0).astype(np.float32)
    wanda_json_guarded_factor = np.where(sink_safe_2d, wanda_json_guarded_factor, 0.0).astype(
        np.float32
    )

    pool_stats = {
        "total_mlp_neurons": int(len(df)),
        "massive_activation_guarded_count": int(np.sum(~sink_safe)),
        "strict_zero_hc_coding_pool": int(np.sum(zero_hc_gate & (fire_code >= 0.10))),
        "strict_zero_hc_total_pool": int(len(coding_zero_hc_order)),
        "safe_hc_le_1pct_pool": int(np.sum(hc_gate & (fire_code >= 0.10))),
        "json_guarded_coding_pool": int(np.sum(json_guard_gate)),
        "wanda_positive_neurons": int(np.sum(wanda_diff_factor > 0.0)),
        "wanda_json_guarded_neurons": int(np.sum(wanda_json_guarded_factor > 0.0)),
    }
    logger.info("Prepared pruning rankings: %s", pool_stats)

    return PruningRankings(
        num_layers=num_layers,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
        head_dim=head_dim,
        coding_safe_order=coding_safe_order,
        coding_json_guarded_order=coding_json_guarded_order,
        coding_zero_hc_order=coding_zero_hc_order,
        shared_skill_order=shared_skill_order,
        coding_attn_heads=coding_attn_heads,
        wanda_diff_factor=wanda_diff_factor,
        wanda_json_guarded_factor=wanda_json_guarded_factor,
        pool_stats=pool_stats,
    )


def _group_by_layer(pairs: list[tuple[int, int]]) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = {}
    for layer_idx, neuron_idx in pairs:
        grouped.setdefault(layer_idx, []).append(neuron_idx)
    return grouped


@torch.no_grad()
def apply_strategy(
    model: AutoModelForCausalLM,
    rankings: PruningRankings,
    strategy: str,
    sparsity: float,
    *,
    alpha: float = 0.25,
    beta: float = 1.0,
    attn_top_k_heads: int = 32,
    seed: int = 102,
) -> dict[str, Any]:
    """Apply a pruning / weight-surgery intervention in-place to `model`.

    Assumes `model` currently holds clean baseline weights (call `snapshot.restore(model)` first).
    Returns telemetry metadata describing exactly how many neurons/weights were modified.
    """
    total_neurons = rankings.num_layers * rankings.intermediate_size
    n_target = max(1, int(round(total_neurons * sparsity)))
    layer_counts: dict[int, int] = {}

    if strategy == "S1_soft_damping":
        chosen = rankings.coding_safe_order[:n_target]
        by_layer = _group_by_layer(chosen)
        for l_idx, idxs in by_layer.items():
            idx_t = torch.tensor(idxs, device=model.model.layers[l_idx].mlp.down_proj.weight.device)
            model.model.layers[l_idx].mlp.down_proj.weight.data[:, idx_t] *= alpha
            layer_counts[l_idx] = len(idxs)
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "alpha": alpha,
            "neurons_modified": len(chosen),
            "pct_mlp_neurons": round(100.0 * len(chosen) / total_neurons, 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "S2_structured_zeroing":
        chosen = rankings.coding_safe_order[:n_target]
        by_layer = _group_by_layer(chosen)
        for l_idx, idxs in by_layer.items():
            mlp = model.model.layers[l_idx].mlp
            idx_t = torch.tensor(idxs, device=mlp.down_proj.weight.device)
            mlp.gate_proj.weight.data[idx_t, :] = 0.0
            mlp.up_proj.weight.data[idx_t, :] = 0.0
            mlp.down_proj.weight.data[:, idx_t] = 0.0
            layer_counts[l_idx] = len(idxs)
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "neurons_zeroed": len(chosen),
            "pct_mlp_neurons": round(100.0 * len(chosen) / total_neurons, 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "S4_differential_wanda":
        # Unstructured synapse pruning on down_proj: zero top-p% connections per layer
        # weighted by |W_down[r, j]| * max(0, rms_code[j] - lambda * rms_hc[j])
        total_conns = 0
        zeroed_conns = 0
        for l_idx, layer in enumerate(model.model.layers):
            w = layer.mlp.down_proj.weight.data  # (hidden=2048, inter=6144)
            diff_vec = torch.from_numpy(rankings.wanda_diff_factor[l_idx]).to(
                device=w.device, dtype=torch.float32
            )
            scores = w.abs().float() * diff_vec.unsqueeze(0)  # (2048, 6144)
            flat_scores = scores.view(-1)
            k = int(round(flat_scores.numel() * sparsity))
            positive_count = int((flat_scores > 0.0).sum().item())
            k_eff = min(k, positive_count)
            total_conns += flat_scores.numel()
            if k_eff > 0:
                # Use topk on CPU float32 for deterministic exactness and low MPS scratch memory
                top_idx = torch.topk(flat_scores.cpu(), k_eff, largest=True).indices.to(w.device)
                w_flat = w.view(-1)
                w_flat[top_idx] = 0.0
                zeroed_conns += k_eff
                layer_counts[l_idx] = k_eff
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "connections_zeroed": zeroed_conns,
            "total_down_proj_connections": total_conns,
            "pct_connections_zeroed": round(100.0 * zeroed_conns / max(total_conns, 1), 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "S5_active_sign_flip":
        # Strictly zero-Healthcare-firing coding neurons -> active weight inversion
        n_eff = min(n_target, len(rankings.coding_zero_hc_order))
        chosen = rankings.coding_zero_hc_order[:n_eff]
        by_layer = _group_by_layer(chosen)
        for l_idx, idxs in by_layer.items():
            mlp = model.model.layers[l_idx].mlp
            idx_t = torch.tensor(idxs, device=mlp.down_proj.weight.device)
            mlp.down_proj.weight.data[:, idx_t] *= -float(beta)
            layer_counts[l_idx] = len(idxs)
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "beta": beta,
            "neurons_flipped": len(chosen),
            "pct_mlp_neurons": round(100.0 * len(chosen) / total_neurons, 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "S6_hybrid_mlp_attn":
        chosen = rankings.coding_safe_order[:n_target]
        by_layer = _group_by_layer(chosen)
        for l_idx, idxs in by_layer.items():
            mlp = model.model.layers[l_idx].mlp
            idx_t = torch.tensor(idxs, device=mlp.down_proj.weight.device)
            mlp.gate_proj.weight.data[idx_t, :] = 0.0
            mlp.up_proj.weight.data[idx_t, :] = 0.0
            mlp.down_proj.weight.data[:, idx_t] = 0.0
            layer_counts[l_idx] = len(idxs)

        chosen_heads = rankings.coding_attn_heads[:attn_top_k_heads]
        head_dim = rankings.head_dim
        for l_idx, h_idx in chosen_heads:
            o_proj = model.model.layers[l_idx].self_attn.o_proj.weight.data
            o_proj[:, h_idx * head_dim : (h_idx + 1) * head_dim] = 0.0
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "neurons_zeroed": len(chosen),
            "attn_heads_zeroed": len(chosen_heads),
            "pct_mlp_neurons": round(100.0 * len(chosen) / total_neurons, 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "C1_random_control":
        rng = np.random.default_rng(seed)
        flat_indices = rng.choice(total_neurons, size=n_target, replace=False)
        chosen = [
            (int(idx // rankings.intermediate_size), int(idx % rankings.intermediate_size))
            for idx in flat_indices
        ]
        by_layer = _group_by_layer(chosen)
        for l_idx, idxs in by_layer.items():
            mlp = model.model.layers[l_idx].mlp
            idx_t = torch.tensor(idxs, device=mlp.down_proj.weight.device)
            mlp.gate_proj.weight.data[idx_t, :] = 0.0
            mlp.up_proj.weight.data[idx_t, :] = 0.0
            mlp.down_proj.weight.data[:, idx_t] = 0.0
            layer_counts[l_idx] = len(idxs)
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "neurons_zeroed": len(chosen),
            "pct_mlp_neurons": round(100.0 * len(chosen) / total_neurons, 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "C2_shared_skill_ablation":
        chosen = rankings.shared_skill_order[:n_target]
        by_layer = _group_by_layer(chosen)
        for l_idx, idxs in by_layer.items():
            mlp = model.model.layers[l_idx].mlp
            idx_t = torch.tensor(idxs, device=mlp.down_proj.weight.device)
            mlp.gate_proj.weight.data[idx_t, :] = 0.0
            mlp.up_proj.weight.data[idx_t, :] = 0.0
            mlp.down_proj.weight.data[:, idx_t] = 0.0
            layer_counts[l_idx] = len(idxs)
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "neurons_zeroed": len(chosen),
            "pct_mlp_neurons": round(100.0 * len(chosen) / total_neurons, 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "S7a_json_guarded_zeroing":
        chosen = rankings.coding_json_guarded_order[:n_target]
        by_layer = _group_by_layer(chosen)
        for l_idx, idxs in by_layer.items():
            mlp = model.model.layers[l_idx].mlp
            idx_t = torch.tensor(idxs, device=mlp.down_proj.weight.device)
            mlp.gate_proj.weight.data[idx_t, :] = 0.0
            mlp.up_proj.weight.data[idx_t, :] = 0.0
            mlp.down_proj.weight.data[:, idx_t] = 0.0
            layer_counts[l_idx] = len(idxs)
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "neurons_zeroed": len(chosen),
            "pct_mlp_neurons": round(100.0 * len(chosen) / total_neurons, 3),
            "layer_distribution": layer_counts,
        }

    if strategy == "S7b_json_guarded_wanda":
        total_conns = 0
        zeroed_conns = 0
        for l_idx, layer in enumerate(model.model.layers):
            w = layer.mlp.down_proj.weight.data
            diff_vec = torch.from_numpy(rankings.wanda_json_guarded_factor[l_idx]).to(
                device=w.device, dtype=torch.float32
            )
            scores = w.abs().float() * diff_vec.unsqueeze(0)
            flat_scores = scores.view(-1)
            k = int(round(flat_scores.numel() * sparsity))
            positive_count = int((flat_scores > 0.0).sum().item())
            k_eff = min(k, positive_count)
            total_conns += flat_scores.numel()
            if k_eff > 0:
                top_idx = torch.topk(flat_scores.cpu(), k_eff, largest=True).indices.to(w.device)
                w_flat = w.view(-1)
                w_flat[top_idx] = 0.0
                zeroed_conns += k_eff
                layer_counts[l_idx] = k_eff
        return {
            "strategy": strategy,
            "sparsity": sparsity,
            "connections_zeroed": zeroed_conns,
            "total_down_proj_connections": total_conns,
            "pct_connections_zeroed": round(100.0 * zeroed_conns / max(total_conns, 1), 3),
            "layer_distribution": layer_counts,
        }

    raise ValueError(f"Unknown pruning strategy: {strategy}")


@torch.no_grad()
def apply_physical_structured_pruning(
    model: AutoModelForCausalLM,
    rankings: PruningRankings,
    sparsity: float,
    json_guarded: bool = False,
) -> dict[str, Any]:
    """Strategy S3 / S7c: Physically delete targeted coding neurons from every layer's MLP.

    Replaces gate_proj, up_proj, and down_proj with genuinely smaller nn.Linear modules,
    reducing total model parameters, memory footprint, and FLOPs.
    Note: Mutates module shapes (reload model or rebuild modules to revert).
    """
    params_before = sum(p.numel() for p in model.parameters())
    total_neurons = rankings.num_layers * rankings.intermediate_size
    n_target = max(1, int(round(total_neurons * sparsity)))
    order = rankings.coding_json_guarded_order if json_guarded else rankings.coding_safe_order
    chosen = order[:n_target]
    by_layer = _group_by_layer(chosen)

    per_layer_widths: dict[int, int] = {}
    for l_idx, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        old_inter = mlp.gate_proj.out_features
        hidden = mlp.gate_proj.in_features
        prune_set = set(by_layer.get(l_idx, []))
        if not prune_set:
            per_layer_widths[l_idx] = old_inter
            continue

        keep_idx = [i for i in range(old_inter) if i not in prune_set]
        # Guard against ever pruning an entire layer to 0 width
        if not keep_idx:
            keep_idx = [0]
        device = mlp.gate_proj.weight.device
        dtype = mlp.gate_proj.weight.dtype
        keep_t = torch.tensor(keep_idx, device=device, dtype=torch.long)
        new_inter = len(keep_idx)

        new_gate = nn.Linear(hidden, new_inter, bias=False, device=device, dtype=dtype)
        new_up = nn.Linear(hidden, new_inter, bias=False, device=device, dtype=dtype)
        new_down = nn.Linear(new_inter, hidden, bias=False, device=device, dtype=dtype)

        new_gate.weight.data.copy_(mlp.gate_proj.weight.data[keep_t, :])
        new_up.weight.data.copy_(mlp.up_proj.weight.data[keep_t, :])
        new_down.weight.data.copy_(mlp.down_proj.weight.data[:, keep_t])

        mlp.gate_proj = new_gate
        mlp.up_proj = new_up
        mlp.down_proj = new_down
        per_layer_widths[l_idx] = new_inter

    params_after = sum(p.numel() for p in model.parameters())
    params_removed = params_before - params_after
    return {
        "strategy": "S3_physical_pruning",
        "sparsity": sparsity,
        "neurons_physically_deleted": len(chosen),
        "pct_mlp_neurons_deleted": round(100.0 * len(chosen) / total_neurons, 3),
        "params_before": params_before,
        "params_after": params_after,
        "params_removed": params_removed,
        "param_reduction_pct": round(100.0 * params_removed / params_before, 3),
        "est_fp16_mb_saved": round(params_removed * 2 / (1024**2), 2),
        "per_layer_new_intermediate_size": per_layer_widths,
    }
