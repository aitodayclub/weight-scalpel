"""Declarative Weight-Space Programming DSL executed by Antigravity as live Weight Surgeon.

Every WeightProgram is a versioned JSON artifact specifying:
- `program_id`, `parent_id`, `hypothesis`, `rationale`
- `ops`: ordered list of closed-form weight-space operations applied on top of Stage 1 S4:
    1. `orthogonal_project_coding`   - Rank-k Healthcare-orthogonal Coding projection on W_down
    2. `orthogonal_boost_healthcare` - Rank-r Coding-orthogonal Healthcare boost on W_down
    3. `wanda_extra_sql`             - Extra Differential Wanda strictly on SQL-only synapses
    4. `scale_domain_neurons`        - Scale/zero top-k domain-specific neurons in a layer band
    5. `scale_functional_buckets`    - Scale Exp 01 within-layer functional buckets (336 knobs)
    6. `bake_refusal_steering`       - Bake HC-orthogonal refusal vector into 0%-HC coding neurons
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.strategies import PruningRankings
from weight_scalpel.exp03_weight_space_programming.refusal_baking import (
    RefusalDirections,
    apply_weight_baked_refusal,
)
from weight_scalpel.exp03_weight_space_programming.subspace_surgery import (
    OrthogonalSubspaceBases,
)

logger = get_logger(__name__)

OpType = Literal[
    "orthogonal_project_coding",
    "orthogonal_boost_healthcare",
    "wanda_extra_sql",
    "scale_domain_neurons",
    "scale_functional_buckets",
    "bake_refusal_steering",
]


class WeightOp(BaseModel):
    op: OpType
    params: dict[str, Any] = Field(default_factory=dict)


class WeightProgram(BaseModel):
    program_id: str
    parent_id: str = "stage1_exp02_s4"
    author: str = "antigravity"
    hypothesis: str
    rationale: str
    ops: list[WeightOp] = Field(default_factory=list)


@dataclass
class SurgeonContext:
    """Precomputed Exp 01 atlas, SQL/HC raw RMS arrays, SVD bases, and refusal vectors."""

    rankings: PruningRankings
    bases: OrthogonalSubspaceBases
    refusal_dirs: RefusalDirections
    atlas_df: pd.DataFrame
    sink_safe_2d: np.ndarray        # (28, 6144) bool
    wanda_sql_factor: np.ndarray    # (28, 6144) float32 strictly SQL > lambda * HC
    sql_only_order: list[tuple[int, int]]
    hc_pure_order: list[tuple[int, int]]


def build_surgeon_context(
    exp01_dir: Path,
    exp01_probes_path: Path,
    rankings: PruningRankings,
    bases: OrthogonalSubspaceBases,
    refusal_dirs: RefusalDirections,
) -> SurgeonContext:
    """Prepare rich per-domain, per-bucket, and SQL-only maps for the Weight-Space DSL."""
    df = pd.read_parquet(exp01_dir / "neuron_soft_atlas.parquet")
    cache = np.load(exp01_dir / "activation_cache.npz", allow_pickle=True)
    mlp_c = cache["base_mlp_content"].astype(np.float32)
    mlp_d = cache["base_mlp_decision"].astype(np.float32)

    probes = [
        json.loads(line)
        for line in exp01_probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    doms = np.array([p["domain"] for p in probes])
    hc_m = doms == "healthcare"
    sql_m = doms == "sql"
    py_m = doms == "python"

    rms_hc = 0.65 * np.sqrt(np.mean(mlp_c[hc_m] ** 2, axis=0)) + 0.35 * np.sqrt(
        np.mean(mlp_d[hc_m] ** 2, axis=0)
    )
    rms_sql = 0.65 * np.sqrt(np.mean(mlp_c[sql_m] ** 2, axis=0)) + 0.35 * np.sqrt(
        np.mean(mlp_d[sql_m] ** 2, axis=0)
    )
    rms_py = 0.65 * np.sqrt(np.mean(mlp_c[py_m] ** 2, axis=0)) + 0.35 * np.sqrt(
        np.mean(mlp_d[py_m] ** 2, axis=0)
    )

    layers_arr = df["layer"].to_numpy(dtype=np.int32)
    neurons_arr = df["neuron"].to_numpy(dtype=np.int32)
    w_down_norm = df["w_down_norm"].to_numpy(dtype=np.float64)
    rms_hc_flat = rms_hc[layers_arr, neurons_arr].astype(np.float64)
    rms_sql_flat = rms_sql[layers_arr, neurons_arr].astype(np.float64)
    rms_py_flat = rms_py[layers_arr, neurons_arr].astype(np.float64)

    hc_energy = rms_hc_flat * w_down_norm
    p98 = float(np.percentile(hc_energy, 98.0))
    sink_safe = (hc_energy < p98) & (df["global_mean_act"].abs().to_numpy() < 5.0)
    sink_safe_2d = np.zeros((rankings.num_layers, rankings.intermediate_size), dtype=bool)
    sink_safe_2d[layers_arr, neurons_arr] = sink_safe

    # SQL-specific Wanda factor (shields Healthcare strictly with 2.2x penalty)
    wanda_sql_factor = np.where(
        sink_safe_2d, np.maximum(0.0, rms_sql - 2.2 * rms_hc), 0.0
    ).astype(np.float32)

    # SQL-exclusive safe neuron ranking (for finishing residual SQL on S4)
    f_hc = df["fire_prob_healthcare"].to_numpy(dtype=np.float64)
    f_sql = df["fire_prob_sql"].to_numpy(dtype=np.float64)
    p_sql = df["p_dom_sql"].to_numpy(dtype=np.float64)
    task_pur = df["task_purity_decision"].to_numpy(dtype=np.float64)
    sql_ratio = rms_sql_flat / (rms_hc_flat + 1e-4)
    sql_score = np.where(
        sink_safe & (f_hc <= 0.01) & (sql_ratio >= 1.35),
        100.0 + p_sql * f_sql * (1.0 - 0.75 * task_pur) * np.clip(sql_ratio - 1.0, 0.2, 6.0),
        -1000.0,
    )
    sql_idx = np.argsort(-sql_score)
    sql_only_order = [
        (int(layers_arr[i]), int(neurons_arr[i])) for i in sql_idx if sql_score[i] > 0.0
    ]

    # Pure Healthcare-exclusive neuron ranking (zero Python/SQL firing, safe to gently boost)
    f_py = df["fire_prob_python"].to_numpy(dtype=np.float64)
    p_hc = df["p_dom_healthcare"].to_numpy(dtype=np.float64)
    hc_ratio = rms_hc_flat / (np.maximum(rms_py_flat, rms_sql_flat) + 1e-4)
    hc_fire = df["fire_prob_healthcare"].to_numpy(dtype=np.float64)
    hc_score = np.where(
        sink_safe & (f_py <= 0.01) & (f_sql <= 0.01) & (hc_ratio >= 1.5),
        100.0 + p_hc * hc_fire * np.clip(hc_ratio - 1.0, 0.2, 5.0),
        -1000.0,
    )
    hc_idx = np.argsort(-hc_score)
    hc_pure_order = [
        (int(layers_arr[i]), int(neurons_arr[i])) for i in hc_idx if hc_score[i] > 0.0
    ]

    return SurgeonContext(
        rankings=rankings,
        bases=bases,
        refusal_dirs=refusal_dirs,
        atlas_df=df,
        sink_safe_2d=sink_safe_2d,
        wanda_sql_factor=wanda_sql_factor,
        sql_only_order=sql_only_order,
        hc_pure_order=hc_pure_order,
    )


@torch.no_grad()
def execute_weight_program(
    model: AutoModelForCausalLM,
    ctx: SurgeonContext,
    program: WeightProgram,
) -> list[dict[str, Any]]:
    """Execute an ordered WeightProgram in-place on `model` (starting from Stage 1 S4)."""
    trace: list[dict[str, Any]] = []

    for step_idx, wop in enumerate(program.ops, start=1):
        p = wop.params
        if wop.op == "orthogonal_project_coding":
            layers = [int(x) for x in p.get("layers", ctx.bases.target_layers)]
            gamma_code = float(p.get("gamma_code", 0.65))
            rank_k = int(p.get("rank_k", ctx.bases.diagnostics["code_basis_rank"]))
            rel_deltas = []
            for l_idx in layers:
                if l_idx not in ctx.bases.u_code_perp_hc:
                    continue
                w_param = model.model.layers[l_idx].mlp.down_proj.weight
                dev, dt = w_param.device, w_param.dtype
                w = w_param.detach().to("cpu", dtype=torch.float32)
                u_c = ctx.bases.u_code_perp_hc[l_idx][:, :rank_k]
                delta = -gamma_code * (u_c @ (u_c.T @ w))
                rel_deltas.append(float(torch.linalg.norm(delta) / (torch.linalg.norm(w) + 1e-8)))
                w_param.data.copy_((w + delta).to(device=dev, dtype=dt))
            trace.append(
                {
                    "step": step_idx,
                    "op": wop.op,
                    "layers": len(layers),
                    "gamma_code": gamma_code,
                    "rank_k": rank_k,
                    "mean_rel_delta_pct": round(100.0 * float(np.mean(rel_deltas or [0.0])), 3),
                }
            )

        elif wop.op == "orthogonal_boost_healthcare":
            layers = [int(x) for x in p.get("layers", ctx.bases.target_layers)]
            gamma_hc = float(p.get("gamma_hc", 0.08))
            rank_r = int(p.get("rank_r", ctx.bases.diagnostics["hc_boost_rank"]))
            rel_deltas = []
            for l_idx in layers:
                if l_idx not in ctx.bases.u_hc_perp_code:
                    continue
                w_param = model.model.layers[l_idx].mlp.down_proj.weight
                dev, dt = w_param.device, w_param.dtype
                w = w_param.detach().to("cpu", dtype=torch.float32)
                u_h = ctx.bases.u_hc_perp_code[l_idx][:, :rank_r]
                delta = gamma_hc * (u_h @ (u_h.T @ w))
                rel_deltas.append(float(torch.linalg.norm(delta) / (torch.linalg.norm(w) + 1e-8)))
                w_param.data.copy_((w + delta).to(device=dev, dtype=dt))
            trace.append(
                {
                    "step": step_idx,
                    "op": wop.op,
                    "layers": len(layers),
                    "gamma_hc": gamma_hc,
                    "rank_r": rank_r,
                    "mean_rel_delta_pct": round(100.0 * float(np.mean(rel_deltas or [0.0])), 3),
                }
            )

        elif wop.op == "wanda_extra_sql":
            layers = [int(x) for x in p.get("layers", list(range(8, 26)))]
            sparsity = float(p.get("sparsity", 0.08))
            zeroed = 0
            for l_idx in layers:
                w = model.model.layers[l_idx].mlp.down_proj.weight.data
                diff_vec = torch.from_numpy(ctx.wanda_sql_factor[l_idx]).to(
                    device=w.device, dtype=torch.float32
                )
                scores = (w.abs().float() * diff_vec.unsqueeze(0)).view(-1)
                pos = int((scores > 0.0).sum().item())
                k_eff = min(int(round(scores.numel() * sparsity)), pos)
                if k_eff > 0:
                    top_idx = torch.topk(scores.cpu(), k_eff, largest=True).indices.to(w.device)
                    w.view(-1)[top_idx] = 0.0
                    zeroed += k_eff
            trace.append(
                {
                    "step": step_idx,
                    "op": wop.op,
                    "layers": len(layers),
                    "sparsity": sparsity,
                    "sql_connections_zeroed": zeroed,
                }
            )

        elif wop.op == "scale_domain_neurons":
            target = str(p.get("target", "sql_only"))
            scale = float(p.get("scale", 0.0))
            fraction = float(p.get("fraction", 0.02))
            layer_filter = set(int(x) for x in p["layers"]) if "layers" in p else None

            pool_map = {
                "sql_only": ctx.sql_only_order,
                "hc_pure": ctx.hc_pure_order,
                "coding_safe": ctx.rankings.coding_safe_order,
                "coding_zero_hc": ctx.rankings.coding_zero_hc_order,
            }
            order = pool_map[target]
            if layer_filter is not None:
                order = [(l_i, n_i) for (l_i, n_i) in order if l_i in layer_filter]
            total_n = ctx.rankings.num_layers * ctx.rankings.intermediate_size
            chosen = order[: max(1, int(round(total_n * fraction)))]
            by_layer: dict[int, list[int]] = {}
            for l_i, n_i in chosen:
                by_layer.setdefault(l_i, []).append(n_i)
            for l_i, idxs in by_layer.items():
                w = model.model.layers[l_i].mlp.down_proj.weight.data
                idx_t = torch.tensor(idxs, device=w.device, dtype=torch.long)
                w[:, idx_t] *= scale
            trace.append(
                {
                    "step": step_idx,
                    "op": wop.op,
                    "target": target,
                    "scale": scale,
                    "neurons_scaled": len(chosen),
                }
            )

        elif wop.op == "scale_functional_buckets":
            bucket_specs = list(p.get("buckets", []))
            scaled_total = 0
            df = ctx.atlas_df
            for spec in bucket_specs:
                l_i = int(spec["layer"])
                b_i = int(spec["bucket_id"])
                sc = float(spec["scale"])
                sub = df[(df["layer"] == l_i) & (df["bucket_id"] == b_i)]
                safe_neurons = [
                    int(n) for n in sub["neuron"].tolist() if ctx.sink_safe_2d[l_i, int(n)]
                ]
                if not safe_neurons:
                    continue
                w = model.model.layers[l_i].mlp.down_proj.weight.data
                idx_t = torch.tensor(safe_neurons, device=w.device, dtype=torch.long)
                w[:, idx_t] *= sc
                scaled_total += len(safe_neurons)
            trace.append(
                {
                    "step": step_idx,
                    "op": wop.op,
                    "buckets_touched": len(bucket_specs),
                    "neurons_scaled": scaled_total,
                }
            )

        elif wop.op == "bake_refusal_steering":
            layers = [int(x) for x in p.get("layers", ctx.refusal_dirs.layers)]
            sub_dirs = RefusalDirections(
                layers=[l_i for l_i in layers if l_i in ctx.refusal_dirs.vectors_perp_hc],
                vectors_perp_hc=ctx.refusal_dirs.vectors_perp_hc,
                diagnostics=ctx.refusal_dirs.diagnostics,
            )
            rmeta = apply_weight_baked_refusal(
                model,
                ctx.rankings,
                sub_dirs,
                coding_neuron_fraction=float(p.get("coding_neuron_fraction", 0.015)),
                lambda_refusal=float(p.get("lambda_refusal", 0.70)),
                blend_alpha=float(p.get("blend_alpha", 0.35)),
            )
            trace.append({"step": step_idx, **rmeta})

    return trace
