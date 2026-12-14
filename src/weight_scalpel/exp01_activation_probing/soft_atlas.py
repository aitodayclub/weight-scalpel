"""Layer-by-Layer, Neuron-by-Neuron Soft Domain & Task Classification Atlas.

Computes for ALL 172,032 SwiGLU MLP neurons (28 layers x 6,144 neurons) and ALL 448 Attention Heads:
  1. Conditional Firing Probabilities: P(fires | Domain d) and P(fires | Task t)
  2. Laplace-Smoothed Bayesian Soft Classification Posteriors (summing to 1.0):
       - 3-Domain Soft Posterior:  [Healthcare, Python, SQL]
       - 6-Domain Sum Posterior:   [Healthcare, Python, SQL, Finance, Retail Ops, Shakespeare]
       - 4-Task Soft Posterior:    [Summarization, Extraction, QA/Inference, Generation]
         computed separately for Content Mean AND Decision Boundary (Last-3 Tokens)
  3. Normalized-Entropy Specialization Purity: 1 - H(P) / log(K) in [0, 1]
  4. Soft 4-Way Functional Role Probabilities from 2-Way ANOVA
  5. Within-Layer Soft Functional Buckets (K=12 strictly single-layer clusters per layer)
     benchmarked directly against naive adjacent-index buckets (#0..511, #512..1023, ...).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp01_activation_probing.analyzer import DOMAINS, TASKS

logger = get_logger(__name__)

SIX_DOMAINS = ["healthcare", "python", "sql", "finance", "retail_ops", "shakespeare"]
TASK_SHORT = {
    "T1_summarization": "summarization",
    "T2_extraction": "extraction",
    "T3_qa_inference": "qa_inference",
    "T4_generation": "generation",
}


def _bayesian_posterior(rates: np.ndarray, alpha: float = 0.005) -> np.ndarray:
    """Convert conditional firing rates [..., K] into Laplace-smoothed posteriors summing to 1.0."""
    smoothed = np.maximum(rates, 0.0) + alpha
    return smoothed / smoothed.sum(axis=-1, keepdims=True)


def _purity_from_probs(probs: np.ndarray) -> np.ndarray:
    """Compute normalized specialization purity 1 - H(P)/log(K) in [0, 1]."""
    k = probs.shape[-1]
    p = np.clip(probs, 1e-12, 1.0)
    entropy = -(p * np.log(p)).sum(axis=-1)
    return np.clip(1.0 - entropy / np.log(float(k)), 0.0, 1.0)


def _auto_label_bucket(
    dom_probs: list[float],
    task_probs_dec: list[float],
    dom_purity: float,
    task_purity: float,
) -> str:
    dom_names = ["Healthcare", "Python", "SQL"]
    task_names = ["Summarization", "Extraction", "QA/Inference", "Generation"]
    top_d = int(np.argmax(dom_probs))
    top_t = int(np.argmax(task_probs_dec))

    if dom_purity >= 0.30 and task_purity >= 0.18:
        return (
            f"{dom_names[top_d]} ({dom_probs[top_d] * 100:.0f}%) + "
            f"{task_names[top_t]} ({task_probs_dec[top_t] * 100:.0f}%)"
        )
    if dom_purity >= 0.25:
        return f"{dom_names[top_d]}-Focused ({dom_probs[top_d] * 100:.0f}%)"
    if task_purity >= 0.15:
        return f"Cross-Domain {task_names[top_t]} Skill ({task_probs_dec[top_t] * 100:.0f}%)"
    return "General / Multi-Domain Backbone"


def build_soft_neuron_atlas(
    mlp_content: np.ndarray,
    mlp_decision: np.ndarray,
    extra_mlp_content: np.ndarray,
    attn_content: np.ndarray,
    attn_decision: np.ndarray,
    domains: list[str],
    tasks: list[str],
    cells: list[str],
    extra_domains: list[str],
    anova_arrays: dict[str, np.ndarray],
    down_proj_norms: np.ndarray,
    output_dir: Path,
    num_buckets_per_layer: int = 12,
    z_threshold: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Build exact per-neuron soft probability tables, within-layer buckets & dashboard summary."""
    n, num_layers, d_mlp = mlp_content.shape
    logger.info(
        "Building per-neuron soft classification atlas for %d MLP neurons (%d layers x %d)...",
        num_layers * d_mlp,
        num_layers,
        d_mlp,
    )

    dom_arr = np.array(domains)
    task_arr = np.array(tasks)
    cell_arr = np.array(cells)
    extra_dom_arr = np.array(extra_domains)

    # 1. Standardize Content & Decision windows
    xc = mlp_content.astype(np.float32)
    xd = mlp_decision.astype(np.float32)
    mean_c = anova_arrays["global_mean"].astype(np.float32)  # [L, D]
    std_c = anova_arrays["global_std"].astype(np.float32)  # [L, D]
    mean_d = xd.mean(axis=0)
    std_d = xd.std(axis=0) + 1e-6

    zc = (xc - mean_c) / std_c
    zd = (xd - mean_d) / std_d
    fc = zc > z_threshold  # [720, L, D]
    fd = zd > z_threshold  # [720, L, D]

    fire_rate_global_c = fc.mean(axis=0).astype(np.float32)  # [L, D]
    fire_rate_global_d = fd.mean(axis=0).astype(np.float32)

    # Conditional firing probabilities: Domain (content) and Task (content + decision)
    fire_dom_c = np.stack([fc[dom_arr == d].mean(axis=0) for d in DOMAINS], axis=-1).astype(
        np.float32
    )  # [L, D, 3]
    fire_task_c = np.stack([fc[task_arr == t].mean(axis=0) for t in TASKS], axis=-1).astype(
        np.float32
    )  # [L, D, 4]
    fire_task_d = np.stack([fd[task_arr == t].mean(axis=0) for t in TASKS], axis=-1).astype(
        np.float32
    )  # [L, D, 4]

    # 6-Domain Summarization contrast firing rates (standardized against corpus mean_c/std_c)
    z_extra_c = (extra_mlp_content.astype(np.float32) - mean_c) / std_c
    f_extra_c = z_extra_c > z_threshold
    sum6_rates_list = []
    for d in SIX_DOMAINS:
        if d in {"healthcare", "python", "sql"}:
            m = cell_arr == f"{d}__T1_summarization"
            sum6_rates_list.append(fc[m][:10].mean(axis=0))
        else:
            m = extra_dom_arr == d
            sum6_rates_list.append(f_extra_c[m].mean(axis=0))
    fire_sum6_c = np.stack(sum6_rates_list, axis=-1).astype(np.float32)  # [L, D, 6]

    # 2. Laplace-Smoothed Bayesian Soft Posteriors (exact probability distributions summing to 1.0)
    p_dom = _bayesian_posterior(fire_dom_c, alpha=0.005)  # [L, D, 3]
    p_sum6 = _bayesian_posterior(fire_sum6_c, alpha=0.01)  # [L, D, 6]
    p_task_c = _bayesian_posterior(fire_task_c, alpha=0.005)  # [L, D, 4]
    p_task_d = _bayesian_posterior(fire_task_d, alpha=0.005)  # [L, D, 4]

    # 3. Normalized-Entropy Specialization Purity in [0, 1]
    dom_purity = _purity_from_probs(p_dom).astype(np.float32)
    sum6_purity = _purity_from_probs(p_sum6).astype(np.float32)
    task_purity_c = _purity_from_probs(p_task_c).astype(np.float32)
    task_purity_d = _purity_from_probs(p_task_d).astype(np.float32)

    # 4. Soft 4-way Functional Role Probabilities from exact 2-Way ANOVA
    eta2_dom = np.clip(anova_arrays["eta2_domain"].astype(np.float32), 0.0, 1.0)
    eta2_task = np.clip(anova_arrays["eta2_task"].astype(np.float32), 0.0, 1.0)
    eta2_inter = np.clip(anova_arrays["eta2_interaction"].astype(np.float32), 0.0, 1.0)
    role_gen = np.clip(1.0 - (eta2_dom + eta2_task + eta2_inter), 0.0, 1.0)
    role_sum = eta2_dom + eta2_task + eta2_inter + role_gen + 1e-8
    role_prob_dom = eta2_dom / role_sum
    role_prob_task = eta2_task / role_sum
    role_prob_inter = eta2_inter / role_sum
    role_prob_gen = role_gen / role_sum

    # 5. Within-Layer Soft Functional Bucketing (strictly single-layer!) + Adjacent-Index Benchmark
    logger.info(
        "Clustering each layer into %d soft functional buckets (vs. adjacent-index baseline)...",
        num_buckets_per_layer,
    )
    bucket_ids = np.zeros((num_layers, d_mlp), dtype=np.int16)
    bucket_probs = np.zeros((num_layers, d_mlp), dtype=np.float32)
    layers_bucket_summary: list[dict[str, Any]] = []
    func_dom_purities_all: list[float] = []
    adj_dom_purities_all: list[float] = []
    func_task_purities_all: list[float] = []
    adj_task_purities_all: list[float] = []

    weights_per_neuron = 3 * 2048  # W_gate[i] + W_up[i] + W_down[:, i] = 6,144 weights

    for l_idx in range(num_layers):
        # 11-dim functional fingerprint for every neuron inside Layer l_idx
        feats = np.concatenate(
            [
                p_dom[l_idx],  # 3
                p_task_d[l_idx],  # 4
                fire_dom_c[l_idx],  # 3
                task_purity_d[l_idx, :, None],  # 1
            ],
            axis=-1,
        )  # [6144, 11]

        km = KMeans(n_clusters=num_buckets_per_layer, n_init=5, random_state=seed + l_idx)
        labels = km.fit_predict(feats)
        dists = km.transform(feats)  # [6144, K] Euclidean distance to each bucket centroid
        # Soft membership probabilities via temperature-scaled softmax over squared distance
        tau = float(np.median(dists**2) * 0.25 + 1e-6)
        logits = -(dists**2) / tau
        logits -= logits.max(axis=1, keepdims=True)
        soft_mem = np.exp(logits)
        soft_mem /= soft_mem.sum(axis=1, keepdims=True)

        bucket_ids[l_idx] = labels.astype(np.int16)
        bucket_probs[l_idx] = soft_mem[np.arange(d_mlp), labels].astype(np.float32)

        # Build functional bucket summaries for Layer l_idx
        func_buckets: list[dict[str, Any]] = []
        for b in range(num_buckets_per_layer):
            m = labels == b
            cnt = int(m.sum())
            if cnt == 0:
                continue
            b_dom_p = p_dom[l_idx][m].mean(axis=0)
            b_dom_p = b_dom_p / b_dom_p.sum()
            b_task_c_p = p_task_c[l_idx][m].mean(axis=0)
            b_task_c_p = b_task_c_p / b_task_c_p.sum()
            b_task_d_p = p_task_d[l_idx][m].mean(axis=0)
            b_task_d_p = b_task_d_p / b_task_d_p.sum()
            b_sum6_p = p_sum6[l_idx][m].mean(axis=0)
            b_sum6_p = b_sum6_p / b_sum6_p.sum()

            b_dom_pur = float(_purity_from_probs(b_dom_p))
            b_task_pur = float(_purity_from_probs(b_task_d_p))
            func_dom_purities_all.append(b_dom_pur)
            func_task_purities_all.append(b_task_pur)

            func_buckets.append(
                {
                    "bucket_id": b,
                    "label": _auto_label_bucket(
                        b_dom_p.tolist(), b_task_d_p.tolist(), b_dom_pur, b_task_pur
                    ),
                    "neuron_count": cnt,
                    "weight_count_millions": round((cnt * weights_per_neuron) / 1e6, 2),
                    "mean_soft_membership": round(float(bucket_probs[l_idx][m].mean()), 3),
                    "domain_probs": {
                        d: round(float(b_dom_p[i]) * 100.0, 1) for i, d in enumerate(DOMAINS)
                    },
                    "task_probs_decision": {
                        TASK_SHORT[t]: round(float(b_task_d_p[i]) * 100.0, 1)
                        for i, t in enumerate(TASKS)
                    },
                    "task_probs_content": {
                        TASK_SHORT[t]: round(float(b_task_c_p[i]) * 100.0, 1)
                        for i, t in enumerate(TASKS)
                    },
                    "sum6_probs": {
                        d: round(float(b_sum6_p[i]) * 100.0, 1) for i, d in enumerate(SIX_DOMAINS)
                    },
                    "domain_purity": round(b_dom_pur, 3),
                    "task_purity_decision": round(b_task_pur, 3),
                }
            )
        # Sort functional buckets in each layer by max(domain_purity, task_purity) descending
        func_buckets.sort(
            key=lambda x: max(x["domain_purity"], x["task_purity_decision"]), reverse=True
        )

        # Adjacent-Index Baseline (naive contiguous chunks of 512 neurons)
        chunk = d_mlp // num_buckets_per_layer
        adj_dom_purs = []
        adj_task_purs = []
        for b in range(num_buckets_per_layer):
            sl = slice(b * chunk, (b + 1) * chunk)
            a_dom_p = p_dom[l_idx][sl].mean(axis=0)
            a_dom_p = a_dom_p / a_dom_p.sum()
            a_task_p = p_task_d[l_idx][sl].mean(axis=0)
            a_task_p = a_task_p / a_task_p.sum()
            dp = float(_purity_from_probs(a_dom_p))
            tp = float(_purity_from_probs(a_task_p))
            adj_dom_purs.append(dp)
            adj_task_purs.append(tp)
            adj_dom_purities_all.append(dp)
            adj_task_purities_all.append(tp)

        layers_bucket_summary.append(
            {
                "layer": l_idx,
                "mean_neuron_domain_purity": round(float(dom_purity[l_idx].mean()), 3),
                "mean_neuron_task_purity_decision": round(float(task_purity_d[l_idx].mean()), 3),
                "high_dom_purity_count": int((dom_purity[l_idx] >= 0.5).sum()),
                "high_task_purity_count": int((task_purity_d[l_idx] >= 0.35).sum()),
                "functional_bucket_mean_dom_purity": round(
                    float(np.mean([x["domain_purity"] for x in func_buckets])), 3
                ),
                "adjacent_bucket_mean_dom_purity": round(float(np.mean(adj_dom_purs)), 4),
                "functional_bucket_mean_task_purity": round(
                    float(np.mean([x["task_purity_decision"] for x in func_buckets])), 3
                ),
                "adjacent_bucket_mean_task_purity": round(float(np.mean(adj_task_purs)), 4),
                "buckets": func_buckets,
            }
        )

    # 6. Persist Lossless Full 172,032-Neuron Soft Atlas Parquet
    layer_grid = np.repeat(np.arange(num_layers, dtype=np.int16), d_mlp)
    neuron_grid = np.tile(np.arange(d_mlp, dtype=np.int16), num_layers)
    top_dom_idx = np.argmax(p_dom, axis=-1).ravel()
    top_task_d_idx = np.argmax(p_task_d, axis=-1).ravel()

    df_mlp = pd.DataFrame(
        {
            "layer": layer_grid,
            "neuron": neuron_grid,
            "weight_count": np.full(num_layers * d_mlp, weights_per_neuron, dtype=np.int32),
            "w_down_norm": down_proj_norms.ravel().astype(np.float32),
            "global_mean_act": mean_c.ravel().astype(np.float32),
            "fire_rate_global_content": fire_rate_global_c.ravel(),
            "fire_rate_global_decision": fire_rate_global_d.ravel(),
            # Conditional firing rates P(fires | Domain)
            "fire_prob_healthcare": fire_dom_c[:, :, 0].ravel(),
            "fire_prob_python": fire_dom_c[:, :, 1].ravel(),
            "fire_prob_sql": fire_dom_c[:, :, 2].ravel(),
            # Conditional firing rates P(fires | Task, decision boundary)
            "fire_prob_task_d_summarization": fire_task_d[:, :, 0].ravel(),
            "fire_prob_task_d_extraction": fire_task_d[:, :, 1].ravel(),
            "fire_prob_task_d_qa_inference": fire_task_d[:, :, 2].ravel(),
            "fire_prob_task_d_generation": fire_task_d[:, :, 3].ravel(),
            # Soft 3-Domain Posterior P(Domain | fires) — sums to 1.0
            "p_dom_healthcare": p_dom[:, :, 0].ravel(),
            "p_dom_python": p_dom[:, :, 1].ravel(),
            "p_dom_sql": p_dom[:, :, 2].ravel(),
            "domain_purity": dom_purity.ravel(),
            "top_domain": [DOMAINS[i] for i in top_dom_idx],
            # Soft 6-Domain Summarization Posterior P(Domain6 | fires) — sums to 1.0
            "p_sum6_healthcare": p_sum6[:, :, 0].ravel(),
            "p_sum6_python": p_sum6[:, :, 1].ravel(),
            "p_sum6_sql": p_sum6[:, :, 2].ravel(),
            "p_sum6_finance": p_sum6[:, :, 3].ravel(),
            "p_sum6_retail_ops": p_sum6[:, :, 4].ravel(),
            "p_sum6_shakespeare": p_sum6[:, :, 5].ravel(),
            "sum6_purity": sum6_purity.ravel(),
            # Soft 4-Task Posterior (Content) — sums to 1.0
            "p_task_c_summarization": p_task_c[:, :, 0].ravel(),
            "p_task_c_extraction": p_task_c[:, :, 1].ravel(),
            "p_task_c_qa_inference": p_task_c[:, :, 2].ravel(),
            "p_task_c_generation": p_task_c[:, :, 3].ravel(),
            "task_purity_content": task_purity_c.ravel(),
            # Soft 4-Task Posterior (Decision Boundary Last-3) — sums to 1.0
            "p_task_d_summarization": p_task_d[:, :, 0].ravel(),
            "p_task_d_extraction": p_task_d[:, :, 1].ravel(),
            "p_task_d_qa_inference": p_task_d[:, :, 2].ravel(),
            "p_task_d_generation": p_task_d[:, :, 3].ravel(),
            "task_purity_decision": task_purity_d.ravel(),
            "top_task_decision": [TASK_SHORT[TASKS[i]] for i in top_task_d_idx],
            # Soft 4-way Role Probabilities — sums to 1.0
            "role_prob_domain": role_prob_dom.ravel(),
            "role_prob_task": role_prob_task.ravel(),
            "role_prob_interaction": role_prob_inter.ravel(),
            "role_prob_general": role_prob_gen.ravel(),
            # Within-layer functional bucket assignment
            "bucket_id": bucket_ids.ravel(),
            "bucket_soft_prob": bucket_probs.ravel(),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    mlp_parquet_path = output_dir / "neuron_soft_atlas.parquet"
    df_mlp.to_parquet(mlp_parquet_path, index=False)
    logger.info("Saved lossless 172,032-neuron soft atlas -> [bold]%s[/bold]", mlp_parquet_path)

    # 7. Also build exact Attention-Head Soft Atlas (448 heads)
    num_heads = attn_content.shape[2]
    ac = attn_content.astype(np.float32)
    ad = attn_decision.astype(np.float32)
    fac = ((ac - ac.mean(axis=0)) / (ac.std(axis=0) + 1e-6)) > z_threshold
    fad = ((ad - ad.mean(axis=0)) / (ad.std(axis=0) + 1e-6)) > z_threshold
    ah_dom = _bayesian_posterior(
        np.stack([fac[dom_arr == d].mean(axis=0) for d in DOMAINS], axis=-1), alpha=0.005
    )
    ah_task_d = _bayesian_posterior(
        np.stack([fad[task_arr == t].mean(axis=0) for t in TASKS], axis=-1), alpha=0.005
    )
    df_attn = pd.DataFrame(
        {
            "layer": np.repeat(np.arange(num_layers, dtype=np.int16), num_heads),
            "head": np.tile(np.arange(num_heads, dtype=np.int16), num_layers),
            "p_dom_healthcare": ah_dom[:, :, 0].ravel(),
            "p_dom_python": ah_dom[:, :, 1].ravel(),
            "p_dom_sql": ah_dom[:, :, 2].ravel(),
            "domain_purity": _purity_from_probs(ah_dom).ravel(),
            "p_task_d_summarization": ah_task_d[:, :, 0].ravel(),
            "p_task_d_extraction": ah_task_d[:, :, 1].ravel(),
            "p_task_d_qa_inference": ah_task_d[:, :, 2].ravel(),
            "p_task_d_generation": ah_task_d[:, :, 3].ravel(),
            "task_purity_decision": _purity_from_probs(ah_task_d).ravel(),
        }
    )
    attn_parquet_path = output_dir / "attention_soft_atlas.parquet"
    df_attn.to_parquet(attn_parquet_path, index=False)
    logger.info("Saved 448-head soft atlas -> [bold]%s[/bold]", attn_parquet_path)

    # 8. Build compact per-layer explorer sample for HTML Tab 5 (top 140 diverse neurons/layer)
    per_layer_top_neurons: list[list[dict[str, Any]]] = []
    for l_idx in range(num_layers):
        chosen: set[int] = set()
        # Top 25 per domain (75), top 15 per decision-boundary task (60), top 15 general/mixed
        for d_i in range(len(DOMAINS)):
            score = p_dom[l_idx, :, d_i] * fire_dom_c[l_idx, :, d_i]
            idx = np.argpartition(score, -25)[-25:]
            chosen.update(int(x) for x in idx)
        for t_i in range(len(TASKS)):
            score = p_task_d[l_idx, :, t_i] * fire_task_d[l_idx, :, t_i]
            idx = np.argpartition(score, -15)[-15:]
            chosen.update(int(x) for x in idx)
        # Rank chosen neurons by max(dom_purity, task_purity_d) descending, cap at 140
        ranked = sorted(
            chosen,
            key=lambda ni: max(float(dom_purity[l_idx, ni]), float(task_purity_d[l_idx, ni])),
            reverse=True,
        )[:140]
        rows = []
        for ni in ranked:
            rows.append(
                {
                    "n": ni,
                    "b": int(bucket_ids[l_idx, ni]),
                    "bp": round(float(bucket_probs[l_idx, ni]) * 100.0, 1),
                    "dp": round(float(dom_purity[l_idx, ni]), 3),
                    "tp": round(float(task_purity_d[l_idx, ni]), 3),
                    "dom": [round(float(p_dom[l_idx, ni, k]) * 100.0, 1) for k in range(3)],
                    "td": [round(float(p_task_d[l_idx, ni, k]) * 100.0, 1) for k in range(4)],
                    "fr": [round(float(fire_dom_c[l_idx, ni, k]) * 100.0, 1) for k in range(3)],
                    "s6": [round(float(p_sum6[l_idx, ni, k]) * 100.0, 1) for k in range(6)],
                }
            )
        per_layer_top_neurons.append(rows)

    func_dom_mean = float(np.mean(func_dom_purities_all))
    adj_dom_mean = float(np.mean(adj_dom_purities_all))
    func_task_mean = float(np.mean(func_task_purities_all))
    adj_task_mean = float(np.mean(adj_task_purities_all))

    # 9. Pack ALL 172,032 neurons (28 x 6,144 x 10 uint8 bytes) as Base64 for the interactive
    #    96x64 exact per-neuron color-coded visual grid in HTML Tab 5:
    #    Byte layout per neuron: [p_hc, p_py, p_sql, p_sum, p_ext, p_qa, p_gen, dp, tp, bucket_id]
    packed = np.zeros((num_layers, d_mlp, 10), dtype=np.uint8)
    packed[:, :, 0] = np.clip(np.round(p_dom[:, :, 0] * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 1] = np.clip(np.round(p_dom[:, :, 1] * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 2] = np.clip(np.round(p_dom[:, :, 2] * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 3] = np.clip(np.round(p_task_d[:, :, 0] * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 4] = np.clip(np.round(p_task_d[:, :, 1] * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 5] = np.clip(np.round(p_task_d[:, :, 2] * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 6] = np.clip(np.round(p_task_d[:, :, 3] * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 7] = np.clip(np.round(dom_purity * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 8] = np.clip(np.round(task_purity_d * 100.0), 0, 100).astype(np.uint8)
    packed[:, :, 9] = np.clip(bucket_ids, 0, 255).astype(np.uint8)
    neuron_grid_b64 = base64.b64encode(packed.tobytes()).decode("ascii")

    return {
        "z_threshold": z_threshold,
        "num_buckets_per_layer": num_buckets_per_layer,
        "total_buckets": num_layers * num_buckets_per_layer,
        "mlp_parquet": str(mlp_parquet_path),
        "attn_parquet": str(attn_parquet_path),
        "global_summary": {
            "total_mlp_neurons": int(num_layers * d_mlp),
            "high_domain_purity_neurons_ge_0_5": int((dom_purity >= 0.5).sum()),
            "high_domain_purity_pct": round(100.0 * float((dom_purity >= 0.5).mean()), 2),
            "high_task_purity_neurons_ge_0_35": int((task_purity_d >= 0.35).sum()),
            "high_task_purity_pct": round(100.0 * float((task_purity_d >= 0.35).mean()), 2),
            "mean_domain_purity": round(float(dom_purity.mean()), 4),
            "mean_task_purity_decision": round(float(task_purity_d.mean()), 4),
            "mean_task_purity_content": round(float(task_purity_c.mean()), 4),
            "functional_bucket_mean_dom_purity": round(func_dom_mean, 4),
            "adjacent_bucket_mean_dom_purity": round(adj_dom_mean, 4),
            "functional_vs_adjacent_dom_gain_x": round(func_dom_mean / max(adj_dom_mean, 1e-6), 1),
            "functional_bucket_mean_task_purity": round(func_task_mean, 4),
            "adjacent_bucket_mean_task_purity": round(adj_task_mean, 4),
            "functional_vs_adjacent_task_gain_x": round(
                func_task_mean / max(adj_task_mean, 1e-6), 1
            ),
        },
        "layers": layers_bucket_summary,
        "layer_top_neurons": per_layer_top_neurons,
        "neuron_grid_b64": neuron_grid_b64,
    }
