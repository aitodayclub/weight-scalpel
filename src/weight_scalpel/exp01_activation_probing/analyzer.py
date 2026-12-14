"""Statistical Domain-vs-Task Disentanglement Analyzer.

Computes:
1. Relative (z-scored) & raw Top-k active neuron overlap % across the 12 (Domain x Task) cells.
2. Same-Task/Different-Domain vs. Same-Domain/Different-Task vs. Control overlap breakdowns.
3. 6-Domain Summarization overlap % (Healthcare, Python, SQL, Finance, Retail, Shakespeare).
4. Layer-by-layer (0 -> 27) Domain vs. Task overlap curves + Residual Linear Probe accuracies.
5. Exact closed-form 2-Way ANOVA (eta^2_domain vs. eta^2_task vs. eta^2_interaction) on all
   172,032 MLP neurons and 448 Attention Heads, producing Phase 2 surgical neuron masks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from weight_scalpel.common.logging import get_logger

logger = get_logger(__name__)

DOMAINS = ["healthcare", "python", "sql"]
TASKS = ["T1_summarization", "T2_extraction", "T3_qa_inference", "T4_generation"]
CELLS = [f"{d}__{t}" for d in DOMAINS for t in TASKS]

# Integer class codes for neuron surgical map
CLASS_GENERAL = 0
CLASS_HEALTHCARE = 1
CLASS_PYTHON = 2
CLASS_SQL = 3
CLASS_SHARED_SKILL = 4

CLASS_ID_TO_NAME = {
    CLASS_GENERAL: "general",
    CLASS_HEALTHCARE: "healthcare_exclusive",
    CLASS_PYTHON: "python_exclusive",
    CLASS_SQL: "sql_exclusive",
    CLASS_SHARED_SKILL: "shared_task_skill",
}


def _topk_overlap_matrix(
    group_vectors: np.ndarray,
    topk_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise Top-k overlap % (|A ∩ B| / k * 100) and Jaccard % across groups.

    group_vectors: [G, D] where G is number of cells/domains and D is number of neurons.
    """
    g, d = group_vectors.shape
    k = max(1, int(round(d * topk_frac)))
    masks = np.zeros((g, d), dtype=np.float32)
    for i in range(g):
        vec = group_vectors[i]
        idx = np.argpartition(vec, -k)[-k:]
        masks[i, idx] = 1.0
    inter = masks @ masks.T  # [G, G]
    overlap_pct = (inter / float(k)) * 100.0
    union = 2.0 * float(k) - inter
    jaccard_pct = (inter / np.maximum(union, 1.0)) * 100.0
    return overlap_pct, jaccard_pct


def _cosine_matrix(group_vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(group_vectors, axis=1, keepdims=True) + 1e-8
    normed = group_vectors / norms
    return normed @ normed.T


def compute_overlap_suite(
    mlp_acts: np.ndarray,
    cell_labels: list[str],
    topk_fractions: list[float],
) -> dict[str, Any]:
    """Compute global & per-layer 12x12 overlap matrices for both raw and z-scored firing."""
    n, num_layers, d_mlp = mlp_acts.shape
    acts_f32 = mlp_acts.astype(np.float32)
    global_mean = acts_f32.mean(axis=0)  # [L, D]
    global_std = acts_f32.std(axis=0) + 1e-6  # [L, D]

    # Build 12 cell-mean vectors in raw and relative (z-score) space
    cell_raw = np.zeros((len(CELLS), num_layers, d_mlp), dtype=np.float32)
    cell_rel = np.zeros((len(CELLS), num_layers, d_mlp), dtype=np.float32)
    label_arr = np.array(cell_labels)
    for c_idx, cell in enumerate(CELLS):
        mask = label_arr == cell
        mean_c = acts_f32[mask].mean(axis=0)
        cell_raw[c_idx] = mean_c
        cell_rel[c_idx] = (mean_c - global_mean) / global_std

    flat_raw = cell_raw.reshape(len(CELLS), -1)
    flat_rel = cell_rel.reshape(len(CELLS), -1)

    results: dict[str, Any] = {
        "cells": CELLS,
        "cosine_raw": np.round(_cosine_matrix(flat_raw), 4).tolist(),
        "cosine_relative": np.round(_cosine_matrix(flat_rel), 4).tolist(),
        "topk": {},
    }

    # Precompute pair category masks on the 12x12 matrix (off-diagonal pairs only)
    same_domain_diff_task: list[tuple[int, int]] = []
    same_task_diff_domain: list[tuple[int, int]] = []
    diff_domain_diff_task: list[tuple[int, int]] = []
    by_task_pairs: dict[str, list[tuple[int, int]]] = {t: [] for t in TASKS}
    by_domain_pairs: dict[str, list[tuple[int, int]]] = {d: [] for d in DOMAINS}

    for i, ci in enumerate(CELLS):
        di, ti = ci.split("__")
        for j in range(i + 1, len(CELLS)):
            dj, tj = CELLS[j].split("__")
            if di == dj and ti != tj:
                same_domain_diff_task.append((i, j))
                by_domain_pairs[di].append((i, j))
            elif ti == tj and di != dj:
                same_task_diff_domain.append((i, j))
                by_task_pairs[ti].append((i, j))
            elif di != dj and ti != tj:
                diff_domain_diff_task.append((i, j))

    def _avg_pairs(mat: np.ndarray, pairs: list[tuple[int, int]]) -> float:
        return round(float(np.mean([mat[i, j] for i, j in pairs])), 2) if pairs else 0.0

    for frac in topk_fractions:
        key = f"top_{int(round(frac * 100))}pct"
        ov_raw, jac_raw = _topk_overlap_matrix(flat_raw, frac)
        ov_rel, jac_rel = _topk_overlap_matrix(flat_rel, frac)

        # Layer-by-layer curves (0 -> 27) for relative & raw
        layer_curves_rel = []
        layer_curves_raw = []
        for l_idx in range(num_layers):
            l_ov_rel, _ = _topk_overlap_matrix(cell_rel[:, l_idx, :], frac)
            l_ov_raw, _ = _topk_overlap_matrix(cell_raw[:, l_idx, :], frac)
            layer_curves_rel.append(
                {
                    "layer": l_idx,
                    "same_domain_diff_task": _avg_pairs(l_ov_rel, same_domain_diff_task),
                    "same_task_diff_domain": _avg_pairs(l_ov_rel, same_task_diff_domain),
                    "diff_domain_diff_task": _avg_pairs(l_ov_rel, diff_domain_diff_task),
                }
            )
            layer_curves_raw.append(
                {
                    "layer": l_idx,
                    "same_domain_diff_task": _avg_pairs(l_ov_raw, same_domain_diff_task),
                    "same_task_diff_domain": _avg_pairs(l_ov_raw, same_task_diff_domain),
                    "diff_domain_diff_task": _avg_pairs(l_ov_raw, diff_domain_diff_task),
                }
            )

        results["topk"][key] = {
            "raw": {
                "overlap_pct": np.round(ov_raw, 2).tolist(),
                "jaccard_pct": np.round(jac_raw, 2).tolist(),
                "summary": {
                    "same_domain_diff_task": _avg_pairs(ov_raw, same_domain_diff_task),
                    "same_task_diff_domain": _avg_pairs(ov_raw, same_task_diff_domain),
                    "diff_domain_diff_task": _avg_pairs(ov_raw, diff_domain_diff_task),
                    "by_task_cross_domain": {
                        t: _avg_pairs(ov_raw, pairs) for t, pairs in by_task_pairs.items()
                    },
                    "by_domain_cross_task": {
                        d: _avg_pairs(ov_raw, pairs) for d, pairs in by_domain_pairs.items()
                    },
                },
                "layer_curves": layer_curves_raw,
            },
            "relative": {
                "overlap_pct": np.round(ov_rel, 2).tolist(),
                "jaccard_pct": np.round(jac_rel, 2).tolist(),
                "summary": {
                    "same_domain_diff_task": _avg_pairs(ov_rel, same_domain_diff_task),
                    "same_task_diff_domain": _avg_pairs(ov_rel, same_task_diff_domain),
                    "diff_domain_diff_task": _avg_pairs(ov_rel, diff_domain_diff_task),
                    "by_task_cross_domain": {
                        t: _avg_pairs(ov_rel, pairs) for t, pairs in by_task_pairs.items()
                    },
                    "by_domain_cross_task": {
                        d: _avg_pairs(ov_rel, pairs) for d, pairs in by_domain_pairs.items()
                    },
                },
                "layer_curves": layer_curves_rel,
            },
        }

    return results


def compute_six_domain_summarization_overlap(
    base_mlp_acts: np.ndarray,
    base_cells: list[str],
    extra_mlp_acts: np.ndarray,
    extra_domains: list[str],
    global_mean: np.ndarray,
    global_std: np.ndarray,
    topk_fractions: list[float],
) -> dict[str, Any]:
    """Measure Same-Task (Summarization) overlap % across 6 maximally diverse domains."""
    six_domains = ["healthcare", "python", "sql", "finance", "retail_ops", "shakespeare"]
    num_layers, d_mlp = global_mean.shape

    dom_raw = np.zeros((len(six_domains), num_layers, d_mlp), dtype=np.float32)
    dom_rel = np.zeros((len(six_domains), num_layers, d_mlp), dtype=np.float32)

    base_cells_arr = np.array(base_cells)
    extra_dom_arr = np.array(extra_domains)

    for idx, dom in enumerate(six_domains):
        if dom in {"healthcare", "python", "sql"}:
            mask = base_cells_arr == f"{dom}__T1_summarization"
            # Use first 10 samples to match n=10 of Finance/Retail/Shakespeare cleanly
            mean_v = base_mlp_acts[mask][:10].astype(np.float32).mean(axis=0)
        else:
            mask = extra_dom_arr == dom
            mean_v = extra_mlp_acts[mask].astype(np.float32).mean(axis=0)
        dom_raw[idx] = mean_v
        dom_rel[idx] = (mean_v - global_mean) / (global_std + 1e-6)

    flat_raw = dom_raw.reshape(len(six_domains), -1)
    flat_rel = dom_rel.reshape(len(six_domains), -1)

    out: dict[str, Any] = {
        "domains": six_domains,
        "cosine_raw": np.round(_cosine_matrix(flat_raw), 4).tolist(),
        "cosine_relative": np.round(_cosine_matrix(flat_rel), 4).tolist(),
        "topk": {},
    }
    for frac in topk_fractions:
        key = f"top_{int(round(frac * 100))}pct"
        ov_raw, jac_raw = _topk_overlap_matrix(flat_raw, frac)
        ov_rel, jac_rel = _topk_overlap_matrix(flat_rel, frac)
        off_diag_raw = [
            ov_raw[i, j] for i in range(len(six_domains)) for j in range(i + 1, len(six_domains))
        ]
        off_diag_rel = [
            ov_rel[i, j] for i in range(len(six_domains)) for j in range(i + 1, len(six_domains))
        ]
        out["topk"][key] = {
            "raw": {
                "overlap_pct": np.round(ov_raw, 2).tolist(),
                "jaccard_pct": np.round(jac_raw, 2).tolist(),
                "mean_cross_domain_overlap_pct": round(float(np.mean(off_diag_raw)), 2),
            },
            "relative": {
                "overlap_pct": np.round(ov_rel, 2).tolist(),
                "jaccard_pct": np.round(jac_rel, 2).tolist(),
                "mean_cross_domain_overlap_pct": round(float(np.mean(off_diag_rel)), 2),
            },
        }
    return out


def compute_two_way_anova_and_masks(
    mlp_acts: np.ndarray,
    domains: list[str],
    tasks: list[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Exact balanced 2-Way ANOVA (Domain x Task) across all 172,032 MLP neurons.

    Decomposes every neuron's total variance into:
      eta2_domain + eta2_task + eta2_interaction + eta2_error = 1.0
    and computes Cohen's d selectivity for Python vs. Healthcare to build Phase 2 masks.
    """
    n, num_layers, d_mlp = mlp_acts.shape
    x = mlp_acts.astype(np.float32)  # [720, 28, 6144]
    dom_arr = np.array(domains)
    task_arr = np.array(tasks)

    grand_mean = x.mean(axis=0)  # [28, 6144]
    ss_total = ((x - grand_mean) ** 2).sum(axis=0) + 1e-12  # [28, 6144]

    # Domain main effect
    ss_domain = np.zeros((num_layers, d_mlp), dtype=np.float32)
    dom_means: dict[str, np.ndarray] = {}
    dom_vars: dict[str, np.ndarray] = {}
    for d in DOMAINS:
        m = dom_arr == d
        cnt = int(m.sum())
        mu = x[m].mean(axis=0)
        dom_means[d] = mu
        dom_vars[d] = x[m].var(axis=0)
        ss_domain += cnt * (mu - grand_mean) ** 2

    # Task main effect
    ss_task = np.zeros((num_layers, d_mlp), dtype=np.float32)
    task_means: dict[str, np.ndarray] = {}
    for t in TASKS:
        m = task_arr == t
        cnt = int(m.sum())
        mu = x[m].mean(axis=0)
        task_means[t] = mu
        ss_task += cnt * (mu - grand_mean) ** 2

    # Cell interaction effect
    ss_inter = np.zeros((num_layers, d_mlp), dtype=np.float32)
    for d in DOMAINS:
        for t in TASKS:
            m = (dom_arr == d) & (task_arr == t)
            cnt = int(m.sum())
            mu_cell = x[m].mean(axis=0)
            inter_term = mu_cell - dom_means[d] - task_means[t] + grand_mean
            ss_inter += cnt * (inter_term**2)

    eta2_domain = ss_domain / ss_total
    eta2_task = ss_task / ss_total
    eta2_inter = ss_inter / ss_total

    # Cohen's d selectivity: Python vs Healthcare, and each domain vs rest
    pooled_std_py_hc = np.sqrt(0.5 * (dom_vars["python"] + dom_vars["healthcare"]) + 1e-8)
    cohen_d_py_vs_hc = (dom_means["python"] - dom_means["healthcare"]) / pooled_std_py_hc

    global_std = x.std(axis=0) + 1e-6
    z_hc = (dom_means["healthcare"] - grand_mean) / global_std
    z_py = (dom_means["python"] - grand_mean) / global_std
    z_sql = (dom_means["sql"] - grand_mean) / global_std

    # Classify every neuron into clean surgical categories
    neuron_classes = np.full((num_layers, d_mlp), CLASS_GENERAL, dtype=np.int8)

    # Shared Task/Skill neurons: strong task variance, minimal domain dominance
    skill_mask = (eta2_task >= 0.08) & (eta2_task > 1.5 * eta2_domain)
    neuron_classes[skill_mask] = CLASS_SHARED_SKILL

    # Domain-exclusive neurons: strong domain variance, low task variance, clear single-domain peak
    dom_dom_mask = (eta2_domain >= 0.12) & (eta2_domain > 2.0 * eta2_task)
    hc_mask = dom_dom_mask & (z_hc > 0.45) & (z_hc > z_py + 0.35) & (z_hc > z_sql + 0.35)
    py_mask = dom_dom_mask & (z_py > 0.45) & (z_py > z_hc + 0.35) & (z_py > z_sql + 0.35)
    sql_mask = dom_dom_mask & (z_sql > 0.45) & (z_sql > z_hc + 0.35) & (z_sql > z_py + 0.35)

    neuron_classes[hc_mask] = CLASS_HEALTHCARE
    neuron_classes[py_mask] = CLASS_PYTHON
    neuron_classes[sql_mask] = CLASS_SQL

    # Surgical Python Scalpel Score: high Python z, low Healthcare z, low Task variance
    python_scalpel_score = z_py - np.maximum(z_hc, 0.0) - 2.0 * eta2_task

    # Aggregate summary per layer and globally
    total_neurons = num_layers * d_mlp
    counts_global = {
        CLASS_ID_TO_NAME[cid]: int((neuron_classes == cid).sum())
        for cid in sorted(CLASS_ID_TO_NAME)
    }
    pct_global = {k: round(100.0 * v / total_neurons, 2) for k, v in counts_global.items()}

    per_layer_stats = []
    for l_idx in range(num_layers):
        row = {
            "layer": l_idx,
            "mean_eta2_domain": round(float(eta2_domain[l_idx].mean()), 4),
            "mean_eta2_task": round(float(eta2_task[l_idx].mean()), 4),
            "mean_eta2_interaction": round(float(eta2_inter[l_idx].mean()), 4),
        }
        for cid, cname in CLASS_ID_TO_NAME.items():
            row[f"count_{cname}"] = int((neuron_classes[l_idx] == cid).sum())
        per_layer_stats.append(row)

    # Sample up to 3,000 high-variance neurons for the interactive ANOVA scatter plot
    total_explained = eta2_domain + eta2_task
    flat_expl = total_explained.ravel()
    sample_n = min(3000, flat_expl.size)
    top_idx = np.argpartition(flat_expl, -sample_n)[-sample_n:]
    scatter_points = []
    for flat_i in top_idx:
        l_i, n_i = divmod(int(flat_i), d_mlp)
        scatter_points.append(
            {
                "layer": l_i,
                "neuron": n_i,
                "eta2_domain": round(float(eta2_domain[l_i, n_i]), 4),
                "eta2_task": round(float(eta2_task[l_i, n_i]), 4),
                "cohen_d_py_hc": round(float(cohen_d_py_vs_hc[l_i, n_i]), 2),
                "class": CLASS_ID_TO_NAME[int(neuron_classes[l_i, n_i])],
            }
        )

    summary = {
        "total_mlp_neurons": total_neurons,
        "global_mean_eta2_domain": round(float(eta2_domain.mean()), 4),
        "global_mean_eta2_task": round(float(eta2_task.mean()), 4),
        "global_mean_eta2_interaction": round(float(eta2_inter.mean()), 4),
        "class_counts": counts_global,
        "class_pct": pct_global,
        "per_layer": per_layer_stats,
        "scatter_sample": scatter_points,
    }

    arrays = {
        "global_mean": grand_mean.astype(np.float32),
        "global_std": global_std.astype(np.float32),
        "eta2_domain": eta2_domain.astype(np.float32),
        "eta2_task": eta2_task.astype(np.float32),
        "eta2_interaction": eta2_inter.astype(np.float32),
        "cohen_d_py_vs_hc": cohen_d_py_vs_hc.astype(np.float32),
        "python_scalpel_score": python_scalpel_score.astype(np.float32),
        "neuron_classes": neuron_classes,
    }
    return summary, arrays


def compute_attention_head_anova(
    attn_acts: np.ndarray,
    domains: list[str],
    tasks: list[str],
) -> dict[str, Any]:
    """Compute 2-Way ANOVA (Domain vs. Task) & Python-vs-Healthcare selectivity on all 448 heads."""
    _, num_layers, num_heads = attn_acts.shape
    x = attn_acts.astype(np.float32)
    dom_arr = np.array(domains)
    task_arr = np.array(tasks)

    grand_mean = x.mean(axis=0)
    ss_total = ((x - grand_mean) ** 2).sum(axis=0) + 1e-12

    ss_domain = np.zeros((num_layers, num_heads), dtype=np.float32)
    dom_means: dict[str, np.ndarray] = {}
    dom_vars: dict[str, np.ndarray] = {}
    for d in DOMAINS:
        m = dom_arr == d
        dom_means[d] = x[m].mean(axis=0)
        dom_vars[d] = x[m].var(axis=0)
        ss_domain += int(m.sum()) * (dom_means[d] - grand_mean) ** 2

    ss_task = np.zeros((num_layers, num_heads), dtype=np.float32)
    for t in TASKS:
        m = task_arr == t
        ss_task += int(m.sum()) * (x[m].mean(axis=0) - grand_mean) ** 2

    eta2_domain = ss_domain / ss_total
    eta2_task = ss_task / ss_total
    pooled_std = np.sqrt(0.5 * (dom_vars["python"] + dom_vars["healthcare"]) + 1e-8)
    cohen_d_py_hc = (dom_means["python"] - dom_means["healthcare"]) / pooled_std

    return {
        "num_layers": num_layers,
        "num_heads": num_heads,
        "eta2_domain": np.round(eta2_domain, 4).tolist(),
        "eta2_task": np.round(eta2_task, 4).tolist(),
        "cohen_d_py_vs_hc": np.round(cohen_d_py_hc, 3).tolist(),
    }


def compute_residual_linear_probes(
    resid_last: np.ndarray,
    domains: list[str],
    tasks: list[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Train 5-fold CV linear probes per layer (0 -> 27) for Domain (3-way) vs. Task (4-way)."""
    num_layers = resid_last.shape[1]
    y_dom = np.array([DOMAINS.index(d) for d in domains])
    y_task = np.array([TASKS.index(t) for t in tasks])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    layer_scores = []
    for l_idx in range(num_layers):
        x_l = StandardScaler().fit_transform(resid_last[:, l_idx, :].astype(np.float32))
        clf_dom = LogisticRegression(max_iter=300, C=0.1)
        clf_task = LogisticRegression(max_iter=300, C=0.1)
        dom_acc = float(cross_val_score(clf_dom, x_l, y_dom, cv=cv, scoring="accuracy").mean())
        task_acc = float(cross_val_score(clf_task, x_l, y_task, cv=cv, scoring="accuracy").mean())
        layer_scores.append(
            {
                "layer": l_idx,
                "domain_probe_acc_pct": round(dom_acc * 100.0, 2),
                "task_probe_acc_pct": round(task_acc * 100.0, 2),
            }
        )
    return layer_scores
