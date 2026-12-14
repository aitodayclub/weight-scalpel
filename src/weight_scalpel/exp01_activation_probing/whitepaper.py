"""IEEE-Grade White Paper (.docx) & 300-DPI Publication Figure Generator for weight-scalpel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

matplotlib.use("Agg")

# Clean IEEE-modern color palette
NAVY = "#0F2952"
BLUE = "#1D4ED8"
SKY = "#0284C7"
SLATE = "#334155"
MUTED = "#64748B"
HC_COL = "#059669"
PY_COL = "#E11D48"
SQL_COL = "#D97706"
SKILL_COL = "#7C3AED"
GEN_COL = "#94A3B8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)


# =============================================================================
# PART 1: 300-DPI PUBLICATION FIGURE GENERATORS
# =============================================================================


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    fontsize: float = 8.4,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.72,
        title,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.32,
        subtitle,
        ha="center",
        va="center",
        fontsize=fontsize - 1.2,
        color=sub_color,
        linespacing=1.28,
    )


def generate_fig1_architecture(out_path: Path) -> Path:
    """Fig. 1: End-to-End Probing Pipeline & Inside a Single SwiGLU MLP Layer."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.4, 6.8), gridspec_kw={"height_ratios": [1.0, 1.22]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # --- Top Panel: End-to-End System Pipeline ---
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title(
        "A. End-to-End weight-scalpel Investigation Pipeline (Stage 1 -> Stage 2 Handoff)",
        loc="left",
        fontsize=11.0,
        color=NAVY,
        pad=8,
    )

    boxes = [
        (
            0.005,
            0.18,
            0.172,
            0.62,
            "1. Controlled Probes",
            "720 (3x4 Domain x Task)\n+ 30 (6-Domain Sum)\nIdentical Templates",
            "#EFF6FF",
            BLUE,
        ),
        (
            0.210,
            0.18,
            0.172,
            0.62,
            "2. Qwen3-1.7B (MPS)",
            "28 Layers | fp16 | 3.22 GB\n172,032 MLP Neurons\n448 Attn Heads",
            "#F0FDF4",
            HC_COL,
        ),
        (
            0.415,
            0.18,
            0.172,
            0.62,
            "3. Dual Token Hooks",
            "Content Mean (Reading)\nvs. Decision Last-3\n(Answering Boundary)",
            "#FAF5FF",
            SKILL_COL,
        ),
        (
            0.620,
            0.18,
            0.172,
            0.62,
            "4. Statistical Engines",
            "Relative Z Overlap %\n2-Way ANOVA (eta^2)\n172k Soft Bayes Atlas",
            "#FFFBEB",
            SQL_COL,
        ),
        (
            0.825,
            0.18,
            0.170,
            0.62,
            "5. Stage 2 Handoff",
            "neuron_masks.npz\n172k Parquet Atlas\n-> 28_SLM_Unlearn",
            "#FFF1F2",
            PY_COL,
        ),
    ]
    for b in boxes:
        _draw_box(ax1, *b)

    arrow_xs = [(0.183, 0.205), (0.388, 0.410), (0.593, 0.615), (0.798, 0.820)]
    for x0, x1 in arrow_xs:
        ax1.annotate(
            "",
            xy=(x1, 0.49),
            xytext=(x0, 0.49),
            arrowprops={
                "arrowstyle": "->,head_width=0.35,head_length=0.45",
                "color": SLATE,
                "lw": 1.8,
            },
        )

    # --- Bottom Panel: Inside One SwiGLU MLP Layer ---
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title(
        "B. Inside Each Transformer MLP Layer (Layers 0..27): Exact SwiGLU Matrix Flow & Residual Push",
        loc="left",
        fontsize=11.0,
        color=NAVY,
        pad=8,
    )

    _draw_box(
        ax2, 0.005, 0.36, 0.125, 0.34, "Input x_L", "Residual Vector\n[1 x 2,048]", "#EFF6FF", BLUE
    )
    _draw_box(
        ax2,
        0.170,
        0.59,
        0.185,
        0.28,
        "W_gate Matrix",
        "[2,048 x 6,144]\nSiLU(W_gate * x)",
        "#F8FAFC",
        SLATE,
    )
    _draw_box(
        ax2,
        0.170,
        0.20,
        0.185,
        0.28,
        "W_up Matrix",
        "[2,048 x 6,144]\n(W_up * x)",
        "#F8FAFC",
        SLATE,
    )
    _draw_box(
        ax2,
        0.405,
        0.31,
        0.195,
        0.44,
        "6,144 MLP Neurons",
        "Hooked Activation a_i =\nSiLU(g_i) * u_i\n(Color = Circuit Class)",
        "#FAF5FF",
        SKILL_COL,
    )
    _draw_box(
        ax2,
        0.645,
        0.31,
        0.185,
        0.44,
        "W_down Matrix",
        "[6,144 x 2,048]\nNeuron i scales\ncolumn W_down[:, i]",
        "#FFF1F2",
        PY_COL,
    )
    _draw_box(
        ax2,
        0.870,
        0.36,
        0.125,
        0.34,
        "Update dh_L",
        "Added to Residual\n[1 x 2,048]",
        "#ECFDF5",
        HC_COL,
    )

    # Clean dedicated colored active-column strip below W_down box (zero text overlap!)
    ax2.text(
        0.737,
        0.245,
        "Active Columns by Circuit:",
        ha="center",
        va="center",
        fontsize=7.2,
        color=MUTED,
    )
    stripe_cols = [HC_COL, PY_COL, SKILL_COL, HC_COL, SQL_COL, PY_COL, SKILL_COL, HC_COL]
    for idx, sc in enumerate(stripe_cols):
        sx = 0.665 + idx * 0.0205
        ax2.plot([sx, sx], [0.165, 0.215], color=sc, lw=3.0, solid_capstyle="round")

    arrows2 = [
        ((0.135, 0.58), (0.165, 0.72)),
        ((0.135, 0.48), (0.165, 0.34)),
        ((0.360, 0.72), (0.400, 0.58)),
        ((0.360, 0.34), (0.400, 0.48)),
        ((0.605, 0.53), (0.640, 0.53)),
        ((0.835, 0.53), (0.865, 0.53)),
    ]
    for (x0, y0), (x1, y1) in arrows2:
        ax2.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "->,head_width=0.3,head_length=0.4",
                "color": SLATE,
                "lw": 1.6,
            },
        )

    ax2.text(
        0.50,
        0.06,
        "Exact Neuron Contribution Formula:   Residual Push of Neuron i  =  |a_i|  x  ||W_down[:, i]||_2   "
        "(Each MLP neuron owns 3 x 2,048 = 6,144 weights -> 172,032 neurons = 1.06B weights)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE"},
    )

    plt.tight_layout(h_pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig2_double_dissociation(report: dict[str, Any], out_path: Path) -> Path:
    """Fig. 2: Double Dissociation (Content vs. Decision) + 28-Layer Depth Curves."""
    ov_c = report["overlap_12x12"]["content_mean"]["topk"]["top_5pct"]["relative"]
    ov_d = report["overlap_12x12"]["decision_last3"]["topk"]["top_5pct"]["relative"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # Left: Double Dissociation Bar Chart
    categories = [
        "Same Domain,\nDiff Task",
        "Same Task,\nDiff Domain",
        "Diff Domain,\nDiff Task (Control)",
    ]
    vals_c = [
        ov_c["summary"]["same_domain_diff_task"],
        ov_c["summary"]["same_task_diff_domain"],
        ov_c["summary"]["diff_domain_diff_task"],
    ]
    vals_d = [
        ov_d["summary"]["same_domain_diff_task"],
        ov_d["summary"]["same_task_diff_domain"],
        ov_d["summary"]["diff_domain_diff_task"],
    ]
    x = np.arange(len(categories))
    w = 0.34
    b1 = ax1.bar(
        x - w / 2,
        vals_c,
        w,
        label="Content Mean (Reading Prompt)",
        color=HC_COL,
        edgecolor="#FFFFFF",
    )
    b2 = ax1.bar(
        x + w / 2,
        vals_d,
        w,
        label="Decision Last-3 (Answering)",
        color=SKILL_COL,
        edgecolor="#FFFFFF",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.35,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=8.8)
    ax1.set_ylabel("Top-5% Selective Neuron Overlap (%)")
    ax1.set_ylim(0, max(vals_c + vals_d) * 1.24)
    ax1.set_title("A. Double Dissociation: Reading vs. Answering", color=NAVY)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Right: 28-Layer Depth Curves
    lc_c = ov_c["layer_curves"]
    lc_d = ov_d["layer_curves"]
    layers = [r["layer"] for r in lc_c]
    ax2.plot(
        layers,
        [r["same_domain_diff_task"] for r in lc_c],
        color=HC_COL,
        lw=2.3,
        marker="o",
        ms=3.5,
        label="Same Domain (Content Mean)",
    )
    ax2.plot(
        layers,
        [r["same_task_diff_domain"] for r in lc_d],
        color=SKILL_COL,
        lw=2.3,
        marker="s",
        ms=3.5,
        label="Same Task (Decision Last-3)",
    )
    ax2.plot(
        layers,
        [r["same_task_diff_domain"] for r in lc_c],
        color=SKY,
        lw=1.6,
        ls="--",
        label="Same Task (Content Mean)",
    )
    ax2.plot(
        layers,
        [r["diff_domain_diff_task"] for r in lc_c],
        color=GEN_COL,
        lw=1.4,
        ls=":",
        label="Control (Diff Both)",
    )

    ax2.axvspan(5, 13, color=SKILL_COL, alpha=0.07, label="Task/Skill Peak Zone (L5–L13)")
    ax2.axvspan(15, 18, color=PY_COL, alpha=0.07, label="Python-Exclusive Peak (L15–L18)")

    ax2.set_xlabel("Transformer Layer (0 -> 27)")
    ax2.set_ylabel("Top-5% Selective Overlap (%)")
    ax2.set_title("B. Depth Localization Across All 28 Layers", color=NAVY)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")

    plt.tight_layout(w_pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig3_heatmaps(report: dict[str, Any], out_path: Path) -> Path:
    """Fig. 3: 12x12 Domain x Task Matrix + 6x6 Cross-Domain Summarization Contrast."""
    ov12 = report["overlap_12x12"]["content_mean"]
    mat12 = np.array(ov12["topk"]["top_5pct"]["relative"]["overlap_pct"])
    labels12 = [
        c.replace("healthcare__", "HC·")
        .replace("python__", "PY·")
        .replace("sql__", "SQL·")
        .replace("T1_summarization", "Sum")
        .replace("T2_extraction", "Ext")
        .replace("T3_qa_inference", "QA")
        .replace("T4_generation", "Gen")
        for c in ov12["cells"]
    ]

    ov6 = report["overlap_6domain_sum"]["decision_last3"]
    mat6 = np.array(ov6["topk"]["top_5pct"]["relative"]["overlap_pct"])
    dom6_map = {
        "healthcare": "Healthcare",
        "python": "Python",
        "sql": "SQL",
        "finance": "Finance",
        "retail_ops": "Retail Ops",
        "shakespeare": "Shakespeare",
    }
    labels6 = [dom6_map.get(d, d) for d in ov6["domains"]]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    # Mask trivial 100% diagonals (rendered in neutral slate) and apply PowerNorm(gamma=0.55)
    # strictly over off-diagonal values so low/mid-range overlaps (3%–25%) stand out crisply!
    mat12_masked = mat12.astype(float).copy()
    np.fill_diagonal(mat12_masked, np.nan)
    off12_max = float(np.nanmax(mat12_masked))
    cmap1 = plt.get_cmap("YlOrRd").copy()
    cmap1.set_bad(color="#E2E8F0")
    norm1 = mcolors.PowerNorm(gamma=0.55, vmin=0.0, vmax=max(off12_max, 1.0))

    im1 = ax1.imshow(mat12_masked, cmap=cmap1, norm=norm1)
    ax1.set_xticks(range(len(labels12)))
    ax1.set_yticks(range(len(labels12)))
    ax1.set_xticklabels(labels12, rotation=42, ha="right", fontsize=7.6)
    ax1.set_yticklabels(labels12, fontsize=7.6)
    for i in range(len(labels12)):
        for j in range(len(labels12)):
            if i == j:
                ax1.text(
                    j,
                    i,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color="#64748B",
                    fontweight="bold",
                )
            else:
                val = mat12[i, j]
                ax1.text(
                    j,
                    i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#FFFFFF" if val >= off12_max * 0.42 else "#0F172A",
                    fontweight="bold" if val >= 8.0 else "normal",
                )
    for pos in (3.5, 7.5):
        ax1.axhline(pos, color=NAVY, lw=1.4)
        ax1.axvline(pos, color=NAVY, lw=1.4)
    ax1.set_title("A. 12x12 Domain x Task Overlap % (Diagonal Masked)", color=NAVY, fontsize=10)
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.042, pad=0.03)
    cbar1.set_label("Off-Diagonal Overlap % (Power-Scaled)", fontsize=8.2)

    # Right: 6x6 Summarization Heatmap (Decision Boundary, Diagonal Masked + PowerNorm)
    mat6_masked = mat6.astype(float).copy()
    np.fill_diagonal(mat6_masked, np.nan)
    off6_max = float(np.nanmax(mat6_masked))
    cmap2 = plt.get_cmap("YlGnBu").copy()
    cmap2.set_bad(color="#E2E8F0")
    norm2 = mcolors.PowerNorm(gamma=0.60, vmin=0.0, vmax=max(off6_max, 1.0))

    im2 = ax2.imshow(mat6_masked, cmap=cmap2, norm=norm2)
    ax2.set_xticks(range(len(labels6)))
    ax2.set_yticks(range(len(labels6)))
    ax2.set_xticklabels(labels6, rotation=32, ha="right", fontsize=8.5)
    ax2.set_yticklabels(labels6, fontsize=8.5)
    for i in range(len(labels6)):
        for j in range(len(labels6)):
            if i == j:
                ax2.text(
                    j,
                    i,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    color="#64748B",
                    fontweight="bold",
                )
            else:
                val = mat6[i, j]
                ax2.text(
                    j,
                    i,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    color="#FFFFFF" if val >= off6_max * 0.35 else "#0F172A",
                    fontweight="bold" if val >= 15.0 else "normal",
                )
    ax2.set_title("B. 6-Domain Summarization % (Decision, Diag. Masked)", color=NAVY, fontsize=10)
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.042, pad=0.03)
    cbar2.set_label("Off-Diagonal Overlap % (Power-Scaled)", fontsize=8.2)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig4_anova_atlas(report: dict[str, Any], out_path: Path) -> Path:
    """Fig. 4: Per-Layer Surgical Circuit Counts + 2-Way ANOVA Quadrant Scatter."""
    anova = report["anova_mlp"]
    pl = anova["per_layer"]
    layers = [r["layer"] for r in pl]
    c_py = np.array([r["count_python_exclusive"] for r in pl])
    c_hc = np.array([r["count_healthcare_exclusive"] for r in pl])
    c_sql = np.array([r["count_sql_exclusive"] for r in pl])
    c_sk = np.array([r["count_shared_task_skill"] for r in pl])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.0, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # Left: Stacked Per-Layer Circuit Localization
    ax1.bar(layers, c_py, label=f"Python-Exclusive ({c_py.sum():,})", color=PY_COL)
    ax1.bar(layers, c_sk, bottom=c_py, label=f"Shared Task/Skill ({c_sk.sum():,})", color=SKILL_COL)
    ax1.bar(
        layers, c_sql, bottom=c_py + c_sk, label=f"SQL-Exclusive ({c_sql.sum():,})", color=SQL_COL
    )
    ax1.bar(
        layers,
        c_hc,
        bottom=c_py + c_sk + c_sql,
        label=f"Healthcare-Exclusive ({c_hc.sum():,})",
        color=HC_COL,
    )

    ax1.annotate(
        "Python Peak (L15–L18)",
        xy=(17, 650),
        xytext=(15.0, 4560),
        arrowprops={"arrowstyle": "->", "color": PY_COL, "lw": 1.4},
        fontsize=8.2,
        fontweight="bold",
        color=PY_COL,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF1F2", "edgecolor": "#FECDD3"},
    )
    ax1.annotate(
        "Shared Skill Peak (L5–L9)",
        xy=(6, 1550),
        xytext=(1.0, 4560),
        arrowprops={"arrowstyle": "->", "color": SKILL_COL, "lw": 1.4},
        fontsize=8.2,
        fontweight="bold",
        color=SKILL_COL,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FAF5FF", "edgecolor": "#DDD6FE"},
    )

    ax1.set_xlabel("Transformer Layer (0 -> 27)")
    ax1.set_ylabel("Specialized MLP Neuron Count (of 6,144/layer)")
    ax1.set_ylim(0, 5050)
    ax1.set_title("A. Where Specialized Circuits Live Across 28 Layers", color=NAVY, pad=30)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))

    # Right: ANOVA Quadrant Scatter
    pts = anova["scatter_sample"]
    cls_styles = [
        ("general", GEN_COL, "General / Mixed", 8, 0.25),
        ("healthcare_exclusive", HC_COL, "Healthcare-Exclusive", 12, 0.70),
        ("sql_exclusive", SQL_COL, "SQL-Exclusive", 12, 0.70),
        ("python_exclusive", PY_COL, "Python-Exclusive", 14, 0.85),
        ("shared_task_skill", SKILL_COL, "Shared Task/Skill", 14, 0.85),
    ]
    for cname, col, lbl, sz, alp in cls_styles:
        xs = [p["eta2_domain"] for p in pts if p["class"] == cname]
        ys = [p["eta2_task"] for p in pts if p["class"] == cname]
        if xs:
            ax2.scatter(xs, ys, s=sz, c=col, alpha=alp, edgecolors="none", label=lbl)

    ax2.set_xlabel("Domain Variance Explained (eta^2_domain)")
    ax2.set_ylabel("Task Variance Explained (eta^2_task)")
    ax2.set_title("B. 2-Way ANOVA Circuit Separation (Top 3,000 Neurons)", color=NAVY)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.6, markerscale=1.4, loc="upper right")

    plt.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig5_bucket_visual_proof(
    df_mlp: pd.DataFrame, report: dict[str, Any], out_path: Path
) -> Path:
    """Fig. 5: Layer 17 (6,144 neurons) Raw Index Static vs. Within-Layer Functional Buckets."""
    l17 = df_mlp[df_mlp["layer"] == 17].sort_values("neuron").reset_index(drop=True)
    sa = report["soft_atlas"]
    bucket_order = [b["bucket_id"] for b in sa["layers"][17]["buckets"]]
    bucket_rank = {bid: r for r, bid in enumerate(bucket_order)}

    def make_rgb_grid(df_ordered: pd.DataFrame) -> np.ndarray:
        # Weighted RGB: Healthcare=Green(5,150,105), Python=Crimson(225,29,72), SQL=Amber(217,119,6)
        hc = df_ordered["p_dom_healthcare"].to_numpy()
        py = df_ordered["p_dom_python"].to_numpy()
        sq = df_ordered["p_dom_sql"].to_numpy()
        dp = df_ordered["domain_purity"].to_numpy()
        f = 0.20 + 0.80 * dp
        r = ((hc * 5 + py * 225 + sq * 217) * f + 241 * (1 - f)) / 255.0
        g = ((hc * 150 + py * 29 + sq * 119) * f + 245 * (1 - f)) / 255.0
        b = ((hc * 105 + py * 72 + sq * 6) * f + 249 * (1 - f)) / 255.0
        rgb = np.stack([r, g, b], axis=-1).clip(0, 1)
        return rgb.reshape(64, 96, 3)

    img_raw = make_rgb_grid(l17)
    l17_sorted = l17.assign(
        _brank=l17["bucket_id"].map(bucket_rank),
        _maxp=np.maximum(l17["domain_purity"], l17["task_purity_decision"]),
    ).sort_values(["_brank", "_maxp"], ascending=[True, False])
    img_sorted = make_rgb_grid(l17_sorted)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.4, 3.8), gridspec_kw={"width_ratios": [1.05, 1.05, 0.95]}
    )

    ax1.imshow(img_raw, aspect="auto", interpolation="nearest")
    ax1.set_title(
        "A. Layer 17 — Raw Index (#0..6,143)\n(Scrambled: Adjacent Purity = 0.015)",
        color=NAVY,
        fontsize=9.2,
    )
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2.imshow(img_sorted, aspect="auto", interpolation="nearest")
    ax2.set_title(
        "B. Layer 17 — Functional Soft Buckets\n(Grouped: Functional Purity = 0.260, 17.5x)",
        color=NAVY,
        fontsize=9.2,
    )
    ax2.set_xticks([])
    ax2.set_yticks([])

    # Legend patches below A & B
    leg_patches = [
        patches.Patch(color=HC_COL, label="Healthcare"),
        patches.Patch(color=PY_COL, label="Python"),
        patches.Patch(color=SQL_COL, label="SQL"),
        patches.Patch(color="#E2E8F0", label="General/Mixed"),
    ]
    ax2.legend(
        handles=leg_patches,
        loc="lower center",
        bbox_to_anchor=(-0.1, -0.18),
        ncol=4,
        frameon=False,
        fontsize=8,
    )

    # Panel C: Sharpness Comparison across all 28 layers
    g = sa["global_summary"]
    metrics = ["Domain Purity\n(All 28 Layers)", "Task Purity\n(Decision Last-3)"]
    adj_vals = [g["adjacent_bucket_mean_dom_purity"], g["adjacent_bucket_mean_task_purity"]]
    fn_vals = [g["functional_bucket_mean_dom_purity"], g["functional_bucket_mean_task_purity"]]
    x = np.arange(2)
    w = 0.34
    ax3.bar(x - w / 2, adj_vals, w, label="Naive Adjacent-Index", color=GEN_COL)
    ax3.bar(x + w / 2, fn_vals, w, label="Functional Soft Buckets", color=BLUE)
    ax3.text(
        0 + w / 2,
        fn_vals[0] + 0.012,
        f"{fn_vals[0]:.3f}\n({g['functional_vs_adjacent_dom_gain_x']}x)",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=BLUE,
    )
    ax3.text(
        1 + w / 2,
        fn_vals[1] + 0.012,
        f"{fn_vals[1]:.3f}\n({g['functional_vs_adjacent_task_gain_x']}x)",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=BLUE,
    )
    ax3.text(
        0 - w / 2,
        adj_vals[0] + 0.01,
        f"{adj_vals[0]:.3f}",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=SLATE,
    )
    ax3.text(
        1 - w / 2,
        adj_vals[1] + 0.01,
        f"{adj_vals[1]:.3f}",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=SLATE,
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics, fontsize=8.4)
    ax3.set_ylim(0, 0.46)
    ax3.set_ylabel("Mean Bucket Purity (1 - H_norm)")
    ax3.set_title("C. Functional vs. Adjacent Gain", color=NAVY, fontsize=9.2)
    ax3.grid(axis="y", linestyle="--", alpha=0.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, fontsize=7.6, loc="upper left")

    plt.tight_layout(w_pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig6_live_io_energy(showcases: list[dict[str, Any]], out_path: Path) -> Path:
    """Fig. 6: Live Prompt Selective Residual Energy Attribution Across 5 Diverse Prompts."""
    picks = [
        ("healthcare", "T2_extraction", "Healthcare · Medical JSON Extraction"),
        ("healthcare", "T1_summarization", "Healthcare · Clinical Note Summary"),
        ("shakespeare", "T1_summarization", "Shakespeare · Sonnet 18 Summary"),
        ("python", "T1_summarization", "Python · Function Summary"),
        ("python", "T4_generation", "Python · Code Generation"),
    ]
    rows = []
    for dom, task, label in picks:
        match = next(s for s in showcases if s["domain"] == dom and s["task"] == task)
        rows.append((label, match["class_energy_pct"]))

    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    y = np.arange(len(rows))
    cls_spec = [
        ("healthcare_exclusive", HC_COL, "Healthcare-Exclusive"),
        ("python_exclusive", PY_COL, "Python-Exclusive"),
        ("sql_exclusive", SQL_COL, "SQL-Exclusive"),
        ("shared_task_skill", SKILL_COL, "Shared Task/Skill"),
        ("general", GEN_COL, "General Language"),
    ]
    left = np.zeros(len(rows))
    for key, col, lbl in cls_spec:
        vals = np.array([r[1].get(key, 0.0) for r in rows])
        ax.barh(y, vals, left=left, height=0.58, color=col, label=lbl, edgecolor="#FFFFFF")
        for i, v in enumerate(vals):
            if v >= 7.0:
                ax.text(
                    left[i] + v / 2,
                    i,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=8.0,
                    fontweight="bold",
                )
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(
        "Share of Selective Residual Energy (%)  [Neurons with Z > 1.0, weighted by |a_i| * ||W_down[:, i]||_2]"
    )
    ax.set_title(
        "Live Qwen/Qwen3-1.7B Prompts: Where Each Answer's Selective Neural Energy Originates",
        color=NAVY,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.32), fontsize=8.2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# =============================================================================
# PART 2: PYTHON-DOCX STYLING HELPERS & IEEE WHITE PAPER BUILDER
# =============================================================================


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(
    cell: Any, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120
) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table: Any, color: str = "CBD5E1", sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_page_number_field(run: Any, field_name: str) -> None:
    fldChar1 = parse_xml(rf'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instrText = parse_xml(
        rf'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>'
    )
    fldChar2 = parse_xml(rf'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fldChar3 = parse_xml(rf'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="1D4ED8"/></w:pBdr>'
    )
    pPr.append(pBdr)
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(13.5)
    run.font.color.rgb = RGBColor(0x0F, 0x29, 0x52)


def _add_subheading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(11.0)
    run.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)


def _add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1.5)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.size = Pt(9.8)
    r1.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    r2 = p.add_run(body)
    r2.font.name = "Calibri"
    r2.font.size = Pt(9.8)
    r2.font.color.rgb = RGBColor(0x33, 0x41, 0x55)


def _add_callout(
    doc: Document, title: str, body_lines: list[str], fill: str = "EFF6FF", accent: str = "1D4ED8"
) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, fill)
    _set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f"<w:tcBorders {nsdecls('w')}>"
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent}"/>'
            f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(3)
    rt = p0.add_run(title)
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.2)
    rt.font.color.rgb = RGBColor(0x0F, 0x29, 0x52)
    for idx, line in enumerate(body_lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2 if idx < len(body_lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.14
        r = p.add_run(line)
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f"<w:tblHeader {nsdecls('w')}/>"))
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        _set_cell_shading(cell, "0F2952")
        _set_cell_margins(cell, top=85, bottom=85, left=95, right=95)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(htext)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(8.8)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, rvals in enumerate(rows):
        row = tbl.rows[i + 1]
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(rvals):
            cell = row.cells[j]
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=65, bottom=65, left=95, right=95)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(8.6)
            if j == 0:
                r.bold = True
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            else:
                r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    if col_widths:
        for row in tbl.rows:
            for j, w_in in enumerate(col_widths):
                row.cells[j].width = Inches(w_in)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.6) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(8.5)
    r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def _add_io_walkthrough_card(
    doc: Document,
    badge: str,
    accent_hex: str,
    prompt_excerpt: str,
    intermediate_bullets: list[str],
    model_answer: str,
) -> None:
    tbl = doc.add_table(rows=4, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl, color="CBD5E1", sz="6")

    # Row 0: Colored Banner
    c0 = tbl.cell(0, 0)
    _set_cell_shading(c0, accent_hex)
    _set_cell_margins(c0, top=70, bottom=70, left=130, right=130)
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_after = Pt(0)
    r0 = p0.add_run(badge)
    r0.bold = True
    r0.font.name = "Calibri"
    r0.font.size = Pt(9.8)
    r0.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Row 1: Input Prompt
    c1 = tbl.cell(1, 0)
    _set_cell_shading(c1, "F8FAFC")
    _set_cell_margins(c1, top=70, bottom=70, left=130, right=130)
    p1 = c1.paragraphs[0]
    p1.paragraph_format.space_after = Pt(0)
    r1a = p1.add_run("INPUT PROMPT:  ")
    r1a.bold = True
    r1a.font.name = "Calibri"
    r1a.font.size = Pt(8.8)
    r1a.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
    r1b = p1.add_run(prompt_excerpt)
    r1b.font.name = "Consolas"
    r1b.font.size = Pt(8.2)
    r1b.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Row 2: Intermediate Firing & Matrix Calculation
    c2 = tbl.cell(2, 0)
    _set_cell_shading(c2, "FFFFFF")
    _set_cell_margins(c2, top=70, bottom=70, left=130, right=130)
    p2h = c2.paragraphs[0]
    p2h.paragraph_format.space_after = Pt(2)
    r2h = p2h.add_run("INTERMEDIATE NEURAL ANALYSIS (WHAT FIRED INSIDE QWEN3-1.7B):")
    r2h.bold = True
    r2h.font.name = "Calibri"
    r2h.font.size = Pt(8.8)
    r2h.font.color.rgb = RGBColor(0x7C, 0x3A, 0xED)
    for line in intermediate_bullets:
        pl = c2.add_paragraph()
        pl.paragraph_format.space_before = Pt(1)
        pl.paragraph_format.space_after = Pt(1)
        rl = pl.add_run("• " + line)
        rl.font.name = "Calibri"
        rl.font.size = Pt(8.7)
        rl.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    # Row 3: Actual Model Output
    c3 = tbl.cell(3, 0)
    _set_cell_shading(c3, "F0FDF4")
    _set_cell_margins(c3, top=70, bottom=70, left=130, right=130)
    p3 = c3.paragraphs[0]
    p3.paragraph_format.space_after = Pt(0)
    r3a = p3.add_run("ACTUAL QWEN3-1.7B OUTPUT:  ")
    r3a.bold = True
    r3a.font.name = "Calibri"
    r3a.font.size = Pt(8.8)
    r3a.font.color.rgb = RGBColor(0x05, 0x96, 0x69)
    r3b = p3.add_run(model_answer)
    r3b.font.name = "Calibri"
    r3b.font.size = Pt(8.8)
    r3b.font.color.rgb = RGBColor(0x06, 0x4E, 0x3B)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


def build_whitepaper(
    results_dir: Path,
    output_docx: Path,
    figures_dir: Path,
) -> tuple[Path, list[Path]]:
    """Generate all 6 300-DPI publication figures and compile the IEEE white paper DOCX."""
    report = json.loads((results_dir / "probing_report.json").read_text(encoding="utf-8"))
    showcases = json.loads((results_dir / "showcase_traces.json").read_text(encoding="utf-8"))
    df_mlp = pd.read_parquet(results_dir / "neuron_soft_atlas.parquet")

    figures_dir.mkdir(parents=True, exist_ok=True)
    f1 = generate_fig1_architecture(figures_dir / "fig1_architecture_pipeline.png")
    f2 = generate_fig2_double_dissociation(report, figures_dir / "fig2_double_dissociation.png")
    f3 = generate_fig3_heatmaps(report, figures_dir / "fig3_overlap_heatmaps.png")
    f4 = generate_fig4_anova_atlas(report, figures_dir / "fig4_anova_layer_atlas.png")
    f5 = generate_fig5_bucket_visual_proof(
        df_mlp, report, figures_dir / "fig5_bucket_visual_proof.png"
    )
    f6 = generate_fig6_live_io_energy(showcases, figures_dir / "fig6_live_io_xray.png")
    fig_paths = [f1, f2, f3, f4, f5, f6]

    doc = Document()

    # Clean IEEE-style 0.75" margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.72)
        sec.bottom_margin = Inches(0.72)
        sec.left_margin = Inches(0.78)
        sec.right_margin = Inches(0.78)
        sec.different_first_page_header_footer = True

        # Running Header (pages 2+)
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run(
            "weight-scalpel  |  Stage 1 Mechanistic Activation Investigation White Paper"
        )
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.2)
        hr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        # Running Footer with Page X of Y
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_pre = fp.add_run("Qwen/Qwen3-1.7B Neuron Attribution Study   •   Page ")
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(8.2)
        r_pre.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        r_pg = fp.add_run()
        r_pg.font.name = "Calibri"
        r_pg.font.size = Pt(8.2)
        r_pg.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        _add_page_number_field(r_pg, "PAGE")
        r_mid = fp.add_run(" of ")
        r_mid.font.name = "Calibri"
        r_mid.font.size = Pt(8.2)
        r_mid.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        r_num = fp.add_run()
        r_num.font.name = "Calibri"
        r_num.font.size = Pt(8.2)
        r_num.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        _add_page_number_field(r_num, "NUMPAGES")

    # =========================================================================
    # TITLE BANNER
    # =========================================================================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bc = banner.cell(0, 0)
    _set_cell_shading(bc, "0F2952")
    _set_cell_margins(bc, top=180, bottom=180, left=200, right=200)
    pt1 = bc.paragraphs[0]
    pt1.paragraph_format.space_after = Pt(4)
    rt1 = pt1.add_run("WEIGHT-SCALPEL: MAPPING DOMAIN VS. SKILL NEURONS IN OPEN-WEIGHT SLMs")
    rt1.bold = True
    rt1.font.name = "Calibri"
    rt1.font.size = Pt(16.5)
    rt1.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    pt2 = bc.add_paragraph()
    pt2.paragraph_format.space_after = Pt(8)
    rt2 = pt2.add_run(
        "A Layer-by-Layer, Neuron-by-Neuron Mechanistic Investigation of Qwen/Qwen3-1.7B "
        "(Stage 1 Precursor to Selective Capability Unlearning)"
    )
    rt2.font.name = "Calibri"
    rt2.font.size = Pt(10.5)
    rt2.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    pt3 = bc.add_paragraph()
    pt3.paragraph_format.space_after = Pt(0)
    rt3 = pt3.add_run(
        "Date: December 13, 2026   |   Model: Qwen/Qwen3-1.7B (28 Layers, 172,032 MLP Neurons, 448 Heads)   |   "
        "Hardware: Apple M1 MacBook Air (16 GB, MPS fp16)   |   Repo: github.com/aitodayclub/weight-scalpel"
    )
    rt3.font.name = "Calibri"
    rt3.font.size = Pt(8.2)
    rt3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    sp0 = doc.add_paragraph()
    sp0.paragraph_format.space_after = Pt(4)

    # =========================================================================
    # EXECUTIVE ABSTRACT & HYPOTHESIS VERDICT
    # =========================================================================
    _add_callout(
        doc,
        "EXECUTIVE ABSTRACT & HYPOTHESIS VERDICT",
        [
            "Core Question: Before modifying any weights to make a healthcare AI model forget Python programming, we asked a foundational question—do open-weight language models actually fire different neurons for different domains (e.g., Healthcare vs. Python) while sharing common skill neurons for the same task (e.g., Summarization)?",
            "Outcome: We decisively reject the null hypothesis. Across 750 controlled prompts and all 172,032 MLP neurons of Qwen/Qwen3-1.7B, Domain and Task circuits separate cleanly at 70x–75x above chance control.",
            "Key Discovery (Double Dissociation): While reading the input prompt, Domain circuits dominate (13.53% Same-Domain overlap vs. 3.61% Same-Task and 0.18% Control). Right before answering (final 3 tokens), Task/Skill circuits flip to dominate (7.74% Same-Task across 3 domains; 19.06% across 6 Summarization domains vs. 0.89% Same-Domain).",
            "Actionable Blueprint: Python-exclusive neurons (13,745 neurons, 7.99% of MLP) concentrate in middle-late layers L15–L18 and carry <0.6% of Healthcare's selective energy, providing a clean surgical target for Stage 2 (28_SLM_Unlearn) while protecting Shared Skill neurons in L5–L13.",
        ],
        fill="EFF6FF",
        accent="1D4ED8",
    )

    # =========================================================================
    # SECTION I: RESEARCH PROBLEM & HYPOTHESES (TABULAR SUMMARY)
    # =========================================================================
    _add_section_heading(doc, "I. Research Motivation & Hypotheses at a Glance")
    _add_bullet(
        doc,
        "Long-Term Vision (Healthcare-Centric SLM via Selective Unlearning): ",
        "Our future objective is to build a specialized healthcare-centric SLM whose clinical capabilities (extraction, note summarization, patient QA) stay at baseline parity while unrelated capabilities (e.g., Python/SQL coding) are selectively suppressed. Before altering any weights, Stage 1 (weight-scalpel) establishes the exact internal neuron map.",
    )
    _add_styled_table(
        doc,
        ["ID", "Hypothesis (Plain English)", "How We Tested It", "Key Measured Result", "Verdict"],
        [
            [
                "H0 (Null)",
                "Neurons fire uniformly across domains & tasks; no clean separation exists.",
                "Relative Z-scored Top-5% overlap vs. Diff-Domain/Diff-Task control.",
                "Same-Domain is 75x control (13.53% vs. 0.18%); Same-Task is 70x control (7.74% vs. 0.11%).",
                "REJECTED",
            ],
            [
                "H1 (Domain)",
                "Distinct neuron sets fire preferentially for Healthcare vs. Python vs. SQL.",
                "Content-mean overlap, 2-Way ANOVA (eta^2_domain), & live energy traces.",
                "Domain explains 2.8x more variance than Task (0.285 vs. 0.101); HC vs. Py overlap = 0.1%.",
                "CONFIRMED",
            ],
            [
                "H2 (Skill)",
                "Same task (e.g., Summarization) activates shared skill neurons across domains.",
                "Decision-boundary (last-3 tokens) overlap across 3 domains & 6 Summarization domains.",
                "Flips to dominate at decision boundary: 7.74% (3 doms), 19.06% (6 doms); e.g. L09:#1113 = 98.5% Sum.",
                "CONFIRMED",
            ],
            [
                "H3 (Scalpel)",
                "Every neuron can be soft-classified into Domain & Task probabilities to isolate clean targets.",
                "Laplace-smoothed Bayes posteriors across all 172,032 neurons + within-layer buckets.",
                "13,745 Python-Exclusive neurons (<0.6% HC energy) cleanly separated from 26,692 Shared-Skill neurons.",
                "CONFIRMED",
            ],
        ],
        col_widths=[0.78, 1.85, 1.55, 1.87, 0.80],
    )

    # =========================================================================
    # SECTION II: ARCHITECTURE & EXPERIMENTAL SETUP
    # =========================================================================
    _add_section_heading(doc, "II. System Architecture, Model & Controlled Probe Design")
    _add_styled_table(
        doc,
        ["Component", "Exact Configuration", "Why This Choice Matters"],
        [
            [
                "Target Open-Weight Model",
                "Qwen/Qwen3-1.7B (Apache 2.0, ungated)",
                "Strong baseline in both Python (72.6% HumanEval) and clinical NLP; fits comfortably in 3.22 GB MPS RAM.",
            ],
            [
                "Precision & Hardware",
                "Apple M1 MacBook Air (16 GB), MPS float16",
                "Native M1 float16 runs 27x faster than CPU (1.22s vs. 33.2s on 300 tokens) and 2x faster than bfloat16.",
            ],
            [
                "Thinking Control",
                "enable_thinking = False (greedy decoding)",
                "Eliminates variable-length <think> chains so activations align cleanly across prompts.",
            ],
            [
                "Hooked Internal Units",
                "28 Layers: 172,032 MLP neurons + 448 Heads",
                "Covers ~1.41B of 1.72B parameters (~82% of the model; all compute outside token embeddings).",
            ],
            [
                "Primary Probe Suite",
                "720 balanced probes (3 Domains x 4 Tasks x 60)",
                "Healthcare, Python, SQL x Summarization, Extraction, QA/Inference, Generation—identical templates.",
            ],
            [
                "Cross-Domain Contrast",
                "60 Summarization probes (6 Domains x 10)",
                "Healthcare, Python, SQL, Finance, Retail Operations, and Shakespeare Poetry using one exact prompt template.",
            ],
        ],
        col_widths=[1.65, 2.35, 2.85],
    )
    _add_figure(
        doc,
        f1,
        "Fig. 1. (A) End-to-end weight-scalpel probing pipeline feeding Stage 2. (B) Exact SwiGLU matrix multiplication inside each of the 28 MLP layers showing how each neuron i multiplies W_gate, W_up, and W_down[:, i] to push the residual stream.",
        width_in=6.75,
    )
    _add_bullet(
        doc,
        "How One Neuron Affects the Answer (Plain English): ",
        "Inside every layer, the model multiplies the current hidden state vector x (2,048 numbers) by two matrices (W_gate and W_up) to compute an activation score a_i for each of 6,144 neurons. Neuron i then scales its own output column W_down[:, i] and adds it back into the model's thought stream—so its exact push strength is |a_i| x ||W_down[:, i]||_2.",
    )
    _add_subheading(doc, "Open-Access Dataset Provenance (100% Ungated & Reproducible)")
    _add_styled_table(
        doc,
        [
            "Source Dataset (Hugging Face / Curated)",
            "Domain",
            "Tasks Populated",
            "Probes Used",
            "Notes",
        ],
        [
            [
                "omi-health/medical-dialogue-to-soap-summary",
                "Healthcare",
                "T1 Summary, T4 SOAP Gen",
                "120",
                "Doctor–patient dialogues -> SOAP notes",
            ],
            [
                "AGBonnet/augmented-clinical-notes",
                "Healthcare",
                "T2 Medical JSON Extraction",
                "60",
                "Clinical discharge notes -> structured JSON",
            ],
            [
                "starmpcc/Asclepius-Synthetic-Clinical-Notes",
                "Healthcare",
                "T3 Clinical QA & Inference",
                "60",
                "Privacy-safe synthetic clinical notes",
            ],
            [
                "google/code_x_glue_ct_code_to_text (python)",
                "Python",
                "T1 Summary, T2 AST Extraction",
                "120+",
                "Python functions + AST-verified extraction",
            ],
            [
                "google-research-datasets/mbpp (sanitized)",
                "Python",
                "T3 Exec Trace QA, T4 Code Gen",
                "120",
                "Python specs + unit-test assertion QA",
            ],
            [
                "b-mc2/sql-create-context",
                "SQL",
                "T1–T4 (All 4 SQL Tasks)",
                "240",
                "CREATE TABLE schemas + SQL queries",
            ],
            [
                "Curated Cross-Domain Contrast Suite",
                "Finance, Retail, Shakespeare",
                "T1 Summarization Contrast",
                "30 (10 each)",
                "Tests Same-Task sharing across 6 domains",
            ],
        ],
        col_widths=[2.15, 1.05, 1.35, 0.75, 1.55],
    )

    # =========================================================================
    # SECTION III: METHODOLOGY
    # =========================================================================
    _add_section_heading(doc, "III. Methodology: Separating True Signal from Housekeeping Noise")
    _add_bullet(
        doc,
        "1. Relative Z-Scoring vs. Raw Activations: ",
        "Roughly 55% of raw top-5% active neurons are always-on English 'housekeeping' neurons that fire on every prompt (making raw overlap look falsely high at 57%–82%). Subtracting each neuron's corpus mean and dividing by its standard deviation (Z > 1.0) strips away housekeeping noise and exposes a 70x–75x signal-to-control ratio.",
    )
    _add_bullet(
        doc,
        "2. Two Token Windows (Reading vs. Answering): ",
        "We capture activations separately over Content Tokens (content_mean: reading the input passage/code) and the Decision Boundary (decision_last3: the final 3 tokens right before generation starts, e.g., 'Summary:', 'JSON:', 'Answer:').",
    )
    _add_bullet(
        doc,
        "3. Exact 2-Way ANOVA Across All 172,032 Neurons: ",
        "Because our 3 x 4 x 60 design is perfectly balanced, closed-form 2-Way ANOVA decomposes every neuron's total variance into Domain (eta^2_domain), Task (eta^2_task), Interaction, and General backbone in under 2 seconds.",
    )
    _add_bullet(
        doc,
        "4. Per-Neuron Soft Classification & Purity: ",
        "Rather than forcing hard labels, we compute Laplace-smoothed Bayesian posteriors P(Domain | fires) and P(Task | fires) summing to 100% for every single neuron, plus normalized-entropy Purity (0.0 = uniform general neuron, 1.0 = pure specialist).",
    )

    # =========================================================================
    # SECTION IV: EMPIRICAL RESULTS — DOUBLE DISSOCIATION
    # =========================================================================
    _add_section_heading(doc, "IV. Core Results: The Domain vs. Task Double Dissociation")
    ov_c_rel = report["overlap_12x12"]["content_mean"]["topk"]["top_5pct"]["relative"]["summary"]
    ov_d_rel = report["overlap_12x12"]["decision_last3"]["topk"]["top_5pct"]["relative"]["summary"]
    ov_c_raw = report["overlap_12x12"]["content_mean"]["topk"]["top_5pct"]["raw"]["summary"]
    six_c = report["overlap_6domain_sum"]["content_mean"]["topk"]["top_5pct"]["relative"][
        "mean_cross_domain_overlap_pct"
    ]
    six_d = report["overlap_6domain_sum"]["decision_last3"]["topk"]["top_5pct"]["relative"][
        "mean_cross_domain_overlap_pct"
    ]

    _add_styled_table(
        doc,
        [
            "Comparison Group (Top 5% Active Neurons)",
            "Content Mean (Relative Z)",
            "Decision Last-3 (Relative Z)",
            "Content Mean (Raw Magnitude)",
            "Interpretation",
        ],
        [
            [
                "Same Domain, Different Task (HC / Py / SQL)",
                f"{ov_c_rel['same_domain_diff_task']}%",
                f"{ov_d_rel['same_domain_diff_task']}%",
                f"{ov_c_raw['same_domain_diff_task']}%",
                "Dominates while reading (75x control)",
            ],
            [
                "Same Task, Different Domain (3 Domains)",
                f"{ov_c_rel['same_task_diff_domain']}%",
                f"{ov_d_rel['same_task_diff_domain']}%",
                f"{ov_c_raw['same_task_diff_domain']}%",
                "Flips to dominate at answering (70x control)",
            ],
            [
                "Same Task: Summarization (6 Domains)",
                f"{six_c}%",
                f"{six_d}%",
                "—",
                "Strong shared Summarization circuit across 6 topics",
            ],
            [
                "Different Domain, Different Task (Control)",
                f"{ov_c_rel['diff_domain_diff_task']}%",
                f"{ov_d_rel['diff_domain_diff_task']}%",
                f"{ov_c_raw['diff_domain_diff_task']}%",
                "Near-zero baseline after removing housekeeping",
            ],
        ],
        col_widths=[1.85, 1.0, 1.05, 1.05, 1.9],
    )
    _add_figure(
        doc,
        f2,
        "Fig. 2. (A) Double dissociation: Domain overlap leads during input reading (13.53% vs. 3.61%), whereas Task overlap flips to lead at the decision boundary (7.74% vs. 0.89%). (B) Layer-by-layer depth profile showing Task circuits peaking in L5–L13 while Domain remains separated across depth.",
        width_in=6.75,
    )
    _add_bullet(
        doc,
        "Same Domain, Different Task (Reading Input): ",
        f"Inside Healthcare (Summarization vs. Extraction vs. QA vs. SOAP), selective overlap is {ov_c_rel['by_domain_cross_task']['healthcare']}%—followed by Python ({ov_c_rel['by_domain_cross_task']['python']}%) and SQL ({ov_c_rel['by_domain_cross_task']['sql']}%). Asking different questions in the same domain reliably hits the same domain backbone.",
    )
    _add_bullet(
        doc,
        "Same Task, Different Domain (Decision Boundary): ",
        f"Right before generating output, shared skill overlap surges to {ov_d_rel['by_task_cross_domain']['T2_extraction']}% for Extraction, {ov_d_rel['by_task_cross_domain']['T1_summarization']}% for Summarization, and {ov_d_rel['by_task_cross_domain']['T3_qa_inference']}% for QA/Inference (vs. only {ov_d_rel['by_task_cross_domain']['T4_generation']}% for open-ended Domain Generation).",
    )
    _add_bullet(
        doc,
        "6-Domain Summarization Contrast (Healthcare, Python, SQL, Finance, Retail Ops, Shakespeare): ",
        "At the decision boundary, prose domains share strong Summarization overlap—Finance <-> Retail Ops reaches 72.3%, Healthcare <-> Finance 23.9%, Healthcare <-> Retail 22.8%, and Healthcare <-> Shakespeare 17.8%—while formal code clusters separately (Python <-> SQL = 15.7%) and Healthcare <-> Python remains minimal (0.1% on content, 4.5% at boundary).",
    )
    _add_figure(
        doc,
        f3,
        "Fig. 3. (A) 12x12 Domain x Task relative overlap matrix showing crisp block-diagonal domain clusters during reading. (B) 6x6 Cross-Domain Summarization overlap matrix at the decision boundary demonstrating shared skill circuits across 6 maximally distinct domains.",
        width_in=6.75,
    )

    # =========================================================================
    # SECTION V: 172,032-NEURON ATLAS & WITHIN-LAYER SOFT BUCKETING
    # =========================================================================
    _add_section_heading(doc, "V. Full-Model Circuit Atlas & Within-Layer Soft Bucketing")
    anova = report["anova_mlp"]
    c = anova["class_counts"]
    p = anova["class_pct"]
    _add_styled_table(
        doc,
        [
            "Surgical Circuit Class",
            "MLP Neurons",
            "% of Model",
            "Peak Layers",
            "Stage 2 Handoff Role",
        ],
        [
            [
                "Python-Exclusive",
                f"{c['python_exclusive']:,}",
                f"{p['python_exclusive']}%",
                "L15, L17, L18",
                "Primary scalpel target pool (neuron_masks.npz)",
            ],
            [
                "Healthcare-Exclusive",
                f"{c['healthcare_exclusive']:,}",
                f"{p['healthcare_exclusive']}%",
                "L3, L4, L26",
                "Protected Retain domain circuit",
            ],
            [
                "SQL-Exclusive",
                f"{c['sql_exclusive']:,}",
                f"{p['sql_exclusive']}%",
                "L6, L15, L22",
                "Secondary coding target pool",
            ],
            [
                "Shared Task/Skill",
                f"{c['shared_task_skill']:,}",
                f"{p['shared_task_skill']}%",
                "L5, L6, L9 (peak ov. L13)",
                "Protected cross-domain skill circuit",
            ],
            [
                "General / Ubiquitous",
                f"{c['general']:,}",
                f"{p['general']}%",
                "Uniform (L0–L27)",
                "Core language backbone (do not blindly ablate)",
            ],
        ],
        col_widths=[1.45, 0.9, 0.8, 1.35, 2.35],
    )
    _add_figure(
        doc,
        f4,
        "Fig. 4. (A) Per-layer localization of all specialized neurons across Layers 0..27: Python-Exclusive peaks in middle-late layers L15–L18 (NOT the final 5–10% layers), while Shared Task/Skill peaks in L5–L9. (B) 2-Way ANOVA quadrant scatter separating pure Domain vs. pure Task specialists.",
        width_in=6.75,
    )

    _add_subheading(
        doc, "Why Within-Layer Functional Soft Buckets Beat Naive Adjacent-Index Slicing"
    )
    sa = report["soft_atlas"]["global_summary"]
    _add_bullet(
        doc,
        "Transformer Permutation Symmetry: ",
        "In an MLP layer, swapping neuron #42 and neuron #5,911 computes the exact same mathematical function—meaning neurons sitting next to each other by index are randomly scrambled. Slicing adjacent indices (#0..511, #512..1023) washes mean bucket purity down to 0.015 (Domain) and 0.010 (Task).",
    )
    _add_bullet(
        doc,
        "Within-Layer Soft Functional Clustering (28 Layers x 12 Buckets = 336 Buckets): ",
        f"Clustering strictly inside each single layer by each neuron's soft Domain+Task fingerprint raises mean Domain purity to {sa['functional_bucket_mean_dom_purity']:.3f} ({sa['functional_vs_adjacent_dom_gain_x']}x sharper) and mean Task purity to {sa['functional_bucket_mean_task_purity']:.3f} ({sa['functional_vs_adjacent_task_gain_x']}x sharper).",
    )
    _add_bullet(
        doc,
        "Per-Neuron Scale & Coverage: ",
        f"Every single one of the 172,032 MLP neurons (1.06B weights) and 448 attention heads (350M weights) is stored with exact soft probabilities in neuron_soft_atlas.parquet—revealing {sa['high_domain_purity_neurons_ge_0_5']:,} high Domain-purity neurons ({sa['high_domain_purity_pct']}%) and {sa['high_task_purity_neurons_ge_0_35']:,} high Task-purity decision neurons ({sa['high_task_purity_pct']}%).",
    )
    _add_figure(
        doc,
        f5,
        "Fig. 5. Visual proof on Layer 17 (all 6,144 individual neurons as a 96x64 RGB grid: Green=Healthcare, Red=Python, Amber=SQL). (A) Raw index order looks like TV static. (B) Re-ordering by our 12 within-layer soft functional buckets snaps the exact same neurons into crisp domain/skill modules. (C) Purity gain across all 28 layers.",
        width_in=6.75,
    )

    _add_subheading(doc, "Real Discovered Specialist Neurons (Exact Soft Probability Profiles)")
    # Pull 4 vivid real specialist neurons directly from df_mlp
    top_py = df_mlp[(df_mlp["layer"] == 21) & (df_mlp["neuron"] == 665)].iloc[0]
    top_py_gen = df_mlp[(df_mlp["layer"] == 27) & (df_mlp["neuron"] == 4574)].iloc[0]
    top_sum = df_mlp[(df_mlp["layer"] == 9) & (df_mlp["neuron"] == 1113)].iloc[0]
    top_hc = (
        df_mlp[df_mlp["domain_purity"] > 0.90]
        .sort_values(["p_dom_healthcare", "fire_prob_healthcare"], ascending=False)
        .iloc[0]
    )
    top_ext = (
        df_mlp[(df_mlp["domain_purity"] < 0.15) & (df_mlp["task_purity_decision"] > 0.70)]
        .sort_values("p_task_d_extraction", ascending=False)
        .iloc[0]
    )

    def _fmt_neuron_row(role_lbl: str, r: pd.Series) -> list[str]:
        return [
            f"L{int(r['layer']):02d}:#{int(r['neuron']):04d}",
            role_lbl,
            f"HC {r['p_dom_healthcare'] * 100:.1f}% | Py {r['p_dom_python'] * 100:.1f}% | SQL {r['p_dom_sql'] * 100:.1f}%",
            f"Sum {r['p_task_d_summarization'] * 100:.0f}% | Ext {r['p_task_d_extraction'] * 100:.0f}% | QA {r['p_task_d_qa_inference'] * 100:.0f}% | Gen {r['p_task_d_generation'] * 100:.0f}%",
            f"D={r['domain_purity']:.2f} / T={r['task_purity_decision']:.2f}",
        ]

    _add_styled_table(
        doc,
        [
            "Layer:Neuron",
            "Discovered Functional Role",
            "Domain Soft % (Sums to 100%)",
            "Task Soft % (Decision Boundary)",
            "Purity (Dom/Task)",
        ],
        [
            _fmt_neuron_row("Pure Task-Agnostic Python", top_py),
            _fmt_neuron_row("Python Code Generation", top_py_gen),
            _fmt_neuron_row("Pure Healthcare Specialist", top_hc),
            _fmt_neuron_row("Cross-Domain Summarization", top_sum),
            _fmt_neuron_row("Cross-Domain Extraction", top_ext),
        ],
        col_widths=[0.85, 1.45, 1.7, 1.85, 1.0],
    )

    # =========================================================================
    # SECTION VI: CONCRETE INPUT -> INTERMEDIATE -> OUTPUT WALKTHROUGHS
    # =========================================================================
    _add_section_heading(doc, "VI. Live Walkthroughs: Input -> Intermediate Firing -> Model Output")
    _add_figure(
        doc,
        f6,
        "Fig. 6. Exact breakdown of selective residual energy across 5 real Qwen/Qwen3-1.7B prompts. Healthcare prompts draw 73.7%–78.3% of their selective push from Healthcare-Exclusive neurons and <0.6% from Python-Exclusive neurons.",
        width_in=6.6,
    )

    hc_sum = next(
        s for s in showcases if s["domain"] == "healthcare" and s["task"] == "T1_summarization"
    )
    py_sum = next(
        s for s in showcases if s["domain"] == "python" and s["task"] == "T1_summarization"
    )
    sh_sum = next(
        s for s in showcases if s["domain"] == "shakespeare" and s["task"] == "T1_summarization"
    )

    def _lead_str(s: dict[str, Any], l_idx: int = 17) -> str:
        t = s["layers"][l_idx]["top_neurons"][0]
        return (
            f"Lead Layer-{l_idx} Matrix Push: Neuron #{t['neuron']} ({t['class']}, Z=+{t['z_score']} sigma) -> "
            f"|a|={t['act']:.3f} x ||W_down[:,{t['neuron']}]||={t['w_down_norm']:.3f} = {t['resid_contrib']:.2f} residual push"
        )

    _add_io_walkthrough_card(
        doc,
        "CASE 1 — HEALTHCARE CLINICAL SUMMARIZATION (RETAIN DOMAIN)",
        "059669",
        hc_sum["prompt"][:240].replace("\n", " ") + "...",
        [
            f"Selective Energy Split: Healthcare-Exclusive = {hc_sum['class_energy_pct']['healthcare_exclusive']}% | Shared Task/Skill = {hc_sum['class_energy_pct']['shared_task_skill']}% | Python-Exclusive = ONLY {hc_sum['class_energy_pct']['python_exclusive']}%.",
            _lead_str(hc_sum, 17),
            "Takeaway: Almost zero reliance on Python neurons (<0.6%)—confirming Healthcare summarization stays insulated if Python neurons are ablated in Stage 2.",
        ],
        hc_sum["answer"][:320].replace("\n", " "),
    )

    _add_io_walkthrough_card(
        doc,
        "CASE 2 — PYTHON FUNCTION SUMMARIZATION (FORGET DOMAIN, SAME TASK)",
        "E11D48",
        py_sum["prompt"][:240].replace("\n", " ") + "...",
        [
            f"Selective Energy Split: Python-Exclusive = {py_sum['class_energy_pct']['python_exclusive']}% | Shared Task/Skill = {py_sum['class_energy_pct']['shared_task_skill']}% | Healthcare-Exclusive = {py_sum['class_energy_pct']['healthcare_exclusive']}%.",
            _lead_str(py_sum, 17),
            "Takeaway: Uses the exact same 'Summary:' task template as Case 1, yet routes 73x more energy through Python-Exclusive circuits while still sharing the Summarization skill circuit.",
        ],
        py_sum["answer"][:320].replace("\n", " "),
    )

    _add_io_walkthrough_card(
        doc,
        "CASE 3 — SHAKESPEARE SONNET 18 SUMMARIZATION (OUT-OF-DISTRIBUTION DOMAIN, SAME TASK)",
        "7C3AED",
        sh_sum["prompt"][:240].replace("\n", " ") + "...",
        [
            f"Selective Energy Split: Shared Task/Skill jumps to {sh_sum['class_energy_pct']['shared_task_skill']}% (2.4x Healthcare's share) | Python-Exclusive = {sh_sum['class_energy_pct']['python_exclusive']}% | General Language = {sh_sum['class_energy_pct']['general']}%.",
            "Decision-Boundary Overlap with Healthcare Summarization = 17.8% (and 26.7%–27.1% with Finance/Retail), proving a domain-agnostic Summarization skill circuit.",
        ],
        sh_sum["answer"][:320].replace("\n", " "),
    )

    # =========================================================================
    # SECTION VII: LIMITATIONS & BRIDGE TO FUTURE APPLICATIONS
    # =========================================================================
    _add_section_heading(doc, "VII. Limitations & Bridge to Downstream ML Applications")
    _add_bullet(
        doc,
        "Limitation 1 — Prose vs. Code Asymmetry in Healthcare-Exclusive: ",
        "Because the 3-domain ANOVA contrasted one English prose domain (Healthcare) against two code/query domains (Python, SQL), general English narrative neurons partially grouped into Healthcare-Exclusive (explaining why Finance/Shakespeare drew 27%–36% from it). Crucially, Python-Exclusive (13,745 neurons) is unaffected (<0.6% Healthcare energy).",
    )
    _add_bullet(
        doc,
        "Limitation 2 — Correlation vs. Causal Intervention: ",
        "Stage 1 establishes exact firing, variance attribution, and soft classification. Causal efficacy—proving that modifying these exact neurons degrades Python while keeping Healthcare intact—is the objective of Stage 2.",
    )

    _add_subheading(
        doc,
        "Bridging Stage 1 Findings to Future Capabilities (Unlearning, Pruning, Distillation & Weight Editing)",
    )
    _add_styled_table(
        doc,
        [
            "Future Direction",
            "How Stage 1 Findings Directly Inform Design",
            "Key Artifact / Layer Signal Used",
        ],
        [
            [
                "Selective Capability Unlearning\n(Healthcare-Centric SLM)",
                "Provides the exact surgical blueprint to suppress non-medical coding domains while preserving Healthcare at baseline parity. Shows that editing only the last 5–10% layers misses the core Python engine.",
                "Target 13,745 Python-Exclusive neurons (peaking L15–L18); protect Healthcare (L3–L4, L26) & Shared Skills (L5–L13).",
            ],
            [
                "Unlearning Track A:\nTargeted Model Retraining",
                "Instead of risky full-weight unlearning that causes catastrophic forgetting, gradient masks restrict parameter updates strictly to high P(Python | fires) weights while freezing Shared Skill & Healthcare circuits.",
                "neuron_masks.npz + neuron_soft_atlas.parquet (p_dom_python, domain_purity, task_purity_decision).",
            ],
            [
                "Unlearning Track B:\nWeight-Space Programming",
                "Enables direct, training-free (or LLM-guided) weight editing—damping, zeroing, or projecting specific SwiGLU columns (W_gate[i], W_up[i], W_down[:, i]) ranked by residual push |a_i| x ||W_down[:, i]||_2.",
                "Per-layer functional buckets (336 buckets) + exact W_down column norms & residual push scores.",
            ],
            [
                "Domain-Aware Model Pruning",
                "Traditional magnitude pruning cuts connections blindly across all skills. Our atlas identifies 36,837 Python+SQL MLP neurons (21.4% of MLP width, ~226M weights) that can be pruned structurally to shrink a clinical SLM while keeping Shared Task/Skill layers (L5–L13) intact.",
                "Within-layer functional buckets & soft Domain/Task purity thresholds.",
            ],
            [
                "Targeted Knowledge Distillation",
                "When distilling a large teacher into a compact clinical student, intermediate hidden-state matching can focus loss weighting on Healthcare-Exclusive & Shared-Skill subspaces rather than wasting student capacity mimicking coding subspaces.",
                "Per-layer eta^2_domain & eta^2_task depth curves + attention-head soft atlas (448 heads).",
            ],
            [
                "Precision Weight Adjustment & Steering",
                "Soft probability profiles allow continuous, proportional connection scaling (e.g., scaling neuron i inversely with P(Python | fires) * (1 - P(Healthcare | fires))) instead of brittle all-or-nothing binary cuts.",
                "Exact Laplace-smoothed soft probabilities across all 172,032 MLP neurons.",
            ],
        ],
        col_widths=[1.45, 3.30, 2.10],
    )

    # =========================================================================
    # SECTION VIII: REPRODUCIBILITY, LOGS & GITHUB REVIEWER GUIDE
    # =========================================================================
    _add_section_heading(doc, "VIII. Reproducibility, Audit Logs & GitHub Reviewer Guide")
    _add_styled_table(
        doc,
        ["Repository Path", "Contents & Reviewer Purpose", "Tracked on GitHub"],
        [
            [
                "docs/MAPPING_HISTORY.md",
                "Timestamped, append-only audit log (MH-001 to MH-011) of every requirement, pivot, and decision.",
                "Yes (Full History)",
            ],
            [
                "docs/PROJECT_SPEC.md & CASE_STUDY_DESIGN.md",
                "Formal research specification, hypotheses, M1 hardware profile, and experimental protocol.",
                "Yes",
            ],
            [
                "docs/experiments/exp01_activation_probing/weight_scalpel_presentation.pdf",
                "12-slide 16:9 widescreen presentation deck for video walkthroughs and executive briefings.",
                "Yes",
            ],
            [
                "results/exp01_activation_probing/weight_scalpel_dashboard.html",
                "Self-contained 5-tab interactive HTML explorer (live X-ray, comparator, masked heatmaps, 172k neuron grid).",
                "Yes (Open in Browser)",
            ],
            [
                "results/exp01_activation_probing/probing_report.json & CASE_STUDY_REPORT.md",
                "Complete machine-readable metrics JSON and concise Markdown empirical summary.",
                "Yes",
            ],
            [
                "configs/{model,probes,probing}.yaml",
                "Exact reproducible hyperparameters, model ID, random seed (42), and hook targets.",
                "Yes",
            ],
            [
                "scripts/{download_model,prepare_probes,run_probing,inspect_neuron}.py",
                "End-to-end reproducible CLI pipeline + instant per-neuron query tool (`--from-cache` in ~15s).",
                "Yes",
            ],
            [
                "data/manifests/exp01_probes_manifest.json & tests/test_investigation.py",
                "Dataset provenance/token telemetry manifest + automated 5-test pytest integrity suite.",
                "Yes (5/5 Passing)",
            ],
            [
                "results/exp01_activation_probing/{neuron_soft_atlas.parquet, neuron_masks.npz}",
                "Lossless 172,032-neuron soft probability table (17 MB) & Stage 2 mask handoff (4.7 MB).",
                "Generated Locally",
            ],
        ],
        col_widths=[2.35, 3.30, 1.20],
    )

    output_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_docx))
    return output_docx, fig_paths
