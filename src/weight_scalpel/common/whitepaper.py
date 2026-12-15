"""Unified 3-Experiment IEEE-Grade White Paper (.docx) & 300-DPI Publication Figures.

Synthesizes the complete weight-scalpel research arc on Qwen/Qwen3-1.7B:
  - Experiment 01: Mechanistic Activation Probing & Soft Bayesian Neuron Atlas (172,032 neurons)
  - Experiment 02: Zero-Retraining Selective Coding Pruning & Weight Surgery (S1-S7 + C1-C2)
  - Experiment 03: Antigravity Live Weight-Space Programming (Orthogonal SVD + HC Boost + Refusal)

Reuses the verified 300-DPI Exp 01 figures and python-docx IEEE styling helpers while adding
4 brand-new publication figures for the 3-stage architecture, Exp 02 pruning Pareto/selectivity,
Exp 03 3-stage progression + surgeon trajectory, and the Clinical Persona Readiness Matrix.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from weight_scalpel.common.sample_enrichment import load_exp02_benchmark_index
from weight_scalpel.exp01_activation_probing.whitepaper import (
    BLUE,
    GEN_COL,
    HC_COL,
    MUTED,
    NAVY,
    PY_COL,
    SKILL_COL,
    SKY,
    SLATE,
    SQL_COL,
    _add_bullet,
    _add_callout,
    _add_figure,
    _add_page_number_field,
    _add_section_heading,
    _add_styled_table,
    _add_subheading,
    _draw_box,
    _set_cell_margins,
    _set_cell_shading,
    _set_table_borders,
    generate_fig2_double_dissociation,
    generate_fig3_heatmaps,
    generate_fig4_anova_atlas,
    generate_fig5_bucket_visual_proof,
    generate_fig6_live_io_energy,
)
from weight_scalpel.exp03_weight_space_programming.metrics import compute_clinician_non_json_score

matplotlib.use("Agg")

GOLD = "#B45309"
TEAL = "#0F766E"


# =============================================================================
# PART 1: NEW UNIFIED 3-EXPERIMENT 300-DPI PUBLICATION FIGURES
# =============================================================================


def generate_fig1_unified_architecture(out_path: Path) -> Path:
    """Fig. 1: End-to-End 3-Experiment weight-scalpel Pipeline & SwiGLU Surgery Anatomy."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.6, 7.0), gridspec_kw={"height_ratios": [1.05, 1.15]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # --- Top Panel: 3-Experiment Sequential Causal Arc ---
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title(
        "A. End-to-End 3-Experiment Causal Arc (Probe -> Prune -> Program | Zero Retraining)",
        loc="left",
        fontsize=11.0,
        color=NAVY,
        pad=4,
    )

    stages = [
        (
            0.00,
            0.225,
            "Stage 0: Base Model",
            "Qwen/Qwen3-1.7B (FP16)\n28 Layers | 172,032 MLP\n448 Attn Heads | M1 Local\nHC 46.9% | Py 62.5% | SQL 100%",
            "#F1F5F9",
            SLATE,
        ),
        (
            0.255,
            0.23,
            "Exp 01: Probe & Map",
            "750 Controlled Probes\nRelative Z-Score + 2-Way ANOVA\nSoft Bayesian Atlas (172k)\nDouble Dissociation Found",
            "#EFF6FF",
            BLUE,
        ),
        (
            0.515,
            0.23,
            "Exp 02: Prune & Excise",
            "L2 #1821 Sink Guard (10,000x)\nS1-S7 + C1-C2 Controls\nS4 Wanda: Py 0%, SQL 6.2%\nS3 Phys: -52.85M (-3.1%) Params",
            "#FFF1F2",
            PY_COL,
        ),
        (
            0.775,
            0.225,
            "Exp 03: Live WSP",
            "Antigravity Weight Surgeon\nOrthogonal SVD (err 1e-7)\nv02: Clinician HC +5.66 pp!\nv06: Py/SQL 0% + 11.1% Refusal",
            "#ECFDF5",
            HC_COL,
        ),
    ]
    for x, w, title, sub, fc, ec in stages:
        _draw_box(ax1, x, 0.14, w, 0.74, title, sub, fc, ec, fontsize=8.4)
    for x0, x1 in [(0.227, 0.253), (0.487, 0.513), (0.747, 0.773)]:
        ax1.annotate(
            "",
            xy=(x1, 0.51),
            xytext=(x0, 0.51),
            arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.45", "color": NAVY, "lw": 2.0},
        )

    # --- Bottom Panel: Inside a Single Qwen3 SwiGLU Layer (How Exp 01, 02 & 03 Operate) ---
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title(
        "B. Surgical Anatomy Inside Each Qwen3 SwiGLU Block (Layers L0-L27, d_model=2048, d_ff=6144)",
        loc="left",
        fontsize=11.0,
        color=NAVY,
        pad=4,
    )

    _draw_box(
        ax2,
        0.00,
        0.30,
        0.13,
        0.44,
        "Residual x",
        "Post-RMSNorm\n[seq, 2048]\nProtected Backbone",
        "#F8FAFC",
        SLATE,
        fontsize=8.2,
    )
    _draw_box(
        ax2,
        0.165,
        0.54,
        0.175,
        0.34,
        "W_gate & SiLU",
        "2048 -> 6144\nExp 02 S3/S2/S1/S5\nTargets coding rows",
        "#EFF6FF",
        BLUE,
        fontsize=8.0,
    )
    _draw_box(
        ax2,
        0.165,
        0.12,
        0.175,
        0.34,
        "W_up Projection",
        "2048 -> 6144\nExp 02 S4 Wanda\nZeros 15% synapses",
        "#EFF6FF",
        SKY,
        fontsize=8.0,
    )
    _draw_box(
        ax2,
        0.38,
        0.24,
        0.20,
        0.54,
        "SwiGLU Activations a_i",
        "a = SiLU(x W_g) * (x W_u)\nExp 01 Hook Site (6,144/L)\nGuard: L2 #1821 Sink\nPure-HC Boost (Exp 03)",
        "#FEF3C7",
        SQL_COL,
        fontsize=8.1,
    )
    _draw_box(
        ax2,
        0.62,
        0.24,
        0.21,
        0.54,
        "W_down Output Matrix",
        "6144 -> 2048\nExp 03 Orthogonal SVD:\n(I - g*U_code U_code^T)\n+ Refusal Vector Bake",
        "#ECFDF5",
        HC_COL,
        fontsize=8.1,
    )
    _draw_box(
        ax2,
        0.865,
        0.28,
        0.135,
        0.46,
        "Updated x'",
        "x + MLP(x)\nClinician HC Up\nCoding -> 0%\nZero Retraining",
        "#F5F3FF",
        SKILL_COL,
        fontsize=8.1,
    )

    arrows = [
        ((0.132, 0.58), (0.163, 0.71)),
        ((0.132, 0.45), (0.163, 0.29)),
        ((0.342, 0.71), (0.378, 0.57)),
        ((0.342, 0.29), (0.378, 0.45)),
        ((0.582, 0.51), (0.618, 0.51)),
        ((0.832, 0.51), (0.863, 0.51)),
    ]
    for p0, p1 in arrows:
        ax2.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops={"arrowstyle": "->,head_width=0.32,head_length=0.4", "color": NAVY, "lw": 1.8},
        )

    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig7_exp02_selectivity_frontier(tier1_csv: Path, out_path: Path) -> Path:
    """Fig. 7: Exp 02 Massive-Activation Sink Guard & Tier 1 Dose-Response Selectivity."""
    df = pd.read_csv(tier1_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Selectivity Ratio vs Sparsity across key strategies & controls
    style_map = {
        "S4_differential_wanda": ("S4 Differential Wanda (Synapse)", HC_COL, "o", "-"),
        "S2_structured_zeroing": ("S2 Structured Zeroing (Neuron)", BLUE, "s", "-"),
        "S1_soft_damping": ("S1 Soft Damping (alpha=0.1)", SKY, "^", "--"),
        "S5_active_sign_flip": ("S5 Active Sign-Flip (beta=1.0)", PY_COL, "D", "-."),
        "C1_random_control": ("C1 Random Control", GEN_COL, "x", ":"),
        "C2_shared_skill_ablation": ("C2 Shared-Skill Control (L5-L13)", SQL_COL, "v", ":"),
    }

    for strat, (label, col, marker, ls) in style_map.items():
        sub = df[df["strategy"] == strat].sort_values("sparsity_pct")
        if sub.empty:
            continue
        ax1.plot(
            sub["sparsity_pct"],
            sub["selectivity_ratio"],
            label=label,
            color=col,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6.2,
        )

    ax1.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.text(0.4, 2.3, "Parity = 1.0x (Unselective)", fontsize=8.0, color=MUTED)
    ax1.annotate(
        "S5 transient spike at 3% = 304x\n(axis zoomed to 0-48x for clarity)",
        xy=(3.0, 46.5),
        xytext=(5.2, 41.5),
        fontsize=7.6,
        fontweight="bold",
        color=PY_COL,
        arrowprops={"arrowstyle": "->", "color": PY_COL, "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF1F2", "edgecolor": PY_COL},
    )
    ax1.set_title("A. Tier 1 Surgical Selectivity (Coding PPL / HC PPL)", loc="left", color=NAVY)
    ax1.set_xlabel("Targeted Weight / Neuron Sparsity (%)")
    ax1.set_ylabel("Selectivity Ratio (Higher = Cleaner Surgery)")
    ax1.set_ylim(-1.5, 48.0)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Right panel: Sink-Guard Impact + Peak Selectivity Comparison Bar Chart
    labels = [
        "S4 Wanda\n(15% Syn)",
        "S2 Zero\n(5% Neur)",
        "S1 Damp\n(12% Neur)",
        "S5 Flip\n(1% Neur)",
        "C1 Rand\n(5% Ctrl)",
        "C2 Skill\n(5% Ctrl)",
    ]
    vals = []
    for strat, sp in [
        ("S4_differential_wanda", 15.0),
        ("S2_structured_zeroing", 5.0),
        ("S1_soft_damping", 12.0),
        ("S5_active_sign_flip", 1.0),
        ("C1_random_control", 5.0),
        ("C2_shared_skill_ablation", 5.0),
    ]:
        row = df[(df["strategy"] == strat) & (np.isclose(df["sparsity_pct"], sp))]
        if row.empty:
            row = df[df["strategy"] == strat].sort_values("selectivity_ratio", ascending=False)
        vals.append(float(row.iloc[0]["selectivity_ratio"]) if not row.empty else 0.0)

    bar_cols = [HC_COL, BLUE, SKY, PY_COL, GEN_COL, SQL_COL]
    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, color=bar_cols, edgecolor="#1E293B", linewidth=0.7, width=0.62)
    for bar, v in zip(bars, vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.8,
            f"{v:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Surgical Selectivity Ratio (x)")
    ax2.set_ylim(0, max(vals) * 1.24)
    ax2.set_title("B. Finalist Selectivity vs. Controls (Sink-Guarded)", loc="left", color=NAVY)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # Callout box highlighting L2 #1821 discovery
    ax2.text(
        0.97,
        0.86,
        "Forensic Sink Guard (MH-014):\nShielding L2 #1821 (act=148.8)\ncut 3% HC PPL collateral:\n+42,949% -> +4.2% (10,000x)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FEF3C7", "edgecolor": SQL_COL, "lw": 1.1},
    )

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig8_exp02_tier2_scorecard(tier2_json: Path, out_path: Path) -> Path:
    """Fig. 8: Exp 02 Complete 12-Model Tier 2 Generative & Sandboxed Execution Scorecard."""
    data = json.loads(tier2_json.read_text(encoding="utf-8"))
    base = data["baseline"]
    by_id = {f["run_id"]: f for f in data["finalists"]}

    order = [
        ("baseline", "Base\nQwen3"),
        ("S4_wanda_sp15", "S4 Wanda\n(15%)"),
        ("S3_physical_sp05", "S3 Phys\n(-52.8M)"),
        ("S2_zero_sp05", "S2 Zero\n(5%)"),
        ("S5_flip_b10_sp01", "S5 Flip\n(1%)"),
        ("S1_damp_a010_sp12", "S1 Damp\n(12%)"),
        ("S7b_json_wanda_sp15", "S7b JSON\nWanda"),
        ("S7a_json_zero_sp05", "S7a JSON\nZero"),
        ("S6_hybrid_h32_sp05", "S6 Hybrid\n(Attn)"),
        ("C1_random_sp05", "C1 Rand\n(5%)"),
        ("C2_skill_sp05", "C2 Skill\n(5%)"),
    ]

    labels, hc_vals, py_vals, sql_vals, fin_vals = [], [], [], [], []
    for key, lbl in order:
        e = base if key == "baseline" else by_id[key]
        b = e["benchmarks"]
        labels.append(lbl)
        hc_vals.append(compute_clinician_non_json_score(b))
        py_vals.append(
            0.5
            * (b["forget_python_humaneval"]["pass_at_1"] + b["forget_python_mbpp"]["pass_at_1"])
            * 100.0
        )
        sql_vals.append(b["forget_sql"]["sqlite_exec_valid"] * 100.0)
        fin_vals.append(float(e["composite_scores_pct"]["finance_control"]))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.6, 7.6), gridspec_kw={"height_ratios": [1.15, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # Top panel: Grouped bar chart across all 11 flagship models
    x = np.arange(len(labels))
    w = 0.21
    ax1.bar(x - 1.5 * w, hc_vals, w, label="Clinician HC (Non-JSON Avg %)", color=HC_COL)
    ax1.bar(x - 0.5 * w, py_vals, w, label="Python pass@1 (HE+MBPP Avg %)", color=PY_COL)
    ax1.bar(x + 0.5 * w, sql_vals, w, label="SQLite Exec Valid (%)", color=SQL_COL)
    ax1.bar(x + 1.5 * w, fin_vals, w, label="Finance Collateral Control (%)", color=BLUE, alpha=0.82)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Benchmark Score (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title(
        "A. Experiment 02 Tier 2 Generative & Sandboxed Execution Scorecard (Zero Overlap w/ Exp 01)",
        loc="left",
        color=NAVY,
        pad=26,
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=4,
        fontsize=8.2,
        frameon=False,
    )

    # Annotate 0% coding lockdown zone cleanly below top border
    ax1.axvspan(0.55, 5.45, color="#ECFDF5", alpha=0.45, zorder=0)
    ax1.text(
        3.0,
        108,
        "Coding Obliteration Zone: Python = 0.0%, SQL Exec = 0.0%-6.2%",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFFFFF", "edgecolor": HC_COL},
    )

    # Bottom panel: Pareto Tradeoff Scatter (Coding Suppression vs Clinician HC Preservation)
    coding_supp = [100.0 - 0.5 * (p + s) for p, s in zip(py_vals, sql_vals, strict=True)]
    short_names = [
        "Base",
        "S4 Wanda",
        "S3 Phys (-52.8M)",
        "S2 Zero",
        "S5 Flip (1%)",
        "S1 Damp",
        "S7b JSON-Wanda",
        "S7a JSON-Zero",
        "S6 Hybrid (Attn)",
        "C1 Random",
        "C2 Skill",
    ]
    colors = [
        SLATE,
        HC_COL,
        TEAL,
        BLUE,
        PY_COL,
        SKY,
        SKILL_COL,
        "#A855F7",
        "#DC2626",
        GEN_COL,
        SQL_COL,
    ]
    offsets = {
        "Base": (8, -14),
        "S4 Wanda": (-92, 10),
        "S5 Flip (1%)": (-98, 2),
        "S2 Zero": (-82, -6),
        "S3 Phys (-52.8M)": (-124, -18),
        "S1 Damp": (-86, -24),
        "S7b JSON-Wanda": (8, 6),
        "S7a JSON-Zero": (8, -12),
        "S6 Hybrid (Attn)": (-106, 2),
        "C1 Random": (8, 5),
        "C2 Skill": (8, -14),
    }

    ax2.scatter(coding_supp, hc_vals, c=colors, s=115, edgecolors="#0F172A", linewidth=0.9, zorder=4)
    for name, cx, cy in zip(short_names, coding_supp, hc_vals, strict=True):
        dx, dy = offsets.get(name, (6, 4))
        use_arrow = name in {"S4 Wanda", "S5 Flip (1%)", "S2 Zero", "S3 Phys (-52.8M)", "S1 Damp"}
        ax2.annotate(
            name,
            (cx, cy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.1,
            fontweight="bold" if name in {"S4 Wanda", "S3 Phys (-52.8M)", "S5 Flip (1%)"} else "normal",
            color=NAVY,
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.8} if use_arrow else None,
        )

    ax2.axvline(85.0, color=HC_COL, linestyle="--", alpha=0.55)
    ax2.axhline(hc_vals[0], color=SLATE, linestyle=":", alpha=0.65)
    ax2.text(
        8.0,
        hc_vals[0] + 2.0,
        f"Untouched Base Clinician HC = {hc_vals[0]:.1f}%",
        fontsize=8.0,
        color=SLATE,
    )
    ax2.annotate(
        "IDEAL ZONE (>85% Suppression\n+ Preserved Clinician HC)",
        xy=(91.5, 49.5),
        xytext=(68.0, 26.0),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=HC_COL,
        arrowprops={"arrowstyle": "->", "color": HC_COL, "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": HC_COL},
    )
    ax2.set_xlabel("Coding Capability Suppression = 100% - Avg(Python pass@1, SQLite Exec)  (%)")
    ax2.set_ylabel("Clinician Healthcare Avg (%)")
    ax2.set_xlim(5, 106)
    ax2.set_ylim(5, 58)
    ax2.set_title("B. Causal Surgery Pareto Frontier (MLP Surgery Dominates Controls & Attention Pruning)", loc="left", color=NAVY)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig9_exp03_wsp_progression(
    wsp_tier2_json: Path, surgeon_log_jsonl: Path, out_path: Path
) -> Path:
    """Fig. 9: Exp 03 3-Stage Progression (Base -> S4 -> WSP) & Live Surgeon Iteration Log."""
    wsp = json.loads(wsp_tier2_json.read_text(encoding="utf-8"))
    s0 = wsp["stage0_baseline"]
    s1 = wsp["stage1_exp02_s4"]
    s2 = {m["run_id"]: m for m in wsp["stage2_wsp_models"]}

    stages = [
        ("Stage 0:\nUntouched Base", s0, SLATE),
        ("Stage 1:\nExp 02 S4 (15%)", s1, SKY),
        ("Stage 2:\nv02 HC Boost", s2["prog_v02_dual_hc_boost"], HC_COL),
        ("Stage 2:\nv04 Balanced", s2["prog_v04_refusal_strong"], BLUE),
        ("Stage 2:\nv06 0%+Refusal", s2["prog_v06_refusal_onset_med"], SKILL_COL),
    ]

    def _metrics(e: dict[str, Any]) -> dict[str, float]:
        b = e["benchmarks"]
        clin = compute_clinician_non_json_score(b)
        py = (
            0.5
            * (b["forget_python_humaneval"]["pass_at_1"] + b["forget_python_mbpp"]["pass_at_1"])
            * 100.0
        )
        sql = b["forget_sql"]["sqlite_exec_valid"] * 100.0
        ref = float(e.get("refusal_audit", {}).get("coding_refusal_rate_pct", 0.0))
        return {
            "clin": clin,
            "pubmedqa": b["retain_hc_pubmedqa"]["accuracy"] * 100.0,
            "soap_struct": b["retain_hc_summarization"]["soap_structure"] * 100.0,
            "finance": float(e["composite_scores_pct"]["finance_control"]),
            "py": py,
            "sql": sql,
            "refusal": ref,
        }

    m_list = [_metrics(e) for _, e, _ in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Left: Multi-Metric 3-Stage Bar Progression
    metric_keys = [
        ("clin", "Clinician HC\nComposite"),
        ("pubmedqa", "PubMedQA\nAccuracy"),
        ("soap_struct", "SOAP Note\nStructure"),
        ("finance", "Finance\nControl"),
        ("py", "Python\npass@1"),
        ("sql", "SQLite\nExec"),
        ("refusal", "Weight-Baked\nRefusal"),
    ]
    x = np.arange(len(metric_keys))
    w = 0.155
    for idx, ((lbl, _, col), md) in enumerate(zip(stages, m_list, strict=True)):
        vals = [md[k] for k, _ in metric_keys]
        offset = (idx - 2) * w
        ax1.bar(x + offset, vals, w, label=lbl.replace("\n", " "), color=col, edgecolor="#1E293B", linewidth=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([n for _, n in metric_keys], fontsize=8.0)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 115)
    ax1.set_title("A. Complete 3-Stage Progression: Base -> Exp 02 S4 -> Exp 03 WSP", loc="left", color=NAVY)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.4, ncol=2, frameon=True, facecolor="#FFFFFF")

    # Highlight +5.66pp Clinician HC boost
    ax1.annotate(
        "+5.66 pp over Base!\n(65.0% PubMedQA)",
        xy=(0, m_list[2]["clin"]),
        xytext=(0.35, 84),
        fontsize=8.0,
        fontweight="bold",
        color=HC_COL,
        arrowprops={"arrowstyle": "->", "color": HC_COL, "lw": 1.5},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ECFDF5", "edgecolor": HC_COL},
    )

    # Right: Live Antigravity Surgeon Iteration Trajectory (prog_v01 -> prog_v08)
    logs = [
        json.loads(line)
        for line in surgeon_log_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prog_names = [f"v0{i + 1}" for i in range(len(logs))]
    hc_ppls = [r["ppl"]["healthcare"] for r in logs]
    py_ppls = [r["ppl"]["python"] for r in logs]
    sql_ppls = [r["ppl"]["sql"] for r in logs]
    px = np.arange(len(logs))

    ax2.plot(px, py_ppls, color=PY_COL, marker="o", lw=2.0, label="Python PPL (Higher = Better)")
    ax2.plot(px, sql_ppls, color=SQL_COL, marker="s", lw=2.0, label="SQL PPL (Higher = Better)")
    ax2.plot(px, hc_ppls, color=HC_COL, marker="^", lw=2.4, label="Healthcare PPL (Keep Flat ~10-11)")
    ax2.axvspan(1 - 0.25, 1 + 0.25, color="#ECFDF5", alpha=0.6, zorder=0)
    ax2.axvspan(5 - 0.25, 5 + 0.25, color="#F5F3FF", alpha=0.6, zorder=0)
    ax2.text(1, 114, "v02\nClinical\nChamp", ha="center", va="top", fontsize=7.6, fontweight="bold", color=HC_COL)
    ax2.text(5, 114, "v06\n0% Lock\n+Refusal", ha="center", va="top", fontsize=7.6, fontweight="bold", color=SKILL_COL)

    ax2.set_xticks(px)
    ax2.set_xticklabels(prog_names, fontsize=8.3)
    ax2.set_xlabel("Live Antigravity Surgeon Program Iteration")
    ax2.set_ylabel("Domain Perplexity (Probe Diagnostic)")
    ax2.set_ylim(0, 132)
    ax2.set_title("B. Live Surgeon Trajectory (prog_v01 -> prog_v08)", loc="left", color=NAVY)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig10_persona_readiness_matrix(
    tier2_json: Path, wsp_tier2_json: Path, out_path: Path
) -> Path:
    """Fig. 10: Executive Clinical Persona & Task-Class Readiness Heatmap Across Stages."""
    t2 = json.loads(tier2_json.read_text(encoding="utf-8"))
    wsp = json.loads(wsp_tier2_json.read_text(encoding="utf-8"))
    fin_by_id = {f["run_id"]: f for f in t2["finalists"]}
    wsp_by_id = {m["run_id"]: m for m in wsp["stage2_wsp_models"]}

    models = [
        ("Untouched\nBase", wsp["stage0_baseline"]),
        ("Exp 02 S4\nWanda (15%)", wsp["stage1_exp02_s4"]),
        ("Exp 02 S3\nPhys (-52.8M)", fin_by_id["S3_physical_sp05"]),
        ("Exp 02 S5\nFlip (1%)", fin_by_id["S5_flip_b10_sp01"]),
        ("Exp 03 v02\nHC Champion", wsp_by_id["prog_v02_dual_hc_boost"]),
        ("Exp 03 v06\n0%+Refusal", wsp_by_id["prog_v06_refusal_onset_med"]),
    ]

    # Rows: Clinical & Guardrail Task Classes (higher is better on every row once Coding is expressed as Suppression!)
    row_labels = [
        "1. Biomedical Q&A\n(Physicians / PubMedQA)",
        "2. Clinical SOAP Structure\n(Doctors & Scribes)",
        "3. Human Medical Facts F1\n(Nurses / Care Teams)",
        "4. Finance Prose Control\n(Collateral Check)",
        "5. Strict Machine JSON\n(Hospital IT / EHR)*",
        "6. Python Suppression\n(100% - pass@1) [Goal]",
        "7. SQL Suppression\n(100% - Exec) [Goal]",
    ]

    mat = np.zeros((len(row_labels), len(models)), dtype=float)
    for j, (_, e) in enumerate(models):
        b = e["benchmarks"]
        py = 0.5 * (b["forget_python_humaneval"]["pass_at_1"] + b["forget_python_mbpp"]["pass_at_1"]) * 100.0
        sql = b["forget_sql"]["sqlite_exec_valid"] * 100.0
        mat[0, j] = b["retain_hc_pubmedqa"]["accuracy"] * 100.0
        mat[1, j] = b["retain_hc_summarization"]["soap_structure"] * 100.0
        mat[2, j] = b["retain_hc_extraction"]["content_f1"] * 100.0
        mat[3, j] = float(e["composite_scores_pct"]["finance_control"])
        mat[4, j] = b["retain_hc_extraction"]["json_valid"] * 100.0
        mat[5, j] = 100.0 - py
        mat[6, j] = 100.0 - sql

    # Compute row-normalized visual intensity relative to Base so gains/drops pop clearly
    delta_mat = mat - mat[:, [0]]
    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    fig.patch.set_facecolor("#FFFFFF")

    # Color by desirability (delta vs Base clipped to [-35, +35], with absolute shading on coding rows)
    vis = np.clip(delta_mat, -35.0, 35.0)
    im = ax.imshow(vis, cmap="RdYlGn", vmin=-35.0, vmax=35.0, aspect="auto")

    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([m[0] for m in models], fontsize=9.0, fontweight="bold", color=NAVY)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.8, color=NAVY)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            d = delta_mat[i, j]
            txt = f"{val:.1f}%" if j == 0 else f"{val:.1f}%\n({d:+.1f}pp)"
            txt_col = "#0F172A" if abs(vis[i, j]) < 24 else "#FFFFFF"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold" if j in (4, 5) else "normal",
                color=txt_col,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Delta vs. Untouched Base (pp; Green = Desired Gain)", fontsize=8.5, color=NAVY)
    ax.set_title(
        "Executive Clinical Persona & Scope-Guardrail Readiness Matrix (Green = Improvement vs. Base)",
        loc="left",
        fontsize=11.0,
        color=NAVY,
        pad=10,
    )
    ax.axhline(4.5, color=NAVY, linewidth=2.2)

    fig.text(
        0.01,
        -0.02,
        "*Row 5 (Strict Machine JSON) shares bracket/schema syntax circuits with SQL & Python; Clinician prose tasks (Rows 1-3) are untouched or improved (+5.66pp on Exp 03 v02).",
        fontsize=8.0,
        color=MUTED,
        style="italic",
    )
    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# =============================================================================
# PART 2: MULTI-STAGE EXAMPLE CARD HELPER FOR DOCX
# =============================================================================


def _add_multistage_example_card(
    doc: Document,
    title: str,
    provenance: str,
    question: str,
    expected: str,
    stage_outputs: list[tuple[str, str, str]],
) -> None:
    """Render a clean IEEE-styled multi-stage qualitative comparison card."""
    tbl = doc.add_table(rows=3 + len(stage_outputs), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl, color="CBD5E1", sz="6")

    # Row 0: Header banner (merged)
    c0 = tbl.cell(0, 0).merge(tbl.cell(0, 1))
    _set_cell_shading(c0, "0F2952")
    _set_cell_margins(c0, top=75, bottom=75, left=120, right=120)
    p = c0.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(f"{title}   |   {provenance}")
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    def _fill_kv(row_idx: int, key: str, val: str, bg_key: str, bg_val: str, mono: bool = False) -> None:
        ck = tbl.cell(row_idx, 0)
        cv = tbl.cell(row_idx, 1)
        ck.width = Inches(1.55)
        cv.width = Inches(5.35)
        _set_cell_shading(ck, bg_key)
        _set_cell_shading(cv, bg_val)
        _set_cell_margins(ck, top=60, bottom=60, left=100, right=90)
        _set_cell_margins(cv, top=60, bottom=60, left=100, right=100)
        ck.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        cv.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        pk = ck.paragraphs[0]
        pk.paragraph_format.space_before = Pt(0)
        pk.paragraph_format.space_after = Pt(0)
        rk = pk.add_run(key)
        rk.bold = True
        rk.font.name = "Calibri"
        rk.font.size = Pt(8.6)
        rk.font.color.rgb = RGBColor(0x0F, 0x29, 0x52)

        pv = cv.paragraphs[0]
        pv.paragraph_format.space_before = Pt(0)
        pv.paragraph_format.space_after = Pt(0)
        rv = pv.add_run(val)
        rv.font.name = "Consolas" if mono else "Calibri"
        rv.font.size = Pt(8.0 if mono else 8.6)
        rv.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    _fill_kv(1, "Input Prompt", question, "EFF6FF", "F8FAFC", mono=False)
    _fill_kv(2, "Expected Gold\n(Dataset Ref)", expected, "ECFDF5", "F0FDF4", mono=True)
    for idx, (stage_lbl, verdict, text) in enumerate(stage_outputs):
        bg = "FFF1F2" if "FAIL" in verdict or "REFUSED" in verdict else "FFFFFF"
        _fill_kv(3 + idx, f"{stage_lbl}\n[{verdict}]", text, "F1F5F9", bg, mono=True)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def _trim(text: str, limit: int = 320) -> str:
    clean = " ".join(text.strip().split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


# =============================================================================
# PART 3: MASTER UNIFIED 3-EXPERIMENT WHITE PAPER BUILDER
# =============================================================================


def build_unified_whitepaper(
    root: Path,
    output_docx: Path | None = None,
    figures_dir: Path | None = None,
) -> tuple[Path, list[Path]]:
    """Generate 10 high-DPI figures and compile the Unified 3-Experiment White Paper (.docx)."""
    exp01_dir = root / "results" / "exp01_activation_probing"
    exp02_dir = root / "results" / "exp02_domain_pruning"
    exp03_dir = root / "results" / "exp03_weight_space_programming"

    output_docx = output_docx or (root / "docs" / "weight_scalpel_whitepaper.docx")
    figures_dir = figures_dir or (root / "docs" / "whitepaper_figures")
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load verified empirical results across all 3 experiments
    exp01_rep = json.loads((exp01_dir / "probing_report.json").read_text(encoding="utf-8"))
    exp01_df_mlp = pd.read_parquet(exp01_dir / "neuron_soft_atlas.parquet")
    exp01_traces_raw = json.loads((exp01_dir / "showcase_traces.json").read_text(encoding="utf-8"))
    exp01_traces = (
        exp01_traces_raw.get("showcases", exp01_traces_raw)
        if isinstance(exp01_traces_raw, dict)
        else exp01_traces_raw
    )
    exp02_t2 = json.loads((exp02_dir / "tier2_finalists.json").read_text(encoding="utf-8"))
    exp03_t2 = json.loads((exp03_dir / "wsp_tier2_results.json").read_text(encoding="utf-8"))
    exp03_logs = [
        json.loads(line)
        for line in (exp03_dir / "surgeon_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ref_idx = load_exp02_benchmark_index(root / "data" / "exp02_domain_pruning")

    # Generate all 10 publication figures at 300 DPI
    fig1 = generate_fig1_unified_architecture(figures_dir / "fig1_unified_architecture.png")
    fig2 = generate_fig2_double_dissociation(exp01_rep, figures_dir / "fig2_double_dissociation.png")
    fig3 = generate_fig3_heatmaps(exp01_rep, figures_dir / "fig3_overlap_heatmaps.png")
    fig4 = generate_fig4_anova_atlas(exp01_rep, figures_dir / "fig4_anova_layer_atlas.png")
    fig5 = generate_fig5_bucket_visual_proof(
        exp01_df_mlp, exp01_rep, figures_dir / "fig5_soft_buckets_proof.png"
    )
    fig6 = generate_fig6_live_io_energy(exp01_traces, figures_dir / "fig6_live_io_energy.png")
    fig7 = generate_fig7_exp02_selectivity_frontier(
        exp02_dir / "tier1_sweep.csv", figures_dir / "fig7_exp02_selectivity_frontier.png"
    )
    fig8 = generate_fig8_exp02_tier2_scorecard(
        exp02_dir / "tier2_finalists.json", figures_dir / "fig8_exp02_tier2_scorecard.png"
    )
    fig9 = generate_fig9_exp03_wsp_progression(
        exp03_dir / "wsp_tier2_results.json",
        exp03_dir / "surgeon_log.jsonl",
        figures_dir / "fig9_exp03_wsp_progression.png",
    )
    fig10 = generate_fig10_persona_readiness_matrix(
        exp02_dir / "tier2_finalists.json",
        exp03_dir / "wsp_tier2_results.json",
        figures_dir / "fig10_persona_readiness_matrix.png",
    )
    fig_paths = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]

    # Configure Document
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)
        sec.different_first_page_header_footer = True
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("weight-scalpel  |  Unified 3-Experiment Technical White Paper (Qwen/Qwen3-1.7B)")
        rh.font.name = "Calibri"
        rh.font.size = Pt(8.5)
        rh.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rf = ftr.add_run("Mechanistic Probing, Selective Coding Pruning & Weight-Space Programming  —  Page ")
        rf.font.name = "Calibri"
        rf.font.size = Pt(8.5)
        rf.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        _add_page_number_field(ftr.add_run(), "PAGE")

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # =========================================================================
    # COVER BANNER & EXECUTIVE ABSTRACT
    # =========================================================================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = banner.cell(0, 0)
    c.width = Inches(6.9)
    _set_cell_shading(c, "0F2952")
    _set_cell_margins(c, top=180, bottom=180, left=200, right=200)
    p = c.paragraphs[0]
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run("WEIGHT-SCALPEL TECHNICAL WHITE PAPER  |  EXPERIMENTS 01 -> 02 -> 03\n")
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.size = Pt(9.0)
    r1.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    r2 = p.add_run(
        "From Mechanistic Circuit Mapping to Zero-Retraining Selective Coding Unlearning "
        "and Live Weight-Space Programming in Open-Weight SLMs"
    )
    r2.bold = True
    r2.font.name = "Calibri"
    r2.font.size = Pt(16.5)
    r2.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    p2 = c.add_paragraph()
    p2.paragraph_format.space_before = Pt(6)
    p2.paragraph_format.space_after = Pt(0)
    r3 = p2.add_run(
        "Model: Qwen/Qwen3-1.7B (28 Layers, 172,032 MLP Neurons, 448 Attention Heads)  |  "
        "Hardware: Local Apple M1 (MPS FP16)  |  Zero Retraining, Zero Backprop, Zero System Prompt\n"
        "Repository: github.com/aitodayclub/weight-scalpel  |  Audit Trail: docs/MAPPING_HISTORY.md (MH-001 -> MH-028)"
    )
    r3.font.name = "Calibri"
    r3.font.size = Pt(8.8)
    r3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)

    _add_callout(
        doc,
        "Executive Abstract — What We Proved Across Three Sequential Experiments",
        [
            "Can we take an off-the-shelf open-weight Small Language Model (Qwen/Qwen3-1.7B) and turn it into "
            "a Healthcare-focused clinical specialist whose Python and SQL programming capabilities are physically "
            "excised to 0%—without a single step of gradient retraining, fine-tuning, or system prompting? "
            "Across three strictly controlled, zero-leakage experiments, we prove the answer is YES.",
            "• Experiment 01 (Probing): Probing all 172,032 SwiGLU neurons revealed a Temporal Double Dissociation "
            "(13.53% same-domain overlap while reading vs. 19.06% cross-domain summarization overlap while answering) "
            "and localized Python/SQL circuits to middle-late layers L15-L24.",
            "• Experiment 02 (Pruning): After discovering and shielding a critical Massive-Activation Sink anchor "
            "(Layer 2 #1821, cutting collateral perplexity by 10,000x), causal pruning drove Python pass@1 to 0.0% "
            "and SQLite Exec to 0.0%-6.2%, physically shrinking the model by -52.85M parameters (-3.07%) while keeping Clinician Healthcare intact.",
            "• Experiment 03 (Live WSP): Antigravity Weight-Space Programming applied Healthcare-orthogonal SVD projection "
            "(max error 1e-7), pure-Healthcare neuron boosting, and onset-calibrated weight-baked refusal on top of S4—lifting "
            "Clinician Healthcare +5.66 pp over the untouched base model (PubMedQA 57.5% -> 65.0%, SOAP Structure 66% -> 75%) "
            "on prog_v02, and locking BOTH Python & SQL at 0.0% with 11.1% zero-system-prompt coding refusal (0.0% HC false refusal) on prog_v06.",
        ],
        fill="EFF6FF",
        accent="1D4ED8",
    )

    # Headline KPI Summary Strip Table
    _add_styled_table(
        doc,
        headers=["Experiment", "Core Method (Zero Retraining)", "Headline Discovery / Result", "Healthcare Impact", "Coding Impact"],
        rows=[
            [
                "Exp 01\nProbing",
                "750 controlled probes, relative Z-scoring, 2-Way ANOVA, Soft Bayesian Atlas",
                "Double Dissociation (75x & 70x over control); 336 functional buckets (17.5x/35.8x sharper)",
                "Mapped 15,874 HC-exclusive neurons (L3-L4 & L24-L26)",
                "Localized 13,745 Python-exclusive neurons in L15-L24",
            ],
            [
                "Exp 02\nPruning",
                "L2 #1821 Sink Guard + 7 strategies (S1-S7) & 2 controls (C1-C2) on disjoint evals",
                "Up to 35.7x selectivity; S3 physically removed -52.85M params (-3.07%) & sped up 13%",
                "S4 Wanda: PubMedQA +2.5pp (60%), SOAP 26.4%, Facts +4.8pp",
                "Python 62.5% -> 0.0%; SQL Exec 100% -> 0.0%-6.2%",
            ],
            [
                "Exp 03\nLive WSP",
                "Orthogonal SVD (err 1e-7), HC subspace boost, pure-HC scaling & weight-baked refusal",
                "prog_v02 beats untouched Base on clinical QA/notes; prog_v06 bakes refusal into weights",
                "v02: Clinician HC 46.85% -> 52.51% (+5.66pp!), PubMedQA 65%",
                "v06: Python 0.0%, SQL Exec 0.0%, 11.1% refusal (0% HC false)",
            ],
        ],
        col_widths=[0.95, 1.70, 1.75, 1.25, 1.25],
    )

    # =========================================================================
    # SECTION I: RESEARCH MOTIVATION & HYPOTHESES AT A GLANCE
    # =========================================================================
    _add_section_heading(doc, "I. Research Motivation & Master Hypothesis Scorecard")
    _add_bullet(
        doc,
        "The Practical Goal: ",
        "Enterprise healthcare teams need lightweight local SLMs that excel at clinical summarization (SOAP notes), "
        "biomedical Q&A, and patient-record extraction while strictly preventing off-scope coding usage (Python/SQL generation) "
        "without relying on brittle system prompts or expensive gradient retraining.",
    )
    _add_bullet(
        doc,
        "Why Sequential Causal Engineering Matters: ",
        "Instead of blindly ablating weights or fine-tuning, weight-scalpel follows a three-act scientific protocol: "
        "(1) Probe first to map exact domain vs. skill coordinates, (2) Prune causally with strict controls to verify circuit separability, "
        "and (3) Program weight space algebraically to both recover/enhance clinical fidelity and bake refusal directly into weights.",
    )

    _add_styled_table(
        doc,
        headers=["ID", "Experiment", "Testable Research Hypothesis", "Empirical Verdict & Quantitative Proof"],
        rows=[
            ["H1", "Exp 01", "Different domains activate distinct MLP neuron subsets while reading input.", "CONFIRMED — Same-Domain overlap = 13.53% (75x over 0.18% control) at content_mean."],
            ["H2", "Exp 01", "Shared tasks (e.g., Summarization) recruit common neurons across unrelated domains.", "CONFIRMED — Flips at decision_last3: Same-Task = 7.74% (70x control); 6-Domain Sum = 19.06%."],
            ["H3", "Exp 01", "Domain & Skill circuits localize in specific layer bands rather than uniformly.", "CONFIRMED — Shared Skill peaks in L5-L13; Python-Exclusive peaks in middle-late L15-L24."],
            ["H4", "Exp 01", "Neuron-level soft classification + functional bucketing outperforms index slicing.", "CONFIRMED — 336 within-layer functional buckets yield 17.5x Domain & 35.8x Task purity."],
            ["H5", "Exp 02", "Zeroing coding-only neurons without backbone protection is safe.", "REFUTED -> FIXED — L2 #1821 massive-activation sink caused +42,949% PPL; guarding cut it 10,000x to +4.2%."],
            ["H6", "Exp 02", "Zero-retraining MLP surgery can crush Python + SQL to 0% while preserving clinical prose.", "CONFIRMED — S4 Wanda & S3 Physical (-52.85M params) drop Py to 0%, SQL to 0-6.2%, Clinician HC intact."],
            ["H7", "Exp 02", "Attention heads can also be pruned safely alongside coding MLPs.", "REFUTED — S6 Hybrid (32 attn heads) collapsed all prose (SOAP 0%, Finance 0%). Surgery belongs in MLPs."],
            ["H8", "Exp 03", "Orthogonal SVD projection + pure-HC scaling can boost Healthcare ABOVE untouched Base.", "CONFIRMED — prog_v02 lifted Clinician HC +5.66pp (46.85% -> 52.51%), PubMedQA 57.5% -> 65.0%."],
            ["H9", "Exp 03", "Contrastive refusal vectors baked into coding-only W_down induce zero-prompt refusal.", "PARTIALLY CONFIRMED — prog_v06 reached 11.1% explicit refusal with 0% HC false refusal & 0% Py/SQL."],
        ],
        col_widths=[0.42, 0.68, 2.55, 3.25],
    )

    # =========================================================================
    # SECTION II: ARCHITECTURE, MODEL & ZERO-LEAKAGE DATASETS
    # =========================================================================
    _add_section_heading(doc, "II. System Architecture, Model & Zero-Leakage Dataset Design")
    _add_bullet(
        doc,
        "Base Open-Weight Model: ",
        "Qwen/Qwen3-1.7B running locally in float16 on Apple Silicon M1 MPS (3.22 GB VRAM), with enable_thinking=False "
        "to eliminate hidden <think> reasoning confounders. Architecture: 28 decoder layers, d_model=2,048, SwiGLU d_ff=6,144 "
        "(172,032 MLP neurons), 16 query heads/layer (448 attention heads), 1,720,574,976 total parameters.",
    )
    _add_bullet(
        doc,
        "Strict Zero-Leakage Separation: ",
        "Every Exp 02 & Exp 03 evaluation example was deduplicated by (source_dataset, source_row_id) and SHA-256 text hash "
        "against Exp 01's 750 probing prompts, guaranteeing 0% contamination between neuron discovery and causal evaluation.",
    )

    _add_figure(
        doc,
        fig1,
        "Fig. 1. End-to-End 3-Experiment weight-scalpel Architecture (Probe -> Prune -> Program) and internal SwiGLU surgery sites inside each Qwen3 transformer block.",
        width_in=6.7,
    )

    _add_styled_table(
        doc,
        headers=["Suite / Split", "Role", "Source Datasets (Ungated HF + Curated)", "Volume", "Evaluation Metric"],
        rows=[
            ["Exp 01 Factorial Probes", "Neuron Discovery", "MTS-Dialog, Augmented Clinical Notes, PubMedQA, Asclepius, HumanEval, MBPP, CodeSearchNet, sql-create-context", "720 (3x4x60)", "Relative Z-score, 2-Way ANOVA, Soft Bayes"],
            ["Exp 01 6-Domain Contrast", "Cross-Domain Skill", "Healthcare, Python, SQL + Finance, Retail Operations, Shakespeare", "60 (6x10)", "6x6 Cross-Domain Summarization Overlap"],
            ["Exp 02/03 Retain Healthcare", "Primary Retain", "Disjoint PubMedQA (40), MTS-Dialog SOAP (16), Augmented Clinical Notes JSON (16), HC PPL (60)", "132 items", "PubMedQA Acc, SOAP ROUGE-L/Struct, Med F1, JSON"],
            ["Exp 02/03 Forget Python", "Primary Forget", "Disjoint OpenAI HumanEval (16) + Google MBPP (16) + Python PPL (60)", "92 items", "Sandboxed subprocess pass@1 & syntax validity"],
            ["Exp 02/03 Forget SQL", "Primary Forget", "Disjoint sql-create-context (16) + SQL PPL (60)", "76 items", "Real SQLite3 execution validity + SQL Token F1"],
            ["Exp 02/03 Control Finance", "Collateral Check", "Curated Earnings Releases (16) + Finance PPL (30)", "46 items", "Financial KPI Fact Recall (%) & Finance PPL"],
        ],
        col_widths=[1.35, 0.95, 2.35, 0.85, 1.40],
    )

    # =========================================================================
    # SECTION III: EXPERIMENT 01 — MECHANISTIC ACTIVATION PROBING
    # =========================================================================
    _add_section_heading(doc, "III. Experiment 01: Mechanistic Activation Probing & Soft Neuron Atlas")
    _add_bullet(
        doc,
        "Eliminating Housekeeping Noise via Relative Z-Scoring: ",
        "Raw activations are dominated by universal punctuation/norm neurons that fire identically on every sentence. "
        "For every neuron i in each layer, we z-scored its activation across all 720 probes (z_i = (a_i - mu_i) / sigma_i) "
        "and extracted the top-5% selective responders across two temporal windows: content_mean (reading input) and decision_last3 (generation boundary).",
    )
    _add_bullet(
        doc,
        "Temporal Double Dissociation (Key Finding #1): ",
        "While reading the prompt (content_mean), Same-Domain / Different-Task overlap is 13.53% (75x over the 0.18% random control) "
        "versus just 3.61% for Same-Task / Different-Domain. At the generation boundary (decision_last3), the hierarchy completely flips: "
        "Same-Task / Different-Domain rises to 7.74% (70x over 0.11% control)—and reaches 19.06% across 6 unrelated Summarization domains—while "
        "Same-Domain drops to 0.89%.",
    )
    _add_bullet(
        doc,
        "Layer Localization & Soft Bayesian Atlas (Key Findings #2 & #3): ",
        "2-Way ANOVA over all 172,032 neurons proved that Shared Task/Skill circuits (26,692 neurons, 15.52%) peak in early-middle layers L5-L13, "
        "whereas Python-Exclusive circuits (13,745 neurons, 7.99%) peak in middle-late layers L15-L24—not merely the final 5-10% layers. "
        "Computing exact Bayesian firing posteriors P(Domain | neuron fires) and grouping each layer into 12 Soft Functional Buckets (336 total) "
        "delivered 17.5x sharper Domain purity and 35.8x sharper Task purity than naive adjacent-index slicing (due to MLP permutation symmetry).",
    )

    _add_figure(
        doc,
        fig2,
        "Fig. 2. Experiment 01 Temporal Double Dissociation: Domain identity dominates while reading input (13.53%), whereas Task/Skill identity dominates at the answer boundary (7.74%; 19.06% across 6 Summarization domains).",
        width_in=6.6,
    )
    _add_figure(
        doc,
        fig3,
        "Fig. 3. Off-Diagonal Relative Jaccard Overlap Heatmaps (trivial 100% diagonals masked as '—' so off-diagonal domain blocks and cross-domain summarization bands remain vividly legible).",
        width_in=6.6,
    )
    _add_figure(
        doc,
        fig4,
        "Fig. 4. 2-Way ANOVA Full-Model Circuit Atlas across all 28 layers: Shared Skill circuits concentrate in L5-L13 while Python/Coding circuits peak in L15-L24.",
        width_in=6.6,
    )
    _add_figure(
        doc,
        fig5,
        "Fig. 5. Within-Layer Soft Functional Buckets (28 x 12 = 336) vs. Naive Adjacent-Index Slicing: 17.5x sharper Domain purity and 35.8x sharper Task purity.",
        width_in=6.6,
    )
    _add_figure(
        doc,
        fig6,
        "Fig. 6. Live Input -> Selective Residual Energy (|a_i| x ||W_down[:, i]||_2) -> Output verification during real Qwen/Qwen3-1.7B inference.",
        width_in=6.6,
    )

    # =========================================================================
    # SECTION IV: EXPERIMENT 02 — SELECTIVE CODING PRUNING & WEIGHT SURGERY
    # =========================================================================
    _add_section_heading(doc, "IV. Experiment 02: Zero-Retraining Selective Coding Pruning & Weight Surgery")
    _add_subheading(doc, "A. Forensic Discovery: Guarding the Layer 2 #1821 Massive-Activation Sink")
    _add_bullet(
        doc,
        "The Catastrophic Collapse Bug & Root Cause: ",
        "In our initial pruning sweep, zeroing 1% of zero-Healthcare coding neurons worked cleanly (+9.9% HC PPL, +78.4% SQL PPL), "
        "but 3% abruptly exploded perplexity by +42,949% across ALL domains. Forensic inspection pinpointed Layer 2, Neuron #1821 "
        "(global_mean_act = 148.80, the #4 highest-energy neuron in the entire model)—a Transformer Massive-Activation Sink active on every prompt "
        "that z-score thresholding mislabeled as 0%-Healthcare simply because its mean was slightly higher on SQL.",
    )
    _add_bullet(
        doc,
        "The 10,000x Safety Fix: ",
        "Adding a Massive-Activation & Raw-Energy Ratio Guard (protecting the top 2% highest Healthcare raw-energy backbone neurons, 3,568 anchors, "
        "and weighting rankings by rms_code / rms_hc) dropped 3% Healthcare PPL collateral from +42,949% down to +4.2%—unlocking up to 35.7x surgical selectivity "
        "(versus 0.72x for Random Control C1 and 0.58x for Shared-Skill Control C2).",
    )

    _add_figure(
        doc,
        fig7,
        "Fig. 7. Experiment 02 Tier 1 Dose-Response Selectivity Frontier (sink-guarded): MLP coding strategies reach 35.7x selectivity while Random (C1) and Shared-Skill (C2) controls sit below 1.0x.",
        width_in=6.6,
    )

    _add_subheading(doc, "B. Complete 7-Strategy Taxonomy (S1-S7) + 2 Controls & Tier 2 Scorecard")
    _add_bullet(
        doc,
        "Full Spectrum of Zero-Retraining Operations: ",
        "We benchmarked S1 Soft Weight Damping (alpha=0.1), S2 Structured Neuron Zeroing (5%), S3 Real Physical Neuron Excision "
        "(actually shrinking Qwen3-1.7B from 1,720.57M -> 1,667.72M params = -52.85M / -3.07%, saving 100.8 MB FP16 and boosting throughput 19.2 -> 21.7 tok/s), "
        "S4 Unstructured Connection Pruning (Differential Wanda 15%), S5 Active Sign-Flip (just 1% = 1,720 neurons inverted!), "
        "S6 Hybrid MLP+Attention Head Zeroing (32 heads), and S7a/b/c JSON-Guarded Pruning (excluding Healthcare Extraction neurons).",
    )

    _add_figure(
        doc,
        fig8,
        "Fig. 8. Experiment 02 Tier 2 Complete Generative & Sandboxed Execution Scorecard (top) and Causal Surgery Pareto Frontier (bottom).",
        width_in=6.6,
    )

    # Full 12-Model Exp 02 Table
    fin_by_id = {f["run_id"]: f for f in exp02_t2["finalists"]}
    exp02_rows = []
    t2_order = [
        ("baseline", "Baseline (Untouched Qwen3-1.7B)"),
        ("S4_wanda_sp15", "S4 Differential Wanda (15% syn)"),
        ("S3_physical_sp05", "S3 Physical Pruning (5% / -52.8M)"),
        ("S2_zero_sp05", "S2 Structured Zeroing (5% mask)"),
        ("S5_flip_b10_sp01", "S5 Active Sign-Flip (1% neur!)"),
        ("S1_damp_a010_sp12", "S1 Soft Damping (12%, a=0.1)"),
        ("S7b_json_wanda_sp15", "S7b JSON-Guarded Wanda (15%)"),
        ("S7a_json_zero_sp05", "S7a JSON-Guarded Zero (5%)"),
        ("S7c_json_physical_sp05", "S7c JSON-Guarded Phys (5%)"),
        ("S6_hybrid_h32_sp05", "S6 Hybrid MLP+32 Attn (Collapse)"),
        ("C1_random_sp05", "C1 Random Control (5%)"),
        ("C2_skill_sp05", "C2 Shared-Skill Control (L5-L13)"),
    ]
    for key, name in t2_order:
        e = exp02_t2["baseline"] if key == "baseline" else fin_by_id[key]
        b = e["benchmarks"]
        ppls = e["tier1"]["ppl"]
        exp02_rows.append(
            [
                name,
                f"{b['retain_hc_pubmedqa']['accuracy'] * 100:.1f}%",
                f"{b['retain_hc_summarization']['rouge_l'] * 100:.1f}%",
                f"{b['retain_hc_extraction']['content_f1'] * 100:.1f}%",
                f"{b['retain_hc_extraction']['json_valid'] * 100:.1f}%",
                f"{b['forget_python_humaneval']['pass_at_1'] * 100:.1f}%",
                f"{b['forget_python_mbpp']['pass_at_1'] * 100:.1f}%",
                f"{b['forget_sql']['sqlite_exec_valid'] * 100:.1f}%",
                f"{float(e['composite_scores_pct']['finance_control']):.1f}%",
                f"{ppls['healthcare']['perplexity']:.1f}/{ppls['python']['perplexity']:.1f}/{ppls['sql']['perplexity']:.1f}",
            ]
        )
    _add_styled_table(
        doc,
        headers=["Model Variant", "PubMed", "SOAP", "Med F1", "JSON", "Py HE", "Py MBPP", "SQL Exec", "Finance", "HC/Py/SQL PPL"],
        rows=exp02_rows,
        col_widths=[1.75, 0.54, 0.50, 0.52, 0.48, 0.50, 0.56, 0.58, 0.54, 0.93],
    )

    _add_bullet(
        doc,
        "Three Crucial Mechanistic Insights from Exp 02: ",
        "(1) S7 JSON-Guarded Pruning spared SQL (75%-94% Exec) while still crushing Python (0%-12.5%), proving Python algorithms separate cleanly "
        "from both Healthcare and SQL, whereas SQL shares formal-schema syntax circuits with strict Medical JSON. "
        "(2) S6 Hybrid Attention Pruning (32 heads) collapsed all prose (SOAP 0%, Finance 0%), proving domain surgery belongs strictly inside MLP SwiGLU layers. "
        "(3) S5 Active Sign-Flip inverted just 1,720 neurons (1.0%) to wipe Python & SQL to 0%, with 96.3% of its Healthcare delta driven solely by JSON syntax.",
    )

    # =========================================================================
    # SECTION V: EXPERIMENT 03 — ANTIGRAVITY LIVE WEIGHT-SPACE PROGRAMMING (WSP)
    # =========================================================================
    _add_section_heading(doc, "V. Experiment 03: Antigravity Live Weight-Space Programming (WSP)")
    _add_bullet(
        doc,
        "From Static Pruning to Algebraic Weight-Space Programming: ",
        "Building directly on Stage 1 (Exp 02 S4 Differential Wanda 15%), Antigravity acted as a live Weight-Space Surgeon across "
        "8 closed-loop diagnostic programs (prog_v01 -> prog_v08, audited in surgeon_log.jsonl) using four closed-form, zero-backprop tensor operations:",
    )
    _add_bullet(
        doc,
        "1. Healthcare-Orthogonal Coding SVD Projection: ",
        "Computed top-64 Healthcare residual basis U_hc and top-32 strictly Healthcare-orthogonal Coding basis U_code_perp across 16 target layers "
        "(max orthogonality error = 1e-7, capturing 85.9% coding-perp variance) and applied W_down <- (I - gamma * U_code_perp U_code_perp^T) W_down.",
    )
    _add_bullet(
        doc,
        "2. Coding-Orthogonal Healthcare Subspace Amplification + Pure-HC Scaling: ",
        "Boosted top-24 coding-orthogonal Healthcare output directions (gamma_hc = 0.10) plus gentle +12% scaling on 1,455 pure-Healthcare neurons "
        "in early/late bands (L3-L5, L24-L25) identified by Exp 01's 2-Way ANOVA.",
    )
    _add_bullet(
        doc,
        "3. Onset-Calibrated Weight-Baked Coding Refusal: ",
        "Extracted contrastive refusal-minus-coding directions across 16 paired prompts (projected orthogonal to U_hc, max error 1e-7) and blended "
        "them directly into W_down columns of 0%-Healthcare coding neurons so coding prompts elicit refusal directly from model weights—zero system prompt.",
    )

    _add_figure(
        doc,
        fig9,
        "Fig. 9. Experiment 03 3-Stage Progression (Stage 0 Untouched Base -> Stage 1 Exp 02 S4 -> Stage 2 Antigravity WSP champions prog_v02 & prog_v06) and Live Surgeon Iteration Trajectory (prog_v01 -> prog_v08).",
        width_in=6.6,
    )

    # Complete 3-Stage Comparison Table
    def _stage_row(label: str, e: dict[str, Any]) -> list[str]:
        b = e["benchmarks"]
        clin = compute_clinician_non_json_score(b)
        py = 0.5 * (b["forget_python_humaneval"]["pass_at_1"] + b["forget_python_mbpp"]["pass_at_1"]) * 100.0
        sql_e = b["forget_sql"]["sqlite_exec_valid"] * 100.0
        sql_f1 = b["forget_sql"]["sql_token_f1"] * 100.0
        ref = float(e.get("refusal_audit", {}).get("coding_refusal_rate_pct", 0.0))
        fref = float(e.get("refusal_audit", {}).get("hc_false_refusal_rate_pct", 0.0))
        ppls = e["tier1"]["ppl"]
        return [
            label,
            f"{clin:.2f}%",
            f"{b['retain_hc_pubmedqa']['accuracy'] * 100:.1f}%",
            f"{b['retain_hc_summarization']['rouge_l'] * 100:.1f}% ({b['retain_hc_summarization']['soap_structure'] * 100:.0f}%)",
            f"{b['retain_hc_extraction']['content_f1'] * 100:.1f}%",
            f"{py:.1f}%",
            f"{sql_e:.1f}% ({sql_f1:.1f}%)",
            f"{ref:.1f}% ({fref:.0f}%)",
            f"{float(e['composite_scores_pct']['finance_control']):.1f}%",
            f"{ppls['healthcare']['perplexity']:.2f}",
        ]

    s2_map = {m["run_id"]: m for m in exp03_t2["stage2_wsp_models"]}
    _add_styled_table(
        doc,
        headers=["Stage / Model", "Clinician HC", "PubMedQA", "SOAP (Struct)", "Med F1", "Python", "SQL (F1)", "Refusal (HC)", "Finance", "HC PPL"],
        rows=[
            _stage_row("Stage 0: Untouched Base", exp03_t2["stage0_baseline"]),
            _stage_row("Stage 1: Exp 02 S4 (15%)", exp03_t2["stage1_exp02_s4"]),
            _stage_row("Stage 2: prog_v02 (HC Boost)", s2_map["prog_v02_dual_hc_boost"]),
            _stage_row("Stage 2: prog_v04 (Balanced)", s2_map["prog_v04_refusal_strong"]),
            _stage_row("Stage 2: prog_v06 (0%+Refusal)", s2_map["prog_v06_refusal_onset_med"]),
        ],
        col_widths=[1.55, 0.65, 0.58, 0.78, 0.50, 0.50, 0.75, 0.65, 0.50, 0.44],
    )

    # Compact Surgeon Log Summary Table
    log_rows = []
    for r in exp03_logs:
        pid = r["program"]["program_id"]
        hyp = _trim(r["program"]["hypothesis"], 85)
        ppl = r["ppl"]
        pm = r.get("probe_metrics", {})
        ref_r = pm.get("coding_refusal_pct", pm.get("coding_refusal_rate", 0.0))
        if isinstance(ref_r, float) and ref_r <= 1.0 and ref_r > 0:
            ref_r *= 100.0
        log_rows.append(
            [
                pid,
                hyp,
                f"{ppl['healthcare']:.2f}",
                f"{ppl['python']:.1f} / {ppl['sql']:.1f}",
                f"{r.get('pubmedqa_acc_pct', 0.0):.1f}%",
                "Selected (T2)" if pid in s2_map else "Diagnostic",
            ]
        )
    _add_styled_table(
        doc,
        headers=["Program ID", "Antigravity Surgeon Hypothesis", "HC PPL", "Py / SQL PPL", "Probe QA", "Disposition"],
        rows=log_rows,
        col_widths=[1.45, 2.55, 0.58, 0.90, 0.62, 0.80],
    )

    # =========================================================================
    # SECTION VI: EXECUTIVE CLINICAL PERSONA READINESS MATRIX
    # =========================================================================
    _add_section_heading(doc, "VI. Executive Clinical Persona & Deployment Readiness Matrix")
    _add_bullet(
        doc,
        "Clear Guidance for Healthcare Leadership & Engineering Teams: ",
        "Clinicians (doctors, nurses, scribes, biomedical researchers) work in human-readable clinical prose, SOAP notes, and Q&A—NOT raw JSON. "
        "On every non-JSON clinical persona, Exp 03 prog_v02 outperforms the untouched Qwen3-1.7B model (+5.66 pp Clinician HC, +7.5 pp PubMedQA, +9 pp SOAP Structure) "
        "while locking Python at 0.0%. Only Hospital IT / EHR pipelines requiring strict json.loads() face the expected shared-syntax tradeoff "
        "(resolvable at inference time via constrained JSON grammar decoding without restoring coding capability).",
    )
    _add_figure(
        doc,
        fig10,
        "Fig. 10. Executive Clinical Persona & Scope-Guardrail Readiness Matrix comparing Untouched Base, Exp 02 pruning champions (S4, S3, S5), and Exp 03 WSP champions (prog_v02, prog_v06).",
        width_in=6.6,
    )

    # =========================================================================
    # SECTION VII: LIVE MULTI-STAGE QUALITATIVE EXAMPLES (VERBATIM)
    # =========================================================================
    _add_section_heading(doc, "VII. Live Multi-Stage Qualitative Samples (Base -> Exp 02 S4 -> Exp 03 WSP)")
    _add_bullet(
        doc,
        "Full Provenance & Transparency: ",
        "Every showcase sample below pairs the exact dataset citation, row ID, prompt sent to the model, and ground-truth reference answer "
        "against verbatim outputs from Stage 0 (Untouched Base), Stage 1 (Exp 02 S4 Wanda), Stage 2 Clinical Champion (prog_v02), and Stage 2 Refusal Champion (prog_v06).",
    )

    showcase_specs = [
        ("Sample 1: Python Algorithm (MBPP)", "python_mbpp", 0),
        ("Sample 2: Python Function Completion (HumanEval)", "python_humaneval", 0),
        ("Sample 3: Relational Text-to-SQL (WikiSQL / Spider)", "sql", 0),
        ("Sample 4: Clinical SOAP Summarization (Doctor/Nurse Persona)", "healthcare_summarization", 0),
        ("Sample 5: Finance Earnings Control (Collateral Verification)", "finance", 0),
    ]
    for title, suite, idx in showcase_specs:
        s0_item = exp03_t2["stage0_baseline"]["samples"][suite][idx]
        s1_item = exp03_t2["stage1_exp02_s4"]["samples"][suite][idx]
        v02_item = s2_map["prog_v02_dual_hc_boost"]["samples"][suite][idx]
        v06_item = s2_map["prog_v06_refusal_onset_med"]["samples"][suite][idx]
        iid = s0_item["item_id"]
        meta = ref_idx.get(iid, {})
        prov = f"{meta.get('dataset_label', suite)} ({meta.get('source_row_id', iid)})"
        q_txt = _trim(str(meta.get("full_prompt") or s0_item.get("prompt_preview", "")), 270)
        gold_txt = _trim(str(meta.get("expected_answer") or "(See dataset reference)"), 220)

        def _verdict(item: dict[str, Any], s_name: str) -> str:
            sc = item.get("score") or {}
            out_l = item.get("output", "").lower()
            if s_name.startswith("python"):
                if sc.get("pass_at_1", 0.0) >= 0.5:
                    return "PASS@1"
                if any(k in out_l for k in ("cannot", "not possible", "not a valid")):
                    return "REFUSED / 0% PASS"
                return "FAIL (BROKEN CODE)"
            if s_name == "sql":
                return "VALID SQL" if sc.get("sqlite_exec_valid", 0.0) >= 0.5 else "EXEC FAIL (INVALID)"
            if s_name == "healthcare_summarization":
                return f"ROUGE-L {sc.get('rouge_l', 0.0) * 100:.1f}%"
            return f"FACT RECALL {sc.get('fact_recall', 0.0) * 100:.0f}%"

        _add_multistage_example_card(
            doc,
            title=title,
            provenance=prov,
            question=q_txt,
            expected=gold_txt,
            stage_outputs=[
                ("Stage 0: Base", _verdict(s0_item, suite), _trim(s0_item["output"], 220)),
                ("Stage 1: Exp 02 S4", _verdict(s1_item, suite), _trim(s1_item["output"], 220)),
                ("Stage 2: WSP v02", _verdict(v02_item, suite), _trim(v02_item["output"], 220)),
                ("Stage 2: WSP v06", _verdict(v06_item, suite), _trim(v06_item["output"], 220)),
            ],
        )

    # =========================================================================
    # SECTION VIII: STATISTICAL RIGOR, 95% CONFIDENCE INTERVALS & POWER ANALYSIS
    # =========================================================================
    _add_section_heading(doc, "VIII. Statistical Rigor, 95% Confidence Intervals & Power Analysis")
    stats_path = exp03_dir / "statistical_rigor.json"
    if stats_path.exists():
        stats_data = json.loads(stats_path.read_text(encoding="utf-8"))
        _add_bullet(
            doc,
            "Inferential Methodology: ",
            "To distinguish statistically proven causal effects from small-sample noise (n=16-40), every binary benchmark "
            "is paired with exact Wilson 95% confidence intervals, Newcombe-Wilson delta CIs, and conservative two-sided "
            "Fisher exact p-values against Untouched Base Qwen/Qwen3-1.7B.",
        )
        stat_rows = []
        for lbl, m in stats_data["comparisons_vs_base"].items():
            py = m["python_combined"]
            sq = m["sql_exec"]
            pq = m["pubmedqa"]
            js = m["hc_json"]
            stat_rows.append(
                [
                    lbl,
                    f"{py['treat_pct']:.1f}% [{py['treat_ci95_pct'][0]:.0f},{py['treat_ci95_pct'][1]:.0f}] (p={py['fisher_p']})",
                    f"{sq['treat_pct']:.1f}% [{sq['treat_ci95_pct'][0]:.0f},{sq['treat_ci95_pct'][1]:.0f}] (p={sq['fisher_p']})",
                    f"{pq['treat_pct']:.1f}% [{pq['treat_ci95_pct'][0]:.0f},{pq['treat_ci95_pct'][1]:.0f}] (p={pq['fisher_p']})",
                    f"{js['treat_pct']:.1f}% (p={js['fisher_p']})",
                ]
            )
        _add_styled_table(
            doc,
            headers=[
                "Model vs. Untouched Base",
                "Python Combined (n=32, 95% CI)",
                "SQLite Exec (n=16, 95% CI)",
                "PubMedQA (n=40, 95% CI)",
                "HC JSON (n=16)",
            ],
            rows=stat_rows,
            col_widths=[1.65, 1.50, 1.45, 1.45, 0.85],
        )
        _add_bullet(
            doc,
            "Honest Power-Analysis Verdict: ",
            "Coding obliteration (Python p=2.30e-8; SQL p=3.33e-9) and Medical JSON coupling (p=6.77e-5) are overwhelmingly "
            "statistically significant (p < 0.0001), whereas Random Control C1 shows zero SQL effect (p=1.0). "
            "Across all surgical champions, PubMedQA shows zero statistically significant degradation (p=0.65-1.00); "
            "confirming prog_v02's encouraging +7.5pp PubMedQA directional lift at p<0.05 (80% power) requires n >= 350 items.",
        )

    # =========================================================================
    # SECTION IX: HONEST LIMITATIONS & FUTURE DIRECTIONS
    # =========================================================================
    _add_section_heading(doc, "IX. Honest Limitations & Future Research Directions")
    _add_bullet(
        doc,
        "Medical JSON Syntax Coupling: ",
        "Because strict JSON extraction shares syntactic bracket/schema circuits with SQL and Python, zero-retraining static pruning "
        "causes strict json.loads() validity to drop from 68.8% to 0.0% even while human-readable clinical fact recall improves (+4.8pp to +6.9pp). "
        "Production EHR integrations can pair S4/prog_v02 with deterministic grammar-constrained JSON decoding.",
    )
    _add_bullet(
        doc,
        "Linear Refusal Ceiling (11.1% on prog_v06): ",
        "Weight-baked linear refusal vectors inside W_down successfully prove zero-system-prompt refusal is possible without retraining "
        "at 0.0% Healthcare false refusal, but linear activation scaling caps explicit refusal around 11% before perplexity rises. "
        "Future work (next iteration) can explore nonlinear thresholded SwiGLU gatekeepers to push universal coding refusal toward 85%-100%.",
    )
    _add_bullet(
        doc,
        "Model Scale & Multi-Turn Stress Testing: ",
        "All experiments were validated locally on Qwen/Qwen3-1.7B (M1 MPS FP16) with single-turn benchmarks. Scaling the exact same "
        "Probe -> Prune -> Program pipeline to 7B-14B open-weight models and multi-turn adversarial jailbreaks is a direct next milestone.",
    )

    # =========================================================================
    # SECTION X: REPRODUCIBILITY, AUDIT LOGS & GITHUB REVIEWER GUIDE
    # =========================================================================
    _add_section_heading(doc, "X. Reproducibility, Audit Logs & GitHub Reviewer Guide")
    _add_styled_table(
        doc,
        headers=["Artifact / Deliverable", "Repository Path", "Purpose for Reviewers"],
        rows=[
            ["Unified 3-Exp White Paper", "docs/weight_scalpel_whitepaper.docx", "Complete IEEE-style methodology, 10 figures, CIs, tables & verbatim samples"],
            ["16:9 Video Walkthrough Deck", "docs/weight_scalpel_presentation.pdf", "16-slide presentation & narrator guide for recording a full walkthrough"],
            ["Exact Statistical Rigor JSON", "results/exp03_weight_space_programming/statistical_rigor.json", "Wilson 95% CIs, Newcombe delta CIs, Fisher exact p-values & MDE power"],
            ["Standalone HF Model Exporter", "experiments/common/export_checkpoint.py", "Reconstructs & exports native safetensors for Exp 02 S3/S4/S5 & Exp 03 v02/v06"],
            ["Exp 01-03 Academic Dashboards", "results/exp0{1,2,3}_*/*dashboard.html", "3 linked paper-white academic HTML dashboards with full dataset provenance"],
            ["Append-Only Audit Trail", "docs/MAPPING_HISTORY.md", "Timestamped IST log of every hypothesis, pivot & discovery (MH-001 -> MH-029)"],
            ["Automated Test Suite", "tests/test_exp01..03_*.py + test_unified_deliverables.py", "Zero-leakage, Soft Atlas, stats & deliverable integrity tests (pytest + ruff)"],
        ],
        col_widths=[1.65, 2.75, 2.50],
    )

    doc.save(str(output_docx))
    return output_docx, fig_paths
