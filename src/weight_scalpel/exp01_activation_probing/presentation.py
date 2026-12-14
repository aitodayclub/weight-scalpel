"""12-Slide 16:9 Widescreen Presentation PDF Generator for Video Walkthroughs (weight-scalpel)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

matplotlib.use("Agg")

# Palette matching whitepaper & interactive dashboard
NAVY = "#0F2952"
DARK_BG = "#0B162C"
BLUE = "#1D4ED8"
SKY = "#0284C7"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"
HC_COL = "#059669"
PY_COL = "#E11D48"
SQL_COL = "#D97706"
SKILL_COL = "#7C3AED"

TOTAL_SLIDES = 12


def _new_slide(
    slide_num: int,
    section_tag: str,
    title: str,
    subtitle: str = "",
) -> tuple[plt.Figure, plt.Axes]:
    """Create a clean 16:9 widescreen slide canvas (13.333 x 7.5 in)."""
    fig = plt.figure(figsize=(13.333, 7.5), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top sleek accent bar
    ax.add_patch(patches.Rectangle((0, 0.985), 1, 0.015, facecolor=NAVY, edgecolor="none"))
    ax.add_patch(
        patches.Rectangle(
            (0, 0.985), slide_num / TOTAL_SLIDES, 0.015, facecolor=SKY, edgecolor="none"
        )
    )

    # Section pill badge + Title
    ax.text(
        0.04,
        0.942,
        section_tag.upper(),
        fontsize=8.5,
        fontweight="bold",
        color=BLUE,
        va="center",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE"},
    )
    ax.text(
        0.04,
        0.885,
        title,
        fontsize=20.5,
        fontweight="bold",
        color=NAVY,
        va="center",
    )
    if subtitle:
        ax.text(
            0.04,
            0.838,
            subtitle,
            fontsize=11.0,
            color=MUTED,
            va="center",
        )
    ax.plot([0.04, 0.96], [0.808, 0.808], color="#E2E8F0", lw=1.2)

    # Bottom footer bar
    ax.plot([0.04, 0.96], [0.055, 0.055], color="#E2E8F0", lw=1.0)
    ax.text(
        0.04,
        0.028,
        "weight-scalpel  |  Stage 1: Mechanistic Activation Investigation (Qwen/Qwen3-1.7B)",
        fontsize=8.5,
        color=MUTED,
        va="center",
    )
    ax.text(
        0.96,
        0.028,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        fontsize=8.8,
        fontweight="bold",
        color=NAVY,
        ha="right",
        va="center",
    )
    return fig, ax


def _card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    accent: str = BLUE,
    bg: str = LIGHT_BG,
    title_size: float = 11.8,
    body_size: float = 9.8,
) -> None:
    """Draw a clean rounded presentation card with full-width wrapped bullets."""
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=bg,
            edgecolor=BORDER,
            linewidth=1.1,
        )
    )
    ax.add_patch(
        patches.Rectangle((x, y + h - 0.011), w, 0.011, facecolor=accent, edgecolor="none")
    )
    ax.text(
        x + 0.016,
        y + h - 0.028,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    curr_y = y + h - 0.068
    line_step = 0.026 * (body_size / 9.8)
    para_gap = 0.009
    wrap_chars = max(34, int(w * 168 * (9.8 / body_size)))
    for line in lines:
        wrapped = textwrap.wrap(line, width=wrap_chars)
        for wi, wline in enumerate(wrapped):
            prefix = "•  " if wi == 0 else "    "
            ax.text(
                x + 0.016,
                curr_y,
                prefix + wline,
                fontsize=body_size,
                color=SLATE,
                va="top",
            )
            curr_y -= line_step
        curr_y -= para_gap


def _kpi_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    value: str,
    hint: str,
    accent: str,
    bg: str = "#F8FAFC",
) -> None:
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=bg,
            edgecolor=accent,
            linewidth=1.4,
        )
    )
    ax.text(
        x + 0.014,
        y + h - 0.025,
        label.upper(),
        fontsize=8.0,
        fontweight="bold",
        color=MUTED,
        va="top",
    )
    ax.text(
        x + 0.014, y + h * 0.48, value, fontsize=20.0, fontweight="bold", color=accent, va="center"
    )
    ax.text(x + 0.014, y + 0.018, hint, fontsize=8.4, color=SLATE, va="bottom")


def _draw_table_slide(
    ax: plt.Axes,
    x: float,
    y_top: float,
    col_widths: list[float],
    headers: list[str],
    rows: list[list[str]],
    row_h: float = 0.095,
    header_h: float = 0.062,
    font_size: float = 9.5,
) -> None:
    # Header
    cx = x
    for j, htext in enumerate(headers):
        w = col_widths[j]
        ax.add_patch(
            patches.Rectangle(
                (cx, y_top - header_h), w, header_h, facecolor=NAVY, edgecolor="#FFFFFF", lw=0.8
            )
        )
        ax.text(
            cx + 0.01,
            y_top - header_h / 2,
            htext,
            fontsize=font_size,
            fontweight="bold",
            color="#FFFFFF",
            va="center",
        )
        cx += w

    # Rows
    cy = y_top - header_h
    for i, rvals in enumerate(rows):
        cy -= row_h
        bg = "#F8FAFC" if i % 2 == 1 else "#FFFFFF"
        cx = x
        for j, val in enumerate(rvals):
            w = col_widths[j]
            ax.add_patch(
                patches.Rectangle((cx, cy), w, row_h, facecolor=bg, edgecolor="#E2E8F0", lw=0.7)
            )
            wrapped = "\n".join(textwrap.wrap(val, width=max(14, int(w * 112))))
            col_txt = NAVY if j == 0 else SLATE
            if val in {"REJECTED", "CONFIRMED"}:
                col_txt = PY_COL if val == "REJECTED" else HC_COL
            ax.text(
                cx + 0.01,
                cy + row_h / 2,
                wrapped,
                fontsize=font_size - 0.3,
                fontweight="bold" if (j == 0 or val in {"REJECTED", "CONFIRMED"}) else "normal",
                color=col_txt,
                va="center",
                linespacing=1.22,
            )
            cx += w


def _place_image(fig: plt.Figure, img_path: Path, rect: list[float]) -> None:
    """Embed a 300-DPI PNG cleanly preserving aspect ratio inside rect [left, bottom, w, h]."""
    img = mpimg.imread(str(img_path))
    ax_img = fig.add_axes(rect)
    ax_img.imshow(img)
    ax_img.axis("off")


def _save_slide(pdf: PdfPages, fig: plt.Figure, preview_dir: Path | None, slide_num: int) -> None:
    pdf.savefig(fig, dpi=180)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"slide_{slide_num:02d}.png", dpi=130)
    plt.close(fig)


def build_presentation_pdf(
    results_dir: Path,
    figures_dir: Path,
    output_pdf: Path,
    preview_dir: Path | None = None,
) -> Path:
    """Build the 12-slide 16:9 widescreen presentation PDF for video walkthroughs."""
    showcases = json.loads((results_dir / "showcase_traces.json").read_text(encoding="utf-8"))

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(output_pdf)) as pdf:
        # =====================================================================
        # SLIDE 1: TITLE SLIDE (DARK NAVY EXECUTIVE HERO)
        # =====================================================================
        fig = plt.figure(figsize=(13.333, 7.5), dpi=180)
        fig.patch.set_facecolor(DARK_BG)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Geometric subtle accent bands
        ax.add_patch(patches.Rectangle((0, 0), 0.018, 1.0, facecolor=SKY, edgecolor="none"))
        ax.add_patch(
            patches.Rectangle((0.018, 0), 0.006, 1.0, facecolor=SKILL_COL, edgecolor="none")
        )
        ax.add_patch(
            patches.Rectangle((0.08, 0.25), 0.84, 0.003, facecolor="#1E3A8A", edgecolor="none")
        )

        ax.text(
            0.08,
            0.80,
            "STAGE 1  •  MECHANISTIC ACTIVATION INVESTIGATION",
            fontsize=11.0,
            fontweight="bold",
            color="#38BDF8",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#172554", "edgecolor": "#38BDF8"},
        )
        ax.text(0.08, 0.64, "weight-scalpel", fontsize=44.0, fontweight="bold", color="#FFFFFF")
        ax.text(
            0.08,
            0.50,
            "Do Open-Weight SLMs Use Different Neurons for Different Domains vs. Tasks?",
            fontsize=19.5,
            fontweight="bold",
            color="#DBEAFE",
        )
        ax.text(
            0.08,
            0.41,
            "A Layer-by-Layer, Neuron-by-Neuron Investigation of Qwen/Qwen3-1.7B\n"
            "Laying the Empirical Foundation for Selective Capability Unlearning, Pruning & Distillation",
            fontsize=12.8,
            color="#94A3B8",
            linespacing=1.45,
        )

        pills = [
            ("MODEL", "Qwen/Qwen3-1.7B"),
            ("SCOPE", "28 Layers · 172k MLP"),
            ("PROBES", "720 (3x4) + 30 (6-Dom)"),
            ("HARDWARE", "M1 Air · 16 GB · fp16"),
        ]
        for idx, (k, v) in enumerate(pills):
            px = 0.08 + idx * 0.215
            ax.add_patch(
                patches.FancyBboxPatch(
                    (px, 0.11),
                    0.195,
                    0.105,
                    boxstyle="round,pad=0.004,rounding_size=0.012",
                    facecolor="#12213F",
                    edgecolor="#2563EB",
                    lw=1.1,
                )
            )
            ax.text(px + 0.012, 0.185, k, fontsize=8.0, fontweight="bold", color="#60A5FA")
            ax.text(px + 0.012, 0.135, v, fontsize=9.8, fontweight="bold", color="#F8FAFC")

        ax.text(
            0.92,
            0.04,
            "github.com/aitodayclub/weight-scalpel   •   Dec 2026",
            fontsize=9.2,
            color="#64748B",
            ha="right",
        )
        _save_slide(pdf, fig, preview_dir, 1)

        # =====================================================================
        # SLIDE 2: PROBLEM STATEMENT & THOUGHT PROCESS
        # =====================================================================
        fig, ax = _new_slide(
            2,
            "1. The Thought Process",
            "Problem Statement: Look Inside the Brain Before Picking Up the Scalpel",
            "Why we separated Activation Investigation (Stage 1) from Selective Capability Unlearning (Stage 2)",
        )
        _card(
            ax,
            0.04,
            0.44,
            0.44,
            0.33,
            "The Ultimate Goal (Healthcare-Centric SLM)",
            [
                "Start with an open-weight SLM capable in both Healthcare & Coding.",
                "Keep Healthcare skills (medical extraction, discharge note summarization, clinical QA) at 100% baseline parity.",
                "Suppress non-medical capabilities (e.g., Python/SQL coding) down to garbage / out-of-context output.",
            ],
            accent=HC_COL,
            bg="#F0FDF4",
        )
        _card(
            ax,
            0.52,
            0.44,
            0.44,
            0.33,
            "The Hidden Danger of Blind Weight Editing",
            [
                "Suppose we blindly erase every neuron that fires on a Python prompt.",
                "What if 'Summarization' or 'Inference' neurons are SHARED across Python and Healthcare?",
                "Blind editing risks catastrophic collateral damage to clinical note summarization & patient QA!",
            ],
            accent=PY_COL,
            bg="#FFF1F2",
        )
        _card(
            ax,
            0.04,
            0.10,
            0.92,
            0.29,
            "Our Two-Stage Research Stack Strategy",
            [
                "STAGE 1 (weight-scalpel — This Presentation): Pure mechanistic investigation. Measure EXACTLY which neurons fire for Domains (Healthcare, Python, SQL, Finance, Retail, Shakespeare) vs. Tasks (Summarization, Extraction, QA, Generation).",
                "STAGE 2 (28_SLM_Unlearn — Next Project): Use Stage 1's verified 172,032-neuron attribution map (neuron_masks.npz) to execute surgical unlearning via Retraining or Weight-Space Programming.",
            ],
            accent=BLUE,
            bg="#EFF6FF",
        )
        _save_slide(pdf, fig, preview_dir, 2)

        # =====================================================================
        # SLIDE 3: HYPOTHESES & EMPIRICAL VERDICTS
        # =====================================================================
        fig, ax = _new_slide(
            3,
            "2. Hypotheses",
            "What We Set Out to Test (Null vs. Alternative Hypotheses)",
            "Structured as falsifiable mechanistic claims tested across 172,032 MLP neurons & 448 attention heads",
        )
        _draw_table_slide(
            ax,
            0.04,
            0.76,
            [0.12, 0.28, 0.23, 0.25, 0.08],
            [
                "ID",
                "Hypothesis (Plain English)",
                "Experimental Test",
                "Measured Evidence",
                "Verdict",
            ],
            [
                [
                    "H0 (Null)",
                    "Neurons fire broadly & uniformly across domains and tasks; no clean separation exists.",
                    "Compare Top-5% Relative Z overlap against Diff-Domain/Diff-Task control.",
                    "Same-Domain is 75x control (13.53% vs. 0.18%); Same-Task is 70x control (7.74% vs. 0.11%).",
                    "REJECTED",
                ],
                [
                    "H1 (Domain)",
                    "Distinct neuron sets fire preferentially for Healthcare vs. Python vs. SQL.",
                    "Content-mean overlap, 2-Way ANOVA (eta^2_domain), & live residual energy.",
                    "Domain explains 2.8x more variance than Task (0.285 vs. 0.101); HC vs. Py overlap = 0.1%.",
                    "CONFIRMED",
                ],
                [
                    "H2 (Skill)",
                    "Performing the SAME task (e.g. Summarization) fires shared skill neurons across domains.",
                    "Decision-boundary (last-3 tokens) overlap across 3 domains & 6 Summarization domains.",
                    "Task flips to dominate at answering: 7.74% (3 doms), 19.06% (6 doms); L09:#1113 = 98.5% Sum.",
                    "CONFIRMED",
                ],
                [
                    "H3 (Scalpel)",
                    "Every single neuron can be soft-classified by Domain & Task probability to isolate clean targets.",
                    "Laplace-smoothed Bayes posteriors on all 172,032 neurons + within-layer buckets.",
                    "13,745 Python-Exclusive neurons (<0.6% HC energy) cleanly separated from 26,692 Shared-Skill neurons.",
                    "CONFIRMED",
                ],
            ],
            row_h=0.135,
            font_size=9.5,
        )
        _save_slide(pdf, fig, preview_dir, 3)

        # =====================================================================
        # SLIDE 4: MODEL & CONTROLLED DATASET DESIGN
        # =====================================================================
        fig, ax = _new_slide(
            4,
            "3. Model & Datasets",
            "Local M1 Setup: Qwen/Qwen3-1.7B + 750 Controlled Probes",
            "Eliminating confounders (thinking tokens, prompt wording, HIPAA gates) on an Apple M1 MacBook Air",
        )
        _card(
            ax,
            0.04,
            0.12,
            0.41,
            0.65,
            "Why Qwen/Qwen3-1.7B on M1 Air (16 GB)",
            [
                "Dual Baseline Strength: Strong in BOTH Python (72.6% HumanEval) and clinical NLP—essential so coding circuits actually exist to probe.",
                "Unquantized fp16 PyTorch Weights: Uses only 3.22 GB MPS memory (27x faster than CPU, 2x faster than bf16 on M1).",
                "Full Model Coverage: 28 layers x 6,144 MLP neurons = 172,032 neurons (1.06B weights) + 448 heads (350M weights) = 82% of all parameters.",
                "Clean Probing Control: Apache 2.0 ungated, enable_thinking=False so no <think> blocks distort token alignment.",
            ],
            accent=NAVY,
            bg="#F8FAFC",
            body_size=10.0,
        )
        _draw_table_slide(
            ax,
            0.48,
            0.77,
            [0.18, 0.13, 0.17],
            ["Domain", "Probes", "Open-Access Source"],
            [
                [
                    "Healthcare (T1–T4)",
                    "240 (60/task)",
                    "medical-soap, augmented-clinical-notes, Asclepius",
                ],
                ["Python (T1–T4)", "240 (60/task)", "code_x_glue (python), MBPP sanitized"],
                ["SQL (T1–T4)", "240 (60/task)", "sql-create-context (schema + SQL)"],
                ["Finance (T1 Sum)", "10", "Earnings, Fed rates, credit & FX"],
                ["Retail Ops (T1 Sum)", "10", "Fulfillment, markdowns, cold-chain"],
                ["Shakespeare (T1 Sum)", "10", "Sonnets & dramatic soliloquies"],
            ],
            row_h=0.072,
            header_h=0.052,
            font_size=8.8,
        )
        _card(
            ax,
            0.48,
            0.12,
            0.48,
            0.14,
            "Zero Wording Confounders",
            [
                "Every row in the 3x4 + 6-Domain matrix uses the EXACT SAME instruction template across all domains.",
            ],
            accent=HC_COL,
            bg="#F0FDF4",
            title_size=10.8,
            body_size=9.6,
        )
        _save_slide(pdf, fig, preview_dir, 4)

        # =====================================================================
        # SLIDE 5: ARCHITECTURE & SWIGLU X-RAY (FIG. 1)
        # =====================================================================
        fig, ax = _new_slide(
            5,
            "4. Architecture & Hooks",
            "Looking Inside the Transformer: SwiGLU Hooks & Relative Z-Scoring",
            "Tracking exact matrix multiplications (W_gate, W_up, W_down) across all 28 layers without housekeeping noise",
        )
        _place_image(fig, figures_dir / "fig1_architecture_pipeline.png", [0.03, 0.24, 0.94, 0.55])
        _card(
            ax,
            0.04,
            0.075,
            0.44,
            0.145,
            "Why Relative Z-Scoring Is Critical",
            [
                "~55% of raw active neurons are always-on English housekeeping neurons. Z-scoring (Z > 1.0) strips noise and boosts signal-to-control to 75x.",
            ],
            accent=SQL_COL,
            bg="#FFFBEB",
            title_size=10.5,
            body_size=9.2,
        )
        _card(
            ax,
            0.52,
            0.075,
            0.44,
            0.145,
            "Two Distinct Token Windows",
            [
                "Content Mean captures how the model READS the input; Decision Last-3 captures how it EXECUTES the output format ('Summary:', 'JSON:').",
            ],
            accent=SKILL_COL,
            bg="#FAF5FF",
            title_size=10.5,
            body_size=9.2,
        )
        _save_slide(pdf, fig, preview_dir, 5)

        # =====================================================================
        # SLIDE 6: RESULT #1 — DOUBLE DISSOCIATION (FIG. 2)
        # =====================================================================
        fig, ax = _new_slide(
            6,
            "5. Empirical Result #1",
            "The Double Dissociation: Domain While Reading, Task While Answering",
            "Both intuitions proved true—and cleanly separated between input reading and generation boundary",
        )
        _place_image(fig, figures_dir / "fig2_double_dissociation.png", [0.03, 0.26, 0.94, 0.52])
        _kpi_pill(
            ax,
            0.04,
            0.08,
            0.21,
            0.155,
            "Reading: Same Domain",
            "13.53%",
            "75x above 0.18% control",
            HC_COL,
            "#F0FDF4",
        )
        _kpi_pill(
            ax,
            0.28,
            0.08,
            0.21,
            0.155,
            "Answering: Same Task",
            "7.74%",
            "70x above 0.11% control (3 doms)",
            SKILL_COL,
            "#FAF5FF",
        )
        _kpi_pill(
            ax,
            0.52,
            0.08,
            0.21,
            0.155,
            "6-Dom Summarization",
            "19.06%",
            "Shared skill at decision boundary",
            BLUE,
            "#EFF6FF",
        )
        _kpi_pill(
            ax,
            0.76,
            0.08,
            0.20,
            0.155,
            "Extraction Cross-Dom",
            "13.14%",
            "Highest shared task circuit",
            SKY,
            "#F0F9FF",
        )
        _save_slide(pdf, fig, preview_dir, 6)

        # =====================================================================
        # SLIDE 7: RESULT #2 — MASKED-DIAGONAL OVERLAP HEATMAPS (FIG. 3)
        # =====================================================================
        fig, ax = _new_slide(
            7,
            "6. Empirical Result #2",
            "Overlap Heatmaps: Clean Domain Blocks & 6-Domain Summarization",
            "Trivial 100% diagonals masked (—) and power-scaled to expose true off-diagonal structure",
        )
        _place_image(fig, figures_dir / "fig3_overlap_heatmaps.png", [0.03, 0.25, 0.94, 0.54])
        _card(
            ax,
            0.04,
            0.075,
            0.92,
            0.155,
            "Key Visual Takeaways from Both Matrices",
            [
                "Healthcare vs. Python share just 0.1% selective neurons while reading (and 4.5% at Summarization boundary)—a near-total wall between retain & forget domains.",
                "In the 6-Domain Summarization contrast, prose domains cluster naturally (Finance <-> Retail Ops = 72.3%, HC <-> Finance = 23.9%, HC <-> Shakespeare = 17.8%), while Python <-> SQL cluster at 15.7%.",
            ],
            accent=NAVY,
            bg="#F8FAFC",
            title_size=10.5,
            body_size=9.2,
        )
        _save_slide(pdf, fig, preview_dir, 7)

        # =====================================================================
        # SLIDE 8: RESULT #3 — LAYER LOCALIZATION & 2-WAY ANOVA (FIG. 4)
        # =====================================================================
        fig, ax = _new_slide(
            8,
            "7. Empirical Result #3",
            "Where Every Circuit Lives Across the 28 Layers (2-Way ANOVA Atlas)",
            "Exact closed-form variance decomposition across all 172,032 MLP neurons",
        )
        _place_image(fig, figures_dir / "fig4_anova_layer_atlas.png", [0.03, 0.26, 0.94, 0.52])
        _kpi_pill(
            ax,
            0.04,
            0.08,
            0.21,
            0.155,
            "Python-Exclusive",
            "13,745 (8.0%)",
            "Peaks in middle-late L15–L18",
            PY_COL,
            "#FFF1F2",
        )
        _kpi_pill(
            ax,
            0.28,
            0.08,
            0.21,
            0.155,
            "Shared Task/Skill",
            "26,692 (15.5%)",
            "Peaks in early-mid L5–L13",
            SKILL_COL,
            "#FAF5FF",
        )
        _kpi_pill(
            ax,
            0.52,
            0.08,
            0.21,
            0.155,
            "Healthcare-Exclusive",
            "44,730 (26.0%)",
            "Peaks in L3–L4 & L26",
            HC_COL,
            "#F0FDF4",
        )
        _kpi_pill(
            ax,
            0.76,
            0.08,
            0.20,
            0.155,
            "Critical Discovery",
            "Not Last 10%!",
            "Editing L26–27 misses Python peak",
            SQL_COL,
            "#FFFBEB",
        )
        _save_slide(pdf, fig, preview_dir, 8)

        # =====================================================================
        # SLIDE 9: RESULT #4 — SOFT ATLAS & WITHIN-LAYER BUCKETS (FIG. 5)
        # =====================================================================
        fig, ax = _new_slide(
            9,
            "8. Empirical Result #4",
            "Every Neuron Soft-Classified + Within-Layer Functional Buckets",
            "Why raw adjacent-index slicing fails (permutation symmetry) and how soft clustering unlocks 17.5x–35.8x sharpness",
        )
        _place_image(fig, figures_dir / "fig5_bucket_visual_proof.png", [0.03, 0.30, 0.94, 0.48])
        _card(
            ax,
            0.04,
            0.075,
            0.44,
            0.195,
            "Spotlight Neuron #1 — Pure Python (L21:#0665)",
            [
                "Soft Domain %: Python 98.6% | Healthcare 0.7% | SQL 0.7% (Purity 0.925).",
                "Fires on 71% of Python prompts, 0% of Healthcare, 0% of SQL; spread evenly across tasks.",
            ],
            accent=PY_COL,
            bg="#FFF1F2",
            title_size=10.8,
            body_size=9.5,
        )
        _card(
            ax,
            0.52,
            0.075,
            0.44,
            0.195,
            "Spotlight Neuron #2 — Pure Summarization (L09:#1113)",
            [
                "Soft Task % (Decision): Summarization 98.5% | Ext/QA/Gen 0.5% each (Purity 0.933).",
                "Domain-agnostic: fires across Healthcare (37%), Python (46%), and SQL (17%).",
            ],
            accent=SKILL_COL,
            bg="#FAF5FF",
            title_size=10.8,
            body_size=9.5,
        )
        _save_slide(pdf, fig, preview_dir, 9)

        # =====================================================================
        # SLIDE 10: LIVE INPUT -> NEURAL ENERGY -> OUTPUT PROOF (FIG. 6)
        # =====================================================================
        fig, ax = _new_slide(
            10,
            "9. Live Proof",
            "End-to-End Trace: Input -> Selective Residual Energy -> Actual Answer",
            "Measuring exact |a_i| x ||W_down[:, i]||_2 push during real Qwen/Qwen3-1.7B generations",
        )
        _place_image(fig, figures_dir / "fig6_live_io_xray.png", [0.04, 0.41, 0.92, 0.38])

        hc_s = next(
            s for s in showcases if s["domain"] == "healthcare" and s["task"] == "T1_summarization"
        )
        py_s = next(
            s for s in showcases if s["domain"] == "python" and s["task"] == "T1_summarization"
        )
        sh_s = next(
            s for s in showcases if s["domain"] == "shakespeare" and s["task"] == "T1_summarization"
        )

        _card(
            ax,
            0.04,
            0.08,
            0.295,
            0.30,
            "Healthcare Summary (Retain)",
            [
                "Energy: 73.7% HC | 7.3% Skill | 0.54% Python.",
                "Top L17: #2489 (+10.5 sigma, push=5.09).",
                f'Output: "{hc_s["answer"][:90]}..."',
            ],
            accent=HC_COL,
            bg="#F0FDF4",
            title_size=10.2,
            body_size=8.8,
        )
        _card(
            ax,
            0.352,
            0.08,
            0.295,
            0.30,
            "Python Summary (Forget)",
            [
                "Energy: 39.5% Python | 11.0% Skill | 6.2% HC.",
                "Top L17: #5050 (+4.0 sigma, push=4.98).",
                f'Output: "{py_s["answer"][:90]}..."',
            ],
            accent=PY_COL,
            bg="#FFF1F2",
            title_size=10.2,
            body_size=8.8,
        )
        _card(
            ax,
            0.665,
            0.08,
            0.295,
            0.30,
            "Shakespeare Summary (OOD)",
            [
                "Energy: 17.8% Shared Skill (2.4x HC share!).",
                "17.8% boundary overlap w/ Healthcare Sum.",
                f'Output: "{sh_s["answer"][:90]}..."',
            ],
            accent=SKILL_COL,
            bg="#FAF5FF",
            title_size=10.2,
            body_size=8.8,
        )
        _save_slide(pdf, fig, preview_dir, 10)

        # =====================================================================
        # SLIDE 11: LIMITATIONS & REPRODUCIBILITY RIGOR
        # =====================================================================
        fig, ax = _new_slide(
            11,
            "10. Rigor & Caveats",
            "Honest Limitations & Full GitHub Reproducibility",
            "Being transparent about what Stage 1 proves—and what Stage 2 must validate causally",
        )
        _card(
            ax,
            0.04,
            0.12,
            0.46,
            0.64,
            "4 Honest Scientific Limitations",
            [
                "1. Prose vs. Code Asymmetry: With 1 prose domain (Healthcare) vs. 2 code domains (Python, SQL), general English prose neurons partially blended into Healthcare-Exclusive. (Python-Exclusive is unaffected: <0.6% on HC.)",
                "2. Correlation != Causation: Stage 1 proves WHERE circuits fire; causal ablation tests in Stage 2 will prove output collapse.",
                "3. Prompt-Length Spread: Clinical notes averaged ~335 tokens vs. ~128 for Python and ~69 for SQL (mitigated via mean & last-3 normalization).",
                "4. Polysemanticity: Raw MLP neurons can still share sub-features; Sparse Autoencoders (SAEs) remain an optional refinement.",
            ],
            accent=SQL_COL,
            bg="#FFFBEB",
            body_size=9.8,
        )
        _card(
            ax,
            0.53,
            0.12,
            0.43,
            0.64,
            "100% Auditable & Reproducible on GitHub",
            [
                "Full Change Log: docs/MAPPING_HISTORY.md tracks every decision & pivot (MH-001 -> MH-011) with timestamps.",
                "Interactive Visual Explorer: results/exp01_activation_probing/weight_scalpel_dashboard.html (5 tabs + live 172,032-neuron color grid).",
                "Lossless Per-Neuron Tables: neuron_soft_atlas.parquet (172,032 rows) + experiments/exp01_activation_probing/inspect_neuron.py CLI.",
                "Automated Quality Gates: 5/5 pytest integrity tests passing (exact probability sum-to-1 checks) + 0 ruff lint errors.",
                "Fast Re-Analysis: Local activation_cache.npz lets reviewers re-cluster all 172k neurons in ~15 seconds.",
            ],
            accent=BLUE,
            bg="#EFF6FF",
            body_size=9.8,
        )
        _save_slide(pdf, fig, preview_dir, 11)

        # =====================================================================
        # SLIDE 12: THE BRIDGE — HOW THESE LEARNINGS POWER WHAT COMES NEXT
        # =====================================================================
        fig, ax = _new_slide(
            12,
            "11. The Bridge Forward",
            "The Bridge: Unlearning, Pruning, Distillation & Weight Editing",
            "Connecting our 172,032-neuron map directly to building a Healthcare-centric SLM and broader model engineering",
        )
        _card(
            ax,
            0.04,
            0.46,
            0.44,
            0.31,
            "1. Selective Capability Unlearning (Retraining)",
            [
                "Goal: Healthcare-centric SLM with non-medical coding suppressed.",
                "Bridge: Mask gradients strictly to high P(Python) neurons in L15–L18 while freezing L5–L13 Shared Skills & Healthcare.",
                "Avoids catastrophic forgetting caused by blind full-model or naive last-5% fine-tuning.",
            ],
            accent=PY_COL,
            bg="#FFF1F2",
            title_size=11.4,
            body_size=9.6,
        )
        _card(
            ax,
            0.52,
            0.46,
            0.44,
            0.31,
            "2. Weight-Space Programming & Adjustment",
            [
                "Goal: Direct, training-free (or LLM-guided) surgery on SLM weights.",
                "Bridge: Directly damp, zero, or scale specific SwiGLU columns (W_gate[i], W_up[i], W_down[:, i]) using continuous soft probabilities.",
                "Prioritize edits by exact residual push |a_i| x ||W_down[:, i]||_2 and within-layer functional buckets.",
            ],
            accent=BLUE,
            bg="#EFF6FF",
            title_size=11.4,
            body_size=9.6,
        )
        _card(
            ax,
            0.04,
            0.11,
            0.44,
            0.31,
            "3. Domain-Aware Model Pruning",
            [
                "Goal: Shrink a general SLM into a lean edge/clinical model.",
                "Bridge: Structurally prune the 36,837 Python+SQL MLP neurons (21.4% of MLP width = ~226M weights!) without touching L5–L13 Shared Skills.",
                "Preserves clinical summarization & extraction while cutting memory & latency.",
            ],
            accent=HC_COL,
            bg="#F0FDF4",
            title_size=11.4,
            body_size=9.6,
        )
        _card(
            ax,
            0.52,
            0.11,
            0.44,
            0.31,
            "4. Targeted Knowledge Distillation",
            [
                "Goal: Distill a larger teacher into a compact specialist student.",
                "Bridge: Weight layer-wise representation matching heavily on Healthcare (L3–L4, L26) + Shared Skill (L5–L13) subspaces.",
                "Stop wasting student capacity mimicking irrelevant coding subspaces.",
            ],
            accent=SKILL_COL,
            bg="#FAF5FF",
            title_size=11.4,
            body_size=9.6,
        )
        _save_slide(pdf, fig, preview_dir, 12)

    return output_pdf
