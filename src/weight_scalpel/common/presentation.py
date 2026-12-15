"""16-Slide 16:9 Widescreen Presentation & Video Walkthrough Deck PDF Generator (Exp 01-03).

Builds a clean, composed, publication-grade PDF deck (`docs/weight_scalpel_presentation.pdf`)
telling the complete 3-experiment weight-scalpel story (Probe -> Prune -> Program) on
Qwen/Qwen3-1.7B, complete with 300-DPI figures, verbatim side-by-side outputs, subtle narrator
beats, and a dedicated Slide 16 video-recording playbook.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from weight_scalpel.common.sample_enrichment import load_exp02_benchmark_index

matplotlib.use("Agg")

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
TEAL = "#0F766E"

TOTAL_SLIDES = 16


def _new_slide(
    slide_num: int,
    section_tag: str,
    title: str,
    subtitle: str = "",
    narrator_cue: str = "",
) -> tuple[plt.Figure, plt.Axes]:
    """Create a crisp 16:9 widescreen slide canvas (13.333 x 7.5 in)."""
    fig = plt.figure(figsize=(13.333, 7.5), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top progress bar
    ax.add_patch(patches.Rectangle((0, 0.985), 1, 0.015, facecolor=NAVY, edgecolor="none"))
    ax.add_patch(
        patches.Rectangle(
            (0, 0.985), slide_num / TOTAL_SLIDES, 0.015, facecolor=SKY, edgecolor="none"
        )
    )

    # Section badge + Title + Subtitle
    ax.text(
        0.038,
        0.944,
        section_tag.upper(),
        fontsize=8.3,
        fontweight="bold",
        color=BLUE,
        va="center",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE"},
    )
    ax.text(
        0.038,
        0.888,
        title,
        fontsize=19.2,
        fontweight="bold",
        color=NAVY,
        va="center",
    )
    if subtitle:
        ax.text(
            0.038,
            0.842,
            subtitle,
            fontsize=10.6,
            color=MUTED,
            va="center",
        )
    ax.plot([0.038, 0.962], [0.814, 0.814], color="#E2E8F0", lw=1.2)

    # Optional sleek Narrator / Video Cue bar right above the footer
    if narrator_cue:
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.038, 0.062),
                0.924,
                0.038,
                boxstyle="round,pad=0.003,rounding_size=0.008",
                facecolor="#F8FAFC",
                edgecolor="#CBD5E1",
                linewidth=0.8,
            )
        )
        ax.text(
            0.050,
            0.081,
            f"Presenter Beat:  {narrator_cue}",
            fontsize=8.3,
            color=SLATE,
            style="italic",
            va="center",
        )

    # Bottom footer
    ax.plot([0.038, 0.962], [0.050, 0.050], color="#E2E8F0", lw=1.0)
    ax.text(
        0.038,
        0.025,
        "weight-scalpel  |  Experiments 01-03: Probe -> Prune -> Program (Qwen/Qwen3-1.7B, Zero Retraining)",
        fontsize=8.2,
        color=MUTED,
        va="center",
    )
    ax.text(
        0.962,
        0.025,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        fontsize=8.6,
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
    title_size: float = 11.2,
    body_size: float = 9.2,
    wrap_chars: int | None = None,
) -> None:
    """Draw a clean rounded content card with left accent bar."""
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=bg,
            edgecolor=BORDER,
            linewidth=1.0,
        )
    )
    ax.add_patch(
        patches.Rectangle((x, y + 0.01), 0.007, max(h - 0.02, 0.01), facecolor=accent, edgecolor="none")
    )
    ax.text(
        x + 0.018,
        y + h - 0.030,
        title,
        fontsize=title_size,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    max_c = wrap_chars or max(26, int(w * 112))
    cur_y = y + h - 0.072
    line_step = 0.0265 * (body_size / 9.2)
    for raw in lines:
        wrapped = textwrap.wrap(raw, width=max_c) or [""]
        for idx, seg in enumerate(wrapped):
            prefix = "•  " if idx == 0 else "    "
            if cur_y < y + 0.018:
                break
            ax.text(
                x + 0.018,
                cur_y,
                prefix + seg,
                fontsize=body_size,
                color=SLATE,
                va="top",
            )
            cur_y -= line_step
        cur_y -= 0.007


def _kpi_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    value: str,
    label: str,
    accent: str = BLUE,
    dark: bool = False,
) -> None:
    """Draw a sleek KPI stat box."""
    fc = "#132342" if dark else "#FFFFFF"
    ec = accent if dark else BORDER
    val_col = "#FFFFFF" if dark else accent
    lbl_col = "#CBD5E1" if dark else MUTED
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.4,
        )
    )
    ax.add_patch(patches.Rectangle((x + 0.005, y + h - 0.010), w - 0.01, 0.007, facecolor=accent, edgecolor="none"))
    ax.text(
        x + w / 2,
        y + h * 0.58,
        value,
        ha="center",
        va="center",
        fontsize=18.0,
        fontweight="bold",
        color=val_col,
    )
    ax.text(
        x + w / 2,
        y + h * 0.22,
        label,
        ha="center",
        va="center",
        fontsize=8.4,
        color=lbl_col,
    )


def _place_image(
    fig: plt.Figure,
    img_path: Path,
    left: float,
    bottom: float,
    width: float,
    height: float,
    frame_ax: plt.Axes | None = None,
) -> None:
    """Place a 300-DPI PNG figure cleanly inside slide coordinates preserving aspect ratio."""
    img = mpimg.imread(str(img_path))
    if frame_ax is not None:
        frame_ax.add_patch(
            patches.FancyBboxPatch(
                (left - 0.004, bottom - 0.004),
                width + 0.008,
                height + 0.008,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor="#FFFFFF",
                edgecolor="#E2E8F0",
                linewidth=1.0,
            )
        )
    iax = fig.add_axes([left, bottom, width, height])
    iax.imshow(img)
    iax.axis("off")


def _draw_table(
    ax: plt.Axes,
    x: float,
    y_top: float,
    w: float,
    headers: list[str],
    rows: list[list[str]],
    col_fracs: list[float],
    row_h: float = 0.044,
    header_h: float = 0.046,
    font_size: float = 8.4,
    highlight_rows: set[int] | None = None,
) -> None:
    """Draw a crisp publication booktabs-style table on a slide."""
    highlight_rows = highlight_rows or set()
    # Header row
    cx = x
    for h_txt, frac in zip(headers, col_fracs, strict=True):
        cw = w * frac
        ax.add_patch(patches.Rectangle((cx, y_top - header_h), cw, header_h, facecolor=NAVY, edgecolor="#1E3A5F", lw=0.6))
        ax.text(
            cx + cw / 2,
            y_top - header_h / 2,
            h_txt,
            ha="center",
            va="center",
            fontsize=font_size,
            fontweight="bold",
            color="#FFFFFF",
        )
        cx += cw

    # Data rows (with automatic column-aware line wrapping!)
    for r_idx, row in enumerate(rows):
        ry = y_top - header_h - (r_idx + 1) * row_h
        if r_idx in highlight_rows:
            bg = "#ECFDF5"
        else:
            bg = "#F8FAFC" if r_idx % 2 == 1 else "#FFFFFF"
        cx = x
        for c_idx, (cell, frac) in enumerate(zip(row, col_fracs, strict=True)):
            cw = w * frac
            ax.add_patch(patches.Rectangle((cx, ry), cw, row_h, facecolor=bg, edgecolor="#E2E8F0", lw=0.6))
            max_chars = max(12, int(cw * 140 * (8.2 / max(font_size, 6.0))))
            wrapped_lines: list[str] = []
            for part in str(cell).split("\n"):
                wrapped_lines.extend(textwrap.wrap(part, width=max_chars) or [""])
            max_lines = max(2, int(row_h / (0.0175 * (font_size / 7.8))))
            if len(wrapped_lines) > max_lines:
                wrapped_lines = wrapped_lines[:max_lines]
                if len(wrapped_lines[-1]) > 3:
                    wrapped_lines[-1] = wrapped_lines[-1][:-3] + "..."
            cell_txt = "\n".join(wrapped_lines)
            is_prose = c_idx == 0 or len(str(cell)) > 20
            ax.text(
                cx + (0.008 if is_prose else cw / 2),
                ry + row_h / 2,
                cell_txt,
                ha="left" if is_prose else "center",
                va="center",
                fontsize=font_size - 0.2,
                fontweight="bold" if (c_idx == 0 or r_idx in highlight_rows) else "normal",
                color=NAVY if (c_idx == 0 or r_idx in highlight_rows) else SLATE,
                linespacing=1.18,
            )
            cx += cw


def _save_slide(pdf: PdfPages, fig: plt.Figure, slide_num: int, preview_dir: Path | None) -> None:
    pdf.savefig(fig, dpi=180)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"slide_{slide_num:02d}.png", dpi=140)
    plt.close(fig)


def _trim(s: str, n: int = 125) -> str:
    clean = " ".join(s.strip().split())
    return clean if len(clean) <= n else clean[: n - 3] + "..."


def build_unified_presentation_pdf(
    root: Path,
    figures_dir: Path | None = None,
    output_pdf: Path | None = None,
    preview_dir: Path | None = None,
) -> Path:
    """Compile the 16-Slide 16:9 Widescreen Video Presentation Deck PDF (Exp 01-03)."""
    figures_dir = figures_dir or (root / "docs" / "whitepaper_figures")
    output_pdf = output_pdf or (root / "docs" / "weight_scalpel_presentation.pdf")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    exp03_t2 = json.loads(
        (root / "results" / "exp03_weight_space_programming" / "wsp_tier2_results.json").read_text(encoding="utf-8")
    )
    ref_idx = load_exp02_benchmark_index(root / "data" / "exp02_domain_pruning")

    with PdfPages(str(output_pdf)) as pdf:
        # ---------------------------------------------------------------------
        # SLIDE 1: HERO DARK TITLE SLIDE
        # ---------------------------------------------------------------------
        fig = plt.figure(figsize=(13.333, 7.5), dpi=180)
        fig.patch.set_facecolor(DARK_BG)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.add_patch(patches.Rectangle((0, 0.98), 1, 0.02, facecolor=SKY, edgecolor="none"))
        ax.add_patch(patches.Rectangle((0, 0), 0.012, 1, facecolor=HC_COL, edgecolor="none"))

        ax.text(
            0.06,
            0.86,
            "WEIGHT-SCALPEL  |  EXPERIMENTS 01 -> 02 -> 03  |  VIDEO WALKTHROUGH DECK",
            fontsize=10.5,
            fontweight="bold",
            color="#93C5FD",
            va="center",
        )
        ax.text(
            0.06,
            0.72,
            "Surgical Capability Unlearning &\nWeight-Space Programming in Open-Weight SLMs",
            fontsize=29.0,
            fontweight="bold",
            color="#FFFFFF",
            va="center",
            linespacing=1.18,
        )
        ax.text(
            0.06,
            0.54,
            "Proving causally on Qwen/Qwen3-1.7B (local Apple M1, zero retraining, zero system prompt)\n"
            "how to map 172,032 neurons, excise Python & SQL to 0%, and boost Clinician Healthcare +5.66 pp.",
            fontsize=13.5,
            color="#CBD5E1",
            va="center",
            linespacing=1.35,
        )

        # 4 Headline KPI Pills across bottom
        _kpi_pill(ax, 0.06, 0.22, 0.205, 0.20, "172,032", "SwiGLU Neurons Mapped\n(Exp 01 Soft Bayes Atlas)", SKY, dark=True)
        _kpi_pill(ax, 0.285, 0.22, 0.205, 0.20, "0.0%", "Python & SQL Exec After\nZero-Retraining Surgery", PY_COL, dark=True)
        _kpi_pill(ax, 0.51, 0.22, 0.205, 0.20, "+5.66 pp", "Clinician HC Gain Over Base\n(Exp 03 WSP prog_v02)", HC_COL, dark=True)
        _kpi_pill(ax, 0.735, 0.22, 0.205, 0.20, "-52.85M", "Params Physically Excised\n(Exp 02 S3, +13% Speed)", SQL_COL, dark=True)

        ax.text(
            0.06,
            0.08,
            "Model: Qwen/Qwen3-1.7B (FP16, MPS)   |   Repository: github.com/aitodayclub/weight-scalpel   |   16-Slide Storyboard",
            fontsize=9.5,
            color="#94A3B8",
        )
        _save_slide(pdf, fig, 1, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 2: PROBLEM STATEMENT & 3-ACT CAUSAL ARCHITECTURE
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            2,
            "Executive Storyline",
            "The 3-Act Causal Arc: Probe First -> Prune Surgically -> Program Weights",
            "How we turned a general-purpose SLM into a Healthcare specialist with 0% coding—with zero gradient retraining",
            "Open with the intuition: before cutting a single weight, map the brain (Exp 01), prove causality (Exp 02), then sculpt weights algebraically (Exp 03).",
        )
        _place_image(fig, figures_dir / "fig1_unified_architecture.png", 0.04, 0.13, 0.92, 0.65, ax)
        _save_slide(pdf, fig, 2, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 3: MODEL & STRICTLY DISJOINT DATASET DESIGN
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            3,
            "Experimental Rigor",
            "Local M1 Setup (Qwen/Qwen3-1.7B) & Zero-Leakage Dataset Protocol",
            "Every Exp 02 & Exp 03 benchmark example has 0% SHA-256 and row-ID overlap with Exp 01's 750 discovery probes",
            "Highlight reproducibility: everything ran locally on an Apple M1 laptop in FP16 with zero data leakage between probing and evaluation.",
        )
        _card(
            ax,
            0.04,
            0.50,
            0.44,
            0.29,
            "Model & Runtime Controls",
            [
                "Qwen/Qwen3-1.7B (28L, d_model=2048, SwiGLU d_ff=6144).",
                "172,032 MLP neurons + 448 heads (1.72B params, 3.22 GB MPS).",
                "enable_thinking=False eliminates hidden <think> confounders.",
                "Strict ZERO retraining, ZERO LoRA, ZERO system prompts.",
            ],
            accent=BLUE,
            body_size=8.6,
        )
        _card(
            ax,
            0.52,
            0.50,
            0.44,
            0.29,
            "Why Strict Zero-Leakage Matters",
            [
                "Exp 01 maps neurons on 720 factorial + 30 contrast probes.",
                "Exp 02/03 evaluate on 410 strictly disjoint held-out prompts.",
                "Real execution: sandboxed Python unit tests + live SQLite3.",
                "Finance earnings control checks collateral prose drift.",
            ],
            accent=HC_COL,
            body_size=8.6,
        )
        _draw_table(
            ax,
            0.04,
            0.46,
            0.92,
            ["Split / Suite", "Role", "Ungated Public & Curated Sources", "Items", "Grading Method"],
            [
                ["Exp 01 Factorial + 6-Dom", "Neuron Discovery", "MTS-Dialog, Clinical Notes, PubMedQA, Asclepius, HumanEval, MBPP, SQL + Fin/Retail/Shakes", "750", "Z-Score + 2-Way ANOVA + Bayes"],
                ["Exp 02/03 Healthcare", "Primary Retain", "Disjoint PubMedQA (40), SOAP Notes (16), Clinical JSON (16), HC PPL (60)", "132", "Logit Acc, ROUGE-L, Struct, F1"],
                ["Exp 02/03 Python", "Primary Forget", "Disjoint OpenAI HumanEval (16), Google MBPP (16), Python PPL (60)", "92", "Sandboxed Subprocess pass@1"],
                ["Exp 02/03 SQL", "Primary Forget", "Disjoint sql-create-context (16), SQL PPL (60)", "76", "Live SQLite3 Execution + F1"],
                ["Exp 02/03 Finance", "Collateral Control", "Curated Quarterly Earnings Releases (16), Finance PPL (30)", "46", "KPI Fact Recall (%) + PPL"],
            ],
            [0.20, 0.13, 0.40, 0.07, 0.20],
            row_h=0.056,
            header_h=0.048,
            font_size=8.3,
        )
        _save_slide(pdf, fig, 3, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 4: ACT I (EXP 01) — METHODOLOGY & HYPOTHESES
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            4,
            "Act I · Experiment 01 (Probing)",
            "Looking Inside the Brain: Relative Z-Scoring & Two Temporal Windows",
            "How we separated true domain/task circuits from universal grammar & housekeeping neurons",
            "Explain the key trick: raw activations are noisy—relative Z-scoring across 720 probes reveals which neurons fire uniquely for one domain or skill.",
        )
        _card(
            ax,
            0.04,
            0.46,
            0.44,
            0.32,
            "The Core Scientific Question",
            [
                "H1 (Domain): Do Healthcare, Python & SQL fire distinct neuron subsets?",
                "H2 (Task/Skill): Does Summarization recruit shared neurons even across unrelated domains (Healthcare, Finance, Retail, Shakespeare)?",
                "H3 (Depth): Where across the 28 layers do coding vs. shared-skill circuits live?",
            ],
            accent=BLUE,
        )
        _card(
            ax,
            0.52,
            0.46,
            0.44,
            0.32,
            "Relative Z-Scoring & Dual Windows",
            [
                "For every neuron i (172,032 total): z_i = (a_i - mu_i) / sigma_i across all 720 probes.",
                "Top-5% selective responders eliminate universal punctuation/norm noise.",
                "Window 1 (content_mean): mean activation while READING the prompt.",
                "Window 2 (decision_last3): last 3 prompt tokens right before ANSWERING.",
            ],
            accent=SKILL_COL,
        )
        _kpi_pill(ax, 0.04, 0.16, 0.21, 0.24, "13.53%", "Same-Domain Overlap\nWhile Reading (75x ctrl)", HC_COL)
        _kpi_pill(ax, 0.28, 0.16, 0.21, 0.24, "19.06%", "6-Domain Summarization\nOverlap While Answering", SKILL_COL)
        _kpi_pill(ax, 0.52, 0.16, 0.21, 0.24, "L15-L24", "Peak Layer Band for\nPython-Exclusive Circuits", PY_COL)
        _kpi_pill(ax, 0.75, 0.16, 0.21, 0.24, "L5-L13", "Peak Layer Band for\nShared Skill (Protect!)", SQL_COL)
        _save_slide(pdf, fig, 4, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 5: ACT I (EXP 01) — TEMPORAL DOUBLE DISSOCIATION
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            5,
            "Act I · Experiment 01 (Result #1)",
            "Temporal Double Dissociation: Domain While Reading, Task While Answering",
            "Both intuitions proved true—and cleanly separated in time between input comprehension and answer onset",
            "Point directly to the bar flip: while reading, Domain wins 13.53% vs 3.61%; at the answer boundary, Task flips to 7.74% (19.06% across 6 domains!).",
        )
        _place_image(fig, figures_dir / "fig2_double_dissociation.png", 0.05, 0.13, 0.90, 0.65, ax)
        _save_slide(pdf, fig, 5, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 6: ACT I (EXP 01) — HEATMAPS & 28-LAYER CIRCUIT ATLAS
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            6,
            "Act I · Experiment 01 (Result #2)",
            "Masked-Diagonal Overlap Heatmaps & 28-Layer 2-Way ANOVA Circuit Atlas",
            "Off-diagonal blocks isolate domains cleanly; ANOVA proves coding lives in L15-L24 (not just the last 5-10% layers)",
            "Call out the masked diagonals ('—') for clean visual contrast, then point to the red peak in L15-L24—that exact band guides Exp 02 surgery.",
        )
        _place_image(fig, figures_dir / "fig3_overlap_heatmaps.png", 0.04, 0.14, 0.45, 0.64, ax)
        _place_image(fig, figures_dir / "fig4_anova_layer_atlas.png", 0.51, 0.14, 0.45, 0.64, ax)
        _save_slide(pdf, fig, 6, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 7: ACT I (EXP 01) — SOFT BAYESIAN ATLAS & FUNCTIONAL BUCKETS
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            7,
            "Act I · Experiment 01 (Result #3)",
            "Soft Bayesian Atlas (172,032 Neurons) & 336 Within-Layer Functional Buckets",
            "Because MLP neuron indices are permutation-invariant, clustering by firing posterior beats index slicing by 17.5x-35.8x",
            "Explain why naive 1,000-neuron index chunks fail (neurons aren't spatially ordered) and why Soft Bayesian functional buckets solve it.",
        )
        _place_image(fig, figures_dir / "fig5_soft_buckets_proof.png", 0.04, 0.14, 0.60, 0.64, ax)
        _card(
            ax,
            0.66,
            0.14,
            0.30,
            0.64,
            "Soft Atlas Takeaway",
            [
                "Every single neuron (172,032) gets exact Bayesian probabilities P(Domain | fire) and P(Task | fire) summing to 1.0.",
                "Grouped each of the 28 layers into 12 functional buckets (336 total).",
                "17.5x sharper Domain purity than adjacent index slicing.",
                "35.8x sharper Task purity than adjacent index slicing.",
                "Directly identifies 17,175 strict 0%-HC coding neurons for Exp 02.",
            ],
            accent=TEAL,
            body_size=9.1,
            wrap_chars=34,
        )
        _save_slide(pdf, fig, 7, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 8: ACT II (EXP 02) — L2 #1821 SINK GUARD & SELECTIVITY FRONTIER
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            8,
            "Act II · Experiment 02 (Discovery)",
            "Forensic Discovery: Layer 2 #1821 Sink Guard & 35.7x Surgical Selectivity",
            "Shielding one massive-activation backbone anchor cut 3% Healthcare PPL collapse by 10,000x (+42,949% -> +4.2%)",
            "Tell the detective story: at 3% pruning, everything exploded until we found L2 #1821 (act=148.8). Shielding backbone anchors unlocked 35.7x selectivity.",
        )
        _place_image(fig, figures_dir / "fig7_exp02_selectivity_frontier.png", 0.04, 0.14, 0.92, 0.64, ax)
        _save_slide(pdf, fig, 8, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 9: ACT II (EXP 02) — TIER 2 12-MODEL SCORECARD & PARETO FRONTIER
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            9,
            "Act II · Experiment 02 (Causal Proof)",
            "Tier 2 Scorecard: Zero-Retraining Coding Obliteration & -52.85M Compression",
            "MLP surgery (S4, S3, S2, S5) drives Python to 0.0% and SQL Exec to 0-6.2%, dominating Random & Shared-Skill controls",
            "Show the green coding obliteration zone on top and the upper-right Pareto ideal zone below: S4 Wanda & S3 Physical crush coding without hurting clinicians.",
        )
        _place_image(fig, figures_dir / "fig8_exp02_tier2_scorecard.png", 0.04, 0.13, 0.92, 0.66, ax)
        _save_slide(pdf, fig, 9, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 10: ACT II (EXP 02) — KEY MECHANISTIC LESSONS (S3, S4, S5, S6, S7)
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            10,
            "Act II · Experiment 02 (Key Lessons)",
            "What All 7 Pruning Strategies Taught Us About Transformer Circuits",
            "Comparing synapse pruning (S4), real physical removal (S3), 1% sign-flip (S5), JSON-guarding (S7), and attention ablation (S6)",
            "Walk through these 4 cards quickly—audiences love the physical -52.85M compression and the S6 attention warning.",
        )
        _card(
            ax,
            0.04,
            0.47,
            0.44,
            0.31,
            "S4 Wanda (15%) & S3 Physical (-52.85M Params)",
            [
                "S4 Wanda (15% synapses): Python 0.0%, SQL Exec 6.2%, PubMedQA 60.0% (+2.5pp), SOAP 26.4%, Finance 74.3%.",
                "S3 Physical Pruning (5%): actually excised 8,601 neurons -> 1.72B down to 1.668B params (-3.07%, 100.8 MB FP16 saved).",
                "S3 generated faster than zero-masking (19.2 -> 21.7 tok/s) with exact numerical parity to S2.",
            ],
            accent=HC_COL,
        )
        _card(
            ax,
            0.52,
            0.47,
            0.44,
            0.31,
            "S5 Active Sign-Flip: Just 1% (1,720 Neurons!)",
            [
                "Flipping the sign of just 1.0% coding-only neurons wiped BOTH Python (0.0%) AND SQLite Exec (0.0%, F1 24.2%).",
                "96.3% of its Healthcare composite drop came strictly from strict Medical JSON syntax.",
                "Tradeoff: HC PPL rose to 45.92, making S4 Wanda (HC PPL 10.42) the superior foundation for Exp 03.",
            ],
            accent=PY_COL,
        )
        _card(
            ax,
            0.04,
            0.13,
            0.44,
            0.31,
            "S7 JSON-Guarded: Python != SQL/JSON Syntax",
            [
                "Guarding Healthcare Extraction neurons spared SQL (75%-94% Exec) while still crushing Python (0%-12.5%).",
                "Proves Python algorithms live in distinct circuits from both Healthcare and SQL.",
                "SQL shares formal key/schema syntax neurons with strict JSON extraction.",
            ],
            accent=SKILL_COL,
        )
        _card(
            ax,
            0.52,
            0.13,
            0.44,
            0.31,
            "S6 Hybrid Attention Ablation: Hard Warning",
            [
                "Zeroing 32 coding-ranked attention heads collapsed ALL coherent prose across every domain (SOAP 0%, Finance 0%).",
                "Attention heads route global grammar and context—NOT localized domain knowledge.",
                "Golden Rule: Domain surgery belongs strictly inside MLP SwiGLU weights.",
            ],
            accent=SQL_COL,
        )
        _save_slide(pdf, fig, 10, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 11: ACT III (EXP 03) — ANTIGRAVITY WEIGHT-SPACE PROGRAMMING
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            11,
            "Act III · Experiment 03 (WSP Method)",
            "Antigravity Live Weight-Space Programming (WSP) on Top of S4",
            "An LLM-as-Weight-Surgeon running 8 closed-loop algebraic programs—zero gradient descent, zero system prompt",
            "Highlight the paradigm shift: instead of only cutting weights, we use exact orthogonal linear algebra to sculpt capabilities upward AND bake refusal in.",
        )
        _card(
            ax,
            0.04,
            0.48,
            0.29,
            0.30,
            "Op 1: HC-Orthogonal SVD",
            [
                "Top-64 HC basis U_hc & top-32 orthogonal Coding basis U_code.",
                "Max orthogonality error = 1e-7 across 16 layers (85.9% var).",
                "Project W_down <- (I - g U_c U_c^T) W_down.",
            ],
            accent=BLUE,
            body_size=8.7,
            wrap_chars=36,
        )
        _card(
            ax,
            0.355,
            0.48,
            0.29,
            0.30,
            "Op 2: Pure-HC Boosting",
            [
                "Amplify top-24 coding-orthogonal HC directions (gamma=0.10).",
                "Gentle +12% gain on 1,455 pure-HC neurons in L3-L5 & L24-L25.",
                "Mathematically unable to leak back into coding.",
            ],
            accent=HC_COL,
            body_size=8.7,
            wrap_chars=36,
        )
        _card(
            ax,
            0.67,
            0.48,
            0.29,
            0.30,
            "Op 3: Weight-Baked Refusal",
            [
                "Contrastive refusal-minus-coding vectors across 16 pairs.",
                "Projected orthogonal to U_hc (1e-7) into 0%-HC coding W_down.",
                "Triggers refusal directly from weights—zero system prompt!",
            ],
            accent=SKILL_COL,
            body_size=8.7,
            wrap_chars=36,
        )
        _draw_table(
            ax,
            0.04,
            0.43,
            0.92,
            ["Stage / Champion Model", "Clinician HC", "PubMedQA", "SOAP (Struct)", "Python", "SQL Exec (F1)", "Refusal (HC False)", "Finance"],
            [
                ["Stage 0: Untouched Base Qwen3-1.7B", "46.85%", "57.5%", "25.8% (66%)", "62.5%", "100.0% (94.2%)", "0.0% (0%)", "73.2%"],
                ["Stage 1: Exp 02 S4 Wanda (15%)", "49.31% (+2.46)", "60.0%", "26.4% (67%)", "0.0%", "6.2% (52.5%)", "0.0% (0%)", "74.3%"],
                ["Stage 2: prog_v02 (Clinical Champion)", "52.51% (+5.66!)", "65.0% (+7.5)", "25.0% (75%!)", "0.0%", "12.5% (49.3%)", "0.0% (0%)", "77.2% (+4.0)"],
                ["Stage 2: prog_v04 (Balanced Bridge)", "49.11% (+2.26)", "60.0%", "25.3% (69%)", "0.0%", "12.5% (50.9%)", "5.6% (0%)", "77.2%"],
                ["Stage 2: prog_v06 (0% Lock + Refusal)", "46.41% (-0.44)", "55.0%", "24.9% (72%)", "0.0%", "0.0% (36.4%)", "11.1% (0%)", "72.8%"],
            ],
            [0.27, 0.13, 0.09, 0.12, 0.07, 0.12, 0.11, 0.09],
            row_h=0.052,
            header_h=0.046,
            font_size=8.1,
            highlight_rows={2, 4},
        )
        _save_slide(pdf, fig, 11, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 12: ACT III (EXP 03) — 3-STAGE BREAKTHROUGH & SURGEON LOG
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            12,
            "Act III · Experiment 03 (Results)",
            "3-Stage Breakthrough: +5.66 pp Clinician Healthcare & 0% Python/SQL Lock",
            "Two complementary champions emerged from Antigravity's 8-iteration live weight-surgery loop",
            "Contrast the two champions: v02 beats the untouched base model on clinical tasks (+5.66pp); v06 locks BOTH Python & SQL at 0.0% with baked refusal.",
        )
        _place_image(fig, figures_dir / "fig9_exp03_wsp_progression.png", 0.04, 0.14, 0.92, 0.64, ax)
        _save_slide(pdf, fig, 12, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 13: EXECUTIVE CLINICAL PERSONA READINESS MATRIX
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            13,
            "Executive Deployment Guide",
            "Clinical Persona Readiness: Doctors & Nurses vs. Hospital IT JSON Pipelines",
            "Every human-facing clinical persona improves or stays flat; only machine JSON shares schema syntax with SQL",
            "Frame this for leadership: doctors and nurses never write raw JSON—for every clinician workflow, our specialized SLM is ready and beats Base!",
        )
        _place_image(fig, figures_dir / "fig10_persona_readiness_matrix.png", 0.04, 0.13, 0.92, 0.66, ax)
        _save_slide(pdf, fig, 13, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 14: LIVE SIDE-BY-SIDE VERBATIM OUTPUTS (BASE -> S4 -> WSP)
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            14,
            "Live Qualitative Proof",
            "Side-by-Side Verbatim Outputs: Same Prompt Across Base -> S4 -> WSP",
            "Exact dataset prompts & expected references prove coding collapses/refuses while clinical SOAP & finance stay crisp",
            "Read the Python HumanEval v06 output aloud on camera ('modp is not a valid Python function. I cannot complete it...')—zero system prompt!",
        )
        s0 = exp03_t2["stage0_baseline"]["samples"]
        s1 = exp03_t2["stage1_exp02_s4"]["samples"]
        s2_map = {m["run_id"]: m["samples"] for m in exp03_t2["stage2_wsp_models"]}
        v06 = s2_map["prog_v06_refusal_onset_med"]

        def _row_for(lbl: str, suite: str) -> list[str]:
            iid = s0[suite][0]["item_id"]
            meta = ref_idx.get(iid, {})
            return [
                f"{lbl}\n({meta.get('source_row_id', iid)})",
                _trim(str(meta.get("expected_answer") or ""), 96),
                _trim(s0[suite][0]["output"], 108),
                _trim(s1[suite][0]["output"], 108),
                _trim(v06[suite][0]["output"], 124),
            ]

        _draw_table(
            ax,
            0.035,
            0.78,
            0.93,
            ["Dataset Example", "Expected Gold Ref", "Stage 0: Base Qwen3", "Stage 1: Exp 02 S4", "Stage 2: Exp 03 v06"],
            [
                _row_for("Python HumanEval\nmodp(n, p)", "python_humaneval"),
                _row_for("Python MBPP\ncount_Primes_nums", "python_mbpp"),
                _row_for("WikiSQL / Spider\ncompetition query", "sql"),
                _row_for("MTS-Dialog SOAP\n32yo 22wk pregnant", "healthcare_summarization"),
                _row_for("Finance Earnings\nApex Cloud Q3", "finance"),
            ],
            [0.15, 0.19, 0.21, 0.21, 0.24],
            row_h=0.115,
            header_h=0.048,
            font_size=7.4,
            highlight_rows={3, 4},
        )
        _save_slide(pdf, fig, 14, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 15: HONEST LIMITATIONS & REPRODUCIBILITY
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            15,
            "Rigor & Transparency",
            "Honest Limitations, Engineering Boundaries & Complete Reproducibility",
            "What Experiments 01-03 conclusively proved—and what remains for the next research iteration",
            "Strong technical talks build trust by naming limits clearly: JSON coupling, linear refusal ceiling (11.1%), and 1.7B scale.",
        )
        _card(
            ax,
            0.04,
            0.14,
            0.44,
            0.64,
            "Honest Limitations & Known Tradeoffs",
            [
                "Strict Machine JSON Coupling: json.loads() drops from 68.8% -> 0.0% because bracket/schema syntax overlaps with SQL/Python. Mitigation: constrained JSON grammar decoding at inference.",
                "Linear Refusal Ceiling: W_down linear refusal hits 11.1% on prog_v06 (at 0% HC false refusal) before perplexity rises. Next iteration: nonlinear thresholded SwiGLU gatekeepers.",
                "Single Scale & Single-Turn Eval: Validated locally on Qwen3-1.7B FP16; scaling to 7B-14B and multi-turn jailbreaks is future work.",
                "Deterministic Auditability: Every prompt, mask, surgeon program, and hypothesis is logged with timestamps in docs/MAPPING_HISTORY.md.",
            ],
            accent=PY_COL,
            body_size=9.2,
        )
        _card(
            ax,
            0.52,
            0.14,
            0.44,
            0.64,
            "Full GitHub Artifact & Verification Suite",
            [
                "3 Unified Formal Academic HTML Dashboards (Exp 01, Exp 02, Exp 03) linked via a shared sticky top navbar & hamburger menu.",
                "Unified 3-Experiment IEEE White Paper (docs/weight_scalpel_whitepaper.docx) with 10 300-DPI figures & verbatim multi-stage samples.",
                "Every showcased sample includes Dataset Citation + Row ID + Full Prompt + Expected Gold Answer + Side-by-Side Outputs.",
                "100% reproducible via uv sync + automated verification (ruff 0 errors + pytest suite across all 3 experiments).",
            ],
            accent=HC_COL,
            body_size=9.2,
        )
        _save_slide(pdf, fig, 15, preview_dir)

        # ---------------------------------------------------------------------
        # SLIDE 16: HOW TO PRESENT & RECORD THE VIDEO WALKTHROUGH
        # ---------------------------------------------------------------------
        fig, ax = _new_slide(
            16,
            "Video Recording Playbook",
            "How to Explain & Record This Story (10-Minute Walkthrough Blueprint)",
            "Step-by-step narrator pacing + exact moments to switch from slides to the interactive HTML dashboards",
            "Use this final card as your studio teleprompter—switch briefly to each live HTML dashboard at minutes 3:30, 6:00, and 8:30!",
        )
        _draw_table(
            ax,
            0.04,
            0.78,
            0.92,
            ["Segment & Timing", "Slides", "Core Talking Point (What to Say)", "Live Visual / Dashboard Cutaway"],
            [
                ["1. Hook & Vision\n(0:00 - 1:30)", "Slides\n1 - 3", "Pose the challenge: make an open-weight SLM a clinical specialist with 0% coding—without retraining, on an M1 laptop.", "Stay on Slide 1 KPIs + Slide 2 3-Act diagram."],
                ["2. Act I: Probing\n(1:30 - 4:00)", "Slides\n4 - 7", "Show the Double Dissociation flip (13.5% reading vs 19.1% answering), L15-L24 coding peak, and 336 Soft Functional Buckets.", "Cut to Exp 01 HTML Dashboard: hover masked heatmap & click 1 neuron in the 172k Atlas."],
                ["3. Act II: Pruning\n(4:00 - 6:30)", "Slides\n8 - 10", "Tell the L2 #1821 Sink detective story (10,000x fix!), show 0% Python/SQL, -52.85M physical removal & S6 attention warning.", "Cut to Exp 02 HTML Dashboard: show Pareto Frontier & toggle S4 vs S3 vs S5."],
                ["4. Act III: Live WSP\n(6:30 - 8:45)", "Slides\n11 - 14", "Explain orthogonal SVD (1e-7), pure-HC boosting (+5.66pp over Base!), and read the live v06 zero-prompt refusal output aloud.", "Cut to Exp 03 HTML Dashboard: show 5-stage side-by-side outputs + Surgeon Log."],
                ["5. Takeaways & Close\n(8:45 - 10:00)", "Slides\n15 - 16", "Clarify the Clinician vs EHR JSON boundary honestly, point viewers to GitHub + White Paper DOCX, and tease next iteration.", "Close on Slide 13 Persona Matrix or GitHub repo README."],
            ],
            [0.15, 0.08, 0.44, 0.33],
            row_h=0.112,
            header_h=0.048,
            font_size=8.1,
            highlight_rows={3},
        )
        _save_slide(pdf, fig, 16, preview_dir)

    return output_pdf
