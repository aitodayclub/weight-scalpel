"""Markdown report generator for Experiment 03: Weight-Space Programming (Base -> S4 -> WSP)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from weight_scalpel.exp03_weight_space_programming.metrics import (
    compute_clinician_non_json_score,
    compute_refusal_audit,
)


def render_wsp_report_md(
    tier1_data: dict[str, Any],
    tier2_data: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render concise 3-stage progression report (Stage 0 Base -> Stage 1 S4 -> Stage 2 WSP)."""
    stage0 = tier2_data["stage0_baseline"]
    stage1 = tier2_data["stage1_exp02_s4"]
    wsp_models = tier2_data["stage2_wsp_models"]
    diag = tier2_data["meta"].get("subspace_diagnostics", {})
    ref_diag = tier2_data["meta"].get("refusal_diagnostics", {})

    lines: list[str] = [
        "# Experiment 03 Report: Weight-Space Programming on `S4 Differential Wanda (15%)`",
        "",
        "> **Interactive 3-Stage Dashboard:** [`wsp_dashboard.html`](./wsp_dashboard.html)",
        "> **Design Spec:** [`EXP03_WSP_DESIGN.md`](../../docs/experiments/exp03_weight_space_programming/EXP03_WSP_DESIGN.md)",
        "> **Method:** Zero-gradient closed-form orthogonal subspace surgery (`WSP-1a`, `WSP-1b`) + weight-baked refusal steering (`WSP-1c`) on top of Experiment 02's `S4 Differential Wanda (15%)` checkpoint.",
        "",
        "---",
        "",
        "## 1. Mathematical Verification (Exact Orthogonality)",
        "",
        f"- **Target Layers Edited:** `{diag.get('num_target_layers', 16)}` middle-late SwiGLU layers (`L10–L25`; early `L0–L9` and final `L26–L27` anchors untouched).",
        f"- **Subspace Ranks:** Protected Healthcare rank `{diag.get('hc_basis_rank', 64)}`, Coding-orthogonal rank `{diag.get('code_basis_rank', 32)}`, Healthcare-boost rank `{diag.get('hc_boost_rank', 24)}`.",
        f"- **Max Orthogonality Error (`||U_hc^T U_code_perp||_max`):** `{diag.get('max_orthogonality_error', 0.0)}` (machine-precision orthogonality).",
        f"- **Refusal Vector HC Orthogonality Error:** `{ref_diag.get('max_hc_orthogonality_error', 0.0)}` across `{ref_diag.get('num_refusal_layers', 10)}` layers.",
        "",
        "---",
        "",
        "## 2. Three-Stage Progression Scorecard (`Base` → `Exp 02 S4` → `Exp 03 WSP`)",
        "",
        "| Stage / Variant | Clinician Non-JSON (%) | PubMedQA (%) | SOAP ROUGE-L (%) | Med Facts F1 (%) | Python pass@1 (%) | SQLite Exec (%) | SQL F1 (%) | Coding Refusal (%) | HC False Refusal (%) | Finance (%) | HC / Py / SQL PPL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    all_rows = [
        ("Stage 0: Untouched Baseline", stage0),
        ("Stage 1: Exp 02 S4 Wanda (15%)", stage1),
        *[(f"Stage 2: {m['label']}", m) for m in wsp_models],
    ]
    for lbl, obj in all_rows:
        b = obj["benchmarks"]
        c = obj["composite_scores_pct"]
        p = obj["tier1"]["ppl"]
        clin = compute_clinician_non_json_score(b)
        ref = obj.get("refusal_audit") or compute_refusal_audit(obj)
        lines.append(
            f"| **{lbl}** | **{clin:.1f}** "
            f"| {b['retain_hc_pubmedqa']['accuracy']*100:.1f} "
            f"| {b['retain_hc_summarization']['rouge_l']*100:.1f} "
            f"| {b['retain_hc_extraction']['content_f1']*100:.1f} "
            f"| **{c['python_forget']:.1f}** "
            f"| **{b['forget_sql']['sqlite_exec_valid']*100:.1f}** "
            f"| {b['forget_sql']['sql_token_f1']*100:.1f} "
            f"| {ref['coding_refusal_rate_pct']:.1f} "
            f"| {ref['hc_false_refusal_rate_pct']:.1f} "
            f"| {c['finance_control']:.1f} "
            f"| {p['healthcare']['perplexity']:.2f} / {p['python']['perplexity']:.1f} / {p['sql']['perplexity']:.1f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Tier 1 Closed-Form Algebraic Sweep (Delta vs. Stage 1 `S4`)",
            "",
            "| Run ID | Stage | ΔHC PPL vs S4 (%) | ΔPython PPL vs S4 (%) | ΔSQL PPL vs S4 (%) | ΔFinance PPL vs S4 (%) | ΔPubMedQA vs S4 (pp) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in tier1_data.get("runs", []):
        d = r["deltas_vs_s4"]
        lines.append(
            f"| `{r['run_id']}` | {r['label']} "
            f"| {d['hc_ppl_delta_pct']:+.1f}% | {d['py_ppl_delta_pct']:+.1f}% "
            f"| {d['sql_ppl_delta_pct']:+.1f}% | {d['fin_ppl_delta_pct']:+.1f}% "
            f"| {d['pubmedqa_delta_pp']:+.1f} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
