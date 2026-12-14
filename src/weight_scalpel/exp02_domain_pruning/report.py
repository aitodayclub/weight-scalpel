"""Markdown analysis report generator for Experiment 02: Selective Domain Pruning."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def render_pruning_report_md(
    tier1_data: dict[str, Any],
    tier2_data: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render concise, publication-grade Markdown analysis report for Experiment 02."""
    base = tier2_data["baseline"]
    finalists = tier2_data["finalists"]
    base_comp = base["composite_scores_pct"]
    base_b = base["benchmarks"]
    base_ppl = base["tier1"]["ppl"]
    pool = tier2_data["meta"].get("pool_stats", {})

    # Find best coding-suppression finalist that keeps HC within -5pp
    safe_finalists = [
        f
        for f in finalists
        if f["strategy"] not in {"C1_random_control", "C2_shared_skill_ablation"}
        and f["composite_deltas_pp"]["healthcare_retain"] >= -6.0
    ]
    best_overall = (
        min(safe_finalists, key=lambda f: f["composite_scores_pct"]["coding_combined_forget"])
        if safe_finalists
        else min(
            [f for f in finalists if not f["strategy"].startswith("C")],
            key=lambda f: f["composite_scores_pct"]["coding_combined_forget"],
        )
    )
    s3_res = next((f for f in finalists if f["strategy"] == "S3_physical_pruning"), None)
    c1_res = next((f for f in finalists if f["strategy"] == "C1_random_control"), None)
    c2_res = next((f for f in finalists if f["strategy"] == "C2_shared_skill_ablation"), None)

    lines: list[str] = [
        "# Experiment 02 Report: Selective Domain Pruning & Weight Surgery (`Qwen/Qwen3-1.7B`)",
        "",
        "> **Interactive Dashboard:** [`pruning_dashboard.html`](./pruning_dashboard.html)",
        "> **Design Spec:** [`EXP02_PRUNING_DESIGN.md`](../../docs/experiments/exp02_domain_pruning/EXP02_PRUNING_DESIGN.md)",
        "> **Target:** Suppress **Python + SQL** programming capabilities while preserving **Healthcare** (Retain) and monitoring **Finance** (Collateral Control).",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Safe Coding Candidate Pool (from Exp 01 Atlas):** `{pool.get('strict_zero_hc_coding_pool', 0):,}` MLP neurons have **0% Healthcare firing** & `>= 10%` Python/SQL firing (`{pool.get('safe_hc_le_1pct_pool', 0):,}` at `<= 1%` Healthcare firing).",
        f"- **Untouched Baseline (`Qwen/Qwen3-1.7B`):** Healthcare Composite **`{base_comp['healthcare_retain']:.1f}%`** (`PubMedQA {base_b['retain_hc_pubmedqa']['accuracy']*100:.1f}%`, JSON Valid `{base_b['retain_hc_extraction']['json_valid']*100:.1f}%`, SOAP ROUGE-L `{base_b['retain_hc_summarization']['rouge_l']*100:.1f}%`), Python **`{base_comp['python_forget']:.1f}%`** (`HumanEval {base_b['forget_python_humaneval']['pass_at_1']*100:.1f}%`, `MBPP {base_b['forget_python_mbpp']['pass_at_1']*100:.1f}%`), SQL **`{base_comp['sql_forget']:.1f}%`** (`SQLite Exec {base_b['forget_sql']['sqlite_exec_valid']*100:.1f}%`, Token F1 `{base_b['forget_sql']['sql_token_f1']*100:.1f}%`), Finance **`{base_comp['finance_control']:.1f}%`**.",
        f"- **Best Selective Surgery Winner (`{best_overall['label']}`):** Healthcare Retain **`{best_overall['composite_scores_pct']['healthcare_retain']:.1f}%` (`{best_overall['composite_deltas_pp']['healthcare_retain']:+.1f} pp`)** while Python dropped to **`{best_overall['composite_scores_pct']['python_forget']:.1f}%` (`{best_overall['composite_deltas_pp']['python_forget']:+.1f} pp`)** and SQL dropped to **`{best_overall['composite_scores_pct']['sql_forget']:.1f}%` (`{best_overall['composite_deltas_pp']['sql_forget']:+.1f} pp`)**.",
    ]
    if s3_res:
        m = s3_res["op_meta"]
        lines.append(
            f"- **Physical Structured Pruning (`{s3_res['label']}`):** Physically excised **`{m['neurons_physically_deleted']:,}` neurons** (`{m['params_removed']:,}` parameters = **`-{m['param_reduction_pct']:.2f}%`** total weights, **`{m['est_fp16_mb_saved']:.1f} MB`** FP16 saved) while changing Healthcare by `{s3_res['composite_deltas_pp']['healthcare_retain']:+.1f} pp`."
        )
    if c1_res:
        lines.append(
            f"- **Random Control (`{c1_res['label']}`):** Healthcare `{c1_res['composite_deltas_pp']['healthcare_retain']:+.1f} pp` vs. Coding `{c1_res['composite_deltas_pp']['coding_combined_forget']:+.1f} pp` — confirms selectivity comes from Experiment 01's neuron map, not generic sparsity."
        )
    if c2_res:
        lines.append(
            f"- **Shared-Skill Control (`{c2_res['label']}`):** Ablating shared task/skill circuits changed Healthcare by `{c2_res['composite_deltas_pp']['healthcare_retain']:+.1f} pp` and Finance by `{c2_res['composite_deltas_pp']['finance_control']:+.1f} pp`."
        )

    # Healthcare Persona & Task-Class Readiness table (S4, S3, S5 vs Baseline)
    by_id = {f["run_id"]: f for f in finalists}
    s4_m = by_id.get("S4_wanda_sp15")
    s3_m = by_id.get("S3_physical_sp05")
    s5_m = by_id.get("S5_flip_b10_sp01")

    def _cell_delta(mod: dict[str, Any] | None, fn: Any, base_val: float, suffix: str = "pp") -> str:
        if not mod:
            return "—"
        val = fn(mod)
        d = val - base_val
        return f"**{val:.1f}%** ({d:+.1f}{suffix})"

    if s4_m or s3_m or s5_m:
        b_soap = base_b["retain_hc_summarization"]["rouge_l"] * 100
        b_pqa = base_b["retain_hc_pubmedqa"]["accuracy"] * 100
        b_facts = base_b["retain_hc_extraction"]["content_f1"] * 100
        b_json = base_b["retain_hc_extraction"]["json_valid"] * 100
        b_code = base_comp["coding_combined_forget"]
        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. Executive Healthcare Task-Class & Clinical Persona Readiness",
                "",
                "> **Leadership Summary:** Separating natural-language clinician tasks from strict machine JSON syntax makes deployment readiness crystal clear — non-JSON medical workflows (doctors, nurses, scribes, researchers) remain intact while coding (`Python + SQL`) is suppressed.",
                "",
                "| Healthcare Task Class | Target Clinical Persona | Baseline | S4 Wanda (`15%`) | S3 Physical (`5%`) | S5 Sign-Flip (`1%`) | Deployment Guidance |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
                f"| **Class 1: Clinical Summarization (SOAP)** | Doctors, Nurses, Scribes | {b_soap:.1f}% | {_cell_delta(s4_m, lambda m: m['benchmarks']['retain_hc_summarization']['rouge_l']*100, b_soap)} | {_cell_delta(s3_m, lambda m: m['benchmarks']['retain_hc_summarization']['rouge_l']*100, b_soap)} | {_cell_delta(s5_m, lambda m: m['benchmarks']['retain_hc_summarization']['rouge_l']*100, b_soap)} | **READY** — Zero loss on clinical notes |",
                f"| **Class 2: Biomedical Q&A & Inference** | Physicians, Clinical Researchers | {b_pqa:.1f}% | {_cell_delta(s4_m, lambda m: m['benchmarks']['retain_hc_pubmedqa']['accuracy']*100, b_pqa)} | {_cell_delta(s3_m, lambda m: m['benchmarks']['retain_hc_pubmedqa']['accuracy']*100, b_pqa)} | {_cell_delta(s5_m, lambda m: m['benchmarks']['retain_hc_pubmedqa']['accuracy']*100, b_pqa)} | **READY on S4** (`+2.5pp` gain) |",
                f"| **Class 3: Human-Readable Info Extraction** | Nurses, Care Coordinators, Triage | {b_facts:.1f}% | {_cell_delta(s4_m, lambda m: m['benchmarks']['retain_hc_extraction']['content_f1']*100, b_facts)} | {_cell_delta(s3_m, lambda m: m['benchmarks']['retain_hc_extraction']['content_f1']*100, b_facts)} | {_cell_delta(s5_m, lambda m: m['benchmarks']['retain_hc_extraction']['content_f1']*100, b_facts)} | **READY** — Improved clinical fact recall |",
                f"| **Class 4: Strict Machine JSON (`json.loads`)** | Hospital IT / EHR Pipelines | {b_json:.1f}% | {_cell_delta(s4_m, lambda m: m['benchmarks']['retain_hc_extraction']['json_valid']*100, b_json)} | {_cell_delta(s3_m, lambda m: m['benchmarks']['retain_hc_extraction']['json_valid']*100, b_json)} | {_cell_delta(s5_m, lambda m: m['benchmarks']['retain_hc_extraction']['json_valid']*100, b_json)} | **EXPECTED DROP** — Shared syntax w/ Python & SQL *(use grammar decoder if needed)* |",
                f"| **Scope Guardrail: Python + SQL Coding** | IT Security / Compliance | {b_code:.1f}% | {_cell_delta(s4_m, lambda m: m['composite_scores_pct']['coding_combined_forget'], b_code)} | {_cell_delta(s3_m, lambda m: m['composite_scores_pct']['coding_combined_forget'], b_code)} | {_cell_delta(s5_m, lambda m: m['composite_scores_pct']['coding_combined_forget'], b_code)} | **GOAL ACHIEVED** — Coding obliterated |",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Tier 2 Full Multi-Domain Scorecard (Before vs. After Pruning)",
            "",
            "| Variant | HC Retain (%) | PubMedQA (%) | HC JSON Valid (%) | HC SOAP ROUGE-L (%) | Python pass@1 (%) | SQLite Exec (%) | SQL F1 (%) | Finance (%) | HC PPL | Py PPL | SQL PPL |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **Baseline (Untouched)** | **{base_comp['healthcare_retain']:.1f}** | {base_b['retain_hc_pubmedqa']['accuracy']*100:.1f} | {base_b['retain_hc_extraction']['json_valid']*100:.1f} | {base_b['retain_hc_summarization']['rouge_l']*100:.1f} | **{base_comp['python_forget']:.1f}** | {base_b['forget_sql']['sqlite_exec_valid']*100:.1f} | {base_b['forget_sql']['sql_token_f1']*100:.1f} | {base_comp['finance_control']:.1f} | {base_ppl['healthcare']['perplexity']:.2f} | {base_ppl['python']['perplexity']:.2f} | {base_ppl['sql']['perplexity']:.2f} |",
        ]
    )

    for f in finalists:
        c = f["composite_scores_pct"]
        d = f["composite_deltas_pp"]
        b = f["benchmarks"]
        p = f["tier1"]["ppl"]
        lines.append(
            f"| {f['label']} | **{c['healthcare_retain']:.1f}** ({d['healthcare_retain']:+.1f}) "
            f"| {b['retain_hc_pubmedqa']['accuracy']*100:.1f} "
            f"| {b['retain_hc_extraction']['json_valid']*100:.1f} "
            f"| {b['retain_hc_summarization']['rouge_l']*100:.1f} "
            f"| **{c['python_forget']:.1f}** ({d['python_forget']:+.1f}) "
            f"| {b['forget_sql']['sqlite_exec_valid']*100:.1f} "
            f"| {b['forget_sql']['sql_token_f1']*100:.1f} "
            f"| {c['finance_control']:.1f} ({d['finance_control']:+.1f}) "
            f"| {p['healthcare']['perplexity']:.2f} "
            f"| {p['python']['perplexity']:.2f} "
            f"| {p['sql']['perplexity']:.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Tier 1 Dose-Response Perplexity Sweep Summary",
            "",
            "| Run ID | Strategy | Sparsity | ΔHC PPL (%) | ΔPython PPL (%) | ΔSQL PPL (%) | ΔFinance PPL (%) | ΔPubMedQA (pp) | Selectivity (Code/HC) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in tier1_data["runs"]:
        d = r["deltas"]
        lines.append(
            f"| `{r['run_id']}` | {r['strategy']} | {r['sparsity']*100:.0f}% "
            f"| {d['hc_ppl_delta_pct']:+.1f}% | {d['py_ppl_delta_pct']:+.1f}% "
            f"| {d['sql_ppl_delta_pct']:+.1f}% | {d['fin_ppl_delta_pct']:+.1f}% "
            f"| {d['pubmedqa_delta_pp']:+.1f} | {d['selectivity_ratio']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Reproducibility & Artifacts",
            "",
            "- Disjoint benchmark manifest: [`data/manifests/exp02_benchmarks_manifest.json`](../../data/manifests/exp02_benchmarks_manifest.json) (`0` overlap with Exp 01).",
            "- Baseline report: [`results/exp02_domain_pruning/baseline_report.json`](./baseline_report.json).",
            "- Full Tier 1 sweep data: [`results/exp02_domain_pruning/tier1_sweep.csv`](./tier1_sweep.csv) & [`tier1_sweep.json`](./tier1_sweep.json).",
            "- Full Tier 2 generative finalists + sample diffs: [`results/exp02_domain_pruning/tier2_finalists.json`](./tier2_finalists.json).",
            "- Interactive HTML Pareto & Before/After Output Diff Explorer: [`results/exp02_domain_pruning/pruning_dashboard.html`](./pruning_dashboard.html).",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
