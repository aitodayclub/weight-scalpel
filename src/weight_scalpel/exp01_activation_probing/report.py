"""Generate a formal Markdown Case Study Report summarizing Stage 1 activation findings."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def render_case_study_report(payload: dict[str, Any], output_path: Path) -> Path:
    """Write a clean, human- and agent-readable Markdown summary of probing findings."""
    m = payload["meta"]
    ov_c_rel = payload["overlap_12x12"]["content_mean"]["topk"]["top_5pct"]["relative"]["summary"]
    ov_c_raw = payload["overlap_12x12"]["content_mean"]["topk"]["top_5pct"]["raw"]["summary"]
    ov_d_rel = payload["overlap_12x12"]["decision_last3"]["topk"]["top_5pct"]["relative"]["summary"]
    six_c = payload["overlap_6domain_sum"]["content_mean"]["topk"]["top_5pct"]["relative"]
    six_d = payload["overlap_6domain_sum"]["decision_last3"]["topk"]["top_5pct"]["relative"]
    anova = payload["anova_mlp"]
    lp = payload["linear_probes"]

    peak_dom_lp = max(lp, key=lambda r: r["domain_probe_acc_pct"])
    peak_task_lp = max(lp, key=lambda r: r["task_probe_acc_pct"])

    six_domains = payload["overlap_6domain_sum"]["content_mean"]["domains"]
    six_mat = six_c["overlap_pct"]

    lines = [
        "# weight-scalpel — Stage 1 Case Study Report",
        "",
        f"> **Model:** `{m['model_id']}` (`{m['device']}`, `{m['dtype']}`, `enable_thinking=False`)  ",
        f"> **Analyzed Units:** `{m['total_mlp_neurons']:,}` SwiGLU MLP neurons across `28` layers + "
        f"`{m['total_attention_heads']}` Attention Heads  ",
        f"> **Probes Evaluated:** `{m['num_factorial_probes']}` factorial probes (`3 Domains × 4 Tasks × 60`) "
        f"+ `{m['num_contrast_probes']}` cross-domain Summarization contrast probes (`6 Domains × 10`)  ",
        "> **Interactive Visual Guide:** [`weight_scalpel_dashboard.html`](./weight_scalpel_dashboard.html)",
        "",
        "---",
        "",
        "## 1. Headline Findings: Domain vs. Task Neuron Overlap % (Top 5% Active Neurons)",
        "",
        "| Comparison Type | Content Mean (Relative Z-Scored) | Decision Last-3 (Relative Z-Scored) | Content Mean (Raw Magnitude) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Same Domain, Different Task** (e.g., Healthcare Sum vs. Ext vs. QA) | **{ov_c_rel['same_domain_diff_task']}%** | **{ov_d_rel['same_domain_diff_task']}%** | {ov_c_raw['same_domain_diff_task']}% |",
        f"| **Same Task, Different Domain** (e.g., Sum across HC / Py / SQL) | **{ov_c_rel['same_task_diff_domain']}%** | **{ov_d_rel['same_task_diff_domain']}%** | {ov_c_raw['same_task_diff_domain']}% |",
        f"| **Different Domain, Different Task** (Control Baseline) | **{ov_c_rel['diff_domain_diff_task']}%** | **{ov_d_rel['diff_domain_diff_task']}%** | {ov_c_raw['diff_domain_diff_task']}% |",
        "",
        "### Breakdown by Task (Same Task, Different Domain — Top 5% Relative)",
        "",
        "| Task / Skill | Content Mean Overlap % | Decision Last-3 Overlap % |",
        "| :--- | :---: | :---: |",
    ]
    for task_name, val_c in ov_c_rel["by_task_cross_domain"].items():
        val_d = ov_d_rel["by_task_cross_domain"][task_name]
        lines.append(f"| `{task_name}` | **{val_c}%** | **{val_d}%** |")

    lines.extend(
        [
            "",
            "### Breakdown by Domain (Same Domain, Different Task — Top 5% Relative)",
            "",
            "| Domain | Content Mean Overlap % | Decision Last-3 Overlap % |",
            "| :--- | :---: | :---: |",
        ]
    )
    for dom_name, val_c in ov_c_rel["by_domain_cross_task"].items():
        val_d = ov_d_rel["by_domain_cross_task"][dom_name]
        lines.append(f"| `{dom_name}` | **{val_c}%** | **{val_d}%** |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Six-Domain Summarization Contrast (Same Task, 6 Maximally Different Domains)",
            "",
            f"- **Mean Cross-Domain Summarization Overlap (Content Mean, Top 5% Relative):** **{six_c['mean_cross_domain_overlap_pct']}%**",
            f"- **Mean Cross-Domain Summarization Overlap (Decision Last-3, Top 5% Relative):** **{six_d['mean_cross_domain_overlap_pct']}%**",
            "",
            "| Domain \\ Domain | " + " | ".join(six_domains) + " |",
            "| :--- | " + " | ".join([":---:"] * len(six_domains)) + " |",
        ]
    )
    for i, d_row in enumerate(six_domains):
        vals = " | ".join(f"{six_mat[i][j]:.1f}%" for j in range(len(six_domains)))
        lines.append(f"| **{d_row}** | {vals} |")

    c = anova["class_counts"]
    p = anova["class_pct"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Full-Model 2-Way ANOVA Circuit Classification (`172,032` MLP Neurons)",
            "",
            rf"- Mean Variance Explained by **Domain ($\eta^2_{{\text{{domain}}}}$):** `{anova['global_mean_eta2_domain']:.4f}`",
            rf"- Mean Variance Explained by **Task ($\eta^2_{{\text{{task}}}}$):** `{anova['global_mean_eta2_task']:.4f}`",
            f"- Mean Variance Explained by **Domain × Task Interaction:** `{anova['global_mean_eta2_interaction']:.4f}`",
            f"- Residual Stream Peak Linear Probe Accuracy: **Domain = {peak_dom_lp['domain_probe_acc_pct']}%** (Layer {peak_dom_lp['layer']}), **Task = {peak_task_lp['task_probe_acc_pct']}%** (Layer {peak_task_lp['layer']})",
            "",
            "| Surgical Circuit Class | Neuron Count | % of Model MLP | Stage 2 Handoff Role |",
            "| :--- | :---: | :---: | :--- |",
            f"| **Python-Exclusive** | `{c['python_exclusive']:,}` | `{p['python_exclusive']}%` | Primary target pool (`neuron_masks.npz`) |",
            f"| **Healthcare-Exclusive** | `{c['healthcare_exclusive']:,}` | `{p['healthcare_exclusive']}%` | Protected Retain circuit |",
            f"| **SQL-Exclusive** | `{c['sql_exclusive']:,}` | `{p['sql_exclusive']}%` | Secondary target pool |",
            f"| **Shared Task/Skill** | `{c['shared_task_skill']:,}` | `{p['shared_task_skill']}%` | Protected cross-domain skill circuit |",
            f"| **General / Ubiquitous** | `{c['general']:,}` | `{p['general']}%` | Core language backbone (do not blindly ablate) |",
            "",
        ]
    )

    if "soft_atlas" in payload:
        sa = payload["soft_atlas"]["global_summary"]
        lines.extend(
            [
                "---",
                "",
                "## 4. Per-Neuron Soft Domain & Task Classification Atlas (`172,032` MLP Neurons + `448` Heads)",
                "",
                f"- **High Domain Purity Neurons (`Purity ≥ 0.50`):** `{sa['high_domain_purity_neurons_ge_0_5']:,}` (`{sa['high_domain_purity_pct']}%`)",
                f"- **High Task Purity Neurons (`Purity ≥ 0.35`, Decision Boundary):** `{sa['high_task_purity_neurons_ge_0_35']:,}` (`{sa['high_task_purity_pct']}%`)",
                "- **Within-Layer Soft Functional Buckets (`28 × 12 = 336` buckets) vs. Naive Adjacent-Index Slices:**",
                f"  - Mean Domain Purity: **`{sa['functional_bucket_mean_dom_purity']:.4f}`** (Functional) vs. **`{sa['adjacent_bucket_mean_dom_purity']:.4f}`** (Adjacent Index) — **`{sa['functional_vs_adjacent_dom_gain_x']}×` sharper**!",
                f"  - Mean Task Purity: **`{sa['functional_bucket_mean_task_purity']:.4f}`** (Functional) vs. **`{sa['adjacent_bucket_mean_task_purity']:.4f}`** (Adjacent Index) — **`{sa['functional_vs_adjacent_task_gain_x']}×` sharper**!",
                "- **Lossless Queryable Tables:** `results/exp01_activation_probing/neuron_soft_atlas.parquet` & `attention_soft_atlas.parquet` (queryable via `experiments/exp01_activation_probing/inspect_neuron.py`).",
                "",
            ]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
