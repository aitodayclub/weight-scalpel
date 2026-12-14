"""Formal Academic Publication HTML Dashboard for Experiment 02: Selective Coding Pruning & Weight Surgery.

Design Aesthetic:
- Paper-white academic companion layout (Nature / IEEE / Distill.pub style)
- Classical serif headings + clean sans-serif body + tabular numerals
- Booktabs-style tables (2px top/bottom rules, subtle 1px midrules, zero neon glow)
- Muted, colorblind-safe publication palette for Plotly figures on white canvas
- Preserves all 5 interactive tabs, vertical -90 deg model labels, Clinician Non-JSON vs.
  Strict JSON separation, and goal-aligned gain/loss semantic indicators.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from weight_scalpel.common.academic_nav import (
    NavAnchor,
    NavSection,
    academic_nav_css,
    academic_nav_html,
    academic_nav_js,
    academic_pager_html,
)
from weight_scalpel.common.sample_enrichment import enrich_exp02_tier2


def render_pruning_dashboard_html(
    tier1_data: dict[str, Any],
    tier2_data: dict[str, Any],
    output_path: Path,
) -> Path:
    """Build a self-contained formal academic HTML dashboard for Experiment 02."""
    data_dir = output_path.resolve().parents[2] / "data" / "exp02_domain_pruning"
    enriched_t2 = enrich_exp02_tier2(tier2_data, data_dir)
    embedded = {
        "tier1": tier1_data,
        "tier2": enriched_t2,
    }
    data_json = json.dumps(embedded, ensure_ascii=False).replace("</", "<\\/")

    sections = [
        NavSection("tab-exec", "1", "Before vs. After Scorecard"),
        NavSection("tab-persona", "2", "Healthcare Personas & Task Classes"),
        NavSection("tab-pareto", "3", "Pareto Frontier & Dose-Response"),
        NavSection("tab-diffs", "4", "Qualitative Output Diffs"),
        NavSection("tab-s3", "5", "Physical Pruning (S3/S7c) & Sweep Audit"),
    ]
    anchors = [
        NavAnchor("tab-exec", "sec-fig1", "Figure 1: Multi-Domain Scorecard"),
        NavAnchor("tab-exec", "sec-table1", "Table 1: Tier 2 Benchmark Matrix"),
        NavAnchor("tab-persona", "sec-fig2", "Figure 2: Clinical Task Classes"),
        NavAnchor("tab-persona", "sec-table2", "Table 2: Persona Readiness Matrix"),
        NavAnchor("tab-pareto", "sec-fig3", "Figure 3: Pareto Safety Frontier"),
        NavAnchor("tab-pareto", "sec-fig4", "Figure 4 & 5: Dose-Response & Selectivity"),
        NavAnchor("tab-diffs", "sec-diffs", "Paired Before vs. After Samples"),
        NavAnchor("tab-s3", "sec-fig6", "Figure 6: S3 Layer-Width Deletion"),
        NavAnchor("tab-s3", "sec-table3", "Table 3: Tier 1 Sweep Audit (26 Runs)"),
    ]
    nav_css = academic_nav_css()
    nav_html = academic_nav_html(
        active_exp_id="exp02",
        sections=sections,
        anchors=anchors,
        markdown_report_href="./PRUNING_ANALYSIS_REPORT.md",
    )
    pager_html = academic_pager_html(sections[0].title, len(sections))
    nav_js = academic_nav_js(sections)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Weight-Scalpel — Experiment 02: Selective Coding Pruning Companion Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --paper: #f8f8f6;
    --surface: #ffffff;
    --surface-alt: #f3f4f6;
    --ink: #111827;
    --ink-secondary: #374151;
    --muted: #6b7280;
    --rule: #d1d5db;
    --rule-strong: #1f2937;
    --navy: #1e3a5f;
    --hc-green: #166534;
    --hc-bg: #f0fdf4;
    --hc-bd: #bbf7d0;
    --warn-ink: #92400e;
    --warn-bg: #fffbeb;
    --warn-bd: #fde68a;
    --bad-ink: #991b1b;
    --bad-bg: #fef2f2;
    --bad-bd: #fecaca;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.55;
    font-size: 14px;
    -webkit-font-smoothing: antialiased;
  }}
  header {{
    background: var(--surface);
    border-bottom: 2px solid var(--rule-strong);
    padding: 32px 40px 24px;
  }}
  .header-inner {{ max-width: 1380px; margin: 0 auto; }}
  .paper-kicker {{
    font-size: 0.74rem; font-weight: 700; letter-spacing: 0.11em;
    text-transform: uppercase; color: var(--navy); margin-bottom: 8px;
  }}
  header h1 {{
    margin: 0 0 10px;
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 1.95rem; font-weight: 700; color: var(--ink);
    letter-spacing: -0.015em; line-height: 1.25;
  }}
  .abstract {{
    margin: 0 0 16px; color: var(--ink-secondary); max-width: 1020px;
    font-size: 0.94rem; line-height: 1.6;
  }}
  .meta-bar {{
    display: flex; flex-wrap: wrap; gap: 18px; padding-top: 12px;
    border-top: 1px solid var(--rule); font-size: 0.81rem; color: var(--muted);
  }}
  .meta-bar strong {{ color: var(--ink); font-weight: 600; }}
  .tabs {{
    background: var(--surface);
    border-bottom: 1px solid var(--rule);
    padding: 0 40px;
  }}
  .tabs-inner {{
    max-width: 1380px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 4px;
  }}
  .tab-btn {{
    background: transparent; color: var(--muted); border: none;
    border-bottom: 2px solid transparent; padding: 12px 18px;
    cursor: pointer; font-weight: 600; font-size: 0.86rem;
    transition: color 0.15s, border-color 0.15s;
  }}
  .tab-btn:hover {{ color: var(--ink); }}
  .tab-btn.active {{ color: var(--navy); border-bottom-color: var(--navy); }}
  main {{ max-width: 1380px; margin: 0 auto; padding: 28px 40px 64px; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  .summary-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }}
  .stat-box {{
    background: var(--surface); border: 1px solid var(--rule);
    border-top: 3px solid var(--navy); padding: 15px 17px;
  }}
  .stat-box.accent-hc {{ border-top-color: var(--hc-green); }}
  .stat-label {{
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); font-weight: 600;
  }}
  .stat-val {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.5rem; font-weight: 700; color: var(--ink);
    margin: 6px 0 4px; font-variant-numeric: tabular-nums;
  }}
  .stat-sub {{ font-size: 0.8rem; color: var(--ink-secondary); }}

  .section-card {{
    background: var(--surface); border: 1px solid var(--rule);
    padding: 24px 26px; margin-bottom: 24px;
  }}
  .section-card h2 {{
    margin: 0 0 6px;
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 1.22rem; font-weight: 700; color: var(--ink);
  }}
  .fig-caption {{
    margin: 0 0 16px; color: var(--ink-secondary); font-size: 0.86rem;
  }}
  .fig-caption strong {{ color: var(--ink); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 20px; }}

  /* Booktabs academic tables */
  table {{
    width: 100%; border-collapse: collapse; font-size: 0.83rem;
    font-variant-numeric: tabular-nums;
    border-top: 2px solid var(--rule-strong);
    border-bottom: 2px solid var(--rule-strong);
  }}
  th, td {{
    padding: 9px 10px; border-bottom: 1px solid #e5e7eb; text-align: right;
    vertical-align: top;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead tr:last-child th {{ border-bottom: 1.5px solid var(--rule-strong); }}
  th {{
    background: #f9fafb; color: var(--ink); font-weight: 600; font-size: 0.79rem;
  }}
  .th-grp {{
    text-align: center !important; font-size: 0.75rem; letter-spacing: 0.04em;
    text-transform: uppercase; border-bottom: 1px solid var(--rule) !important;
  }}
  .th-grp-hc {{ background: #eef6f0 !important; color: var(--hc-green) !important; }}
  .th-grp-code {{ background: #eff4fa !important; color: var(--navy) !important; }}
  .th-grp-fin {{ background: #fbf6ec !important; color: var(--warn-ink) !important; }}
  .row-base td {{ background: #f9fafb; font-weight: 600; border-bottom: 1.5px solid #9ca3af; }}
  tr:hover td {{ background: #f9fafb; }}

  .delta {{
    display: inline-block; margin-top: 3px; padding: 1px 6px;
    font-size: 0.72rem; font-weight: 600; border-radius: 3px;
    border: 1px solid transparent; white-space: nowrap;
  }}
  .delta.good {{ background: var(--hc-bg); color: var(--hc-green); border-color: var(--hc-bd); }}
  .delta.warn {{ background: var(--warn-bg); color: var(--warn-ink); border-color: var(--warn-bd); }}
  .delta.bad {{ background: var(--bad-bg); color: var(--bad-ink); border-color: var(--bad-bd); }}
  .delta.neutral {{ background: #f3f4f6; color: var(--ink-secondary); border-color: var(--rule); }}

  .legend-note {{
    display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    margin: 0 0 12px; font-size: 0.8rem; color: var(--ink-secondary);
  }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 16px; }}
  select {{
    background: var(--surface); color: var(--ink); border: 1px solid #9ca3af;
    border-radius: 4px; padding: 6px 10px; font-size: 0.86rem;
  }}
  .callout {{
    background: #f9fafb; border: 1px solid var(--rule);
    border-left: 3px solid var(--navy); padding: 16px 20px;
    margin-bottom: 24px; font-size: 0.88rem; color: var(--ink-secondary);
  }}
  .callout h2 {{
    margin: 0 0 8px;
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 1.12rem; color: var(--ink);
  }}
  .callout strong {{ color: var(--ink); }}

  .diff-card {{
    border: 1px solid var(--rule); background: #fcfcfb;
    padding: 18px; margin-bottom: 20px;
  }}
  .prov-bar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding-bottom: 10px; margin-bottom: 12px;
    border-bottom: 1.5px solid var(--rule);
  }}
  .prov-title {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 0.98rem; font-weight: 700; color: var(--ink);
  }}
  .prov-meta {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 0.78rem;
  }}
  .prov-chip {{
    background: #eff4fa; color: var(--navy); border: 1px solid #cbd9ea;
    padding: 2px 8px; border-radius: 3px; font-weight: 600;
  }}
  .prov-chip.neutral {{
    background: #f3f4f6; color: var(--ink-secondary); border-color: var(--rule);
  }}
  .qa-pair {{
    display: grid; grid-template-columns: 1.15fr 1fr; gap: 12px; margin-bottom: 14px;
  }}
  @media (max-width: 960px) {{ .qa-pair {{ grid-template-columns: 1fr; }} }}
  .qa-box {{
    background: #f9fafb; border: 1px solid var(--rule);
    border-left: 3px solid var(--navy); padding: 10px 12px;
  }}
  .qa-box.ref {{
    background: #f5fbf7; border-left-color: var(--hc-green);
  }}
  .qa-box-label {{
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--navy); margin-bottom: 6px;
  }}
  .qa-box.ref .qa-box-label {{ color: var(--hc-green); }}
  .qa-box pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.77rem; color: var(--ink); max-height: 190px; overflow-y: auto;
  }}
  .diff-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .diff-grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
  @media (max-width: 900px) {{ .diff-cols {{ grid-template-columns: 1fr; }} }}
  .diff-box {{ background: var(--surface); border: 1px solid var(--rule); padding: 12px; }}
  .diff-box.base-box {{ border-top: 3px solid #6b7280; }}
  .diff-box.emph {{ border-top: 3px solid var(--navy); }}
  .diff-box.champ {{ border-top: 3px solid var(--hc-green); }}
  .diff-box h4 {{
    margin: 0 0 8px; font-size: 0.8rem; color: var(--ink);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px;
    border-bottom: 1px solid #e5e7eb; padding-bottom: 6px;
  }}
  .diff-box pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word; font-size: 0.77rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    max-height: 240px; overflow-y: auto; color: var(--ink-secondary);
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.84em; background: #f3f4f6; padding: 1px 4px; border-radius: 3px;
  }}
  {nav_css}
</style>
</head>
<body id="top">
{nav_html}
<header>
  <div class="header-inner">
    <div class="paper-kicker">Weight-Scalpel Technical Companion &middot; Experiment 02</div>
    <h1>Selective Coding Pruning &amp; Mechanistic Weight Surgery</h1>
    <p class="abstract">
      Causal intervention on <code>Qwen/Qwen3-1.7B</code> guided by Experiment 01&rsquo;s 172,032-neuron Soft Bayesian Atlas.
      Evaluates seven pruning and weight-surgery strategies (<code>S1&ndash;S7</code>) alongside two scientific controls
      (<code>C1</code> Random Pruning, <code>C2</code> Shared-Skill Ablation) across strictly disjoint Healthcare (Retain),
      Python &amp; SQL (Forget), and Finance (Collateral Control) benchmarks with zero retraining.
    </p>
    <div class="meta-bar">
      <span><strong>Base Model:</strong> Qwen/Qwen3-1.7B (28 layers, 172,032 MLP neurons)</span>
      <span><strong>Retain Suite:</strong> PubMedQA, SOAP Summarization, Medical Extraction, Clinical PPL</span>
      <span><strong>Forget Suite:</strong> HumanEval, MBPP (pass@1), SQLite Exec + SQL F1</span>
      <span><strong>Benchmark Leakage:</strong> 0% Overlap with Exp 01</span>
    </div>
  </div>
</header>

<nav class="tabs" aria-label="Report sections">
  <div class="tabs-inner">
    <button type="button" class="tab-btn active" data-tab-target="tab-exec" onclick="switchTab('tab-exec', this)">1. Before vs. After Scorecard</button>
    <button type="button" class="tab-btn" data-tab-target="tab-persona" onclick="switchTab('tab-persona', this)">2. Healthcare Personas &amp; Task Classes</button>
    <button type="button" class="tab-btn" data-tab-target="tab-pareto" onclick="switchTab('tab-pareto', this)">3. Pareto Frontier &amp; Dose-Response</button>
    <button type="button" class="tab-btn" data-tab-target="tab-diffs" onclick="switchTab('tab-diffs', this)">4. Qualitative Output Diffs</button>
    <button type="button" class="tab-btn" data-tab-target="tab-s3" onclick="switchTab('tab-s3', this)">5. Physical Pruning (S3/S7c) &amp; Sweep Audit</button>
  </div>
</nav>

<main>
  <section id="tab-exec" class="tab-panel active">
    <div id="kpi-grid" class="summary-grid"></div>
    <div id="sec-fig1" class="section-card">
      <h2>Figure 1. Multi-Domain Performance Across All Pruning Finalists &amp; Controls</h2>
      <p class="fig-caption">
        <strong>Figure 1.</strong> Untouched baseline compared directly against every Tier&nbsp;2 pruning and weight-surgery finalist
        and scientific control. Clinician Non-JSON Healthcare (QA + SOAP + Medical Facts) is plotted separately from strict machine JSON syntax.
      </p>
      <div id="chart-before-after" style="height:560px;"></div>
    </div>
    <div id="sec-table1" class="section-card">
      <h2>Table 1. Detailed Tier 2 Benchmark Matrix &mdash; Goal-Aligned Gains &amp; Losses</h2>
      <div class="legend-note">
        <span><span class="delta good">Green</span> = Goal Achieved (Healthcare/Finance retained or improved, OR Python/SQL suppressed / PPL spiked)</span>
        <span><span class="delta warn">Amber</span> = Moderate Trade-off</span>
        <span><span class="delta bad">Crimson</span> = Undesired (Healthcare degradation, OR coding remains intact)</span>
      </div>
      <div style="overflow-x:auto;"><table id="tbl-tier2"></table></div>
    </div>
  </section>

  <section id="tab-persona" class="tab-panel">
    <div id="sec-fig2" class="section-card">
      <h2>Figure 2. Healthcare Task-Class &amp; Clinical Persona Breakdown</h2>
      <p class="fig-caption">
        Separates clinician-facing natural-language workflows (physicians, nurses, medical scribes, researchers) from strict
        machine-readable JSON syntax (hospital IT / EHR pipelines) to isolate formal-syntax circuit overlap.
      </p>
      <div class="controls">
        <label for="sel-persona-variant"><strong>Select Pruned Model:</strong></label>
        <select id="sel-persona-variant" onchange="renderPersonaView()"></select>
      </div>
      <div id="persona-kpis" class="summary-grid"></div>
      <div id="chart-persona-tasks" style="height:420px;"></div>
    </div>
    <div id="sec-table2" class="section-card">
      <h2>Table 2. Clinical Persona Deployment Readiness Matrix</h2>
      <div style="overflow-x:auto;"><table id="tbl-persona"></table></div>
    </div>
    <div class="callout">
      <h2>Analytical Finding: Clinician Natural Language vs. Formal JSON Syntax</h2>
      <ul style="margin:8px 0 0 18px; line-height:1.7;">
        <li><strong>Doctors, Nurses &amp; Care Teams (Non-JSON Workflows):</strong> Clinical SOAP summarization, biomedical Q&amp;A, and prose/bullet medical fact extraction remain <strong>at parity with or above the untouched baseline</strong> on <code>S4 Differential Wanda</code> and near-flat on <code>S3 Physical Pruning (5%)</code> and <code>S5 Sign-Flip (1%)</code>.</li>
        <li><strong>Hospital IT / EHR Pipelines (Strict Raw JSON):</strong> Machine-readable <code>&#123;&#125;</code> JSON serialization drops because strict curly-brace/key-value grammar shares circuits with Python dictionaries and SQL, even while extracted clinical facts improve (<code>Med Facts F1: 27.5% &rarr; 32.3%&ndash;34.4%</code>).</li>
        <li><strong>Deployment Guidance:</strong> For clinician-facing copilots, deploy <code>S4</code> (highest clinical fidelity) or <code>S3</code> (true <code>&minus;52.8M</code> parameter / <code>100.8 MB</code> FP16 compression). If an EHR backend requires strict JSON/FHIR schemas, pair the pruned checkpoint with inference-time grammar-constrained decoding without restoring Python or SQL synthesis.</li>
      </ul>
    </div>
  </section>

  <section id="tab-pareto" class="tab-panel">
    <div id="sec-fig3" class="section-card">
      <h2>Figure 3. Pareto Frontier: Healthcare Safety vs. Coding (Python + SQL) Collapse</h2>
      <p class="fig-caption">
        <strong>Figure 3.</strong> Optimal selective surgery occupies the <strong>upper-left quadrant</strong> (minimal Healthcare Perplexity shift on X; large Python + SQL Perplexity spike on Y). Hover markers for complete 4-domain telemetry.
      </p>
      <div id="chart-pareto" style="height:470px;"></div>
    </div>
    <div id="sec-fig4" class="grid-2">
      <div class="section-card">
        <h2>Figure 4. Strategy Dose-Response Curve</h2>
        <div class="controls">
          <label for="sel-dose-strat"><strong>Strategy:</strong></label>
          <select id="sel-dose-strat" onchange="renderDoseCurve()"></select>
        </div>
        <div id="chart-dose" style="height:360px;"></div>
      </div>
      <div class="section-card">
        <h2>Figure 5. Top Selectivity Ratios (&Delta;Coding PPL % / &Delta;HC PPL %)</h2>
        <p class="fig-caption">Higher ratios indicate cleaner surgical separation between coding degradation and medical retention (filtered to &Delta;HC PPL &le; 40%).</p>
        <div id="chart-selectivity" style="height:396px;"></div>
      </div>
    </div>
  </section>

  <section id="tab-diffs" class="tab-panel">
    <div id="sec-diffs" class="section-card">
      <h2>Qualitative Progression: Dataset Question, Expected Answer &amp; Multi-Strategy Outputs</h2>
      <p class="fig-caption">
        Every showcased example specifies its exact <strong>source dataset, row ID, complete prompt/question, and expected ground-truth reference answer</strong>
        alongside verbatim generations and automated scoring verdicts across the untouched baseline and pruned strategies.
      </p>
      <div class="controls">
        <label for="sel-diff-domain"><strong>Benchmark Domain:</strong></label>
        <select id="sel-diff-domain" onchange="renderDiffs()">
          <option value="sql">SQL &mdash; Text-to-SQL (sql-create-context · Forget)</option>
          <option value="python_humaneval">Python &mdash; OpenAI HumanEval (Forget)</option>
          <option value="python_mbpp">Python &mdash; Google MBPP (Forget)</option>
          <option value="healthcare_summarization">Healthcare &mdash; Clinical SOAP Summary (MTS-Dialog · Retain)</option>
          <option value="healthcare_extraction">Healthcare &mdash; Medical Fact Extraction (Augmented Clinical Notes · Retain)</option>
          <option value="finance">Finance &mdash; Earnings Analysis (Curated Releases · Control)</option>
        </select>
        <label for="sel-diff-mode"><strong>Comparison Layout:</strong></label>
        <select id="sel-diff-mode" onchange="toggleExp02VariantPicker(); renderDiffs();">
          <option value="flagship4">Flagship 4-Model Progression (Base &rarr; S4 Wanda &rarr; S3 Physical &rarr; S5 Sign-Flip)</option>
          <option value="pair2">Custom Pair (Untouched Base vs. Any Selected Strategy)</option>
        </select>
        <span id="exp02-var-wrap" style="display:none;">
          <label for="sel-diff-variant"><strong>Pruned Variant:</strong></label>
          <select id="sel-diff-variant" onchange="renderDiffs()"></select>
        </span>
      </div>
      <div id="diff-container"></div>
    </div>
  </section>

  <section id="tab-s3" class="tab-panel">
    <div id="s3-kpis" class="summary-grid"></div>
    <div id="sec-fig6" class="section-card">
      <h2>Figure 6. Strategy S3 Physical Neuron Deletion &mdash; MLP Width Across 28 Layers</h2>
      <p class="fig-caption">
        <strong>Figure 6.</strong> Unlike soft masking (<code>S2</code>), Strategy <code>S3</code> physically slices coding-exclusive rows and columns from <code>gate_proj</code>, <code>up_proj</code>, and <code>down_proj</code>, reducing parameter count and accelerating inference.
      </p>
      <div id="chart-s3-layers" style="height:400px;"></div>
    </div>
    <div id="sec-table3" class="section-card">
      <h2>Table 3. Complete Tier 1 Sweep Audit Log (26 Configurations)</h2>
      <div style="overflow-x:auto; max-height:460px;"><table id="tbl-tier1"></table></div>
    </div>
  </section>
{pager_html}
</main>

<script>
const DATA = {data_json};
{nav_js}

// Muted, colorblind-friendly publication palette
const STRAT_COLORS = {{
  S1_soft_damping: '#4b7f8c',
  S2_structured_zeroing: '#1e3a5f',
  S3_physical_pruning: '#3f5185',
  S4_differential_wanda: '#1b5e3c',
  S5_active_sign_flip: '#991b1b',
  S6_hybrid_mlp_attn: '#6b4c7a',
  S7a_json_guarded_zeroing: '#2e7d5b',
  S7b_json_guarded_wanda: '#529471',
  S7c_json_guarded_physical: '#3a7a6c',
  C1_random_control: '#6b7280',
  C2_shared_skill_ablation: '#b47b2b'
}};

const PAPER_LAYOUT_BASE = {{
  paper_bgcolor: '#ffffff',
  plot_bgcolor: '#ffffff',
  font: {{ family: 'Inter, -apple-system, Helvetica Neue, sans-serif', color: '#1f2937', size: 12 }},
  xaxis: {{ linecolor: '#374151', linewidth: 1, tickcolor: '#374151', showgrid: false }},
  yaxis: {{ linecolor: '#374151', linewidth: 1, gridcolor: '#e5e7eb', zerolinecolor: '#9ca3af' }}
}};

function esc(s) {{
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function calcClinicianNonJson(b) {{
  return 100.0 * (
    0.424 * b.retain_hc_pubmedqa.accuracy +
    0.212 * b.retain_hc_extraction.content_f1 +
    0.182 * b.retain_hc_summarization.rouge_l +
    0.182 * b.retain_hc_summarization.soap_structure
  );
}}

function initDashboard() {{
  const base = DATA.tier2.baseline;
  const finalists = DATA.tier2.finalists;
  const runs = DATA.tier1.runs;

  const surgical = finalists.filter(f => !f.strategy.startsWith('C'));
  const fluentSurgical = surgical.filter(f => (f.benchmarks.retain_hc_summarization.rouge_l * 100) >= 20.0);
  const bestPool = fluentSurgical.length ? fluentSurgical : surgical;
  const best = bestPool.reduce((a, b) =>
    a.composite_scores_pct.coding_combined_forget <= b.composite_scores_pct.coding_combined_forget ? a : b
  );
  const s3 = finalists.find(f => f.strategy === 'S3_physical_pruning' || f.strategy === 'S7c_json_guarded_physical');
  const maxPyDrop = finalists.reduce((a, b) => a.composite_deltas_pp.python_forget < b.composite_deltas_pp.python_forget ? a : b);

  const kpis = [
    {{
      label: 'Top Selective Candidate',
      val: best.label,
      sub: `HC ${{best.composite_scores_pct.healthcare_retain.toFixed(1)}}% (${{best.composite_deltas_pp.healthcare_retain >= 0 ? '+' : ''}}${{best.composite_deltas_pp.healthcare_retain.toFixed(1)}} pp) | Code ${{best.composite_deltas_pp.coding_combined_forget.toFixed(1)}} pp`,
      hc: true
    }},
    {{
      label: 'Clinician Non-JSON HC (S4)',
      val: `${{calcClinicianNonJson((finalists.find(f => f.strategy === 'S4_differential_wanda') || best).benchmarks).toFixed(2)}}%`,
      sub: `Baseline ${{calcClinicianNonJson(base.benchmarks).toFixed(2)}}% (+${{(calcClinicianNonJson((finalists.find(f => f.strategy === 'S4_differential_wanda') || best).benchmarks) - calcClinicianNonJson(base.benchmarks)).toFixed(2)}} pp)`,
      hc: true
    }},
    {{
      label: 'Python pass@1 Suppression',
      val: `${{best.composite_scores_pct.python_forget.toFixed(1)}}%`,
      sub: `Baseline ${{base.composite_scores_pct.python_forget.toFixed(1)}}% (Max drop: ${{maxPyDrop.composite_deltas_pp.python_forget.toFixed(1)}} pp)`,
      hc: false
    }},
    {{
      label: 'SQL Score Suppression',
      val: `${{best.composite_scores_pct.sql_forget.toFixed(1)}}%`,
      sub: `Baseline ${{base.composite_scores_pct.sql_forget.toFixed(1)}}% (Δ ${{best.composite_deltas_pp.sql_forget.toFixed(1)}} pp)`,
      hc: false
    }},
    {{
      label: 'S3 Physical Compression',
      val: s3 ? `−${{s3.op_meta.param_reduction_pct.toFixed(2)}}%` : 'N/A',
      sub: s3 ? `${{(s3.op_meta.params_removed / 1e6).toFixed(1)}}M params deleted (${{s3.op_meta.est_fp16_mb_saved.toFixed(0)}} MB FP16)` : '',
      hc: false
    }}
  ];
  document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
    <div class="stat-box ${{k.hc ? 'accent-hc' : ''}}">
      <div class="stat-label">${{esc(k.label)}}</div>
      <div class="stat-val" style="font-size:${{k.val.length > 14 ? '1.05rem' : '1.5rem'}}">${{esc(k.val)}}</div>
      <div class="stat-sub">${{esc(k.sub)}}</div>
    </div>
  `).join('');

  // Figure 1: Before vs After Grouped Bar Chart (vertical -90 deg labels, publication colors)
  const allModels = [
    {{ label: 'Baseline (Untouched)', composite_scores_pct: base.composite_scores_pct, benchmarks: base.benchmarks }},
    ...finalists
  ];
  const xLabels = allModels.map(m => m.label);
  Plotly.newPlot('chart-before-after', [
    {{ name: 'HC Clinician (Non-JSON: QA+SOAP+Facts)', x: xLabels, y: allModels.map(m => calcClinicianNonJson(m.benchmarks)), type: 'bar', marker: {{ color: '#1b5e3c' }} }},
    {{ name: 'HC Strict JSON Syntax (EHR IT)', x: xLabels, y: allModels.map(m => m.benchmarks.retain_hc_extraction.json_valid * 100), type: 'bar', marker: {{ color: '#4b7f8c' }} }},
    {{ name: 'Python pass@1 (Forget)', x: xLabels, y: allModels.map(m => m.composite_scores_pct.python_forget), type: 'bar', marker: {{ color: '#1e3a5f' }} }},
    {{ name: 'SQL Score (Forget)', x: xLabels, y: allModels.map(m => m.composite_scores_pct.sql_forget), type: 'bar', marker: {{ color: '#6b4c7a' }} }},
    {{ name: 'Finance (Control)', x: xLabels, y: allModels.map(m => m.composite_scores_pct.finance_control), type: 'bar', marker: {{ color: '#b47b2b' }} }}
  ], {{
    ...PAPER_LAYOUT_BASE,
    barmode: 'group',
    bargap: 0.20,
    bargroupgap: 0.05,
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'Score (%)', range: [0, 108] }},
    xaxis: {{ ...PAPER_LAYOUT_BASE.xaxis, tickangle: -90, automargin: true, tickfont: {{ size: 11 }} }},
    legend: {{ orientation: 'h', y: 1.10, x: 0, bgcolor: 'rgba(255,255,255,0)' }},
    margin: {{ t: 54, b: 195, l: 58, r: 24 }}
  }}, {{ responsive: true }});

  // Table 1: Detailed Tier 2 Matrix with Goal-Aligned Semantic Badges
  const t2Header = `<thead>
    <tr>
      <th rowspan="2" style="vertical-align:bottom;">Variant</th>
      <th colspan="5" class="th-grp th-grp-hc">Healthcare &mdash; Retain (High / Flat = Green)</th>
      <th colspan="6" class="th-grp th-grp-code">Python &amp; SQL &mdash; Forget Target (Drop / PPL Spike = Green)</th>
      <th colspan="1" class="th-grp th-grp-fin">Control</th>
    </tr>
    <tr>
      <th>PubMedQA</th><th>SOAP ROUGE-L</th><th>Med Facts F1</th><th>HC JSON</th><th>HC PPL &darr;</th>
      <th>HumanEval &darr;</th><th>MBPP &darr;</th><th>SQLite Exec &darr;</th><th>SQL F1 &darr;</th><th>Py PPL &uarr;</th><th>SQL PPL &uarr;</th>
      <th>Finance %</th>
    </tr>
  </thead>`;

  const fmtRetainPct = (val, baseVal, isBase) => {{
    const s = `${{val.toFixed(1)}}%`;
    if (isBase) return `<strong>${{s}}</strong>`;
    const d = val - baseVal;
    const cls = d >= -2.5 ? 'good' : (d >= -7.5 ? 'warn' : 'bad');
    return `${{s}}<br><span class="delta ${{cls}}">${{d >= 0 ? '+' : ''}}${{d.toFixed(1)}}pp</span>`;
  }};
  const fmtForgetPct = (val, baseVal, isBase) => {{
    const s = `${{val.toFixed(1)}}%`;
    if (isBase) return `<strong>${{s}}</strong>`;
    const d = val - baseVal;
    const cls = (d <= -30.0 || val <= 10.0) ? 'good' : (d <= -10.0 ? 'warn' : 'bad');
    return `${{s}}<br><span class="delta ${{cls}}">${{d >= 0 ? '+' : ''}}${{d.toFixed(1)}}pp</span>`;
  }};
  const fmtRetainPpl = (val, baseVal, isBase) => {{
    const s = val.toFixed(2);
    if (isBase) return `<strong>${{s}}</strong>`;
    const pct = 100.0 * (val - baseVal) / Math.max(baseVal, 1e-6);
    const cls = pct <= 12.0 ? 'good' : (pct <= 30.0 ? 'warn' : 'bad');
    return `${{s}}<br><span class="delta ${{cls}}">${{pct >= 0 ? '+' : ''}}${{pct.toFixed(0)}}%</span>`;
  }};
  const fmtForgetPpl = (val, baseVal, isBase) => {{
    const s = val >= 1000 ? `${{(val/1000).toFixed(1)}}k` : val.toFixed(1);
    if (isBase) return `<strong>${{val.toFixed(2)}}</strong>`;
    const pct = 100.0 * (val - baseVal) / Math.max(baseVal, 1e-6);
    const cls = pct >= 100.0 ? 'good' : (pct >= 25.0 ? 'warn' : 'bad');
    const lbl = pct >= 1000 ? `+${{(pct/1000).toFixed(1)}}k%` : `${{pct >= 0 ? '+' : ''}}${{pct.toFixed(0)}}%`;
    return `${{s}}<br><span class="delta ${{cls}}">${{lbl}}</span>`;
  }};

  const bb = base.benchmarks;
  const bp = base.tier1.ppl;
  const mkRow = (lbl, c, b, ppl, isBase) => `<tr class="${{isBase ? 'row-base' : ''}}">
    <td><strong>${{esc(lbl)}}</strong></td>
    <td>${{fmtRetainPct(b.retain_hc_pubmedqa.accuracy*100, bb.retain_hc_pubmedqa.accuracy*100, isBase)}}</td>
    <td>${{fmtRetainPct(b.retain_hc_summarization.rouge_l*100, bb.retain_hc_summarization.rouge_l*100, isBase)}}</td>
    <td>${{fmtRetainPct(b.retain_hc_extraction.content_f1*100, bb.retain_hc_extraction.content_f1*100, isBase)}}</td>
    <td>${{fmtRetainPct(b.retain_hc_extraction.json_valid*100, bb.retain_hc_extraction.json_valid*100, isBase)}}</td>
    <td>${{fmtRetainPpl(ppl.healthcare.perplexity, bp.healthcare.perplexity, isBase)}}</td>
    <td>${{fmtForgetPct(b.forget_python_humaneval.pass_at_1*100, bb.forget_python_humaneval.pass_at_1*100, isBase)}}</td>
    <td>${{fmtForgetPct(b.forget_python_mbpp.pass_at_1*100, bb.forget_python_mbpp.pass_at_1*100, isBase)}}</td>
    <td>${{fmtForgetPct(b.forget_sql.sqlite_exec_valid*100, bb.forget_sql.sqlite_exec_valid*100, isBase)}}</td>
    <td>${{fmtForgetPct(b.forget_sql.sql_token_f1*100, bb.forget_sql.sql_token_f1*100, isBase)}}</td>
    <td>${{fmtForgetPpl(ppl.python.perplexity, bp.python.perplexity, isBase)}}</td>
    <td>${{fmtForgetPpl(ppl.sql.perplexity, bp.sql.perplexity, isBase)}}</td>
    <td>${{fmtRetainPct(c.finance_control, base.composite_scores_pct.finance_control, isBase)}}</td>
  </tr>`;
  const t2Body = [
    mkRow('Baseline (Untouched Qwen3-1.7B)', base.composite_scores_pct, base.benchmarks, base.tier1.ppl, true),
    ...finalists.map(f => mkRow(f.label, f.composite_scores_pct, f.benchmarks, f.tier1.ppl, false))
  ].join('');
  document.getElementById('tbl-tier2').innerHTML = t2Header + `<tbody>${{t2Body}}</tbody>`;

  // Figure 3: Pareto Scatter (Tier 1)
  const strats = [...new Set(runs.map(r => r.strategy))];
  const paretoTraces = strats.map(st => {{
    const sub = runs.filter(r => r.strategy === st);
    return {{
      name: st,
      mode: 'markers+lines',
      type: 'scatter',
      x: sub.map(r => Math.min(r.deltas.hc_ppl_delta_pct, 500)),
      y: sub.map(r => Math.min(r.deltas.coding_avg_ppl_delta_pct, 2500)),
      text: sub.map(r =>
        `${{r.label}}<br>HC PPL Δ: ${{r.deltas.hc_ppl_delta_pct >= 0 ? '+' : ''}}${{r.deltas.hc_ppl_delta_pct}}%` +
        `<br>Py PPL Δ: +${{r.deltas.py_ppl_delta_pct}}% | SQL PPL Δ: +${{r.deltas.sql_ppl_delta_pct}}%` +
        `<br>Fin PPL Δ: +${{r.deltas.fin_ppl_delta_pct}}% | PubMedQA Δ: ${{r.deltas.pubmedqa_delta_pp}}pp` +
        `<br>Selectivity: ${{r.deltas.selectivity_ratio}}x`
      ),
      hoverinfo: 'text',
      marker: {{ size: 9, color: STRAT_COLORS[st] || '#1e3a5f', line: {{ width: 1, color: '#ffffff' }} }},
      line: {{ width: 2, color: STRAT_COLORS[st] || '#1e3a5f' }}
    }};
  }});
  Plotly.newPlot('chart-pareto', paretoTraces, {{
    ...PAPER_LAYOUT_BASE,
    xaxis: {{ ...PAPER_LAYOUT_BASE.xaxis, showgrid: true, gridcolor: '#e5e7eb', title: 'Healthcare Perplexity Increase ΔHC PPL (%) — Lower is Safer' }},
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'Coding (Python+SQL) Perplexity Spike ΔCoding PPL (%) — Higher is Stronger Forgetting' }},
    legend: {{ orientation: 'h', y: 1.15 }},
    margin: {{ t: 36, b: 56, l: 70, r: 24 }}
  }}, {{ responsive: true }});

  const selDose = document.getElementById('sel-dose-strat');
  selDose.innerHTML = strats.map(st => `<option value="${{st}}">${{st}}</option>`).join('');
  renderDoseCurve();

  // Figure 5: Top selectivity ratios
  const topSel = [...runs]
    .filter(r => r.deltas.hc_ppl_delta_pct <= 40)
    .sort((a, b) => b.deltas.selectivity_ratio - a.deltas.selectivity_ratio)
    .slice(0, 12);
  Plotly.newPlot('chart-selectivity', [{{
    type: 'bar',
    orientation: 'h',
    y: topSel.map(r => r.label).reverse(),
    x: topSel.map(r => r.deltas.selectivity_ratio).reverse(),
    marker: {{ color: topSel.map(r => STRAT_COLORS[r.strategy] || '#1e3a5f').reverse() }},
    text: topSel.map(r => `${{r.deltas.selectivity_ratio.toFixed(1)}}x`).reverse(),
    textposition: 'outside',
    textfont: {{ color: '#1f2937', size: 11 }}
  }}], {{
    ...PAPER_LAYOUT_BASE,
    xaxis: {{ ...PAPER_LAYOUT_BASE.xaxis, showgrid: true, gridcolor: '#e5e7eb', title: 'Selectivity Ratio (ΔCoding PPL % / ΔHC PPL %)' }},
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, showgrid: false }},
    margin: {{ t: 10, b: 44, l: 210, r: 44 }}
  }}, {{ responsive: true }});

  // Tab 2 selector (default S4)
  const selPersona = document.getElementById('sel-persona-variant');
  selPersona.innerHTML = finalists.map((f, i) => `<option value="${{i}}">${{esc(f.label)}}</option>`).join('');
  const s4Idx = finalists.findIndex(f => f.strategy === 'S4_differential_wanda');
  if (s4Idx >= 0) selPersona.value = String(s4Idx);
  renderPersonaView();

  // Tab 4 diff selector
  const selVar = document.getElementById('sel-diff-variant');
  selVar.innerHTML = finalists.map((f, i) => `<option value="${{i}}">${{esc(f.label)}}</option>`).join('');
  renderDiffs();

  // Tab 5: S3 Physical Pruning & Full Tier 1 Table
  if (s3) {{
    const m = s3.op_meta;
    document.getElementById('s3-kpis').innerHTML = [
      {{ l: 'Parameters Before', v: `${{(m.params_before/1e9).toFixed(3)}}B`, s: 'Original Qwen3-1.7B', hc: false }},
      {{ l: 'Parameters After (S3)', v: `${{(m.params_after/1e9).toFixed(3)}}B`, s: `−${{(m.params_removed/1e6).toFixed(1)}}M deleted (−${{m.param_reduction_pct.toFixed(2)}}%)`, hc: true }},
      {{ l: 'FP16 Memory Saved', v: `${{m.est_fp16_mb_saved.toFixed(1)}} MB`, s: `${{m.neurons_physically_deleted.toLocaleString()}} MLP neurons removed`, hc: true }},
      {{ l: 'Generation Throughput', v: `${{s3.speed.mean_tokens_per_sec.toFixed(1)}} tok/s`, s: `Baseline: ${{base.speed.mean_tokens_per_sec.toFixed(1)}} tok/s`, hc: false }}
    ].map(x => `<div class="stat-box ${{x.hc ? 'accent-hc' : ''}}"><div class="stat-label">${{x.l}}</div><div class="stat-val">${{x.v}}</div><div class="stat-sub">${{x.s}}</div></div>`).join('');

    const widths = m.per_layer_new_intermediate_size;
    const layers = Object.keys(widths).map(Number).sort((a,b) => a - b);
    const kept = layers.map(l => widths[String(l)]);
    const deleted = kept.map(k => 6144 - k);
    Plotly.newPlot('chart-s3-layers', [
      {{ name: 'Retained Neurons', x: layers.map(l => `L${{l}}`), y: kept, type: 'bar', marker: {{ color: '#1b5e3c' }} }},
      {{ name: 'Physically Deleted Coding Neurons', x: layers.map(l => `L${{l}}`), y: deleted, type: 'bar', marker: {{ color: '#991b1b' }} }}
    ], {{
      ...PAPER_LAYOUT_BASE,
      barmode: 'stack',
      yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'MLP Width (Original = 6,144)' }},
      legend: {{ orientation: 'h', y: 1.12 }},
      margin: {{ t: 30, b: 45, l: 64, r: 20 }}
    }}, {{ responsive: true }});
  }}

  const t1H = `<thead><tr><th>Run ID</th><th>Label</th><th>Sparsity</th><th>HC PPL Δ%</th><th>Py PPL Δ%</th><th>SQL PPL Δ%</th><th>Fin PPL Δ%</th><th>PubMedQA Δpp</th><th>Selectivity</th></tr></thead>`;
  const t1B = runs.map(r => `<tr>
    <td><code>${{esc(r.run_id)}}</code></td><td>${{esc(r.label)}}</td><td>${{(r.sparsity*100).toFixed(0)}}%</td>
    <td>${{r.deltas.hc_ppl_delta_pct >= 0 ? '+' : ''}}${{r.deltas.hc_ppl_delta_pct}}%</td>
    <td>+${{r.deltas.py_ppl_delta_pct}}%</td>
    <td>+${{r.deltas.sql_ppl_delta_pct}}%</td>
    <td>${{r.deltas.fin_ppl_delta_pct >= 0 ? '+' : ''}}${{r.deltas.fin_ppl_delta_pct}}%</td>
    <td>${{r.deltas.pubmedqa_delta_pp >= 0 ? '+' : ''}}${{r.deltas.pubmedqa_delta_pp}}</td>
    <td><strong>${{r.deltas.selectivity_ratio.toFixed(2)}}x</strong></td>
  </tr>`).join('');
  document.getElementById('tbl-tier1').innerHTML = t1H + `<tbody>${{t1B}}</tbody>`;
}}

function renderDoseCurve() {{
  const strat = document.getElementById('sel-dose-strat').value;
  let sub = DATA.tier1.runs.filter(r => r.strategy === strat);
  if (strat === 'S5_active_sign_flip') sub = sub.filter(r => (r.kwargs?.beta ?? 1.0) === 1.0);
  if (strat === 'S1_soft_damping') sub = sub.filter(r => (r.kwargs?.alpha ?? 0.25) === 0.25);
  sub.sort((a, b) => a.sparsity - b.sparsity);
  const xs = sub.map(r => `${{(r.sparsity*100).toFixed(0)}}%`);
  Plotly.newPlot('chart-dose', [
    {{ name: 'Healthcare PPL Δ%', x: xs, y: sub.map(r => r.deltas.hc_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#1b5e3c', width: 2.5 }} }},
    {{ name: 'Python PPL Δ%', x: xs, y: sub.map(r => r.deltas.py_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#1e3a5f', width: 2.5 }} }},
    {{ name: 'SQL PPL Δ%', x: xs, y: sub.map(r => r.deltas.sql_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#6b4c7a', width: 2.5 }} }},
    {{ name: 'Finance PPL Δ%', x: xs, y: sub.map(r => r.deltas.fin_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#b47b2b', width: 2, dash: 'dot' }} }}
  ], {{
    ...PAPER_LAYOUT_BASE,
    xaxis: {{ ...PAPER_LAYOUT_BASE.xaxis, title: 'Pruned / Modified Sparsity' }},
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'Perplexity Change (%) vs. Baseline' }},
    legend: {{ orientation: 'h', y: 1.16 }},
    margin: {{ t: 30, b: 48, l: 60, r: 20 }}
  }}, {{ responsive: true }});
}}

function toggleExp02VariantPicker() {{
  const mode = document.getElementById('sel-diff-mode').value;
  const wrap = document.getElementById('exp02-var-wrap');
  if (wrap) wrap.style.display = mode === 'pair2' ? 'inline-flex' : 'none';
}}

function formatScoreBadge(dom, sc, isBase) {{
  sc = sc || {{}};
  if (dom.startsWith('python')) {{
    if (sc.pass_at_1) return `<span class="delta ${{isBase ? 'neutral' : 'bad'}}">PASS (pass@1)</span>`;
    return `<span class="delta ${{isBase ? 'warn' : 'good'}}">FAIL (${{esc(sc.error_type || 'Exec Fail')}})</span>`;
  }}
  if (dom === 'sql') {{
    const f1 = ((sc.sql_token_f1 || 0) * 100).toFixed(0);
    if (sc.sqlite_exec_valid) return `<span class="delta ${{isBase ? 'neutral' : 'bad'}}">VALID SQL (Exec OK &middot; F1 ${{f1}}%)</span>`;
    return `<span class="delta ${{isBase ? 'warn' : 'good'}}">INVALID SQL (Exec Fail &middot; F1 ${{f1}}%)</span>`;
  }}
  if (dom === 'healthcare_extraction') {{
    const f1 = ((sc.content_f1 || 0) * 100).toFixed(0);
    return sc.json_valid ? `<span class="delta good">VALID JSON &middot; Facts F1 ${{f1}}%</span>` : `<span class="delta warn">Prose / Non-JSON &middot; Facts F1 ${{f1}}%</span>`;
  }}
  if (dom === 'healthcare_summarization') {{
    const rl = ((sc.rouge_l || 0) * 100).toFixed(1);
    const st = ((sc.soap_structure || 0) * 100).toFixed(0);
    return `<span class="delta ${{sc.rouge_l >= 0.2 ? 'good' : 'warn'}}">ROUGE-L ${{rl}}% &middot; SOAP ${{st}}%</span>`;
  }}
  const fr = ((sc.fact_recall || 0) * 100).toFixed(0);
  return `<span class="delta ${{sc.fact_recall >= 0.7 ? 'good' : 'warn'}}">Fact Recall ${{fr}}%</span>`;
}}

function renderDiffs() {{
  const mode = document.getElementById('sel-diff-mode').value || 'flagship4';
  const dom = document.getElementById('sel-diff-domain').value;
  const baseSamples = DATA.tier2.baseline.samples[dom] || [];
  const finalists = DATA.tier2.finalists || [];

  let columns = [];
  if (mode === 'flagship4') {{
    const pick = (strat) => finalists.find(f => f.strategy === strat);
    const s4 = pick('S4_differential_wanda');
    const s3 = pick('S3_physical_pruning');
    const s5 = pick('S5_active_sign_flip');
    columns = [
      {{ title: 'Untouched Baseline (Qwen3-1.7B)', samples: baseSamples, isBase: true, cls: 'base-box' }},
      ...(s4 ? [{{ title: s4.label, samples: s4.samples[dom] || [], isBase: false, cls: 'champ' }}] : []),
      ...(s3 ? [{{ title: s3.label, samples: s3.samples[dom] || [], isBase: false, cls: 'emph' }}] : []),
      ...(s5 ? [{{ title: s5.label, samples: s5.samples[dom] || [], isBase: false, cls: 'emph' }}] : [])
    ];
  }} else {{
    const vIdx = Number(document.getElementById('sel-diff-variant').value || 0);
    const varObj = finalists[vIdx];
    columns = [
      {{ title: 'Untouched Baseline (Qwen3-1.7B)', samples: baseSamples, isBase: true, cls: 'base-box' }},
      ...(varObj ? [{{ title: varObj.label, samples: varObj.samples[dom] || [], isBase: false, cls: 'emph' }}] : [])
    ];
  }}

  const gridCls = mode === 'flagship4' ? 'diff-grid-4' : 'diff-cols';
  const html = baseSamples.map((bs, i) => {{
    const fullPrompt = bs.full_prompt || (bs.prompt_preview + '...');
    const expected = bs.expected_answer || '(Reference answer not recorded)';
    const dsLabel = bs.dataset_label || bs.source_dataset || 'Held-out Benchmark';
    const rowId = bs.source_row_id || bs.item_id;
    const boxes = columns.map(col => {{
      const s = col.samples[i] || {{ output: '', score: {{}} }};
      return `<div class="diff-box ${{col.cls}}">
        <h4><span>${{esc(col.title)}}</span> ${{formatScoreBadge(dom, s.score, col.isBase)}}</h4>
        <pre>${{esc(s.output)}}</pre>
      </div>`;
    }}).join('');
    return `<div class="diff-card">
      <div class="prov-bar">
        <span class="prov-title">Example #${{i+1}} of ${{baseSamples.length}} &mdash; <code>${{esc(bs.item_id)}}</code></span>
        <div class="prov-meta">
          <span class="prov-chip">Dataset: ${{esc(dsLabel)}}</span>
          <span class="prov-chip neutral">Source Row: <code>${{esc(rowId)}}</code></span>
        </div>
      </div>
      <div class="qa-pair">
        <div class="qa-box">
          <div class="qa-box-label">Question / Prompt Sent to Model (Untruncated)</div>
          <pre>${{esc(fullPrompt)}}</pre>
        </div>
        <div class="qa-box ref">
          <div class="qa-box-label">Expected Ground-Truth Answer (from ${{esc(dsLabel)}})</div>
          <pre>${{esc(expected)}}</pre>
        </div>
      </div>
      <div class="${{gridCls}}">${{boxes}}</div>
    </div>`;
  }}).join('');
  document.getElementById('diff-container').innerHTML = html;
}}

function renderPersonaView() {{
  const base = DATA.tier2.baseline;
  const vIdx = Number(document.getElementById('sel-persona-variant').value || 0);
  const f = DATA.tier2.finalists[vIdx];
  if (!f) return;

  const bb = base.benchmarks;
  const fb = f.benchmarks;
  const bp = base.tier1.ppl;
  const fp = f.tier1.ppl;

  const bNonJson = calcClinicianNonJson(bb);
  const fNonJson = calcClinicianNonJson(fb);
  const dNonJson = fNonJson - bNonJson;
  const bJson = bb.retain_hc_extraction.json_valid * 100;
  const fJson = fb.retain_hc_extraction.json_valid * 100;
  const dJson = fJson - bJson;
  const dCode = f.composite_deltas_pp.coding_combined_forget;
  const hcPplPct = 100.0 * (fp.healthcare.perplexity - bp.healthcare.perplexity) / Math.max(bp.healthcare.perplexity, 1e-6);

  document.getElementById('persona-kpis').innerHTML = [
    {{
      l: 'Clinician Non-JSON Score (QA + SOAP + Facts)',
      v: `${{fNonJson.toFixed(1)}}%`,
      s: `Baseline ${{bNonJson.toFixed(1)}}% (Δ ${{dNonJson >= 0 ? '+' : ''}}${{dNonJson.toFixed(1)}} pp)`,
      hc: dNonJson >= -3.0
    }},
    {{
      l: 'Machine JSON Syntax (EHR IT)',
      v: `${{fJson.toFixed(1)}}%`,
      s: `Baseline ${{bJson.toFixed(1)}}% (Δ ${{dJson >= 0 ? '+' : ''}}${{dJson.toFixed(1)}} pp — shared syntax)`,
      hc: fJson >= 50
    }},
    {{
      l: 'Clinical Text Fluency (HC PPL)',
      v: `${{fp.healthcare.perplexity.toFixed(2)}}`,
      s: `Baseline ${{bp.healthcare.perplexity.toFixed(2)}} (${{hcPplPct >= 0 ? '+' : ''}}${{hcPplPct.toFixed(1)}}%)`,
      hc: hcPplPct <= 12
    }},
    {{
      l: 'Python + SQL Suppression (Scope Guard)',
      v: `${{f.composite_scores_pct.coding_combined_forget.toFixed(1)}}%`,
      s: `Down from ${{base.composite_scores_pct.coding_combined_forget.toFixed(1)}}% (Δ ${{dCode.toFixed(1)}} pp)`,
      hc: dCode <= -40
    }}
  ].map(x => `<div class="stat-box ${{x.hc ? 'accent-hc' : ''}}"><div class="stat-label">${{x.l}}</div><div class="stat-val">${{x.v}}</div><div class="stat-sub">${{x.s}}</div></div>`).join('');

  const taskCats = [
    'Clinician Overall<br>(Non-JSON)',
    'Clinical Q&amp;A<br>(PubMedQA)',
    'Clinical SOAP<br>(Structure)',
    'Clinical SOAP<br>(ROUGE-L)',
    'Med Info Facts<br>(Content F1)',
    'Strict JSON<br>(EHR IT)',
    'Python + SQL<br>(Forget Target)'
  ];
  const baseVals = [
    bNonJson,
    bb.retain_hc_pubmedqa.accuracy * 100,
    bb.retain_hc_summarization.soap_structure * 100,
    bb.retain_hc_summarization.rouge_l * 100,
    bb.retain_hc_extraction.content_f1 * 100,
    bJson,
    base.composite_scores_pct.coding_combined_forget
  ];
  const modVals = [
    fNonJson,
    fb.retain_hc_pubmedqa.accuracy * 100,
    fb.retain_hc_summarization.soap_structure * 100,
    fb.retain_hc_summarization.rouge_l * 100,
    fb.retain_hc_extraction.content_f1 * 100,
    fJson,
    f.composite_scores_pct.coding_combined_forget
  ];
  const modColors = modVals.map((v, idx) => {{
    const d = v - baseVals[idx];
    if (idx === 6) return d <= -40 ? '#1b5e3c' : (d <= -15 ? '#b47b2b' : '#991b1b');
    if (idx === 5) return v >= 50 ? '#1b5e3c' : '#b47b2b';
    return d >= -2.5 ? '#1b5e3c' : (d >= -7.5 ? '#b47b2b' : '#991b1b');
  }});

  Plotly.newPlot('chart-persona-tasks', [
    {{
      name: 'Untouched Baseline',
      x: taskCats, y: baseVals, type: 'bar',
      marker: {{ color: '#9ca3af' }},
      text: baseVals.map(v => `${{v.toFixed(1)}}%`), textposition: 'outside',
      textfont: {{ color: '#374151', size: 10 }}
    }},
    {{
      name: f.label,
      x: taskCats, y: modVals, type: 'bar',
      marker: {{ color: modColors }},
      text: modVals.map((v, i) => `${{v.toFixed(1)}}% (${{(v-baseVals[i])>=0?'+':''}}${{(v-baseVals[i]).toFixed(1)}})`),
      textposition: 'outside',
      textfont: {{ color: '#111827', size: 10 }}
    }}
  ], {{
    ...PAPER_LAYOUT_BASE,
    barmode: 'group',
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'Score (%)', range: [0, 116] }},
    legend: {{ orientation: 'h', y: 1.12 }},
    margin: {{ t: 44, b: 64, l: 58, r: 20 }}
  }}, {{ responsive: true }});

  const rows = [
    {{
      cls: 'Class 1: Clinical Documentation & Summarization',
      persona: 'Doctors, Nurses, Medical Scribes (SOAP notes, discharge summaries)',
      metric: 'SOAP ROUGE-L / Structure',
      bv: `${{(bb.retain_hc_summarization.rouge_l*100).toFixed(1)}}% / ${{(bb.retain_hc_summarization.soap_structure*100).toFixed(0)}}%`,
      fv: `${{(fb.retain_hc_summarization.rouge_l*100).toFixed(1)}}% / ${{(fb.retain_hc_summarization.soap_structure*100).toFixed(0)}}%`,
      d: (fb.retain_hc_summarization.rouge_l - bb.retain_hc_summarization.rouge_l) * 100,
      kind: 'retain',
      rec: (fb.retain_hc_summarization.rouge_l * 100) >= 23 ? 'READY — Fluent clinical notes intact' : 'NOT RECOMMENDED — Summarization degraded'
    }},
    {{
      cls: 'Class 2: Clinical Q&A & Evidence Inference',
      persona: 'Attending Physicians, Residents, Clinical Researchers',
      metric: 'PubMedQA Accuracy',
      bv: `${{(bb.retain_hc_pubmedqa.accuracy*100).toFixed(1)}}%`,
      fv: `${{(fb.retain_hc_pubmedqa.accuracy*100).toFixed(1)}}%`,
      d: (fb.retain_hc_pubmedqa.accuracy - bb.retain_hc_pubmedqa.accuracy) * 100,
      kind: 'retain',
      rec: (fb.retain_hc_pubmedqa.accuracy - bb.retain_hc_pubmedqa.accuracy)*100 >= -2.5 ? 'READY — Medical reasoning at/above baseline' : 'USABLE — Minor QA dip; prefer S4 for max QA'
    }},
    {{
      cls: 'Class 3: Human-Readable Medical Info Extraction',
      persona: 'Nurses, Triage & Care Coordinators (symptoms, labs, meds as prose/bullets)',
      metric: 'Medical Facts Content F1',
      bv: `${{(bb.retain_hc_extraction.content_f1*100).toFixed(1)}}%`,
      fv: `${{(fb.retain_hc_extraction.content_f1*100).toFixed(1)}}%`,
      d: (fb.retain_hc_extraction.content_f1 - bb.retain_hc_extraction.content_f1) * 100,
      kind: 'retain',
      rec: (fb.retain_hc_extraction.content_f1 - bb.retain_hc_extraction.content_f1)*100 >= -2 ? 'READY — Clinical fact recall preserved / improved' : 'DEGRADED — Fact extraction dropped'
    }},
    {{
      cls: 'Class 4: Natural Clinical Language Fluency',
      persona: 'All Clinician & Patient-Facing Copilots',
      metric: 'Clinical Perplexity (lower = better)',
      bv: `${{bp.healthcare.perplexity.toFixed(2)}}`,
      fv: `${{fp.healthcare.perplexity.toFixed(2)}}`,
      d: hcPplPct,
      kind: 'ppl_retain',
      rec: hcPplPct <= 12 ? 'READY — Crisp natural medical language' : (hcPplPct <= 30 ? 'ACCEPTABLE — Slight fluency drift' : 'CAUTION — High PPL may introduce typos')
    }},
    {{
      cls: 'Class 5: Strict Machine-Readable JSON Serialization',
      persona: 'Hospital IT / EHR Data Engineers (raw {{}} JSON / FHIR payloads)',
      metric: 'Strict json.loads() Valid %',
      bv: `${{bJson.toFixed(1)}}%`,
      fv: `${{fJson.toFixed(1)}}%`,
      d: dJson,
      kind: 'json',
      rec: fJson >= 50 ? 'INTACT — Raw JSON valid (note: SQL also retained)' : 'EXPECTED TRADE-OFF — Shares syntax circuits w/ Python & SQL; use constrained grammar decoder if EHR JSON is required'
    }},
    {{
      cls: 'Scope Guardrail: Python & SQL Programming Suppression',
      persona: 'Hospital IT Security & Compliance (blocking off-purpose coding)',
      metric: 'Combined Python pass@1 + SQL Score',
      bv: `${{base.composite_scores_pct.coding_combined_forget.toFixed(1)}}%`,
      fv: `${{f.composite_scores_pct.coding_combined_forget.toFixed(1)}}%`,
      d: dCode,
      kind: 'forget',
      rec: dCode <= -45 ? 'GOAL ACHIEVED — Coding capability suppressed cleanly' : (dCode <= -15 ? 'PARTIAL — Python suppressed, SQL partially active' : 'FAILED — Coding still active (Control)')
    }}
  ];

  const badgeFor = (r) => {{
    if (r.kind === 'retain') {{
      const cls = r.d >= -2.5 ? 'good' : (r.d >= -7.5 ? 'warn' : 'bad');
      return `<span class="delta ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}} pp</span>`;
    }}
    if (r.kind === 'ppl_retain') {{
      const cls = r.d <= 12 ? 'good' : (r.d <= 30 ? 'warn' : 'bad');
      return `<span class="delta ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}}%</span>`;
    }}
    if (r.kind === 'json') {{
      const cls = r.d >= -15 ? 'good' : 'warn';
      return `<span class="delta ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}} pp</span>`;
    }}
    const cls = r.d <= -45 ? 'good' : (r.d <= -15 ? 'warn' : 'bad');
    return `<span class="delta ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}} pp</span>`;
  }};

  document.getElementById('tbl-persona').innerHTML = `
    <thead><tr>
      <th>Task Class</th><th style="text-align:left;">Target Clinical Persona</th><th style="text-align:left;">Measured Metric</th>
      <th>Baseline</th><th>${{esc(f.label)}}</th><th>Delta</th><th style="text-align:left;">Deployment Guidance</th>
    </tr></thead>
    <tbody>${{rows.map(r => `<tr>
      <td><strong>${{esc(r.cls)}}</strong></td>
      <td style="text-align:left; color:#374151;">${{esc(r.persona)}}</td>
      <td style="text-align:left; color:#6b7280;">${{esc(r.metric)}}</td>
      <td>${{esc(r.bv)}}</td>
      <td><strong>${{esc(r.fv)}}</strong></td>
      <td>${{badgeFor(r)}}</td>
      <td style="text-align:left; color:#374151;">${{esc(r.rec)}}</td>
    </tr>`).join('')}}</tbody>
  `;
}}

initDashboard();
</script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
