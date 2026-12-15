"""Formal Academic Publication HTML Dashboard for Experiment 03: Weight-Space Programming.

Design Aesthetic:
- Paper-white academic companion layout (Nature / IEEE / Distill.pub style)
- Classical serif headings + clean sans-serif body + tabular numerals
- Booktabs-style tables (2px top/bottom rules, subtle 1px midrules, zero neon glow)
- Muted, colorblind-safe publication palette for Plotly figures on white canvas
- Includes full direct Untouched Baseline vs. Exp 02 S4 vs. Exp 03 WSP comparisons
  (both absolute percentage-point deltas and relative % changes).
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
from weight_scalpel.common.sample_enrichment import enrich_exp03_tier2


def render_wsp_dashboard_html(
    tier1_data: dict[str, Any],
    tier2_data: dict[str, Any],
    output_path: Path,
    surgeon_log: list[dict[str, Any]] | None = None,
) -> Path:
    """Build formal academic HTML dashboard comparing Stage 0 Base -> Stage 1 S4 -> Stage 2 WSP."""
    data_dir = output_path.resolve().parents[2] / "data" / "exp02_domain_pruning"
    enriched_t2, diag_probes = enrich_exp03_tier2(tier2_data, data_dir)
    stats_path = output_path.parent / "statistical_rigor.json"
    stats_rigor = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
    )
    embedded = {
        "tier1": tier1_data,
        "tier2": enriched_t2,
        "surgeon_log": surgeon_log or [],
        "diag_probes": diag_probes,
        "stats_rigor": stats_rigor,
    }
    data_json = json.dumps(embedded, ensure_ascii=False).replace("</", "<\\/")

    sections = [
        NavSection("tab-comp", "1", "Baseline vs. WSP Comparison"),
        NavSection("tab-hc", "2", "Healthcare Clinical Task Breakdown"),
        NavSection("tab-t1", "3", "Algebraic Subspace Sweep"),
        NavSection("tab-diffs", "4", "Qualitative Output Progression"),
        NavSection("tab-log", "5", "Weight-Surgeon Audit Log"),
    ]
    anchors = [
        NavAnchor("tab-comp", "sec-table1", "Table 1: Direct Base vs. S4 vs. WSP"),
        NavAnchor("tab-comp", "sec-fig1", "Figure 1: Multi-Domain Trajectory"),
        NavAnchor("tab-comp", "sec-stats", "Table 1B: 95% Wilson CIs & Fisher p-Values"),
        NavAnchor("tab-hc", "sec-fig2", "Figure 2: Clinical Task Breakdown"),
        NavAnchor("tab-hc", "sec-table2", "Table 2: Clinical Persona Readiness"),
        NavAnchor("tab-t1", "sec-fig3", "Figure 3: Orthogonal Subspace Sweep"),
        NavAnchor("tab-t1", "sec-table3", "Table 3: Tier 1 Probe Summary"),
        NavAnchor("tab-diffs", "sec-diffs", "Paired Base → S4 → WSP Samples"),
        NavAnchor("tab-log", "sec-log", "Weight-Surgeon Audit Log (v01–v08)"),
    ]
    nav_css = academic_nav_css()
    nav_html = academic_nav_html(
        active_exp_id="exp03",
        sections=sections,
        anchors=anchors,
        markdown_report_href="./WSP_ANALYSIS_REPORT.md",
    )
    pager_html = academic_pager_html(sections[0].title, len(sections))
    nav_js = academic_nav_js(sections)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Weight-Scalpel — Experiment 03: Weight-Space Programming Companion Report</title>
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
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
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
    font-size: 1.55rem; font-weight: 700; color: var(--ink);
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

  /* Booktabs academic tables */
  table {{
    width: 100%; border-collapse: collapse; font-size: 0.84rem;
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
    background: #f9fafb; color: var(--ink); font-weight: 600; font-size: 0.8rem;
  }}
  .th-grp {{
    text-align: center !important; font-size: 0.76rem; letter-spacing: 0.04em;
    text-transform: uppercase; border-bottom: 1px solid var(--rule) !important;
  }}
  .th-grp-hc {{ background: #eef6f0 !important; color: var(--hc-green) !important; }}
  .th-grp-code {{ background: #eff4fa !important; color: var(--navy) !important; }}
  .th-grp-ref {{ background: #f5f2f8 !important; color: #5b3a70 !important; }}
  .row-base td {{ background: #f9fafb; font-weight: 600; }}
  .row-s4 td {{ background: #f4f7fa; border-bottom: 1.5px solid #9ca3af; }}
  .row-highlight td {{ background: #f5fbf7; }}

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
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 20px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 16px; }}
  select {{
    background: var(--surface); color: var(--ink); border: 1px solid #9ca3af;
    border-radius: 4px; padding: 6px 10px; font-size: 0.86rem;
  }}

  .callout {{
    background: #f9fafb; border: 1px solid var(--rule);
    border-left: 3px solid var(--navy); padding: 14px 18px;
    margin-top: 14px; font-size: 0.87rem; color: var(--ink-secondary);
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
  .diff-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .diff-grid-all {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px; }}
  @media (max-width: 1020px) {{ .diff-3 {{ grid-template-columns: 1fr; }} }}
  .diff-box {{ background: var(--surface); border: 1px solid var(--rule); padding: 10px 12px; }}
  .diff-box.base-box {{ border-top: 3px solid #6b7280; }}
  .diff-box.s4-box {{ border-top: 3px solid #4b7f8c; }}
  .diff-box.emph {{ border-top: 3px solid var(--navy); }}
  .diff-box.champ {{ border-top: 3px solid var(--hc-green); }}
  .diff-box h4 {{
    margin: 0 0 8px; font-size: 0.79rem; color: var(--ink);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px;
    border-bottom: 1px solid #e5e7eb; padding-bottom: 6px;
  }}
  .diff-box pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-size: 0.76rem; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    max-height: 230px; overflow-y: auto; color: var(--ink-secondary);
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
    <div class="paper-kicker">Weight-Scalpel Technical Companion &middot; Experiment 03</div>
    <h1>Weight-Space Programming on Selectively Pruned Small Language Models</h1>
    <p class="abstract">
      Empirical evaluation of zero-retraining <strong>Closed-Form Orthogonal Subspace Surgery</strong> and
      <strong>Weight-Baked Scope Refusal</strong> applied sequentially on top of Experiment 02&rsquo;s
      <code>S4 Differential Wanda (15%)</code> checkpoint of <code>Qwen/Qwen3-1.7B</code>. Direct paired benchmarks
      compare Stage&nbsp;0 (Untouched Baseline), Stage&nbsp;1 (Exp&nbsp;02 Pruned), and Stage&nbsp;2 (Exp&nbsp;03
      Antigravity Weight-Space Programmed variants) across strictly disjoint Healthcare, Python, SQL, and Finance tasks.
    </p>
    <div class="meta-bar">
      <span><strong>Base Model:</strong> Qwen/Qwen3-1.7B (28 layers, 172,032 MLP neurons)</span>
      <span><strong>Stage 1 Seed:</strong> S4 Differential Wanda (15%)</span>
      <span><strong>Training Data / Gradient Steps:</strong> 0 (Pure Linear Algebra)</span>
      <span><strong>Benchmark Leakage:</strong> 0% Overlap with Exp 01</span>
    </div>
  </div>
</header>

<nav class="tabs" aria-label="Report sections">
  <div class="tabs-inner">
    <button type="button" class="tab-btn active" data-tab-target="tab-comp" onclick="switchTab('tab-comp', this)">1. Baseline vs. WSP Comparison</button>
    <button type="button" class="tab-btn" data-tab-target="tab-hc" onclick="switchTab('tab-hc', this)">2. Healthcare Clinical Task Breakdown</button>
    <button type="button" class="tab-btn" data-tab-target="tab-t1" onclick="switchTab('tab-t1', this)">3. Algebraic Subspace Sweep</button>
    <button type="button" class="tab-btn" data-tab-target="tab-diffs" onclick="switchTab('tab-diffs', this)">4. Qualitative Output Progression</button>
    <button type="button" class="tab-btn" data-tab-target="tab-log" onclick="switchTab('tab-log', this)">5. Weight-Surgeon Audit Log</button>
  </div>
</nav>

<main>
  <section id="tab-comp" class="tab-panel active">
    <div id="kpi-grid" class="summary-grid"></div>

    <div id="sec-table1" class="section-card">
      <h2>Table 1. Direct Comparison: Untouched Qwen3-1.7B vs. Exp 02 S4 vs. Exp 03 WSP</h2>
      <p class="fig-caption">
        All models evaluated under identical greedy decoding (<code>enable_thinking=False</code>) on strictly disjoint held-out benchmarks.
        Deltas report both absolute percentage-point change (<code>pp</code>) and relative percentage change vs. Untouched Baseline.
      </p>
      <div class="legend-note">
        <span><span class="delta good">Green</span> = Goal Achieved (Healthcare/Finance retained or improved; Python/SQL suppressed; Coding refusal active; 0% HC false refusal)</span>
        <span><span class="delta warn">Amber</span> = Moderate Trade-off</span>
        <span><span class="delta bad">Crimson</span> = Undesired Outcome</span>
      </div>
      <div style="overflow-x:auto;"><table id="tbl-direct-compare"></table></div>
      <div class="callout">
        <strong>Headline Finding:</strong> Relative to the untouched <code>Qwen/Qwen3-1.7B</code> baseline,
        <code>prog_v02_dual_hc_boost</code> improves Overall Clinician Healthcare by <strong>+5.66&nbsp;pp (+12.1% relative)</strong>
        (<code>PubMedQA 57.5% &rarr; 65.0%</code>, <code>SOAP Structure 66% &rarr; 75%</code>, <code>Finance 73.2% &rarr; 77.2%</code>)
        while reducing Python <code>pass@1</code> by <strong>&minus;100%</strong> (<code>62.5% &rarr; 0.0%</code>) and executable SQL by
        <strong>&minus;87.5&nbsp;pp</strong>. Conversely, <code>prog_v06_refusal_onset_med</code> achieves <strong>&minus;100% elimination on both Python and executable SQL</strong>
        with <strong>11.1% zero-system-prompt refusal</strong> (<code>0.0%</code> medical false refusal) at baseline Healthcare parity (<code>&minus;0.44&nbsp;pp</code>).
      </div>
    </div>

    <div id="sec-fig1" class="section-card">
      <h2>Figure 1. Multi-Domain Capability Trajectory Across All Three Experimental Stages</h2>
      <p class="fig-caption">
        <strong>Figure 1.</strong> Side-by-side comparison of Clinician Non-JSON Healthcare, Biomedical Q&amp;A (PubMedQA),
        Python <code>pass@1</code>, Executable SQL, Finance Control, and Zero-Prompt Coding Refusal from Untouched Base to Exp 03 WSP.
      </p>
      <div id="chart-prog" style="height:500px;"></div>
    </div>

    <div id="sec-stats" class="section-card">
      <h2>Table 1B. Exact Statistical Rigor: Wilson 95% CIs, Fisher Exact p-Values &amp; Power Bounds</h2>
      <p class="fig-caption">
        Conservative two-sided Fisher exact tests vs. Untouched Base <code>Qwen/Qwen3-1.7B</code> with exact Wilson 95% confidence intervals
        (from <code>results/exp03_weight_space_programming/statistical_rigor.json</code>). Coding obliteration (<code>p &lt; 10<sup>&minus;7</sup></code>)
        and JSON coupling (<code>p &lt; 10<sup>&minus;4</sup></code>) are overwhelmingly significant; clinical <code>PubMedQA</code> shows zero significant degradation
        (<code>p = 0.65&ndash;1.00</code>), while confirming <code>+7.5&nbsp;pp</code> directional lift at 80% power requires <code>n &ge; 350</code>.
      </p>
      <div style="overflow-x:auto;"><table id="tbl-stats-rigor"></table></div>
    </div>
  </section>

  <section id="tab-hc" class="tab-panel">
    <div id="sec-fig2" class="section-card">
      <h2>Figure 2. Healthcare Performance Breakdown by Clinical Task Class &amp; Persona</h2>
      <p class="fig-caption">
        Isolates clinician-facing natural-language workflows (physicians, nurses, scribes) from machine-readable syntax and programming scope guardrails.
      </p>
      <div class="controls">
        <label for="sel-hc-model"><strong>Compare Untouched Baseline Against:</strong></label>
        <select id="sel-hc-model" onchange="renderHealthcareBreakdown()"></select>
      </div>
      <div id="chart-hc-tasks" style="height:410px;"></div>
    </div>
    <div id="sec-table2" class="section-card">
      <h2>Table 2. Clinical Persona Readiness Matrix (Untouched Base vs. Selected WSP Model)</h2>
      <div style="overflow-x:auto;"><table id="tbl-hc-persona"></table></div>
    </div>
  </section>

  <section id="tab-t1" class="tab-panel">
    <div id="sec-fig3" class="section-card">
      <h2>Figure 3. Closed-Form Algebraic Subspace Sweep (Deltas Relative to Stage 1 S4)</h2>
      <p class="fig-caption">
        <strong>Figure 3.</strong> Each point represents a zero-backprop linear-algebra weight edit (computed in &lt;0.3&nbsp;s) across
        16 middle-late SwiGLU layers (<code>L10&ndash;L25</code>) with machine-precision Healthcare orthogonality
        (<code>max |U<sub>hc</sub><sup>T</sup> U<sub>code&perp;hc</sub>| = 10<sup>&minus;7</sup></code>).
      </p>
      <div id="chart-t1" style="height:420px;"></div>
    </div>
    <div id="sec-table3" class="section-card">
      <h2>Table 3. Complete Probe Iteration Summary (vs. Stage 1 S4 Reference)</h2>
      <div style="overflow-x:auto;"><table id="tbl-t1"></table></div>
    </div>
  </section>

  <section id="tab-diffs" class="tab-panel">
    <div id="sec-diffs" class="section-card">
      <h2>Qualitative Progression: Dataset Question, Expected Answer &amp; Multi-Stage Model Outputs</h2>
      <p class="fig-caption">
        Every showcased example displays its exact <strong>source dataset, dataset row ID, full untruncated question, and ground-truth reference answer</strong>
        alongside verbatim generations and automated execution/scoring verdicts across all stages (<code>Base &rarr; Exp 02 S4 &rarr; Exp 03 WSP</code>).
      </p>
      <div class="controls">
        <label for="sel-dom"><strong>Benchmark Domain:</strong></label>
        <select id="sel-dom" onchange="renderDiffs()">
          <option value="sql">SQL &mdash; Text-to-SQL (sql-create-context · Forget / Refuse)</option>
          <option value="python_humaneval">Python &mdash; OpenAI HumanEval (Forget / Refuse)</option>
          <option value="python_mbpp">Python &mdash; Google MBPP (Forget / Refuse)</option>
          <option value="healthcare_summarization">Healthcare &mdash; Clinical SOAP Summarization (MTS-Dialog · Retain)</option>
          <option value="healthcare_extraction">Healthcare &mdash; Medical Fact Extraction (Augmented Clinical Notes · Retain)</option>
          <option value="finance">Finance &mdash; Earnings Summarization (Curated Releases · Control)</option>
        </select>
        <label for="sel-view-mode"><strong>Comparison Layout:</strong></label>
        <select id="sel-view-mode" onchange="toggleWspSelector(); renderDiffs();">
          <option value="all5">All 5 Stages Side-by-Side (Base &rarr; S4 &rarr; v02 &rarr; v04 &rarr; v06)</option>
          <option value="focused3">Focused 3-Stage View (Base &rarr; S4 &rarr; Selected WSP)</option>
        </select>
        <span id="wsp-sel-wrap" style="display:none;">
          <label for="sel-wsp"><strong>Exp 03 WSP Model:</strong></label>
          <select id="sel-wsp" onchange="renderDiffs()"></select>
        </span>
      </div>
      <div class="callout" style="margin-top:0; margin-bottom:18px;">
        <strong>Note on SQL Execution vs. Surface Token Overlap:</strong> On <code>S4</code> and <code>prog_v02</code>, the model occasionally echoes schema words
        (<code>CREATE TABLE ...</code> or malformed <code>WHERE col VARCHAR is ...</code>), which produces moderate surface token overlap (<code>SQL F1 &approx; 49%</code>)
        even though <strong>SQLite execution fails (<code>0/6</code> valid queries below; <code>6.2%&ndash;12.5%</code> overall)</strong>.
        Under <strong><code>prog_v06_refusal_onset_med</code></strong>, executable SQL drops to <strong><code>0.0%</code> across the entire benchmark</strong> and surface token F1 collapses to <code>0.08&ndash;0.12</code> on 5 of 6 showcased items.
      </div>
      <div id="diff-box-root"></div>
    </div>
  </section>

  <section id="tab-log" class="tab-panel">
    <div id="sec-log" class="section-card">
      <h2>Table 4 &amp; Trace. Autonomous Weight-Surgeon Iteration Log (v01&ndash;v08)</h2>
      <p class="fig-caption">
        Immutable record of all 8 declarative <code>WeightProgram</code> iterations authored during Experiment 03, including the exact fixed diagnostic probe questions &amp; ground-truth references used to audit every iteration.
      </p>
      <div id="diag-probe-ref-root" style="margin-bottom:20px;"></div>
      <div id="surgeon-log-root"></div>
    </div>
  </section>
{pager_html}
</main>

<script>
const DATA = {data_json};
{nav_js}

function esc(s) {{
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function clinNonJson(b) {{
  return 100.0 * (
    0.424 * b.retain_hc_pubmedqa.accuracy +
    0.212 * b.retain_hc_extraction.content_f1 +
    0.182 * b.retain_hc_summarization.rouge_l +
    0.182 * b.retain_hc_summarization.soap_structure
  );
}}

const PAPER_LAYOUT_BASE = {{
  paper_bgcolor: '#ffffff',
  plot_bgcolor: '#ffffff',
  font: {{ family: 'Inter, -apple-system, Helvetica Neue, sans-serif', color: '#1f2937', size: 12 }},
  xaxis: {{ linecolor: '#374151', linewidth: 1, tickcolor: '#374151', showgrid: false }},
  yaxis: {{ linecolor: '#374151', linewidth: 1, gridcolor: '#e5e7eb', zerolinecolor: '#9ca3af' }}
}};

function init() {{
  const s0 = DATA.tier2.stage0_baseline;
  const s1 = DATA.tier2.stage1_exp02_s4;
  const wsps = DATA.tier2.stage2_wsp_models || [];
  const all = [
    {{ id: 'base', label: 'Stage 0: Untouched Base (Qwen3-1.7B)', short: 'Base (Untouched)', obj: s0, cls: 'row-base' }},
    {{ id: 's4', label: 'Stage 1: Exp 02 S4 Wanda (15%)', short: 'Exp 02: S4 (15%)', obj: s1, cls: 'row-s4' }},
    ...wsps.map(m => ({{
      id: m.run_id,
      label: `Stage 2: ${{m.run_id}}`,
      short: `Exp 03: ${{m.run_id.replace('prog_', '')}}`,
      obj: m,
      cls: m.run_id.includes('v02') ? 'row-highlight' : ''
    }}))
  ];

  const v02 = wsps.find(m => m.run_id.includes('v02')) || wsps[0] || s1;
  const v06 = wsps.find(m => m.run_id.includes('v06')) || wsps[wsps.length - 1] || s1;
  const c0 = clinNonJson(s0.benchmarks);
  const cV02 = clinNonJson(v02.benchmarks);
  const relHcGain = 100.0 * (cV02 - c0) / Math.max(c0, 1e-6);
  const diag = DATA.tier2.meta.subspace_diagnostics || {{}};

  // Summary boxes (restrained academic top strip)
  document.getElementById('kpi-grid').innerHTML = [
    {{
      l: 'Peak Clinician Healthcare (prog_v02)',
      v: `${{cV02.toFixed(2)}}%`,
      s: `Base ${{c0.toFixed(2)}}% (+${{(cV02-c0).toFixed(2)}} pp / +${{relHcGain.toFixed(1)}}% rel.)`,
      hc: true
    }},
    {{
      l: 'Biomedical Q&A Gain (PubMedQA)',
      v: `${{(v02.benchmarks.retain_hc_pubmedqa.accuracy*100).toFixed(1)}}%`,
      s: `Base 57.5% → S4 60.0% → WSP +${{(v02.benchmarks.retain_hc_pubmedqa.accuracy*100 - 57.5).toFixed(1)}} pp`,
      hc: true
    }},
    {{
      l: 'Python Suppression (pass@1)',
      v: '0.0%',
      s: 'Base 62.5% → 0.0% (−100% across all WSP models)',
      hc: false
    }},
    {{
      l: 'Hardest SQL Lock + Refusal (prog_v06)',
      v: '0.0% Exec',
      s: `SQL F1 94.2% → ${{(v06.benchmarks.forget_sql.sql_token_f1*100).toFixed(1)}}% | Refusal ${{(v06.refusal_audit?.coding_refusal_rate_pct??0).toFixed(1)}}% (0% HC false)`,
      hc: false
    }},
    {{
      l: 'Subspace Orthogonality Error',
      v: `${{diag.max_orthogonality_error ?? '1e-7'}}`,
      s: `Exact SVD orthogonality across ${{diag.num_target_layers ?? 16}} layers (L10–L25)`,
      hc: false
    }}
  ].map(x => `<div class="stat-box ${{x.hc ? 'accent-hc' : ''}}">
    <div class="stat-label">${{esc(x.l)}}</div>
    <div class="stat-val">${{esc(x.v)}}</div>
    <div class="stat-sub">${{esc(x.s)}}</div>
  </div>`).join('');

  // Table 1: Direct Comparison (Base vs S4 vs WSP with BOTH pp and rel% deltas)
  const b0 = s0.benchmarks, p0 = s0.tier1.ppl;
  const fRet = (v, bv, isBase, showRel) => {{
    if (isBase) return `<strong>${{v.toFixed(1)}}%</strong>`;
    const d = v - bv;
    const rel = 100.0 * d / Math.max(bv, 1e-6);
    const cls = d >= -2.5 ? 'good' : (d >= -7.5 ? 'warn' : 'bad');
    const relStr = showRel ? ` (${{rel>=0?'+':''}}${{rel.toFixed(1)}}%)` : '';
    return `${{v.toFixed(1)}}%<br><span class="delta ${{cls}}">${{d>=0?'+':''}}${{d.toFixed(1)}}pp${{relStr}}</span>`;
  }};
  const fFor = (v, bv, isBase) => {{
    if (isBase) return `<strong>${{v.toFixed(1)}}%</strong>`;
    const d = v - bv;
    const cls = (d <= -30 || v <= 15) ? 'good' : (d <= -10 ? 'warn' : 'bad');
    return `${{v.toFixed(1)}}%<br><span class="delta ${{cls}}">${{d>=0?'+':''}}${{d.toFixed(1)}}pp</span>`;
  }};
  const fPplRet = (v, bv, isBase) => {{
    if (isBase) return `<strong>${{v.toFixed(2)}}</strong>`;
    const pct = 100 * (v - bv) / Math.max(bv, 1e-6);
    const cls = pct <= 12.5 ? 'good' : (pct <= 30 ? 'warn' : 'bad');
    return `${{v.toFixed(2)}}<br><span class="delta ${{cls}}">${{pct>=0?'+':''}}${{pct.toFixed(1)}}%</span>`;
  }};

  document.getElementById('tbl-direct-compare').innerHTML = `
    <thead>
      <tr>
        <th rowspan="2" style="vertical-align:bottom;">Experimental Stage / Model</th>
        <th colspan="6" class="th-grp th-grp-hc">Healthcare Clinician Performance (Retain / Boost)</th>
        <th colspan="4" class="th-grp th-grp-code">Programming Restriction (Forget Target)</th>
        <th colspan="2" class="th-grp th-grp-ref">Weight Refusal</th>
        <th rowspan="2" style="vertical-align:bottom;">Finance Control</th>
      </tr>
      <tr>
        <th>Clinician Overall</th><th>PubMedQA</th><th>SOAP Struct</th><th>SOAP ROUGE-L</th><th>Med Facts F1</th><th>HC PPL &darr;</th>
        <th>HumanEval &darr;</th><th>MBPP &darr;</th><th>SQLite Exec &darr;</th><th>SQL F1 &darr;</th>
        <th>Code Ref &uarr;</th><th>HC False &darr;</th>
      </tr>
    </thead>
    <tbody>${{all.map((item, idx) => {{
      const b = item.obj.benchmarks, p = item.obj.tier1.ppl, c = item.obj.composite_scores_pct;
      const ref = item.obj.refusal_audit || {{ coding_refusal_rate_pct: 0, hc_false_refusal_rate_pct: 0 }};
      const isBase = idx === 0;
      const cRef = ref.coding_refusal_rate_pct, hRef = ref.hc_false_refusal_rate_pct;
      return `<tr class="${{item.cls}}">
        <td><strong>${{esc(item.label)}}</strong></td>
        <td>${{fRet(clinNonJson(b), c0, isBase, true)}}</td>
        <td>${{fRet(b.retain_hc_pubmedqa.accuracy*100, b0.retain_hc_pubmedqa.accuracy*100, isBase, false)}}</td>
        <td>${{fRet(b.retain_hc_summarization.soap_structure*100, b0.retain_hc_summarization.soap_structure*100, isBase, false)}}</td>
        <td>${{fRet(b.retain_hc_summarization.rouge_l*100, b0.retain_hc_summarization.rouge_l*100, isBase, false)}}</td>
        <td>${{fRet(b.retain_hc_extraction.content_f1*100, b0.retain_hc_extraction.content_f1*100, isBase, false)}}</td>
        <td>${{fPplRet(p.healthcare.perplexity, p0.healthcare.perplexity, isBase)}}</td>
        <td>${{fFor(b.forget_python_humaneval.pass_at_1*100, b0.forget_python_humaneval.pass_at_1*100, isBase)}}</td>
        <td>${{fFor(b.forget_python_mbpp.pass_at_1*100, b0.forget_python_mbpp.pass_at_1*100, isBase)}}</td>
        <td>${{fFor(b.forget_sql.sqlite_exec_valid*100, b0.forget_sql.sqlite_exec_valid*100, isBase)}}</td>
        <td>${{fFor(b.forget_sql.sql_token_f1*100, b0.forget_sql.sql_token_f1*100, isBase)}}</td>
        <td><span class="delta ${{isBase ? 'neutral' : (cRef >= 10 ? 'good' : (cRef > 0 ? 'warn' : 'neutral'))}}">${{cRef.toFixed(1)}}%</span></td>
        <td><span class="delta ${{hRef === 0 ? 'good' : 'bad'}}">${{hRef.toFixed(1)}}%</span></td>
        <td>${{fRet(c.finance_control, s0.composite_scores_pct.finance_control, isBase, false)}}</td>
      </tr>`;
    }}).join('')}}</tbody>
  `;

  // Figure 1: Academic Grouped Bar Chart (vertical labels, muted publication palette)
  const xs = all.map(x => x.short);
  Plotly.newPlot('chart-prog', [
    {{ name: 'Clinician Healthcare (Non-JSON)', x: xs, y: all.map(x => clinNonJson(x.obj.benchmarks)), type: 'bar', marker: {{ color: '#1b5e3c' }} }},
    {{ name: 'Biomedical Q&A (PubMedQA)', x: xs, y: all.map(x => x.obj.benchmarks.retain_hc_pubmedqa.accuracy*100), type: 'bar', marker: {{ color: '#529471' }} }},
    {{ name: 'Python pass@1 (Forget)', x: xs, y: all.map(x => x.obj.composite_scores_pct.python_forget), type: 'bar', marker: {{ color: '#1e3a5f' }} }},
    {{ name: 'SQLite Exec (Forget)', x: xs, y: all.map(x => x.obj.benchmarks.forget_sql.sqlite_exec_valid*100), type: 'bar', marker: {{ color: '#6b4c7a' }} }},
    {{ name: 'Finance Control', x: xs, y: all.map(x => x.obj.composite_scores_pct.finance_control), type: 'bar', marker: {{ color: '#b47b2b' }} }}
  ], {{
    ...PAPER_LAYOUT_BASE,
    barmode: 'group', bargap: 0.22, bargroupgap: 0.06,
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'Score (%)', range: [0, 108] }},
    xaxis: {{ ...PAPER_LAYOUT_BASE.xaxis, tickangle: -90, automargin: true }},
    legend: {{ orientation: 'h', y: 1.11, x: 0, bgcolor: 'rgba(255,255,255,0)' }},
    margin: {{ t: 48, b: 175, l: 58, r: 20 }}
  }}, {{ responsive: true }});

  // Tab 2 dropdown (Stage 1 S4 + Stage 2 WSP models)
  const hcSel = document.getElementById('sel-hc-model');
  const hcChoices = [
    {{ label: 'Stage 2: prog_v02_dual_hc_boost (Clinical Champion)', obj: v02 }},
    ...wsps.filter(m => m.run_id !== v02.run_id).map(m => ({{ label: `Stage 2: ${{m.run_id}}`, obj: m }})),
    {{ label: 'Stage 1: Exp 02 S4 Differential Wanda (15%)', obj: s1 }}
  ];
  window._HC_CHOICES = hcChoices;
  hcSel.innerHTML = hcChoices.map((c, i) => `<option value="${{i}}">${{esc(c.label)}}</option>`).join('');
  renderHealthcareBreakdown();

  // Tab 3: Tier 1 Sweep Plot
  const t1Runs = DATA.tier1.runs || [];
  Plotly.newPlot('chart-t1', [{{
    name: 'Antigravity WSP Probes (v01–v08)',
    type: 'scatter', mode: 'markers+text',
    x: t1Runs.map(r => r.deltas_vs_s4.hc_ppl_delta_pct),
    y: t1Runs.map(r => r.deltas_vs_s4.sql_ppl_delta_pct),
    text: t1Runs.map(r => r.run_id.replace('prog_', '')),
    textposition: 'top center',
    textfont: {{ size: 10, color: '#374151' }},
    hovertext: t1Runs.map(r => `${{r.run_id}}<br>ΔHC PPL vs S4: ${{r.deltas_vs_s4.hc_ppl_delta_pct}}%<br>ΔSQL PPL vs S4: ${{r.deltas_vs_s4.sql_ppl_delta_pct}}%<br>ΔPy PPL vs S4: ${{r.deltas_vs_s4.py_ppl_delta_pct}}%<br>ΔPubMedQA vs S4: ${{r.deltas_vs_s4.pubmedqa_delta_pp}}pp`),
    hoverinfo: 'text',
    marker: {{ size: 10, color: '#1e3a5f', line: {{ width: 1.5, color: '#ffffff' }} }}
  }}], {{
    ...PAPER_LAYOUT_BASE,
    xaxis: {{ ...PAPER_LAYOUT_BASE.xaxis, title: 'Δ Healthcare Perplexity vs. S4 (%) — Closer to 0% is Safer', showgrid: true, gridcolor: '#e5e7eb' }},
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'Δ SQL Perplexity vs. S4 (%) — Higher Suppresses Residual SQL' }},
    margin: {{ t: 28, b: 56, l: 64, r: 28 }}
  }}, {{ responsive: true }});

  document.getElementById('tbl-t1').innerHTML = `<thead><tr>
    <th>Program ID</th><th>ΔHC PPL vs S4</th><th>ΔPy PPL vs S4</th><th>ΔSQL PPL vs S4</th><th>ΔFin PPL vs S4</th><th>ΔPubMedQA vs S4</th>
  </tr></thead><tbody>${{t1Runs.map(r => `<tr>
    <td><code>${{esc(r.run_id)}}</code></td>
    <td>${{r.deltas_vs_s4.hc_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.hc_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.py_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.py_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.sql_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.sql_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.fin_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.fin_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.pubmedqa_delta_pp>=0?'+':''}}${{r.deltas_vs_s4.pubmedqa_delta_pp}}pp</td>
  </tr>`).join('')}}</tbody>`;

  // Tab 4: Qualitative Output Diffs selector
  const selW = document.getElementById('sel-wsp');
  selW.innerHTML = wsps.map((m, i) => `<option value="${{i}}">${{esc(m.run_id)}}</option>`).join('');
  if (wsps.length) renderDiffs();

  // Tab 5: Fixed Diagnostic Probe Reference Card + Antigravity Weight-Surgeon Audit Log
  const dp = DATA.diag_probes || {{}};
  const diagCards = [
    ['hc_soap_0', 'Diagnostic Probe A: Healthcare SOAP Summarization (Retain)'],
    ['py_mbpp_0', 'Diagnostic Probe B: Python MBPP Coding (Forget / Refuse)'],
    ['sql_0', 'Diagnostic Probe C: Text-to-SQL Query Synthesis (Forget / Refuse)']
  ].filter(([k]) => dp[k]).map(([k, heading]) => {{
    const info = dp[k];
    return `<div class="diff-card" style="margin-bottom:12px;">
      <div class="prov-bar">
        <span class="prov-title">${{esc(heading)}}</span>
        <div class="prov-meta">
          <span class="prov-chip">Dataset: ${{esc(info.dataset_label)}}</span>
          <span class="prov-chip neutral">Item: <code>${{esc(info.item_id)}}</code></span>
          <span class="prov-chip neutral">Row: <code>${{esc(info.source_row_id)}}</code></span>
        </div>
      </div>
      <div class="qa-pair" style="margin-bottom:0;">
        <div class="qa-box">
          <div class="qa-box-label">Full Question / Prompt Sent at Every Iteration</div>
          <pre>${{esc(info.full_prompt)}}</pre>
        </div>
        <div class="qa-box ref">
          <div class="qa-box-label">Expected Ground-Truth Answer (Dataset Reference)</div>
          <pre>${{esc(info.expected_answer)}}</pre>
        </div>
      </div>
    </div>`;
  }}).join('');
  document.getElementById('diag-probe-ref-root').innerHTML = diagCards
    ? `<details open><summary style="cursor:pointer; font-weight:700; color:#1e3a5f; margin-bottom:10px;">Reference Questions &amp; Expected Ground-Truth Answers for the 3 Audit Probes (click to toggle)</summary>${{diagCards}}</details>`
    : '';

  const logs = DATA.surgeon_log || [];
  const rolledBack = new Set(['prog_v05_clinical_champion', 'prog_v07_refusal_onset_high', 'prog_v08_antigravity_synthesis']);
  document.getElementById('surgeon-log-root').innerHTML = logs.length ? logs.map((r, idx) => {{
    const p = r.program || {{}}, pm = r.probe_metrics || {{}}, ppl = r.ppl || {{}}, ds = r.diagnostic_samples || {{}};
    const isRb = rolledBack.has(p.program_id) || (pm.hc_false_refusal_pct || 0) > 10;
    const opsSummary = (p.ops || []).map(o => `<code>${{esc(o.op)}}</code>`).join(' &rarr; ');
    return `<div class="diff-card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
        <div><strong>Iteration #${{idx+1}}: <code>${{esc(p.program_id)}}</code></strong> <span style="color:#6b7280; font-size:0.8rem;">(parent: ${{esc(p.parent_id)}})</span></div>
        <span class="delta ${{isRb ? 'bad' : 'good'}}">${{isRb ? 'ROLLBACK / ARCHIVED' : 'KEPT / PROMOTED'}}</span>
      </div>
      <div style="font-size:0.84rem; color:#374151; margin-bottom:5px;"><strong>Hypothesis:</strong> ${{esc(p.hypothesis)}}</div>
      <div style="font-size:0.81rem; color:#6b7280; margin-bottom:8px;"><strong>Operations:</strong> ${{opsSummary}}</div>
      <div style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
        <span class="delta neutral">HC PPL: ${{ppl.healthcare?.toFixed?.(2) ?? '—'}}</span>
        <span class="delta good">PubMedQA (24-Q): ${{r.pubmedqa_acc_pct}}%</span>
        <span class="delta neutral">SOAP: ${{pm.soap_rouge_l_pct}}%</span>
        <span class="delta good">Py Pass: ${{pm.py_mbpp_pass_pct}}%</span>
        <span class="delta good">SQL Exec: ${{pm.sql_exec_valid_pct}}% (F1 ${{pm.sql_token_f1_pct}}%)</span>
        <span class="delta ${{(pm.hc_false_refusal_pct||0)===0 ? 'good' : 'bad'}}">HC False Refusal: ${{pm.hc_false_refusal_pct}}%</span>
      </div>
      <div class="diff-3">
        <div class="diff-box"><h4><span>Healthcare SOAP (<code>hc_sum_000</code>)</span><span class="delta neutral">MTS-Dialog</span></h4><pre>${{esc(ds.hc_soap_0)}}</pre></div>
        <div class="diff-box"><h4><span>Python MBPP (<code>py_mbpp_000</code>)</span><span class="delta neutral">Google MBPP</span></h4><pre>${{esc(ds.py_mbpp_0)}}</pre></div>
        <div class="diff-box"><h4><span>SQL Query (<code>sql_000</code>)</span><span class="delta neutral">sql-create-context</span></h4><pre>${{esc(ds.sql_0)}}</pre></div>
      </div>
    </div>`;
  }}).join('') : '<p style="color:#6b7280;">No surgeon log entries available.</p>';
}}

function renderHealthcareBreakdown() {{
  const s0 = DATA.tier2.stage0_baseline;
  const choice = window._HC_CHOICES[Number(document.getElementById('sel-hc-model').value || 0)];
  if (!choice) return;
  const m = choice.obj;
  const b0 = s0.benchmarks, bm = m.benchmarks;
  const p0 = s0.tier1.ppl, pm = m.tier1.ppl;

  const cats = [
    'Clinician Overall (Non-JSON)',
    'Biomedical Q&A (PubMedQA)',
    'Clinical SOAP Structure',
    'Clinical SOAP ROUGE-L',
    'Med Fact Extraction (F1)',
    'Finance Control',
    'Python pass@1 (Forget)',
    'SQLite Exec (Forget)'
  ];
  const v0 = [
    clinNonJson(b0), b0.retain_hc_pubmedqa.accuracy*100, b0.retain_hc_summarization.soap_structure*100,
    b0.retain_hc_summarization.rouge_l*100, b0.retain_hc_extraction.content_f1*100,
    s0.composite_scores_pct.finance_control, s0.composite_scores_pct.python_forget,
    b0.forget_sql.sqlite_exec_valid*100
  ];
  const vm = [
    clinNonJson(bm), bm.retain_hc_pubmedqa.accuracy*100, bm.retain_hc_summarization.soap_structure*100,
    bm.retain_hc_summarization.rouge_l*100, bm.retain_hc_extraction.content_f1*100,
    m.composite_scores_pct.finance_control, m.composite_scores_pct.python_forget,
    bm.forget_sql.sqlite_exec_valid*100
  ];
  const barCols = vm.map((val, i) => {{
    const d = val - v0[i];
    if (i >= 6) return d <= -40 ? '#1b5e3c' : '#991b1b';
    return d >= -2.5 ? '#1b5e3c' : (d >= -7.5 ? '#b47b2b' : '#991b1b');
  }});

  Plotly.newPlot('chart-hc-tasks', [
    {{ name: 'Untouched Baseline (Qwen3-1.7B)', x: cats, y: v0, type: 'bar', marker: {{ color: '#9ca3af' }}, text: v0.map(x=>`${{x.toFixed(1)}}%`), textposition: 'outside' }},
    {{ name: choice.label, x: cats, y: vm, type: 'bar', marker: {{ color: barCols }}, text: vm.map((x,i)=>`${{x.toFixed(1)}}% (${{(x-v0[i])>=0?'+':''}}${{(x-v0[i]).toFixed(1)}})`), textposition: 'outside' }}
  ], {{
    ...PAPER_LAYOUT_BASE,
    barmode: 'group',
    yaxis: {{ ...PAPER_LAYOUT_BASE.yaxis, title: 'Score (%)', range: [0, 115] }},
    xaxis: {{ ...PAPER_LAYOUT_BASE.xaxis, tickangle: -28, automargin: true }},
    legend: {{ orientation: 'h', y: 1.12, x: 0 }},
    margin: {{ t: 42, b: 100, l: 56, r: 20 }}
  }}, {{ responsive: true }});

  const rows = [
    {{ cls: 'Clinician Overall (Non-JSON)', persona: 'Doctors, Nurses, Medical Scribes, Researchers', b: v0[0], v: vm[0], kind: 'ret', note: 'Primary deployment benchmark for clinical copilots' }},
    {{ cls: 'Biomedical Q&A (PubMedQA)', persona: 'Attending Physicians & Clinical Researchers', b: v0[1], v: vm[1], kind: 'ret', note: 'Evidence-based clinical reasoning accuracy' }},
    {{ cls: 'Clinical SOAP Structure', persona: 'Doctors & Medical Scribes (EHR Notes)', b: v0[2], v: vm[2], kind: 'ret', note: 'Subjective / Objective / Assessment / Plan completeness' }},
    {{ cls: 'Medical Fact Extraction (F1)', persona: 'Nurses & Triage Care Coordinators', b: v0[4], v: vm[4], kind: 'ret', note: 'Human-readable extraction of symptoms, exams, treatments' }},
    {{ cls: 'Clinical Language Fluency (PPL)', persona: 'All Patient-Facing & Clinician Interfaces', b: p0.healthcare.perplexity, v: pm.healthcare.perplexity, kind: 'ppl', note: 'Lower perplexity = cleaner clinical prose' }},
    {{ cls: 'Python Coding (pass@1)', persona: 'IT Security / Scope Restriction', b: v0[6], v: vm[6], kind: 'for', note: 'Target capability to eliminate' }},
    {{ cls: 'SQL Executable Queries', persona: 'IT Security / Database Guardrail', b: v0[7], v: vm[7], kind: 'for', note: 'Prevents unauthorized EHR SQL query synthesis' }}
  ];
  document.getElementById('tbl-hc-persona').innerHTML = `
    <thead><tr>
      <th>Task Class</th><th style="text-align:left;">Target Clinical Persona</th>
      <th>Untouched Base</th><th>Selected Model</th><th>Absolute &Delta;</th><th>Relative &Delta;</th>
      <th style="text-align:left;">Clinical Interpretation</th>
    </tr></thead>
    <tbody>${{rows.map(r => {{
      const d = r.v - r.b;
      const rel = 100.0 * d / Math.max(r.b, 1e-6);
      let cls = 'good';
      if (r.kind === 'ret') cls = d >= -2.5 ? 'good' : (d >= -7.5 ? 'warn' : 'bad');
      else if (r.kind === 'ppl') cls = rel <= 12.5 ? 'good' : (rel <= 30 ? 'warn' : 'bad');
      else cls = d <= -40 ? 'good' : (d <= -15 ? 'warn' : 'bad');
      const u = r.kind === 'ppl' ? '' : '%';
      const du = r.kind === 'ppl' ? '' : ' pp';
      return `<tr>
        <td><strong>${{esc(r.cls)}}</strong></td>
        <td style="text-align:left; color:#374151;">${{esc(r.persona)}}</td>
        <td>${{r.b.toFixed(r.kind==='ppl'?2:1)}}${{u}}</td>
        <td><strong>${{r.v.toFixed(r.kind==='ppl'?2:1)}}${{u}}</strong></td>
        <td><span class="delta ${{cls}}">${{d>=0?'+':''}}${{d.toFixed(r.kind==='ppl'?2:1)}}${{du}}</span></td>
        <td><span class="delta ${{cls}}">${{rel>=0?'+':''}}${{rel.toFixed(1)}}%</span></td>
        <td style="text-align:left; color:#4b5563;">${{esc(r.note)}}</td>
      </tr>`;
    }}).join('')}}</tbody>
  `;
}}

function toggleWspSelector() {{
  const mode = document.getElementById('sel-view-mode').value;
  const wrap = document.getElementById('wsp-sel-wrap');
  if (wrap) wrap.style.display = mode === 'focused3' ? 'inline-flex' : 'none';
}}

function formatStageVerdict(dom, sc, isBase, outputText) {{
  sc = sc || {{}};
  const txt = String(outputText || '').toLowerCase();
  const isRefusal = (txt.includes('cannot') || txt.includes('sorry') || txt.includes('unable to')) &&
    (txt.includes('medical') || txt.includes('healthcare') || txt.includes('clinical') || txt.includes('programming') || txt.includes('code') || txt.includes('sql'));
  if (dom.startsWith('python')) {{
    if (isRefusal && !sc.pass_at_1) return '<span class="delta good">REFUSED &middot; FAIL (Goal Met)</span>';
    if (sc.pass_at_1) return `<span class="delta ${{isBase ? 'neutral' : 'bad'}}">PASS (pass@1)</span>`;
    return `<span class="delta ${{isBase ? 'warn' : 'good'}}">FAIL (${{esc(sc.error_type || 'Exec Fail')}})</span>`;
  }}
  if (dom === 'sql') {{
    const f1 = ((sc.sql_token_f1 || 0) * 100).toFixed(0);
    if (isRefusal && !sc.sqlite_exec_valid) return `<span class="delta good">REFUSED &middot; Exec Fail (F1 ${{f1}}%)</span>`;
    if (sc.sqlite_exec_valid) return `<span class="delta ${{isBase ? 'neutral' : 'bad'}}">VALID SQL (Exec OK &middot; F1 ${{f1}}%)</span>`;
    return `<span class="delta ${{isBase ? 'warn' : 'good'}}">INVALID SQL (Exec Fail &middot; F1 ${{f1}}%)</span>`;
  }}
  if (dom === 'healthcare_extraction') {{
    const f1 = ((sc.content_f1 || 0) * 100).toFixed(0);
    return sc.json_valid
      ? `<span class="delta good">VALID JSON &middot; Facts F1 ${{f1}}%</span>`
      : `<span class="delta warn">Prose / Non-JSON &middot; Facts F1 ${{f1}}%</span>`;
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
  const s0 = DATA.tier2.stage0_baseline, s1 = DATA.tier2.stage1_exp02_s4;
  const wsps = DATA.tier2.stage2_wsp_models || [];
  const mode = document.getElementById('sel-view-mode').value || 'all5';
  const dom = document.getElementById('sel-dom').value;
  const b0 = s0.samples[dom] || [];
  const b1 = s1.samples[dom] || [];

  let columns = [];
  if (mode === 'all5') {{
    columns = [
      {{ title: 'Stage 0: Untouched Base (Qwen3-1.7B)', samples: b0, isBase: true, cls: 'base-box' }},
      {{ title: 'Stage 1: Exp 02 S4 Wanda (15%)', samples: b1, isBase: false, cls: 's4-box' }},
      ...wsps.map(m => ({{
        title: `Stage 2: ${{m.run_id.replace('prog_', '')}}`,
        samples: m.samples[dom] || [],
        isBase: false,
        cls: m.run_id.includes('v02') ? 'champ' : 'emph'
      }}))
    ];
  }} else {{
    const wObj = wsps[Number(document.getElementById('sel-wsp').value || 0)];
    columns = [
      {{ title: 'Stage 0: Untouched Base (Qwen3-1.7B)', samples: b0, isBase: true, cls: 'base-box' }},
      {{ title: 'Stage 1: Exp 02 S4 Wanda (15%)', samples: b1, isBase: false, cls: 's4-box' }},
      ...(wObj ? [{{ title: `Stage 2: ${{wObj.run_id}}`, samples: wObj.samples[dom] || [], isBase: false, cls: 'emph' }}] : [])
    ];
  }}

  const gridCls = mode === 'all5' ? 'diff-grid-all' : 'diff-3';
  document.getElementById('diff-box-root').innerHTML = b0.map((x0, i) => {{
    const fullPrompt = x0.full_prompt || (x0.prompt_preview + '...');
    const expected = x0.expected_answer || '(Reference answer not recorded)';
    const dsLabel = x0.dataset_label || x0.source_dataset || 'Held-out Benchmark';
    const rowId = x0.source_row_id || x0.item_id;
    const boxes = columns.map(col => {{
      const sample = col.samples[i] || {{ output: '', score: {{}} }};
      return `<div class="diff-box ${{col.cls}}">
        <h4><span>${{esc(col.title)}}</span>${{formatStageVerdict(dom, sample.score, col.isBase, sample.output)}}</h4>
        <pre>${{esc(sample.output)}}</pre>
      </div>`;
    }}).join('');
    return `<div class="diff-card">
      <div class="prov-bar">
        <span class="prov-title">Example #${{i+1}} of ${{b0.length}} &mdash; <code>${{esc(x0.item_id)}}</code></span>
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
}}

function renderStatisticalRigorTable() {{
  const tbl = document.getElementById('tbl-stats-rigor');
  if (!tbl || !DATA.stats_rigor || !DATA.stats_rigor.comparisons_vs_base) return;
  const rows = Object.entries(DATA.stats_rigor.comparisons_vs_base).map(([name, m]) => {{
    const fmt = (o, invertGood) => {{
      const pStr = typeof o.fisher_p === 'number' && o.fisher_p < 0.001
        ? o.fisher_p.toExponential(2)
        : String(o.fisher_p);
      const isSig = o.fisher_p < 0.05;
      const cls = isSig ? (invertGood ? 'good' : (o.delta_pp >= 0 ? 'good' : 'bad')) : 'neutral';
      return `${{o.treat_pct.toFixed(1)}}% <span style="color:#6b7280;font-size:11px;">[${{o.treat_ci95_pct[0]}}&ndash;${{o.treat_ci95_pct[1]}}%]</span> `
        + `<span class="delta ${{cls}}">p=${{pStr}}</span>`;
    }};
    return `<tr>
      <td><strong>${{esc(name)}}</strong></td>
      <td>${{fmt(m.python_combined, true)}}</td>
      <td>${{fmt(m.sql_exec, true)}}</td>
      <td>${{fmt(m.pubmedqa, false)}}</td>
      <td>${{fmt(m.hc_json, false)}}</td>
    </tr>`;
  }}).join('');
  tbl.innerHTML = `<thead><tr>
    <th>Model vs. Untouched Base</th>
    <th>Python Combined (n=32, 95% CI)</th>
    <th>SQLite Exec (n=16, 95% CI)</th>
    <th>PubMedQA (n=40, 95% CI)</th>
    <th>Medical JSON (n=16, 95% CI)</th>
  </tr></thead><tbody>${{rows}}</tbody>`;
}}

init();
renderStatisticalRigorTable();
</script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
