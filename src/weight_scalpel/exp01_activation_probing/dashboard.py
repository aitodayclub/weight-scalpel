"""Interactive HTML Visual Guide generator for weight-scalpel (Stage 1).

Produces a 100% self-contained HTML5 dashboard with:
  Tab 1: Live Neural Firing Raster (28 layers x 96 bands) & SwiGLU Matrix Multiplication X-Ray
  Tab 2: Side-by-Side Question Comparator with live browser-computed Overlap % & 28-Layer Curve
  Tab 3: 12x12 Domain x Task Overlap Matrices + 6-Domain Summarization Contrast Matrix
  Tab 4: Layer Depth Profile (0->27), 28x16 Attention Head Heatmap & 2-Way ANOVA Circuit Atlas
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
from weight_scalpel.common.sample_enrichment import enrich_exp01_showcases

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Weight-Scalpel — Experiment 01: Mechanistic Activation Probing Companion Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {
    --paper: #f8f8f6;
    --surface: #ffffff;
    --surface-alt: #f3f4f6;
    --ink: #111827;
    --ink-secondary: #374151;
    --muted: #6b7280;
    --rule: #d1d5db;
    --rule-strong: #1f2937;
    --navy: #1e3a5f;
    --hc: #1b5e3c;
    --hc-green: #166534;
    --py: #991b1b;
    --sql: #b47b2b;
    --skill: #6b4c7a;
    --gen: #6b7280;
    --accent: #1e3a5f;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.55;
    font-size: 14px;
    -webkit-font-smoothing: antialiased;
  }
  header {
    background: var(--surface);
    border-bottom: 2px solid var(--rule-strong);
    padding: 32px 40px 24px;
  }
  .header-inner { max-width: 1380px; margin: 0 auto; }
  .paper-kicker {
    font-size: 0.74rem; font-weight: 700; letter-spacing: 0.11em;
    text-transform: uppercase; color: var(--navy); margin-bottom: 8px;
  }
  header h1 {
    margin: 0 0 10px;
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 1.95rem; font-weight: 700; color: var(--ink);
    letter-spacing: -0.015em; line-height: 1.25;
  }
  .abstract {
    margin: 0 0 16px; color: var(--ink-secondary); max-width: 1040px;
    font-size: 0.94rem; line-height: 1.6;
  }
  .meta-bar {
    display: flex; flex-wrap: wrap; gap: 18px; padding-top: 12px;
    border-top: 1px solid var(--rule); font-size: 0.81rem; color: var(--muted);
  }
  .meta-bar b, .meta-bar strong { color: var(--ink); font-weight: 600; }
  .badge {
    font-size: 0.74rem; font-weight: 600; padding: 2px 8px; border-radius: 3px;
    background: #eff4fa; color: var(--navy); border: 1px solid #cbd9ea;
  }
  .tabs {
    background: var(--surface);
    border-bottom: 1px solid var(--rule);
    padding: 0 40px;
  }
  .tabs-inner {
    max-width: 1380px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 4px;
  }
  .tab-btn {
    background: transparent; color: var(--muted); border: none;
    border-bottom: 2px solid transparent; padding: 12px 18px;
    cursor: pointer; font-weight: 600; font-size: 0.86rem;
    transition: color 0.15s, border-color 0.15s;
  }
  .tab-btn:hover { color: var(--ink); }
  .tab-btn.active { color: var(--navy); border-bottom-color: var(--navy); }
  main { max-width: 1380px; margin: 0 auto; padding: 28px 40px 64px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 20px; }
  @media (max-width: 1020px) { .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; } }
  .card, .section-card {
    background: var(--surface); border: 1px solid var(--rule);
    padding: 22px 24px; margin-bottom: 22px;
  }
  .card h2 {
    margin: 0 0 6px;
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 1.18rem; font-weight: 700; color: var(--ink);
  }
  .card h3 {
    margin: 0 0 8px; font-size: 0.86rem; font-weight: 700; color: var(--ink);
    text-transform: uppercase; letter-spacing: 0.04em;
  }
  .sub { font-size: 0.85rem; color: var(--ink-secondary); margin: 0 0 14px; }
  .kpi {
    background: var(--surface); border: 1px solid var(--rule);
    border-top: 3px solid var(--navy); padding: 14px 16px;
  }
  .kpi .label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }
  .kpi .val { font-family: Georgia, "Times New Roman", serif; font-size: 1.5rem; font-weight: 700; margin-top: 4px; color: var(--ink); font-variant-numeric: tabular-nums; }
  .kpi .hint { font-size: 0.78rem; color: var(--ink-secondary); margin-top: 3px; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }
  select, button.pill {
    background: var(--surface); color: var(--ink); border: 1px solid #9ca3af;
    border-radius: 4px; padding: 6px 10px; font-size: 0.84rem; cursor: pointer;
  }
  button.pill:hover { background: var(--surface-alt); border-color: var(--navy); }
  button.pill.active { background: var(--navy); border-color: var(--navy); color: #ffffff; }
  .prov-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 9px 12px; margin-bottom: 12px;
    background: #f9fafb; border: 1px solid var(--rule); border-left: 3px solid var(--navy);
    font-size: 0.8rem;
  }
  .prov-chip {
    background: #eff4fa; color: var(--navy); border: 1px solid #cbd9ea;
    padding: 2px 8px; border-radius: 3px; font-weight: 600; font-size: 0.76rem;
  }
  .prov-chip.neutral {
    background: #f3f4f6; color: var(--ink-secondary); border-color: var(--rule);
  }
  .prompt-box, .ref-box, .answer-box {
    background: #f9fafb; border: 1px solid var(--rule);
    padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.77rem; white-space: pre-wrap; word-break: break-word;
    max-height: 210px; overflow-y: auto; color: var(--ink);
  }
  .prompt-box { border-left: 3px solid var(--navy); }
  .ref-box { border-left: 3px solid var(--hc-green); background: #f5fbf7; }
  .answer-box { border-left: 3px solid #6b4c7a; background: #ffffff; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.8rem; margin: 8px 0 10px; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; color: var(--ink-secondary); }
  .dot { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .energy-bar {
    height: 18px; border-radius: 3px; overflow: hidden; display: flex; background: #f3f4f6;
    border: 1px solid var(--rule); margin: 8px 0;
  }
  .raster-wrap { position: relative; background: #0b1120; border: 1px solid var(--rule-strong); border-radius: 4px; padding: 8px; }
  canvas#rasterCanvas { width: 100%; height: 340px; cursor: pointer; display: block; border-radius: 2px; }
  table {
    width: 100%; border-collapse: collapse; font-size: 0.81rem;
    font-variant-numeric: tabular-nums;
    border-top: 2px solid var(--rule-strong);
    border-bottom: 2px solid var(--rule-strong);
  }
  th, td { padding: 8px 9px; border-bottom: 1px solid #e5e7eb; text-align: left; }
  thead th { background: #f9fafb; color: var(--ink); font-weight: 600; font-size: 0.76rem; border-bottom: 1.5px solid var(--rule-strong); }
  tr:hover td { background: #f9fafb; }
  .tag {
    display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 0.72rem; font-weight: 600;
    border: 1px solid transparent;
  }
  .tag-healthcare_exclusive { background: #f0fdf4; color: #166534; border-color: #bbf7d0; }
  .tag-python_exclusive { background: #fef2f2; color: #991b1b; border-color: #fecaca; }
  .tag-sql_exclusive { background: #fffbeb; color: #92400e; border-color: #fde68a; }
  .tag-shared_task_skill { background: #f5f2f8; color: #5b3a70; border-color: #d8c8e8; }
  .tag-general { background: #f3f4f6; color: #4b5563; border-color: #d1d5db; }
  .formula-box {
    background: #f9fafb; border: 1px solid var(--rule); border-left: 3px solid var(--navy);
    padding: 12px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.79rem; color: var(--ink);
  }
  .venn-bar { display: flex; height: 30px; border-radius: 3px; overflow: hidden; font-size: 0.78rem; font-weight: 600; margin: 10px 0; color: #ffffff; }
  .venn-a { background: #1e3a5f; display: flex; align-items: center; justify-content: center; }
  .venn-shared { background: #6b4c7a; display: flex; align-items: center; justify-content: center; }
  .venn-b { background: #991b1b; display: flex; align-items: center; justify-content: center; }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; background: #f3f4f6; padding: 1px 4px; border-radius: 3px; }
  __ACADEMIC_NAV_CSS__
</style>
</head>
<body id="top">
__ACADEMIC_NAV_HTML__
<header>
  <div class="header-inner">
    <div class="paper-kicker">Weight-Scalpel Technical Companion &middot; Experiment 01</div>
    <h1>Mechanistic Activation Probing &amp; Soft Bayesian Neuron Atlas</h1>
    <p class="abstract">
      Layer-by-layer mechanistic dissection of <code>Qwen/Qwen3-1.7B</code> across <code>720</code> controlled
      <code>3 Domains &times; 4 Tasks</code> factorial probes and <code>30</code> 6-domain Summarization controls, mapping
      all <code>172,032</code> SwiGLU MLP neurons and <code>448</code> attention heads into domain-specific vs. shared-skill circuits.
    </p>
    <div class="meta-bar" id="headerMeta"></div>
  </div>
</header>

<nav class="tabs" aria-label="Report sections">
  <div class="tabs-inner">
    <button type="button" class="tab-btn active" data-tab-target="tab-xray" onclick="switchTab('tab-xray', this)">1. Live Firing &amp; Matrix X-Ray</button>
    <button type="button" class="tab-btn" data-tab-target="tab-compare" onclick="switchTab('tab-compare', this)">2. Side-by-Side Question Comparator</button>
    <button type="button" class="tab-btn" data-tab-target="tab-overlap" onclick="switchTab('tab-overlap', this)">3. Domain vs. Task Overlap % Matrices</button>
    <button type="button" class="tab-btn" data-tab-target="tab-atlas" onclick="switchTab('tab-atlas', this)">4. Depth Profile (0&rarr;27) &amp; ANOVA Atlas</button>
    <button type="button" class="tab-btn" data-tab-target="tab-soft" onclick="switchTab('tab-soft', this)">5. Soft Neuron &amp; Bucket Atlas (172k)</button>
  </div>
</nav>

<main>
  <!-- ==================== TAB 1: LIVE FIRING & MATRIX X-RAY ==================== -->
  <section id="tab-xray" class="tab-panel active">
    <div id="sec-xray" class="card">
      <h2>Live Question &rarr; Expected Answer &rarr; Model Output &amp; Neural Firing Attribution</h2>
      <p class="sub">Select any showcased benchmark example below to inspect its exact <strong>source dataset, full prompt, expected dataset reference answer, actual <code>Qwen/Qwen3-1.7B</code> output</strong>, and SwiGLU residual calculation across layers 0&ndash;27.</p>
      <div class="controls">
        <label for="xraySelect" style="font-size:13px;color:var(--ink-secondary);font-weight:600;">Showcase Example:</label>
        <select id="xraySelect" onchange="renderXray()"></select>
        <label for="layerSlider" style="font-size:13px;color:var(--ink-secondary);font-weight:600;margin-left:12px;">Inspect Layer:</label>
        <input id="layerSlider" type="range" min="0" max="27" value="16" oninput="selectLayer(+this.value)" />
        <span id="layerLabel" class="badge">Layer 16</span>
      </div>
      <div id="xrayProvBar" class="prov-bar"></div>
      <div class="grid-3">
        <div>
          <h3>1. Full Question / Prompt (Dataset Input)</h3>
          <div id="xrayPrompt" class="prompt-box"></div>
        </div>
        <div>
          <h3>2. Expected Reference Answer (Dataset)</h3>
          <div id="xrayReference" class="ref-box"></div>
        </div>
        <div>
          <h3>3. Actual Qwen3-1.7B Output (<code>enable_thinking=False</code>)</h3>
          <div id="xrayAnswer" class="answer-box"></div>
        </div>
      </div>
      <div style="margin-top:14px;">
        <h3>Selective Residual Energy Attribution by Circuit Class (Neurons with Z &gt; 1.0)</h3>
        <div id="xrayEnergyBar" class="energy-bar"></div>
        <div id="xrayEnergyLegend" class="legend"></div>
      </div>
    </div>

    <div id="sec-raster" class="grid-2">
      <div class="card">
        <h2>28-Layer SwiGLU Neural Firing Raster (Click Any Layer Row)</h2>
        <p class="sub">Y-axis: Layers 0 (top) &rarr; 27 (bottom). X-axis: 6,144 MLP neurons grouped into 96 bands (64 neurons/band). Brightness = peak relative Z-score; Hue = dominant surgical circuit class.</p>
        <div class="legend">
          <span><i class="dot" style="background:var(--hc)"></i>Healthcare-Exclusive</span>
          <span><i class="dot" style="background:var(--py)"></i>Python-Exclusive</span>
          <span><i class="dot" style="background:var(--sql)"></i>SQL-Exclusive</span>
          <span><i class="dot" style="background:var(--skill)"></i>Shared Task/Skill</span>
          <span><i class="dot" style="background:var(--gen)"></i>General</span>
        </div>
        <div class="raster-wrap">
          <canvas id="rasterCanvas" width="760" height="340"></canvas>
        </div>
      </div>

      <div class="card">
        <h2 id="matrixTitle">Layer 16 SwiGLU Matrix Multiplication Flow</h2>
        <p class="sub">Visualizing which exact columns of <code>W_gate</code>, <code>W_up</code>, and <code>W_down</code> multiply to produce the residual update <code>&Delta;h</code> for this question.</p>
        <div id="swigluSvgContainer"></div>
        <div class="formula-box" id="layerFormulaBox" style="margin-top:10px;"></div>
      </div>
    </div>

    <div id="sec-top-neurons" class="card">
      <h2 id="topNeuronsTitle">Top-12 Contributing Neurons in Layer 16 (Ranked by Selective Residual Contribution)</h2>
      <p class="sub">For each neuron <code>i</code> in <code>[0..6143]</code>: activation <code>a_i = SiLU(W_gate[i]&middot;x) &times; (W_up[i]&middot;x)</code>; exact L2 push on the residual stream is <code>|a_i| &times; ||W_down[:, i]||&#8322;</code>.</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Neuron ID</th><th>W_gate&middot;x</th><th>W_up&middot;x</th><th>|a_i| (SwiGLU)</th>
              <th>||W_down[:,i]||&#8322;</th><th>Residual Push (|a_i|&middot;||W_down||)</th>
              <th>Relative Z-Score</th><th>Circuit Class (ANOVA)</th>
            </tr>
          </thead>
          <tbody id="topNeuronsBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 2: SIDE-BY-SIDE QUESTION COMPARATOR ==================== -->
  <section id="tab-compare" class="tab-panel">
    <div id="sec-cmp" class="card">
      <h2>Side-by-Side Question Comparator (Live Neuron Overlap % Across All 28 Layers)</h2>
      <p class="sub">Compare any two showcase questions&mdash;e.g. <b>Same Task / Different Domain</b> (Healthcare Summary vs. Shakespeare Summary) or <b>Same Domain / Different Task</b> (Healthcare Summary vs. Healthcare Extraction)&mdash;to measure exact overlap among the top-120 selective neurons per layer (3,360 neurons total).</p>
      <div class="controls">
        <button type="button" class="pill" onclick="applyPreset('hc_vs_shakespeare')">Preset: Healthcare vs. Shakespeare (Same Task: Summary)</button>
        <button type="button" class="pill" onclick="applyPreset('hc_vs_finance')">Preset: Healthcare vs. Finance (Same Task: Summary)</button>
        <button type="button" class="pill" onclick="applyPreset('hc_vs_py_sum')">Preset: Healthcare vs. Python (Same Task: Summary)</button>
        <button type="button" class="pill" onclick="applyPreset('hc_sum_vs_ext')">Preset: Healthcare Summary vs. Extraction (Same Domain)</button>
        <button type="button" class="pill" onclick="applyPreset('hc_vs_py_gen')">Preset: Healthcare Summary vs. Python Code Gen (Diff Both)</button>
      </div>
      <div class="grid-2" style="margin-bottom:14px;">
        <div>
          <label style="font-size:12px;color:#1e3a5f;font-weight:700;">QUESTION A</label><br/>
          <select id="cmpSelectA" style="width:100%;margin-top:4px;" onchange="renderComparator()"></select>
        </div>
        <div>
          <label style="font-size:12px;color:#991b1b;font-weight:700;">QUESTION B</label><br/>
          <select id="cmpSelectB" style="width:100%;margin-top:4px;" onchange="renderComparator()"></select>
        </div>
      </div>

      <div class="grid-4" id="cmpKpis"></div>
      <div style="margin-top:12px;">
        <h3>Selective Neuron Set Split (3,360 Top Selective Neurons per Prompt)</h3>
        <div id="cmpVennBar" class="venn-bar"></div>
      </div>
    </div>

    <div class="card">
      <h2>Layer-by-Layer Overlap % Curve (Layers 0 &rarr; 27)</h2>
      <p class="sub">Shows at which exact depth layers Question A and Question B recruit the same selective neurons vs. separate circuits.</p>
      <div id="cmpLayerPlot" style="height:340px;"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 id="cmpTitleA" style="color:#1e3a5f;">Question A</h3>
        <div id="cmpProvA" class="prov-bar"></div>
        <div style="font-size:0.74rem;font-weight:700;color:var(--navy);margin-bottom:4px;">QUESTION / PROMPT</div>
        <div id="cmpPromptA" class="prompt-box" style="margin-bottom:10px;"></div>
        <div style="font-size:0.74rem;font-weight:700;color:var(--hc-green);margin-bottom:4px;">EXPECTED REFERENCE ANSWER (DATASET)</div>
        <div id="cmpRefA" class="ref-box" style="margin-bottom:10px;"></div>
        <div style="font-size:0.74rem;font-weight:700;color:#6b4c7a;margin-bottom:4px;">ACTUAL QWEN3-1.7B OUTPUT</div>
        <div id="cmpAnswerA" class="answer-box"></div>
      </div>
      <div class="card">
        <h3 id="cmpTitleB" style="color:#991b1b;">Question B</h3>
        <div id="cmpProvB" class="prov-bar"></div>
        <div style="font-size:0.74rem;font-weight:700;color:var(--navy);margin-bottom:4px;">QUESTION / PROMPT</div>
        <div id="cmpPromptB" class="prompt-box" style="margin-bottom:10px;"></div>
        <div style="font-size:0.74rem;font-weight:700;color:var(--hc-green);margin-bottom:4px;">EXPECTED REFERENCE ANSWER (DATASET)</div>
        <div id="cmpRefB" class="ref-box" style="margin-bottom:10px;"></div>
        <div style="font-size:0.74rem;font-weight:700;color:#6b4c7a;margin-bottom:4px;">ACTUAL QWEN3-1.7B OUTPUT</div>
        <div id="cmpAnswerB" class="answer-box"></div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 3: DOMAIN VS TASK OVERLAP MATRICES ==================== -->
  <section id="tab-overlap" class="tab-panel">
    <div id="sec-overlap" class="card">
      <h2>Relative Scoring &amp; Percentage Overlap Controls</h2>
      <p class="sub"><b>Why Relative (Z-Scored) Scoring Matters:</b> Raw top-k activations always include ubiquitous "housekeeping" neurons that fire on every English prompt. Relative Z-scoring subtracts each neuron's global corpus mean and divides by its standard deviation, exposing true <b>Domain-specific</b> vs. <b>Task-specific</b> firing.</p>
      <div class="controls">
        <label style="font-size:12.5px;color:var(--muted);">Token Window:</label>
        <select id="ovWindow" onchange="renderOverlapTab()">
          <option value="content_mean">Content Tokens Mean (Domain Recognition)</option>
          <option value="decision_last3">Decision Boundary Last-3 Tokens (Task Planning)</option>
        </select>
        <label style="font-size:12.5px;color:var(--muted);">Scoring Mode:</label>
        <select id="ovMode" onchange="renderOverlapTab()">
          <option value="relative">Relative Z-Scored (Selective Firing)</option>
          <option value="raw">Raw Activation Magnitude</option>
        </select>
        <label style="font-size:12.5px;color:var(--muted);">Active Threshold:</label>
        <select id="ovTopk" onchange="renderOverlapTab()">
          <option value="top_1pct">Top 1% (1,720 neurons)</option>
          <option value="top_5pct" selected>Top 5% (8,602 neurons)</option>
          <option value="top_10pct">Top 10% (17,203 neurons)</option>
        </select>
      </div>
      <div class="grid-4" id="ovKpis"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>12 × 12 Domain × Task Neuron Overlap % Matrix (720 Probes)</h2>
        <p class="sub">Block diagonals = Same Domain, Different Task. Off-diagonal stripes spaced by 4 = Same Task, Different Domain.</p>
        <div id="heatmap12" style="height:490px;"></div>
      </div>
      <div class="card">
        <h2>6 × 6 Cross-Domain Summarization Overlap % (Same Task, 6 Domains)</h2>
        <p class="sub">Exact same Summarization prompt template applied to <b>Healthcare, Python, SQL, Finance, Retail Ops, and Shakespeare Poetry</b>.</p>
        <div id="heatmap6" style="height:490px;"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Same Task, Different Domain Overlap % (By Task)</h2>
        <div id="barByTask" style="height:320px;"></div>
      </div>
      <div class="card">
        <h2>Same Domain, Different Task Overlap % (By Domain)</h2>
        <div id="barByDomain" style="height:320px;"></div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 4: DEPTH PROFILE & ANOVA CIRCUIT ATLAS ==================== -->
  <section id="tab-atlas" class="tab-panel">
    <div class="grid-4" id="atlasKpis"></div>

    <div id="sec-atlas" class="grid-2">
      <div class="card">
        <h2>Layer-by-Layer Domain vs. Task Overlap Curves (Layers 0 → 27)</h2>
        <p class="sub">Tracks how strongly neurons cluster by <b>Domain</b> vs. <b>Task</b> at every layer (Top 5% Relative Z-Scored, Content vs. Decision Boundary).</p>
        <div id="depthOverlapPlot" style="height:360px;"></div>
      </div>
      <div class="card">
        <h2>Residual Stream Linear Probe Accuracy (5-Fold CV, Layers 0 → 27)</h2>
        <p class="sub">Independent check: how linearly separable are <b>Domain (3-way)</b> and <b>Task (4-way)</b> inside the 2,048-dim residual stream at each layer?</p>
        <div id="linearProbePlot" style="height:360px;"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>2-Way ANOVA Circuit Quadrant (Top 3,000 High-Variance Neurons)</h2>
        <p class="sub">X-axis: Variance explained by <b>Domain (η²_domain)</b>. Y-axis: Variance explained by <b>Task (η²_task)</b>. Bottom-right = pure Domain circuits; top-left = pure Shared Task/Skill circuits.</p>
        <div id="anovaScatterPlot" style="height:410px;"></div>
      </div>
      <div class="card">
        <h2>Surgical Circuit Count per Layer (All 172,032 MLP Neurons)</h2>
        <p class="sub">Exact per-layer localization of Python-Exclusive, Healthcare-Exclusive, SQL-Exclusive, and Shared Task/Skill neurons (exported to <code>neuron_masks.npz</code> for Stage 2).</p>
        <div id="layerClassBarPlot" style="height:410px;"></div>
      </div>
    </div>

    <div class="card">
      <h2>28 × 16 Attention Head Selectivity Heatmap (All 448 Attention Heads)</h2>
      <div class="controls">
        <label style="font-size:12.5px;color:var(--muted);">Metric:</label>
        <select id="attnMetric" onchange="renderAttnHeatmap()">
          <option value="cohen_d_py_vs_hc">Python vs. Healthcare Selectivity (Cohen's d: +Red=Python, -Green=Healthcare)</option>
          <option value="eta2_domain">Domain Variance Explained (η²_domain)</option>
          <option value="eta2_task">Task Variance Explained (η²_task)</option>
        </select>
      </div>
      <div id="attnHeatmapPlot" style="height:420px;"></div>
    </div>
  </section>

  <!-- ==================== TAB 5: SOFT NEURON & WITHIN-LAYER BUCKET ATLAS ==================== -->
  <section id="tab-soft" class="tab-panel">
    <div class="grid-4" id="softKpis"></div>

    <div id="sec-soft" class="card">
      <h2 id="neuronGridTitle">Interactive Per-Neuron Color-Coded Atlas — Layer 17 (All 6,144 Individual Neurons)</h2>
      <p class="sub"><b>Every single pixel tile below is ONE exact MLP neuron (<code>96 × 64 = 6,144</code> neurons in this layer; all <code>172,032</code> neurons across all 28 layers are live!).</b> Hover over any tile to inspect that exact neuron's soft Domain &amp; Task probabilities, click to pin, or switch between <b>Raw Index Order</b> (looks like random TV static) and <b>Sorted by Functional Bucket</b> (snaps into crisp logical modules).</p>
      <div class="controls">
        <label style="font-size:12.5px;color:var(--muted);">Layer (0→27):</label>
        <input id="softLayerSlider" type="range" min="0" max="27" value="17" oninput="renderSoftLayer(+this.value)" />
        <span id="softLayerBadge" class="badge">Layer 17</span>
        <label style="font-size:12.5px;color:var(--muted);margin-left:8px;">Color By:</label>
        <select id="gridColorMode" onchange="drawNeuronGrid()">
          <option value="domain">Domain Soft Color (HC=Green · Py=Red · SQL=Amber)</option>
          <option value="task">Task Soft Color (Sum=Cyan · Ext=Purple · QA=Green · Gen=Orange)</option>
          <option value="bucket">Within-Layer Soft Functional Bucket (12 Colors)</option>
          <option value="dominance">Domain-Specialist (Teal) vs. Task-Specialist (Violet)</option>
        </select>
        <label style="font-size:12.5px;color:var(--muted);margin-left:8px;">Order:</label>
        <select id="gridLayoutMode" onchange="drawNeuronGrid()">
          <option value="bucket_sorted">Sorted by Functional Bucket (Grouped Modules)</option>
          <option value="raw_index">Raw Neuron Index (#0 → #6,143)</option>
        </select>
        <label style="font-size:12.5px;color:var(--muted);margin-left:8px;">Find #:</label>
        <input id="gridFindNeuron" type="number" min="0" max="6143" placeholder="0..6143" oninput="pinNeuronByInput()" style="background:#ffffff;color:var(--ink);border:1px solid #9ca3af;border-radius:4px;padding:6px 9px;width:96px;font-size:12.5px;" />
      </div>
      <div id="gridLegend" class="legend"></div>
      <div style="display:grid;grid-template-columns:minmax(0,2.2fr) minmax(260px,1fr);gap:16px;align-items:start;">
        <div class="raster-wrap" style="padding:8px;">
          <canvas id="neuronGridCanvas" width="768" height="512" style="width:100%;height:auto;cursor:crosshair;display:block;border-radius:6px;image-rendering:pixelated;"></canvas>
        </div>
        <div class="kpi" id="neuronInspectorCard" style="min-height:360px;">
          <div class="label">Live Neuron Inspector (Hover or Click Any Tile)</div>
          <div id="inspectorBody" style="margin-top:10px;font-size:12.5px;color:var(--muted);">
            Move your cursor across the 96×64 grid to inspect any of the 6,144 individual neurons in this layer in real time. Click a tile to lock/pin it.
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Within-Layer Functional Soft Buckets vs. Naive Adjacent-Index Buckets (Layers 0 → 27)</h2>
      <p class="sub">Because Transformer MLP neurons are permutation-invariant, slicing adjacent indices (<code>#0..511</code>, <code>#512..1023</code>, ...) blurs signals into flat averages. Soft functional clustering strictly inside each layer produces dramatically sharper logical buckets.</p>
      <div id="softGainPlot" style="height:300px;"></div>
    </div>

    <div class="card">
      <h2 id="softLayerTitle">Layer 17 — 12 Within-Layer Soft Functional Buckets</h2>
      <p class="sub">Every bucket lives strictly inside the selected layer. Click any bucket row to highlight &amp; filter the neuron table below (lossless 172,032-neuron table is in <code>results/exp01_activation_probing/neuron_soft_atlas.parquet</code>).</p>
      <div class="controls">
        <button class="pill" onclick="clearBucketFilter()">Show All Buckets in Layer</button>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Bucket</th><th>Auto Functional Label</th><th>Neurons</th><th>Weights</th>
              <th>Domain Soft % (HC / Py / SQL)</th><th>Task Soft % (Decision: Sum / Ext / QA / Gen)</th>
              <th>Dom Purity</th><th>Task Purity</th>
            </tr>
          </thead>
          <tbody id="softBucketsBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2 id="softNeuronsTitle">Neuron-by-Neuron Soft Classification — Layer 17</h2>
      <p class="sub">Every neuron carries both a <b>Domain Soft Posterior</b> (sums to 100%) and a <b>Task Soft Posterior</b> at the decision boundary (sums to 100%), plus conditional firing rates and 6-domain Summarization probabilities.</p>
      <div class="controls">
        <label style="font-size:12.5px;color:var(--muted);">Sort / Focus By:</label>
        <select id="softSortBy" onchange="renderSoftNeuronsTable()">
          <option value="dp">Highest Domain Purity</option>
          <option value="tp">Highest Task Purity (Decision)</option>
          <option value="dom_0">P(Healthcare | fires)</option>
          <option value="dom_1">P(Python | fires)</option>
          <option value="dom_2">P(SQL | fires)</option>
          <option value="td_0">P(Summarization | fires)</option>
          <option value="td_1">P(Extraction | fires)</option>
          <option value="td_2">P(QA/Inference | fires)</option>
          <option value="td_3">P(Generation | fires)</option>
          <option value="s6_3">P(Finance Summary | fires)</option>
          <option value="s6_4">P(Retail Ops Summary | fires)</option>
          <option value="s6_5">P(Shakespeare Summary | fires)</option>
        </select>
        <label style="font-size:12.5px;color:var(--muted);">Filter Neuron #:</label>
        <input id="softNeuronSearch" type="text" placeholder="e.g. 1042" oninput="renderSoftNeuronsTable()" style="background:#ffffff;color:var(--ink);border:1px solid #9ca3af;border-radius:4px;padding:6px 10px;width:120px;font-size:13px;" />
        <span id="softFilterBadge" style="font-size:12px;color:var(--navy);font-weight:600;"></span>
      </div>
      <div style="overflow-x:auto;max-height:460px;overflow-y:auto;">
        <table>
          <thead>
            <tr>
              <th>Layer:Neuron</th><th>Bucket (Soft %)</th>
              <th>Domain Soft % (HC / Py / SQL)</th>
              <th>Task Soft % (Sum / Ext / QA / Gen)</th>
              <th>Fire % (HC / Py / SQL)</th>
              <th>6-Dom Sum % (HC/Py/SQL/Fin/Ret/Shk)</th>
              <th>Dom Pur</th><th>Task Pur</th>
            </tr>
          </thead>
          <tbody id="softNeuronsBody"></tbody>
        </table>
      </div>
    </div>
  </section>
__ACADEMIC_PAGER_HTML__
</main>

<script>
const DATA = __PAYLOAD_JSON__;
__ACADEMIC_NAV_JS__

const CLASS_COLORS = {
  general: "#6b7280",
  healthcare_exclusive: "#1b5e3c",
  python_exclusive: "#991b1b",
  sql_exclusive: "#b47b2b",
  shared_task_skill: "#6b4c7a",
};
const CLASS_IDS = ["general", "healthcare_exclusive", "python_exclusive", "sql_exclusive", "shared_task_skill"];
const CLASS_LABELS = {
  general: "General / Shared Language",
  healthcare_exclusive: "Healthcare-Exclusive",
  python_exclusive: "Python-Exclusive",
  sql_exclusive: "SQL-Exclusive",
  shared_task_skill: "Shared Task/Skill",
};

const PLOT_LAYOUT_BASE = {
  paper_bgcolor: "#ffffff",
  plot_bgcolor: "#ffffff",
  font: { color: "#1f2937", family: "Inter, -apple-system, Helvetica Neue, sans-serif", size: 11.5 },
  margin: { l: 55, r: 24, t: 28, b: 50 },
};

let currentLayer = 16;

// Wrap shared academic navigation tab switch to trigger lazy chart renderers
const _wsBaseNavigateTab = wsNavigateTab;
wsNavigateTab = function(tabId, closeDrawerAndScroll) {
  _wsBaseNavigateTab(tabId, closeDrawerAndScroll);
  if (tabId === "tab-compare") renderComparator();
  if (tabId === "tab-overlap") renderOverlapTab();
  if (tabId === "tab-atlas") renderAtlasTab();
  if (tabId === "tab-soft") renderSoftTab();
};
function switchTab(id, _btn) {
  const fullId = id.startsWith("tab-") ? id : ("tab-" + id);
  wsNavigateTab(fullId, false);
}

function initHeader() {
  const m = DATA.meta;
  document.getElementById("headerMeta").innerHTML = `
    <div>Model: <b>${m.model_id}</b></div>
    <div>Device: <b>${m.device} (${m.dtype})</b></div>
    <div>Probes: <b>${m.num_factorial_probes} (3×4) + ${m.num_contrast_probes} (6-Dom Sum)</b></div>
    <div>Neurons: <b>${m.total_mlp_neurons.toLocaleString()} MLP · ${m.total_attention_heads} Heads</b></div>
  `;
}

// ==================== TAB 1: X-RAY ====================
function populateSelectors() {
  const xraySel = document.getElementById("xraySelect");
  const cmpA = document.getElementById("cmpSelectA");
  const cmpB = document.getElementById("cmpSelectB");
  DATA.showcases.forEach((s, idx) => {
    const label = `[${s.domain.toUpperCase()} · ${s.task.replace(/_/g, " ")}] ${s.title}`;
    [xraySel, cmpA, cmpB].forEach(sel => {
      const opt = document.createElement("option");
      opt.value = idx;
      opt.textContent = label;
      sel.appendChild(opt);
    });
  });
  // Default Comparator: Healthcare Summary vs Shakespeare Summary
  const idxHc = DATA.showcases.findIndex(s => s.domain === "healthcare" && s.task === "T1_summarization");
  const idxSh = DATA.showcases.findIndex(s => s.domain === "shakespeare");
  cmpA.value = idxHc >= 0 ? idxHc : 0;
  cmpB.value = idxSh >= 0 ? idxSh : Math.min(1, DATA.showcases.length - 1);
}

function selectLayer(l) {
  currentLayer = Math.max(0, Math.min(27, l));
  document.getElementById("layerSlider").value = currentLayer;
  document.getElementById("layerLabel").textContent = "Layer " + currentLayer;
  renderXrayLayerDetail();
  drawRaster();
}

function renderXray() {
  const s = DATA.showcases[+document.getElementById("xraySelect").value];
  const dsLabel = s.dataset_label || s.source_dataset || "Factorial Probe Suite";
  const rowId = s.source_row_id || s.id;
  document.getElementById("xrayProvBar").innerHTML = `
    <div><strong>Example ID:</strong> <code>${s.id}</code> &middot; <strong>Domain:</strong> ${s.domain.toUpperCase()} &middot; <strong>Task:</strong> ${s.task.replace(/_/g, " ")}</div>
    <div style="display:flex;flex-wrap:wrap;gap:6px;">
      <span class="prov-chip">Dataset: ${dsLabel}</span>
      <span class="prov-chip neutral">Source Row: <code>${rowId}</code></span>
    </div>
  `;
  document.getElementById("xrayPrompt").textContent = s.prompt;
  document.getElementById("xrayReference").textContent = s.expected_answer || "(No canonical gold string for open-ended contrast probe)";
  document.getElementById("xrayAnswer").textContent = s.answer;

  const bar = document.getElementById("xrayEnergyBar");
  const leg = document.getElementById("xrayEnergyLegend");
  bar.innerHTML = "";
  leg.innerHTML = "";
  ["healthcare_exclusive", "python_exclusive", "sql_exclusive", "shared_task_skill", "general"].forEach(cls => {
    const pct = s.class_energy_pct[cls] || 0;
    if (pct > 0) {
      const seg = document.createElement("div");
      seg.style.width = pct + "%";
      seg.style.background = CLASS_COLORS[cls];
      seg.title = `${CLASS_LABELS[cls]}: ${pct}%`;
      bar.appendChild(seg);
    }
    leg.innerHTML += `<span><i class="dot" style="background:${CLASS_COLORS[cls]}"></i>${CLASS_LABELS[cls]}: <b>${pct}%</b></span>`;
  });
  drawRaster();
  renderXrayLayerDetail();
}

function drawRaster() {
  const s = DATA.showcases[+document.getElementById("xraySelect").value];
  const canvas = document.getElementById("rasterCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#070b14";
  ctx.fillRect(0, 0, W, H);

  const leftPad = 42, topPad = 8, rightPad = 8, botPad = 14;
  const plotW = W - leftPad - rightPad;
  const plotH = H - topPad - botPad;
  const numLayers = s.layers.length;
  const bins = s.layers[0].bin_max_z.length;
  const cellW = plotW / bins;
  const cellH = plotH / numLayers;

  ctx.font = "10px monospace";
  s.layers.forEach((layerObj, l) => {
    const y = topPad + l * cellH;
    ctx.fillStyle = l === currentLayer ? "#38bdf8" : "#64748b";
    ctx.fillText("L" + String(l).padStart(2, "0"), 8, y + cellH * 0.78);

    for (let b = 0; b < bins; b++) {
      const z = layerObj.bin_max_z[b];
      const clsId = layerObj.bin_dom_class[b];
      const clsName = CLASS_IDS[clsId] || "general";
      const intensity = Math.max(0.06, Math.min(1.0, (z - 0.5) / 4.5));
      ctx.fillStyle = hexToRgba(CLASS_COLORS[clsName], intensity);
      ctx.fillRect(leftPad + b * cellW, y + 0.5, Math.ceil(cellW), Math.max(1, cellH - 1));
    }
    if (l === currentLayer) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(leftPad - 1, y, plotW + 2, cellH);
    }
  });
}

function hexToRgba(hex, alpha) {
  const v = parseInt(hex.slice(1), 16);
  const r = (v >> 16) & 255, g = (v >> 8) & 255, b = v & 255;
  return `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
}

document.getElementById("rasterCanvas").addEventListener("click", (e) => {
  const rect = e.target.getBoundingClientRect();
  const relY = (e.clientY - rect.top) / rect.height;
  const clickedLayer = Math.floor(relY * 28);
  selectLayer(clickedLayer);
});

function renderXrayLayerDetail() {
  const s = DATA.showcases[+document.getElementById("xraySelect").value];
  const L = s.layers[currentLayer];
  document.getElementById("matrixTitle").textContent = `Layer ${currentLayer} SwiGLU Matrix Multiplication Flow`;
  document.getElementById("topNeuronsTitle").textContent =
    `Top-12 Contributing Neurons in Layer ${currentLayer} (Selective Residual Push)`;

  // Draw crisp inline SVG diagram of x -> W_gate / W_up -> SiLU*Up -> W_down -> delta_h
  const topActive = L.top_neurons.slice(0, 8);
  const stripeSvg = topActive.map(n => {
    const xPos = 152 + (n.neuron / 6144) * 140;
    const xPosDown = 360 + (n.neuron / 6144) * 140;
    const col = CLASS_COLORS[n.class] || "#38bdf8";
    return `
      <line x1="${xPos.toFixed(1)}" y1="22" x2="${xPos.toFixed(1)}" y2="86" stroke="${col}" stroke-width="2.2" opacity="0.9"/>
      <line x1="${xPos.toFixed(1)}" y1="112" x2="${xPos.toFixed(1)}" y2="176" stroke="${col}" stroke-width="2.2" opacity="0.9"/>
      <line x1="${xPosDown.toFixed(1)}" y1="68" x2="${xPosDown.toFixed(1)}" y2="132" stroke="${col}" stroke-width="2.5" opacity="0.95"/>
    `;
  }).join("");

  document.getElementById("swigluSvgContainer").innerHTML = `
    <svg viewBox="0 0 650 205" style="width:100%;height:auto;background:#070b14;border:1px solid #1e293b;border-radius:10px;">
      <!-- Input residual vector x -->
      <rect x="18" y="68" width="66" height="64" rx="7" fill="#172554" stroke="#38bdf8" stroke-width="1.5"/>
      <text x="51" y="96" fill="#e0f2fe" font-size="12" font-weight="700" text-anchor="middle">x_L${currentLayer}</text>
      <text x="51" y="114" fill="#93c5fd" font-size="10" text-anchor="middle">[2048]</text>
      <text x="51" y="148" fill="#64748b" font-size="10" text-anchor="middle">||x||=${L.x_norm}</text>

      <!-- Arrows from x to W_gate and W_up -->
      <path d="M84 90 L146 54" stroke="#38bdf8" stroke-width="1.4" fill="none"/>
      <path d="M84 110 L146 144" stroke="#38bdf8" stroke-width="1.4" fill="none"/>

      <!-- W_gate matrix -->
      <rect x="148" y="20" width="148" height="68" rx="6" fill="#111827" stroke="#475569"/>
      <text x="222" y="14" fill="#cbd5e1" font-size="10.5" font-weight="600" text-anchor="middle">W_gate [2048 × 6144]</text>

      <!-- W_up matrix -->
      <rect x="148" y="110" width="148" height="68" rx="6" fill="#111827" stroke="#475569"/>
      <text x="222" y="194" fill="#cbd5e1" font-size="10.5" font-weight="600" text-anchor="middle">W_up [2048 × 6144]</text>

      <!-- Elementwise product node -->
      <circle cx="326" cy="100" r="16" fill="#1e1b4b" stroke="#a855f7" stroke-width="1.6"/>
      <text x="326" y="105" fill="#e9d5ff" font-size="15" font-weight="700" text-anchor="middle">⊙</text>
      <path d="M296 54 L314 88" stroke="#94a3b8" stroke-width="1.3"/>
      <path d="M296 144 L314 112" stroke="#94a3b8" stroke-width="1.3"/>

      <!-- W_down matrix -->
      <rect x="356" y="66" width="148" height="68" rx="6" fill="#111827" stroke="#475569"/>
      <text x="430" y="56" fill="#cbd5e1" font-size="10.5" font-weight="600" text-anchor="middle">W_down [6144 × 2048]</text>
      <text x="430" y="150" fill="#94a3b8" font-size="10" text-anchor="middle">Active columns lit by circuit class</text>
      <path d="M342 100 L356 100" stroke="#a855f7" stroke-width="1.6"/>

      <!-- Output delta h -->
      <path d="M504 100 L542 100" stroke="#10b981" stroke-width="1.8"/>
      <rect x="544" y="68" width="88" height="64" rx="7" fill="#064e3b" stroke="#10b981" stroke-width="1.5"/>
      <text x="588" y="96" fill="#d1fae5" font-size="12" font-weight="700" text-anchor="middle">Δh_L${currentLayer}</text>
      <text x="588" y="114" fill="#6ee7b7" font-size="10" text-anchor="middle">[2048]</text>
      <text x="588" y="148" fill="#64748b" font-size="10" text-anchor="middle">max Z = ${L.max_z}</text>

      <!-- Active neuron columns -->
      ${stripeSvg}
    </svg>
  `;

  const top1 = L.top_neurons[0];
  document.getElementById("layerFormulaBox").innerHTML =
    `<b>Lead Active Neuron in Layer ${currentLayer}:</b> Neuron #${top1.neuron} ` +
    `(<span class="tag tag-${top1.class}">${CLASS_LABELS[top1.class]}</span>)<br/>` +
    `a_${top1.neuron} = SiLU(${top1.gate}) × (${top1.up}) → |a| = <b>${top1.act}</b> (Z = <b>+${top1.z_score}σ</b>)<br/>` +
    `Residual Contribution: |a_${top1.neuron}| × ||W_down[:, ${top1.neuron}]||₂ = ${top1.act} × ${top1.w_down_norm} = <b>${top1.resid_contrib}</b>`;

  const tbody = document.getElementById("topNeuronsBody");
  tbody.innerHTML = L.top_neurons.map(n => `
    <tr>
      <td><b>#${n.neuron}</b></td>
      <td>${n.gate}</td>
      <td>${n.up}</td>
      <td>${n.act}</td>
      <td>${n.w_down_norm}</td>
      <td><b>${n.resid_contrib}</b></td>
      <td style="color:#1e3a5f;font-weight:700;">+${n.z_score}σ</td>
      <td><span class="tag tag-${n.class}">${CLASS_LABELS[n.class]}</span></td>
    </tr>
  `).join("");
}

// ==================== TAB 2: COMPARATOR ====================
function applyPreset(name) {
  const find = fn => {
    const idx = DATA.showcases.findIndex(fn);
    return idx >= 0 ? idx : 0;
  };
  let a = 0, b = 1;
  if (name === "hc_vs_shakespeare") {
    a = find(s => s.domain === "healthcare" && s.task === "T1_summarization");
    b = find(s => s.domain === "shakespeare");
  } else if (name === "hc_vs_finance") {
    a = find(s => s.domain === "healthcare" && s.task === "T1_summarization");
    b = find(s => s.domain === "finance");
  } else if (name === "hc_vs_py_sum") {
    a = find(s => s.domain === "healthcare" && s.task === "T1_summarization");
    b = find(s => s.domain === "python" && s.task === "T1_summarization");
  } else if (name === "hc_sum_vs_ext") {
    a = find(s => s.domain === "healthcare" && s.task === "T1_summarization");
    b = find(s => s.domain === "healthcare" && s.task === "T2_extraction");
  } else if (name === "hc_vs_py_gen") {
    a = find(s => s.domain === "healthcare" && s.task === "T1_summarization");
    b = find(s => s.domain === "python" && s.task === "T4_generation");
  }
  document.getElementById("cmpSelectA").value = a;
  document.getElementById("cmpSelectB").value = b;
  renderComparator();
}

function renderComparator() {
  const sA = DATA.showcases[+document.getElementById("cmpSelectA").value];
  const sB = DATA.showcases[+document.getElementById("cmpSelectB").value];

  let totalShared = 0, totalPerPrompt = 0;
  const layerOverlapPct = [];
  const layerNums = [];
  for (let l = 0; l < sA.selective_signature.length; l++) {
    const setA = new Set(sA.selective_signature[l]);
    const listB = sB.selective_signature[l];
    let shared = 0;
    listB.forEach(n => { if (setA.has(n)) shared++; });
    totalShared += shared;
    totalPerPrompt += setA.size;
    layerNums.push("L" + l);
    layerOverlapPct.push(+((shared / setA.size) * 100).toFixed(2));
  }
  const overlapPct = ((totalShared / totalPerPrompt) * 100).toFixed(2);
  const jaccardPct = ((totalShared / (2 * totalPerPrompt - totalShared)) * 100).toFixed(2);
  const relation = (sA.domain === sB.domain && sA.task === sB.task)
    ? "Identical Prompt"
    : (sA.domain === sB.domain ? "Same Domain · Diff Task" : (sA.task === sB.task ? "Same Task · Diff Domain" : "Diff Domain · Diff Task"));

  document.getElementById("cmpKpis").innerHTML = `
    <div class="kpi"><div class="label">Comparison Type</div><div class="val" style="font-size:18px;color:#1e3a5f;">${relation}</div><div class="hint">${sA.domain} vs. ${sB.domain}</div></div>
    <div class="kpi"><div class="label">Selective Neuron Overlap</div><div class="val" style="color:#6b4c7a;">${overlapPct}%</div><div class="hint">${totalShared.toLocaleString()} / ${totalPerPrompt.toLocaleString()} shared</div></div>
    <div class="kpi"><div class="label">Jaccard Similarity</div><div class="val" style="color:#1b5e3c;">${jaccardPct}%</div><div class="hint">|A ∩ B| / |A ∪ B|</div></div>
    <div class="kpi"><div class="label">Peak Overlap Layer</div><div class="val" style="color:#b47b2b;">L${layerOverlapPct.indexOf(Math.max(...layerOverlapPct))} (${Math.max(...layerOverlapPct)}%)</div><div class="hint">Deepest shared circuit</div></div>
  `;

  const unique = totalPerPrompt - totalShared;
  const unionTot = 2 * totalPerPrompt - totalShared;
  const wA = ((unique / unionTot) * 100).toFixed(1);
  const wS = ((totalShared / unionTot) * 100).toFixed(1);
  document.getElementById("cmpVennBar").innerHTML = `
    <div class="venn-a" style="width:${wA}%">Unique A (${unique})</div>
    <div class="venn-shared" style="width:${wS}%">Shared (${totalShared})</div>
    <div class="venn-b" style="width:${wA}%">Unique B (${unique})</div>
  `;

  Plotly.newPlot("cmpLayerPlot", [{
    x: layerNums, y: layerOverlapPct, type: "scatter", mode: "lines+markers",
    fill: "tozeroy", line: { color: "#6b4c7a", width: 2.5 }, fillcolor: "rgba(107,76,122,0.14)",
    name: "Selective Overlap %"
  }], {
    ...PLOT_LAYOUT_BASE,
    yaxis: { title: "Top-120 Selective Overlap (%)", gridcolor: "#e5e7eb", linecolor: "#374151", rangemode: "tozero" },
    xaxis: { title: "Transformer Layer (0 → 27)", gridcolor: "#e5e7eb", linecolor: "#374151" },
  }, { responsive: true });

  const renderCmpProv = (s) => `
    <div><code>${s.id}</code></div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;">
      <span class="prov-chip">Dataset: ${s.dataset_label || s.source_dataset || "Probe Suite"}</span>
      <span class="prov-chip neutral">Row: <code>${s.source_row_id || s.id}</code></span>
    </div>
  `;
  document.getElementById("cmpTitleA").textContent = `A: [${sA.domain.toUpperCase()} · ${sA.task}] ${sA.title}`;
  document.getElementById("cmpProvA").innerHTML = renderCmpProv(sA);
  document.getElementById("cmpPromptA").textContent = sA.prompt;
  document.getElementById("cmpRefA").textContent = sA.expected_answer || "(Open-ended contrast probe)";
  document.getElementById("cmpAnswerA").textContent = sA.answer;
  document.getElementById("cmpTitleB").textContent = `B: [${sB.domain.toUpperCase()} · ${sB.task}] ${sB.title}`;
  document.getElementById("cmpProvB").innerHTML = renderCmpProv(sB);
  document.getElementById("cmpPromptB").textContent = sB.prompt;
  document.getElementById("cmpRefB").textContent = sB.expected_answer || "(Open-ended contrast probe)";
  document.getElementById("cmpAnswerB").textContent = sB.answer;
}

// ==================== TAB 3: OVERLAP MATRICES ====================
function renderOverlapTab() {
  const win = document.getElementById("ovWindow").value;
  const mode = document.getElementById("ovMode").value;
  const topk = document.getElementById("ovTopk").value;

  const ov12 = DATA.overlap_12x12[win];
  const block12 = ov12.topk[topk][mode];
  const sum = block12.summary;

  const ov6 = DATA.overlap_6domain_sum[win];
  const block6 = ov6.topk[topk][mode];

  document.getElementById("ovKpis").innerHTML = `
    <div class="kpi"><div class="label">Same Domain · Diff Task</div><div class="val" style="color:#1b5e3c;">${sum.same_domain_diff_task}%</div><div class="hint">Avg overlap within HC / Py / SQL</div></div>
    <div class="kpi"><div class="label">Same Task · Diff Domain</div><div class="val" style="color:#6b4c7a;">${sum.same_task_diff_domain}%</div><div class="hint">Avg cross-domain skill sharing (3 doms)</div></div>
    <div class="kpi"><div class="label">Diff Domain · Diff Task</div><div class="val" style="color:#4b5563;">${sum.diff_domain_diff_task}%</div><div class="hint">Off-diagonal control baseline</div></div>
    <div class="kpi"><div class="label">6-Domain Summary Overlap</div><div class="val" style="color:#1e3a5f;">${block6.mean_cross_domain_overlap_pct}%</div><div class="hint">HC · Py · SQL · Fin · Retail · Shak.</div></div>
  `;

  const short12 = ov12.cells.map(c => c.replace("healthcare__", "HC·").replace("python__", "PY·").replace("sql__", "SQL·")
    .replace("T1_summarization", "Sum").replace("T2_extraction", "Ext").replace("T3_qa_inference", "QA").replace("T4_generation", "Gen"));

  // Mask trivial 100% diagonal and auto-scale strictly to off-diagonal range for maximum contrast
  function maskDiagAndScale(mat) {
    const offVals = [];
    const n = mat.length;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i !== j) offVals.push(mat[i][j]);
      }
    }
    offVals.sort((a, b) => a - b);
    const zmin = offVals.length ? offVals[0] : 0;
    // Use 96th percentile (or max if tiny matrix) so one outlier doesn't crush mid-range differences
    const p96 = offVals.length ? offVals[Math.min(offVals.length - 1, Math.floor(offVals.length * 0.96))] : 100;
    const zmax = Math.max(zmin + 1.0, p96);
    const z = mat.map((row, i) => row.map((v, j) => (i === j ? null : v)));
    const text = mat.map((row, i) => row.map((v, j) => (i === j ? "—" : v.toFixed(1) + "%")));
    return { z, text, zmin, zmax };
  }

  // Academic paper-friendly perceptual off-diagonal colorscales (high low/mid contrast on white)
  const OFF_DIAG_SCALE_12 = [
    [0.00, "#f8fafc"],
    [0.12, "#dbeafe"],
    [0.28, "#93c5fd"],
    [0.48, "#2dd4bf"],
    [0.70, "#1b7a56"],
    [0.88, "#1e3a5f"],
    [1.00, "#111827"],
  ];
  const OFF_DIAG_SCALE_6 = [
    [0.00, "#fafaf8"],
    [0.18, "#ede9fe"],
    [0.40, "#c4b5fd"],
    [0.62, "#8b5cf6"],
    [0.82, "#6b4c7a"],
    [1.00, "#3b1f47"],
  ];

  const m12 = maskDiagAndScale(block12.overlap_pct);
  Plotly.newPlot("heatmap12", [{
    z: m12.z, x: short12, y: short12, type: "heatmap",
    colorscale: OFF_DIAG_SCALE_12, zmin: m12.zmin, zmax: m12.zmax,
    xgap: 1.5, ygap: 1.5,
    text: m12.text, texttemplate: "%{text}", textfont: { size: 9.5, color: "#111827" },
    colorbar: { title: "Off-Diag %", ticksuffix: "%" },
    hovertemplate: "%{y} ↔ %{x}<br>Overlap: <b>%{text}</b><extra></extra>"
  }], {
    ...PLOT_LAYOUT_BASE, plot_bgcolor: "#f3f4f6", margin: { l: 80, r: 20, t: 20, b: 85 },
    yaxis: { autorange: "reversed" }, xaxis: { tickangle: -35 }
  }, { responsive: true });

  const dom6Labels = ov6.domains.map(d => ({
    healthcare: "Healthcare", python: "Python", sql: "SQL",
    finance: "Finance", retail_ops: "Retail Ops", shakespeare: "Shakespeare"
  }[d] || d));

  const m6 = maskDiagAndScale(block6.overlap_pct);
  Plotly.newPlot("heatmap6", [{
    z: m6.z, x: dom6Labels, y: dom6Labels, type: "heatmap",
    colorscale: OFF_DIAG_SCALE_6, zmin: m6.zmin, zmax: m6.zmax,
    xgap: 2, ygap: 2,
    text: m6.text, texttemplate: "%{text}", textfont: { size: 11, color: "#111827" },
    colorbar: { title: "Off-Diag %", ticksuffix: "%" },
    hovertemplate: "%{y} ↔ %{x}<br>Overlap: <b>%{text}</b><extra></extra>"
  }], {
    ...PLOT_LAYOUT_BASE, plot_bgcolor: "#f3f4f6", margin: { l: 95, r: 20, t: 20, b: 85 },
    yaxis: { autorange: "reversed" }, xaxis: { tickangle: -25 }
  }, { responsive: true });

  const tasks = Object.keys(sum.by_task_cross_domain);
  Plotly.newPlot("barByTask", [{
    x: tasks.map(t => t.replace(/_/g, " ")),
    y: tasks.map(t => sum.by_task_cross_domain[t]),
    type: "bar", marker: { color: "#6b4c7a" },
    text: tasks.map(t => sum.by_task_cross_domain[t] + "%"), textposition: "outside"
  }], {
    ...PLOT_LAYOUT_BASE,
    yaxis: { title: "Cross-Domain Overlap (%)", gridcolor: "#e5e7eb", range: [0, Math.min(100, Math.max(...Object.values(sum.by_task_cross_domain)) * 1.25 + 5)] },
  }, { responsive: true });

  const doms = Object.keys(sum.by_domain_cross_task);
  Plotly.newPlot("barByDomain", [{
    x: doms.map(d => d.toUpperCase()),
    y: doms.map(d => sum.by_domain_cross_task[d]),
    type: "bar", marker: { color: ["#1b5e3c", "#991b1b", "#b47b2b"] },
    text: doms.map(d => sum.by_domain_cross_task[d] + "%"), textposition: "outside"
  }], {
    ...PLOT_LAYOUT_BASE,
    yaxis: { title: "Cross-Task Overlap (%)", gridcolor: "#e5e7eb", range: [0, Math.min(100, Math.max(...Object.values(sum.by_domain_cross_task)) * 1.25 + 5)] },
  }, { responsive: true });
}

// ==================== TAB 4: ATLAS ====================
function renderAtlasTab() {
  const anova = DATA.anova_mlp;
  const c = anova.class_counts;
  const p = anova.class_pct;

  document.getElementById("atlasKpis").innerHTML = `
    <div class="kpi"><div class="label">Python-Exclusive Neurons</div><div class="val" style="color:#991b1b;">${c.python_exclusive.toLocaleString()}</div><div class="hint">${p.python_exclusive}% of 172,032 MLP neurons</div></div>
    <div class="kpi"><div class="label">Healthcare-Exclusive Neurons</div><div class="val" style="color:#1b5e3c;">${c.healthcare_exclusive.toLocaleString()}</div><div class="hint">${p.healthcare_exclusive}% protected medical circuit</div></div>
    <div class="kpi"><div class="label">SQL-Exclusive Neurons</div><div class="val" style="color:#b47b2b;">${c.sql_exclusive.toLocaleString()}</div><div class="hint">${p.sql_exclusive}% SQL-specific circuit</div></div>
    <div class="kpi"><div class="label">Shared Task/Skill Neurons</div><div class="val" style="color:#6b4c7a;">${c.shared_task_skill.toLocaleString()}</div><div class="hint">${p.shared_task_skill}% cross-domain skill circuit</div></div>
  `;

  const curvesContent = DATA.overlap_12x12.content_mean.topk.top_5pct.relative.layer_curves;
  const curvesDec = DATA.overlap_12x12.decision_last3.topk.top_5pct.relative.layer_curves;
  const layers = curvesContent.map(r => r.layer);

  Plotly.newPlot("depthOverlapPlot", [
    { x: layers, y: curvesContent.map(r => r.same_domain_diff_task), name: "Same Domain (Content)", line: { color: "#1b5e3c", width: 2.5 } },
    { x: layers, y: curvesContent.map(r => r.same_task_diff_domain), name: "Same Task (Content)", line: { color: "#6b4c7a", width: 2.5 } },
    { x: layers, y: curvesDec.map(r => r.same_task_diff_domain), name: "Same Task (Decision Last-3)", line: { color: "#1e3a5f", width: 2.5, dash: "dot" } },
    { x: layers, y: curvesContent.map(r => r.diff_domain_diff_task), name: "Control (Diff Both)", line: { color: "#6b7280", width: 1.5, dash: "dash" } },
  ], {
    ...PLOT_LAYOUT_BASE,
    xaxis: { title: "Layer (0 → 27)", gridcolor: "#e5e7eb" },
    yaxis: { title: "Top-5% Selective Overlap (%)", gridcolor: "#e5e7eb" },
    legend: { orientation: "h", y: -0.22 }
  }, { responsive: true });

  const lp = DATA.linear_probes;
  Plotly.newPlot("linearProbePlot", [
    { x: lp.map(r => r.layer), y: lp.map(r => r.domain_probe_acc_pct), name: "Domain 3-Way Accuracy (%)", line: { color: "#1b5e3c", width: 2.8 } },
    { x: lp.map(r => r.layer), y: lp.map(r => r.task_probe_acc_pct), name: "Task 4-Way Accuracy (%)", line: { color: "#6b4c7a", width: 2.8 } },
  ], {
    ...PLOT_LAYOUT_BASE,
    xaxis: { title: "Layer (0 → 27)", gridcolor: "#e5e7eb" },
    yaxis: { title: "5-Fold CV Accuracy (%)", gridcolor: "#e5e7eb", range: [20, 102] },
    legend: { orientation: "h", y: -0.22 }
  }, { responsive: true });

  // ANOVA scatter by class
  const byCls = {};
  anova.scatter_sample.forEach(pt => {
    if (!byCls[pt.class]) byCls[pt.class] = { x: [], y: [], text: [] };
    byCls[pt.class].x.push(pt.eta2_domain);
    byCls[pt.class].y.push(pt.eta2_task);
    byCls[pt.class].text.push(`L${pt.layer} · N#${pt.neuron}<br>η²_dom=${pt.eta2_domain}, η²_task=${pt.eta2_task}<br>Cohen d(Py-HC)=${pt.cohen_d_py_hc}`);
  });
  const scatterTraces = ["general", "healthcare_exclusive", "python_exclusive", "sql_exclusive", "shared_task_skill"]
    .filter(k => byCls[k])
    .map(k => ({
      x: byCls[k].x, y: byCls[k].y, text: byCls[k].text, hoverinfo: "text",
      mode: "markers", type: "scattergl", name: CLASS_LABELS[k],
      marker: { color: CLASS_COLORS[k], size: k === "general" ? 4 : 5.5, opacity: k === "general" ? 0.35 : 0.8 }
    }));
  Plotly.newPlot("anovaScatterPlot", scatterTraces, {
    ...PLOT_LAYOUT_BASE,
    xaxis: { title: "Domain Variance Explained (η²_domain)", gridcolor: "#e5e7eb" },
    yaxis: { title: "Task Variance Explained (η²_task)", gridcolor: "#e5e7eb" },
    legend: { orientation: "h", y: -0.22 }
  }, { responsive: true });

  // Stacked per-layer counts
  const pl = anova.per_layer;
  Plotly.newPlot("layerClassBarPlot", [
    { x: pl.map(r => r.layer), y: pl.map(r => r.count_python_exclusive), name: "Python-Exclusive", type: "bar", marker: { color: "#991b1b" } },
    { x: pl.map(r => r.layer), y: pl.map(r => r.count_healthcare_exclusive), name: "Healthcare-Exclusive", type: "bar", marker: { color: "#1b5e3c" } },
    { x: pl.map(r => r.layer), y: pl.map(r => r.count_sql_exclusive), name: "SQL-Exclusive", type: "bar", marker: { color: "#b47b2b" } },
    { x: pl.map(r => r.layer), y: pl.map(r => r.count_shared_task_skill), name: "Shared Task/Skill", type: "bar", marker: { color: "#6b4c7a" } },
  ], {
    ...PLOT_LAYOUT_BASE, barmode: "stack",
    xaxis: { title: "Layer (0 → 27)", gridcolor: "#e5e7eb" },
    yaxis: { title: "Selective Neuron Count", gridcolor: "#e5e7eb" },
    legend: { orientation: "h", y: -0.22 }
  }, { responsive: true });

  renderAttnHeatmap();
}

function renderAttnHeatmap() {
  const metric = document.getElementById("attnMetric").value;
  const attn = DATA.anova_attn;
  const z = attn[metric];
  const isSigned = metric === "cohen_d_py_vs_hc";
  Plotly.newPlot("attnHeatmapPlot", [{
    z: z,
    x: Array.from({ length: attn.num_heads }, (_, i) => "H" + i),
    y: Array.from({ length: attn.num_layers }, (_, i) => "L" + i),
    type: "heatmap",
    colorscale: isSigned ? [[0, "#1b5e3c"], [0.5, "#f8fafc"], [1, "#991b1b"]] : "YlGnBu",
    zmid: isSigned ? 0 : undefined,
  }], {
    ...PLOT_LAYOUT_BASE, margin: { l: 55, r: 20, t: 18, b: 45 },
    yaxis: { autorange: "reversed", title: "Layer" },
    xaxis: { title: "Attention Head (0 → 15)" },
  }, { responsive: true });
}

// ==================== TAB 5: SOFT NEURON & BUCKET ATLAS ====================
let softCurrentLayer = 17;
let softBucketFilter = null;
let decodedGridBytes = null; // Uint8Array(28 * 6144 * 10)
let currentSlotToNeuron = new Int32Array(6144); // maps visual grid cell [0..6143] -> neuron_id
let currentNeuronToSlot = new Int32Array(6144); // maps neuron_id -> visual grid cell
let pinnedNeuronId = null;

const BUCKET_PALETTE = [
  [16, 185, 129], [244, 63, 94], [245, 158, 11], [56, 189, 248],
  [168, 85, 247], [236, 72, 153], [34, 197, 94], [249, 115, 22],
  [99, 102, 241], [20, 184, 166], [234, 179, 8], [148, 163, 184],
];

function ensureDecodedGrid() {
  if (decodedGridBytes || !DATA.soft_atlas || !DATA.soft_atlas.neuron_grid_b64) return;
  const bin = atob(DATA.soft_atlas.neuron_grid_b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  decodedGridBytes = arr;
}

function getNeuronRecord(layer, neuronId) {
  const off = (layer * 6144 + neuronId) * 10;
  const b = decodedGridBytes;
  return {
    layer, neuron: neuronId,
    p_hc: b[off], p_py: b[off + 1], p_sql: b[off + 2],
    p_sum: b[off + 3], p_ext: b[off + 4], p_qa: b[off + 5], p_gen: b[off + 6],
    dp: b[off + 7], tp: b[off + 8], bucket: b[off + 9],
  };
}

function colorForNeuron(rec, mode) {
  if (mode === "domain") {
    // Weighted RGB blend of Healthcare (green), Python (rose), SQL (amber), scaled by domain purity
    const f = 0.22 + 0.78 * (rec.dp / 100);
    const r = Math.round(((rec.p_hc * 16 + rec.p_py * 244 + rec.p_sql * 245) / 100) * f + 15 * (1 - f));
    const g = Math.round(((rec.p_hc * 185 + rec.p_py * 63 + rec.p_sql * 158) / 100) * f + 23 * (1 - f));
    const bl = Math.round(((rec.p_hc * 129 + rec.p_py * 94 + rec.p_sql * 11) / 100) * f + 42 * (1 - f));
    return [r, g, bl];
  }
  if (mode === "task") {
    // Sum=Cyan(56,189,248), Ext=Purple(168,85,247), QA=Green(34,197,94), Gen=Orange(249,115,22)
    const f = 0.20 + 0.80 * (rec.tp / 100);
    const r = Math.round(((rec.p_sum * 56 + rec.p_ext * 168 + rec.p_qa * 34 + rec.p_gen * 249) / 100) * f + 15 * (1 - f));
    const g = Math.round(((rec.p_sum * 189 + rec.p_ext * 85 + rec.p_qa * 197 + rec.p_gen * 115) / 100) * f + 23 * (1 - f));
    const bl = Math.round(((rec.p_sum * 248 + rec.p_ext * 247 + rec.p_qa * 94 + rec.p_gen * 22) / 100) * f + 42 * (1 - f));
    return [r, g, bl];
  }
  if (mode === "bucket") {
    const base = BUCKET_PALETTE[rec.bucket % BUCKET_PALETTE.length];
    const f = 0.40 + 0.60 * (Math.max(rec.dp, rec.tp) / 100);
    return [Math.round(base[0] * f), Math.round(base[1] * f), Math.round(base[2] * f)];
  }
  // dominance: Teal (Domain-heavy) vs Violet (Task-heavy) vs Slate (General)
  const domStrength = rec.dp / 100;
  const taskStrength = rec.tp / 100;
  if (domStrength > taskStrength + 0.08) {
    return [Math.round(16 + 20 * domStrength), Math.round(90 + 145 * domStrength), Math.round(110 + 90 * domStrength)];
  }
  if (taskStrength > domStrength + 0.08) {
    return [Math.round(100 + 100 * taskStrength), Math.round(45 + 45 * taskStrength), Math.round(150 + 100 * taskStrength)];
  }
  const m = Math.max(domStrength, taskStrength);
  return [Math.round(40 + 130 * m), Math.round(52 + 120 * m), Math.round(75 + 90 * m)];
}

function drawNeuronGrid() {
  ensureDecodedGrid();
  if (!decodedGridBytes) return;
  const mode = document.getElementById("gridColorMode").value;
  const layout = document.getElementById("gridLayoutMode").value;
  const canvas = document.getElementById("neuronGridCanvas");
  const ctx = canvas.getContext("2d");

  // Update legend for current color mode
  const leg = document.getElementById("gridLegend");
  if (mode === "domain") {
    leg.innerHTML = `
      <span><i class="dot" style="background:#10b981"></i>Healthcare Specialist</span>
      <span><i class="dot" style="background:#f43f5e"></i>Python Specialist</span>
      <span><i class="dot" style="background:#f59e0b"></i>SQL Specialist</span>
      <span><i class="dot" style="background:#1e293b"></i>Low-Purity / General (Dim)</span>`;
  } else if (mode === "task") {
    leg.innerHTML = `
      <span><i class="dot" style="background:#38bdf8"></i>Summarization</span>
      <span><i class="dot" style="background:#a855f7"></i>Extraction</span>
      <span><i class="dot" style="background:#22c55e"></i>QA / Inference</span>
      <span><i class="dot" style="background:#f97316"></i>Generation</span>`;
  } else if (mode === "bucket") {
    const info = DATA.soft_atlas.layers[softCurrentLayer];
    leg.innerHTML = info.buckets.slice(0, 6).map(b => {
      const c = BUCKET_PALETTE[b.bucket_id % 12];
      return `<span><i class="dot" style="background:rgb(${c[0]},${c[1]},${c[2]})"></i>B${String(b.bucket_id).padStart(2,"0")}: ${b.label}</span>`;
    }).join("");
  } else {
    leg.innerHTML = `
      <span><i class="dot" style="background:#14b8a6"></i>Domain-Dominated Neuron</span>
      <span><i class="dot" style="background:#a855f7"></i>Task-Dominated Neuron</span>
      <span><i class="dot" style="background:#64748b"></i>Balanced / Mixed</span>`;
  }

  // Build visual slot ordering (96 cols x 64 rows = 6,144 neurons)
  const indices = Array.from({ length: 6144 }, (_, i) => i);
  if (layout === "bucket_sorted") {
    // Group by bucket order in layers[L].buckets (sorted by purity), then by purity within bucket
    const bucketRank = {};
    DATA.soft_atlas.layers[softCurrentLayer].buckets.forEach((b, r) => { bucketRank[b.bucket_id] = r; });
    const baseOff = softCurrentLayer * 6144 * 10;
    indices.sort((a, b) => {
      const ba = bucketRank[decodedGridBytes[baseOff + a * 10 + 9]] ?? 99;
      const bb = bucketRank[decodedGridBytes[baseOff + b * 10 + 9]] ?? 99;
      if (ba !== bb) return ba - bb;
      const pa = Math.max(decodedGridBytes[baseOff + a * 10 + 7], decodedGridBytes[baseOff + a * 10 + 8]);
      const pb = Math.max(decodedGridBytes[baseOff + b * 10 + 7], decodedGridBytes[baseOff + b * 10 + 8]);
      return pb - pa;
    });
  }
  for (let slot = 0; slot < 6144; slot++) {
    const nid = indices[slot];
    currentSlotToNeuron[slot] = nid;
    currentNeuronToSlot[nid] = slot;
  }

  const cols = 96, rows = 64, tileW = 8, tileH = 8;
  const img = ctx.createImageData(cols * tileW, rows * tileH);
  const px = img.data;
  for (let slot = 0; slot < 6144; slot++) {
    const nid = currentSlotToNeuron[slot];
    const rec = getNeuronRecord(softCurrentLayer, nid);
    let [r, g, bl] = colorForNeuron(rec, mode);
    // Dim non-matching buckets if user clicked a bucket filter
    if (softBucketFilter !== null && rec.bucket !== softBucketFilter) {
      r = Math.round(r * 0.16); g = Math.round(g * 0.16); bl = Math.round(bl * 0.16);
    }
    const gx = (slot % cols) * tileW;
    const gy = Math.floor(slot / cols) * tileH;
    for (let dy = 0; dy < tileH - 1; dy++) {
      const rowStart = ((gy + dy) * cols * tileW + gx) * 4;
      for (let dx = 0; dx < tileW - 1; dx++) {
        const p = rowStart + dx * 4;
        px[p] = r; px[p + 1] = g; px[p + 2] = bl; px[p + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);

  // Highlight pinned neuron with crisp white crosshair box
  if (pinnedNeuronId !== null) {
    const slot = currentNeuronToSlot[pinnedNeuronId];
    const gx = (slot % cols) * tileW;
    const gy = Math.floor(slot / cols) * tileH;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.strokeRect(gx - 1, gy - 1, tileW + 1, tileH + 1);
  }
}

function renderNeuronInspector(rec, isPinned) {
  const bucketObj = DATA.soft_atlas.layers[rec.layer].buckets.find(b => b.bucket_id === rec.bucket);
  const bLabel = bucketObj ? bucketObj.label : `Bucket B${rec.bucket}`;
  const domCols = ["#10b981", "#f43f5e", "#f59e0b"];
  const taskCols = ["#38bdf8", "#a855f7", "#22c55e", "#f97316"];
  document.getElementById("inspectorBody").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <span style="font-size:17px;font-weight:700;color:#111827;font-family:Georgia,serif;">Layer ${rec.layer} · Neuron #${rec.neuron}</span>
      <span class="badge">${isPinned ? "PINNED" : "LIVE HOVER"}</span>
    </div>
    <div style="margin-bottom:10px;color:#374151;">
      <b>Within-Layer Bucket:</b> L${rec.layer}-B${String(rec.bucket).padStart(2,"0")} — <span style="color:#1e3a5f;font-weight:600;">${bLabel}</span><br/>
      <span style="font-size:11.5px;color:var(--muted);">Owns 6,144 weights (W_gate[${rec.neuron}], W_up[${rec.neuron}], W_down[:,${rec.neuron}])</span>
    </div>
    <div style="margin-bottom:10px;">
      <div style="font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:3px;">Domain Soft Classification (Purity ${(rec.dp/100).toFixed(2)})</div>
      <div style="font-size:12.5px;color:#111827;">Healthcare: <b style="color:#166534;">${rec.p_hc}%</b> · Python: <b style="color:#991b1b;">${rec.p_py}%</b> · SQL: <b style="color:#92400e;">${rec.p_sql}%</b></div>
      ${miniBar([rec.p_hc, rec.p_py, rec.p_sql], domCols)}
    </div>
    <div style="margin-bottom:10px;">
      <div style="font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:3px;">Task Soft Classification — Decision Boundary (Purity ${(rec.tp/100).toFixed(2)})</div>
      <div style="font-size:12.5px;color:#111827;">Sum: <b style="color:#1e3a5f;">${rec.p_sum}%</b> · Ext: <b style="color:#6b4c7a;">${rec.p_ext}%</b> · QA: <b style="color:#166534;">${rec.p_qa}%</b> · Gen: <b style="color:#b47b2b;">${rec.p_gen}%</b></div>
      ${miniBar([rec.p_sum, rec.p_ext, rec.p_qa, rec.p_gen], taskCols)}
    </div>
    <div style="font-size:11.5px;color:var(--muted);border-top:1px solid #e5e7eb;padding-top:8px;">
      CLI Lookup:<br/><code>uv run python experiments/exp01_activation_probing/inspect_neuron.py --layer ${rec.layer} --neuron ${rec.neuron}</code>
    </div>
  `;
}

function pinNeuronByInput() {
  ensureDecodedGrid();
  const val = parseInt(document.getElementById("gridFindNeuron").value, 10);
  if (isNaN(val) || val < 0 || val > 6143) {
    pinnedNeuronId = null;
    drawNeuronGrid();
    return;
  }
  pinnedNeuronId = val;
  drawNeuronGrid();
  renderNeuronInspector(getNeuronRecord(softCurrentLayer, val), true);
}

(function bindNeuronCanvasEvents() {
  const canvas = document.getElementById("neuronGridCanvas");
  if (!canvas) return;
  const pickSlot = (e) => {
    ensureDecodedGrid();
    if (!decodedGridBytes) return null;
    const rect = canvas.getBoundingClientRect();
    const col = Math.max(0, Math.min(95, Math.floor(((e.clientX - rect.left) / rect.width) * 96)));
    const row = Math.max(0, Math.min(63, Math.floor(((e.clientY - rect.top) / rect.height) * 64)));
    return currentSlotToNeuron[row * 96 + col];
  };
  canvas.addEventListener("mousemove", (e) => {
    const nid = pickSlot(e);
    if (nid !== null) renderNeuronInspector(getNeuronRecord(softCurrentLayer, nid), nid === pinnedNeuronId);
  });
  canvas.addEventListener("click", (e) => {
    const nid = pickSlot(e);
    if (nid !== null) {
      pinnedNeuronId = (pinnedNeuronId === nid) ? null : nid;
      drawNeuronGrid();
      renderNeuronInspector(getNeuronRecord(softCurrentLayer, nid), pinnedNeuronId === nid);
    }
  });
})();

function miniBar(vals, colors) {
  const segs = vals.map((v, i) => `<div style="width:${v}%;background:${colors[i]};height:100%;" title="${v}%"></div>`).join("");
  return `<div style="display:flex;height:8px;width:130px;border-radius:3px;overflow:hidden;background:#f3f4f6;border:1px solid #d1d5db;margin-top:3px;">${segs}</div>`;
}

function renderSoftTab() {
  if (!DATA.soft_atlas) return;
  const g = DATA.soft_atlas.global_summary;
  document.getElementById("softKpis").innerHTML = `
    <div class="kpi"><div class="label">Soft-Classified Neurons</div><div class="val" style="color:#1e3a5f;">${g.total_mlp_neurons.toLocaleString()}</div><div class="hint">+ 448 Attention Heads (~1.41B weights)</div></div>
    <div class="kpi"><div class="label">High Domain Purity (≥0.50)</div><div class="val" style="color:#1b5e3c;">${g.high_domain_purity_neurons_ge_0_5.toLocaleString()}</div><div class="hint">${g.high_domain_purity_pct}% of all MLP neurons</div></div>
    <div class="kpi"><div class="label">High Task Purity (≥0.35)</div><div class="val" style="color:#6b4c7a;">${g.high_task_purity_neurons_ge_0_35.toLocaleString()}</div><div class="hint">${g.high_task_purity_pct}% (Decision Boundary)</div></div>
    <div class="kpi"><div class="label">Functional vs. Adjacent Gain</div><div class="val" style="color:#b47b2b;">${g.functional_vs_adjacent_dom_gain_x}×</div><div class="hint">Dom purity: ${g.functional_bucket_mean_dom_purity} vs ${g.adjacent_bucket_mean_dom_purity}</div></div>
  `;

  const ls = DATA.soft_atlas.layers;
  const xs = ls.map(r => r.layer);
  Plotly.newPlot("softGainPlot", [
    { x: xs, y: ls.map(r => r.functional_bucket_mean_dom_purity), name: "Functional Buckets — Domain Purity", line: { color: "#1b5e3c", width: 2.8 } },
    { x: xs, y: ls.map(r => r.adjacent_bucket_mean_dom_purity), name: "Adjacent-Index Buckets — Domain Purity", line: { color: "#6b7280", width: 1.8, dash: "dash" } },
    { x: xs, y: ls.map(r => r.functional_bucket_mean_task_purity), name: "Functional Buckets — Task Purity", line: { color: "#6b4c7a", width: 2.8 } },
    { x: xs, y: ls.map(r => r.adjacent_bucket_mean_task_purity), name: "Adjacent-Index Buckets — Task Purity", line: { color: "#9ca3af", width: 1.5, dash: "dot" } },
  ], {
    ...PLOT_LAYOUT_BASE,
    xaxis: { title: "Layer (0 → 27)", gridcolor: "#e5e7eb" },
    yaxis: { title: "Mean Bucket Purity (1 - H_norm)", gridcolor: "#e5e7eb" },
    legend: { orientation: "h", y: -0.25 },
  }, { responsive: true });

  renderSoftLayer(softCurrentLayer);
}

function clearBucketFilter() {
  softBucketFilter = null;
  drawNeuronGrid();
  renderSoftNeuronsTable();
}

function selectBucketFilter(bid) {
  softBucketFilter = (softBucketFilter === bid) ? null : bid;
  drawNeuronGrid();
  renderSoftNeuronsTable();
}

function renderSoftLayer(l) {
  softCurrentLayer = Math.max(0, Math.min(27, l));
  softBucketFilter = null;
  pinnedNeuronId = null;
  document.getElementById("softLayerSlider").value = softCurrentLayer;
  document.getElementById("softLayerBadge").textContent = "Layer " + softCurrentLayer;
  document.getElementById("neuronGridTitle").textContent = `Interactive Per-Neuron Color-Coded Atlas — Layer ${softCurrentLayer} (All 6,144 Individual Neurons)`;
  document.getElementById("softLayerTitle").textContent = `Layer ${softCurrentLayer} — ${DATA.soft_atlas.num_buckets_per_layer} Within-Layer Soft Functional Buckets`;
  document.getElementById("softNeuronsTitle").textContent = `Neuron-by-Neuron Soft Classification — Layer ${softCurrentLayer}`;
  drawNeuronGrid();

  const info = DATA.soft_atlas.layers[softCurrentLayer];
  const domCols = ["#10b981", "#f43f5e", "#f59e0b"];
  const taskCols = ["#38bdf8", "#a855f7", "#22c55e", "#f97316"];

  document.getElementById("softBucketsBody").innerHTML = info.buckets.map(b => {
    const dp = [b.domain_probs.healthcare, b.domain_probs.python, b.domain_probs.sql];
    const tp = [b.task_probs_decision.summarization, b.task_probs_decision.extraction, b.task_probs_decision.qa_inference, b.task_probs_decision.generation];
    return `
      <tr style="cursor:pointer;" onclick="selectBucketFilter(${b.bucket_id})">
        <td><b>L${softCurrentLayer}-B${String(b.bucket_id).padStart(2, "0")}</b></td>
        <td><b>${b.label}</b></td>
        <td>${b.neuron_count.toLocaleString()}</td>
        <td>${b.weight_count_millions.toFixed(2)}M</td>
        <td>${dp[0]}% / ${dp[1]}% / ${dp[2]}%${miniBar(dp, domCols)}</td>
        <td>${tp[0]}% / ${tp[1]}% / ${tp[2]}% / ${tp[3]}%${miniBar(tp, taskCols)}</td>
        <td style="color:#166534;font-weight:700;">${b.domain_purity}</td>
        <td style="color:#6b4c7a;font-weight:700;">${b.task_purity_decision}</td>
      </tr>
    `;
  }).join("");

  renderSoftNeuronsTable();
}

function renderSoftNeuronsTable() {
  const rows = [...DATA.soft_atlas.layer_top_neurons[softCurrentLayer]];
  const sortBy = document.getElementById("softSortBy").value;
  const searchVal = document.getElementById("softNeuronSearch").value.trim();

  let filtered = rows;
  if (softBucketFilter !== null) {
    filtered = filtered.filter(r => r.b === softBucketFilter);
  }
  if (searchVal) {
    filtered = filtered.filter(r => String(r.n).includes(searchVal));
  }
  document.getElementById("softFilterBadge").textContent =
    (softBucketFilter !== null ? `Filtered to Bucket B${String(softBucketFilter).padStart(2, "0")} · ` : "") +
    `Showing ${filtered.length} top selective neurons in Layer ${softCurrentLayer} (all 6,144 in Parquet)`;

  const getKey = r => {
    if (sortBy === "dp") return r.dp;
    if (sortBy === "tp") return r.tp;
    if (sortBy.startsWith("dom_")) return r.dom[+sortBy.split("_")[1]];
    if (sortBy.startsWith("td_")) return r.td[+sortBy.split("_")[1]];
    if (sortBy.startsWith("s6_")) return r.s6[+sortBy.split("_")[1]];
    return r.dp;
  };
  filtered.sort((a, b) => getKey(b) - getKey(a));

  const domCols = ["#10b981", "#f43f5e", "#f59e0b"];
  const taskCols = ["#38bdf8", "#a855f7", "#22c55e", "#f97316"];
  document.getElementById("softNeuronsBody").innerHTML = filtered.slice(0, 80).map(r => `
    <tr>
      <td><b>L${softCurrentLayer}:#${r.n}</b></td>
      <td>B${String(r.b).padStart(2, "0")} <span style="color:var(--muted);">(${r.bp}%)</span></td>
      <td>${r.dom[0]} / ${r.dom[1]} / ${r.dom[2]}%${miniBar(r.dom, domCols)}</td>
      <td>${r.td[0]} / ${r.td[1]} / ${r.td[2]} / ${r.td[3]}%${miniBar(r.td, taskCols)}</td>
      <td>${r.fr[0]} / ${r.fr[1]} / ${r.fr[2]}%</td>
      <td style="font-size:11px;color:var(--muted);">${r.s6.join(" / ")}%</td>
      <td style="color:#166534;font-weight:700;">${r.dp}</td>
      <td style="color:#6b4c7a;font-weight:700;">${r.tp}</td>
    </tr>
  `).join("");
}

// Boot
initHeader();
populateSelectors();
renderXray();
</script>
</body>
</html>
"""


def render_dashboard_html(payload: dict[str, Any], output_path: Path) -> Path:
    """Serialize probing report + showcase traces into a formal academic interactive HTML guide."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_dir = output_path.resolve().parents[2] / "data" / "exp01_activation_probing"
    enriched = dict(payload)
    if "showcases" in enriched:
        enriched["showcases"] = enrich_exp01_showcases(enriched["showcases"], data_dir)

    sections = [
        NavSection("tab-xray", "1", "Live Firing & Matrix X-Ray"),
        NavSection("tab-compare", "2", "Side-by-Side Question Comparator"),
        NavSection("tab-overlap", "3", "Domain vs. Task Overlap Matrices"),
        NavSection("tab-atlas", "4", "Depth Profile & ANOVA Atlas"),
        NavSection("tab-soft", "5", "Soft Neuron & Bucket Atlas (172k)"),
    ]
    anchors = [
        NavAnchor("tab-xray", "sec-xray", "Live Example, Reference & Attribution"),
        NavAnchor("tab-xray", "sec-raster", "28-Layer SwiGLU Firing Raster"),
        NavAnchor("tab-xray", "sec-top-neurons", "Top-12 Contributing Neurons"),
        NavAnchor("tab-compare", "sec-cmp", "Side-by-Side Question Comparator"),
        NavAnchor("tab-overlap", "sec-overlap", "12×12 & 6×6 Overlap Heatmaps"),
        NavAnchor("tab-atlas", "sec-atlas", "Depth Profile & 2-Way ANOVA Atlas"),
        NavAnchor("tab-soft", "sec-soft", "Interactive 172k Soft Neuron Atlas"),
    ]

    # Escape closing script tags defensively inside JSON payload
    payload_json = json.dumps(enriched, ensure_ascii=False).replace("</script>", "<\\/script>")
    html = (
        HTML_TEMPLATE.replace("__ACADEMIC_NAV_CSS__", academic_nav_css())
        .replace(
            "__ACADEMIC_NAV_HTML__",
            academic_nav_html(
                active_exp_id="exp01",
                sections=sections,
                anchors=anchors,
                markdown_report_href="./CASE_STUDY_REPORT.md",
            ),
        )
        .replace(
            "__ACADEMIC_PAGER_HTML__",
            academic_pager_html(sections[0].title, len(sections)),
        )
        .replace("__ACADEMIC_NAV_JS__", academic_nav_js(sections))
        .replace("__PAYLOAD_JSON__", payload_json)
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path
