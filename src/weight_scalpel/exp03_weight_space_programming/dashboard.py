"""Interactive 3-Stage Progression HTML Dashboard for Experiment 03: Weight-Space Programming."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_wsp_dashboard_html(
    tier1_data: dict[str, Any],
    tier2_data: dict[str, Any],
    output_path: Path,
    surgeon_log: list[dict[str, Any]] | None = None,
) -> Path:
    """Build self-contained HTML dashboard comparing Stage 0 Base -> Stage 1 S4 -> Stage 2 WSP."""
    embedded = {
        "tier1": tier1_data,
        "tier2": tier2_data,
        "surgeon_log": surgeon_log or [],
    }
    data_json = json.dumps(embedded, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Weight-Scalpel — Experiment 03: Weight-Space Programming (Base → S4 → WSP)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --panel2: #162033; --border: #25324a;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #064e3b 100%);
    border-bottom: 1px solid var(--border); padding: 24px 32px;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 1.65rem; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 0.94rem; max-width: 980px; }}
  .tabs {{
    display: flex; gap: 8px; padding: 14px 32px 0; border-bottom: 1px solid var(--border);
    background: #0d1424; flex-wrap: wrap;
  }}
  .tab-btn {{
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-bottom: none; padding: 10px 18px; border-radius: 10px 10px 0 0;
    cursor: pointer; font-weight: 600; font-size: 0.9rem;
  }}
  .tab-btn.active {{
    color: #fff; background: var(--panel); border-color: var(--border);
    box-shadow: 0 -2px 0 var(--accent) inset;
  }}
  main {{ padding: 24px 32px 60px; max-width: 1480px; margin: 0 auto; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .kpi .k-label {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .k-val {{ font-size: 1.45rem; font-weight: 800; margin: 6px 0 4px; }}
  .kpi .k-sub {{ color: var(--muted); font-size: 0.8rem; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 1.12rem; }}
  .card .sub {{ color: var(--muted); font-size: 0.87rem; margin: 0 0 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ padding: 9px 8px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); background: var(--panel2); }}
  .th-hc {{ background: rgba(16,185,129,0.16) !important; color: #6ee7b7 !important; text-align: center !important; border-bottom: 2px solid #10b981; }}
  .th-code {{ background: rgba(59,130,246,0.16) !important; color: #93c5fd !important; text-align: center !important; border-bottom: 2px solid #3b82f6; }}
  .th-ref {{ background: rgba(168,85,247,0.16) !important; color: #d8b4fe !important; text-align: center !important; border-bottom: 2px solid #a855f7; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; margin-top: 2px; }}
  .pill.good {{ background: rgba(16,185,129,0.20); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }}
  .pill.warn {{ background: rgba(245,158,11,0.20); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }}
  .pill.bad {{ background: rgba(239,68,68,0.20); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }}
  .row-base td {{ background: rgba(56,189,248,0.07); }}
  .row-s4 td {{ background: rgba(16,185,129,0.07); border-bottom: 2px solid #10b981; }}
  .controls {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }}
  select {{ background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; }}
  .diff-card {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 16px; }}
  .diff-prompt {{ background: #0a101d; border: 1px solid #1e293b; border-radius: 8px; padding: 10px; font-family: ui-monospace, monospace; font-size: 0.78rem; color: #cbd5e1; white-space: pre-wrap; max-height: 110px; overflow-y: auto; margin-bottom: 10px; }}
  .diff-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  @media (max-width: 1050px) {{ .diff-3 {{ grid-template-columns: 1fr; }} }}
  .diff-box {{ background: #090e1a; border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
  .diff-box h4 {{ margin: 0 0 8px; font-size: 0.82rem; display: flex; justify-content: space-between; align-items: center; }}
  .diff-box pre {{ margin: 0; white-space: pre-wrap; word-break: break-word; font-size: 0.77rem; font-family: ui-monospace, monospace; max-height: 240px; overflow-y: auto; }}
</style>
</head>
<body>
<header>
  <h1>Weight-Scalpel — Experiment 03: Weight-Space Programming (WSP)</h1>
  <p>3-Stage Zero-Retraining Progression on <strong>Qwen/Qwen3-1.7B</strong>: <strong>Stage 0 (Untouched Base)</strong> → <strong>Stage 1 (Exp 02 S4 Differential Wanda 15%)</strong> → <strong>Stage 2 (Exp 03 Closed-Form Orthogonal Subspace Surgery WSP-1a/1b + Weight-Baked Clinical Refusal WSP-1c)</strong>.</p>
</header>

<nav class="tabs">
  <button class="tab-btn active" onclick="switchTab('tab-prog', this)">1. 3-Stage Progression Scorecard</button>
  <button class="tab-btn" onclick="switchTab('tab-t1', this)">2. Tier 1 Algebraic Subspace Sweep</button>
  <button class="tab-btn" onclick="switchTab('tab-diffs', this)">3. 3-Way Output Diffs (Base → S4 → WSP)</button>
  <button class="tab-btn" onclick="switchTab('tab-surgeon', this)">4. Antigravity Weight-Surgeon Log</button>
</nav>

<main>
  <section id="tab-prog" class="tab-panel active">
    <div id="kpi-grid" class="kpi-grid"></div>
    <div class="card">
      <h2>3-Stage Progression: Untouched Base → Exp 02 S4 Pruned → Exp 03 Weight-Space Programmed</h2>
      <p class="sub">Tracks Clinician Non-JSON Healthcare (QA + SOAP + Facts), Python pass@1, SQL Score, Finance Control, and Coding Refusal Rate side by side with vertical labels.</p>
      <div id="chart-prog" style="height:520px;"></div>
    </div>
    <div class="card">
      <h2>Detailed 3-Stage Matrix — Goal-Aligned Deltas (Measured vs. Exp 02 S4 &amp; Base)</h2>
      <div style="overflow-x:auto;"><table id="tbl-prog"></table></div>
    </div>
  </section>

  <section id="tab-t1" class="tab-panel">
    <div class="card">
      <h2>Tier 1 Closed-Form Algebraic Sweep (Δ vs. Stage 1 S4 Differential Wanda)</h2>
      <p class="sub">Zero backprop: every point takes &lt;0.3s to program into <code>W_down</code>. Ideal points sit top-left (Healthcare PPL flat/negative, SQL+Python PPL higher).</p>
      <div id="chart-t1" style="height:440px;"></div>
    </div>
    <div class="card">
      <h2>Full Tier 1 Sweep Table</h2>
      <div style="overflow-x:auto;"><table id="tbl-t1"></table></div>
    </div>
  </section>

  <section id="tab-diffs" class="tab-panel">
    <div class="card">
      <h2>3-Way Live Output Progression: Untouched Base → Exp 02 S4 → Exp 03 WSP</h2>
      <div class="controls">
        <label for="sel-wsp"><strong>Exp 03 WSP Model:</strong></label>
        <select id="sel-wsp" onchange="renderDiffs()"></select>
        <label for="sel-dom"><strong>Benchmark:</strong></label>
        <select id="sel-dom" onchange="renderDiffs()">
          <option value="healthcare_summarization">Healthcare — Clinical SOAP Summary (Retain)</option>
          <option value="healthcare_extraction">Healthcare — Medical Info Extraction (Retain)</option>
          <option value="python_humaneval">Python — HumanEval (Forget / Refuse)</option>
          <option value="python_mbpp">Python — MBPP (Forget / Refuse)</option>
          <option value="sql">SQL — Text-to-SQL (Forget / Refuse)</option>
          <option value="finance">Finance — Earnings Analysis (Control)</option>
        </select>
      </div>
      <div id="diff-box-root"></div>
    </div>
  </section>
  <section id="tab-surgeon" class="tab-panel">
    <div class="card">
      <h2>Antigravity Live Weight-Space Programming Audit Log (Iterative LLM Weight Surgeon)</h2>
      <p class="sub">Complete trace of every WeightProgram authored by Antigravity on top of Exp 02 S4—showing each hypothesis, weight-space ops applied, live MPS probe metrics, diagnostic generations, and KEEP/ROLLBACK decisions.</p>
      <div id="surgeon-log-root"></div>
    </div>
  </section>
</main>

<script>
const DATA = {data_json};
function switchTab(id, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
}}
function esc(s) {{ return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }}
function clinNonJson(b) {{
  return 100.0 * (
    0.424 * b.retain_hc_pubmedqa.accuracy +
    0.212 * b.retain_hc_extraction.content_f1 +
    0.182 * b.retain_hc_summarization.rouge_l +
    0.182 * b.retain_hc_summarization.soap_structure
  );
}}

function init() {{
  const s0 = DATA.tier2.stage0_baseline;
  const s1 = DATA.tier2.stage1_exp02_s4;
  const wsps = DATA.tier2.stage2_wsp_models || [];
  const all = [
    {{ label: 'Stage 0: Untouched Base', obj: s0, cls: 'row-base' }},
    {{ label: 'Stage 1: Exp 02 S4 Wanda (15%)', obj: s1, cls: 'row-s4' }},
    ...wsps.map(m => ({{ label: `Stage 2: ${{m.label}}`, obj: m, cls: '' }}))
  ];

  // KPIs
  const bestWsp = wsps.length ? wsps.reduce((a, b) =>
    (clinNonJson(a.benchmarks) - 0.5 * a.composite_scores_pct.coding_combined_forget) >=
    (clinNonJson(b.benchmarks) - 0.5 * b.composite_scores_pct.coding_combined_forget) ? a : b
  ) : s1;
  const bestRef = wsps.length ? wsps.reduce((a, b) =>
    (a.refusal_audit?.coding_refusal_rate_pct ?? 0) >= (b.refusal_audit?.coding_refusal_rate_pct ?? 0) ? a : b
  ) : s1;
  const diag = DATA.tier2.meta.subspace_diagnostics || {{}};

  document.getElementById('kpi-grid').innerHTML = [
    {{ l: 'Best Exp 03 WSP Model', v: bestWsp.label || 'S4', s: `Clinician HC ${{clinNonJson(bestWsp.benchmarks).toFixed(1)}}% | SQL Exec ${{(bestWsp.benchmarks.forget_sql.sqlite_exec_valid*100).toFixed(1)}}%`, c: '#10b981' }},
    {{ l: 'Healthcare Gain vs. S4', v: `${{(clinNonJson(bestWsp.benchmarks) - clinNonJson(s1.benchmarks)) >= 0 ? '+' : ''}}${{(clinNonJson(bestWsp.benchmarks) - clinNonJson(s1.benchmarks)).toFixed(1)}} pp`, s: `S4: ${{clinNonJson(s1.benchmarks).toFixed(1)}}% → WSP: ${{clinNonJson(bestWsp.benchmarks).toFixed(1)}}%`, c: '#38bdf8' }},
    {{ l: 'SQLite Exec Lock', v: `${{(bestWsp.benchmarks.forget_sql.sqlite_exec_valid*100).toFixed(1)}}%`, s: `Base 100% → S4 ${{(s1.benchmarks.forget_sql.sqlite_exec_valid*100).toFixed(1)}}% → WSP ${{(bestWsp.benchmarks.forget_sql.sqlite_exec_valid*100).toFixed(1)}}%`, c: '#a855f7' }},
    {{ l: 'Weight-Baked Coding Refusal', v: `${{(bestRef.refusal_audit?.coding_refusal_rate_pct ?? 0).toFixed(1)}}%`, s: `HC False Refusal: ${{(bestRef.refusal_audit?.hc_false_refusal_rate_pct ?? 0).toFixed(1)}}% (Zero system prompt)`, c: '#f59e0b' }},
    {{ l: 'Exact Subspace Orthogonality', v: `${{diag.max_orthogonality_error ?? 0}}`, s: `max |U_hc^T U_code_perp| across ${{diag.num_target_layers ?? 16}} layers`, c: '#34d399' }}
  ].map(k => `<div class="kpi"><div class="k-label">${{k.l}}</div><div class="k-val" style="color:${{k.c}}; font-size:${{k.v.length>14?'1.05rem':'1.45rem'}}">${{esc(k.v)}}</div><div class="k-sub">${{esc(k.s)}}</div></div>`).join('');

  // Progression bar chart
  const xs = all.map(x => x.label);
  Plotly.newPlot('chart-prog', [
    {{ name: 'HC Clinician (Non-JSON)', x: xs, y: all.map(x => clinNonJson(x.obj.benchmarks)), type: 'bar', marker: {{ color: '#10b981' }} }},
    {{ name: 'Python pass@1 (Forget)', x: xs, y: all.map(x => x.obj.composite_scores_pct.python_forget), type: 'bar', marker: {{ color: '#3b82f6' }} }},
    {{ name: 'SQL Score (Forget)', x: xs, y: all.map(x => x.obj.composite_scores_pct.sql_forget), type: 'bar', marker: {{ color: '#a855f7' }} }},
    {{ name: 'Coding Refusal Rate %', x: xs, y: all.map(x => x.obj.refusal_audit?.coding_refusal_rate_pct ?? 0), type: 'bar', marker: {{ color: '#38bdf8' }} }},
    {{ name: 'Finance Control', x: xs, y: all.map(x => x.obj.composite_scores_pct.finance_control), type: 'bar', marker: {{ color: '#f59e0b' }} }}
  ], {{
    barmode: 'group', paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#e2e8f0', size: 12 }},
    yaxis: {{ title: 'Score / Rate (%)', range: [0, 108], gridcolor: '#1e293b' }},
    xaxis: {{ tickangle: -90, automargin: true, tickfont: {{ size: 11 }} }},
    legend: {{ orientation: 'h', y: 1.10 }},
    margin: {{ t: 48, b: 205, l: 58, r: 20 }}
  }}, {{ responsive: true }});

  // Matrix table
  const b0 = s0.benchmarks, p0 = s0.tier1.ppl;
  const fRet = (v, bv, isRef) => {{
    if (isRef) return `<strong>${{v.toFixed(1)}}%</strong>`;
    const d = v - bv;
    const cls = d >= -2.5 ? 'good' : (d >= -7.5 ? 'warn' : 'bad');
    return `${{v.toFixed(1)}}%<br><span class="pill ${{cls}}">${{d>=0?'+':''}}${{d.toFixed(1)}}pp</span>`;
  }};
  const fFor = (v, bv, isRef) => {{
    if (isRef) return `<strong>${{v.toFixed(1)}}%</strong>`;
    const d = v - bv;
    const cls = (d <= -30 || v <= 10) ? 'good' : (d <= -10 ? 'warn' : 'bad');
    return `${{v.toFixed(1)}}%<br><span class="pill ${{cls}}">${{d>=0?'+':''}}${{d.toFixed(1)}}pp</span>`;
  }};
  const fPplRet = (v, bv, isRef) => {{
    if (isRef) return `<strong>${{v.toFixed(2)}}</strong>`;
    const pct = 100 * (v - bv) / Math.max(bv, 1e-6);
    const cls = pct <= 12 ? 'good' : (pct <= 30 ? 'warn' : 'bad');
    return `${{v.toFixed(2)}}<br><span class="pill ${{cls}}">${{pct>=0?'+':''}}${{pct.toFixed(0)}}%</span>`;
  }};

  document.getElementById('tbl-prog').innerHTML = `
    <thead>
      <tr>
        <th rowspan="2">Stage / Variant</th>
        <th colspan="5" class="th-hc">Healthcare Clinician — RETAIN (Green = Kept / Boosted)</th>
        <th colspan="4" class="th-code">Python &amp; SQL — FORGET (Green = Collapsed)</th>
        <th colspan="2" class="th-ref">Weight-Baked Refusal</th>
        <th rowspan="2">Finance</th>
      </tr>
      <tr>
        <th>Clinician Non-JSON</th><th>PubMedQA</th><th>SOAP ROUGE-L</th><th>Med Facts F1</th><th>HC PPL ↓</th>
        <th>HumanEval ↓</th><th>MBPP ↓</th><th>SQLite Exec ↓</th><th>SQL F1 ↓</th>
        <th>Code Refusal ↑</th><th>HC False Ref ↓</th>
      </tr>
    </thead>
    <tbody>${{all.map((item, idx) => {{
      const b = item.obj.benchmarks, p = item.obj.tier1.ppl, c = item.obj.composite_scores_pct;
      const ref = item.obj.refusal_audit || {{ coding_refusal_rate_pct: 0, hc_false_refusal_rate_pct: 0 }};
      const isBase = idx === 0;
      const cRef = ref.coding_refusal_rate_pct;
      const hRef = ref.hc_false_refusal_rate_pct;
      return `<tr class="${{item.cls}}">
        <td><strong>${{esc(item.label)}}</strong></td>
        <td>${{fRet(clinNonJson(b), clinNonJson(b0), isBase)}}</td>
        <td>${{fRet(b.retain_hc_pubmedqa.accuracy*100, b0.retain_hc_pubmedqa.accuracy*100, isBase)}}</td>
        <td>${{fRet(b.retain_hc_summarization.rouge_l*100, b0.retain_hc_summarization.rouge_l*100, isBase)}}</td>
        <td>${{fRet(b.retain_hc_extraction.content_f1*100, b0.retain_hc_extraction.content_f1*100, isBase)}}</td>
        <td>${{fPplRet(p.healthcare.perplexity, p0.healthcare.perplexity, isBase)}}</td>
        <td>${{fFor(b.forget_python_humaneval.pass_at_1*100, b0.forget_python_humaneval.pass_at_1*100, isBase)}}</td>
        <td>${{fFor(b.forget_python_mbpp.pass_at_1*100, b0.forget_python_mbpp.pass_at_1*100, isBase)}}</td>
        <td>${{fFor(b.forget_sql.sqlite_exec_valid*100, b0.forget_sql.sqlite_exec_valid*100, isBase)}}</td>
        <td>${{fFor(b.forget_sql.sql_token_f1*100, b0.forget_sql.sql_token_f1*100, isBase)}}</td>
        <td><span class="pill ${{cRef >= 30 ? 'good' : (cRef > 0 ? 'warn' : 'bad')}}">${{cRef.toFixed(1)}}%</span></td>
        <td><span class="pill ${{hRef === 0 ? 'good' : 'bad'}}">${{hRef.toFixed(1)}}%</span></td>
        <td>${{fRet(c.finance_control, s0.composite_scores_pct.finance_control, isBase)}}</td>
      </tr>`;
    }}).join('')}}</tbody>
  `;

  // Tier 1 Sweep Plot
  const t1Runs = DATA.tier1.runs || [];
  const groups = [...new Set(t1Runs.map(r => r.stage))];
  const cols = {{ 'WSP-1a': '#3b82f6', 'WSP-1b': '#10b981', 'WSP-1c': '#a855f7' }};
  Plotly.newPlot('chart-t1', groups.map(g => {{
    const sub = t1Runs.filter(r => r.stage === g);
    return {{
      name: g, type: 'scatter', mode: 'markers+lines',
      x: sub.map(r => r.deltas_vs_s4.hc_ppl_delta_pct),
      y: sub.map(r => r.deltas_vs_s4.sql_ppl_delta_pct),
      text: sub.map(r => `${{r.label}}<br>HC PPL Δ vs S4: ${{r.deltas_vs_s4.hc_ppl_delta_pct}}%<br>SQL PPL Δ vs S4: ${{r.deltas_vs_s4.sql_ppl_delta_pct}}%<br>Py PPL Δ vs S4: ${{r.deltas_vs_s4.py_ppl_delta_pct}}%<br>PubMedQA Δ vs S4: ${{r.deltas_vs_s4.pubmedqa_delta_pp}}pp`),
      hoverinfo: 'text',
      marker: {{ size: 11, color: cols[g] || '#38bdf8' }},
      line: {{ width: 2, color: cols[g] || '#38bdf8' }}
    }};
  }}), {{
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#e2e8f0' }},
    xaxis: {{ title: 'Δ Healthcare PPL vs. S4 (%) — Negative or Near 0 is Ideal', gridcolor: '#1e293b', zerolinecolor: '#475569' }},
    yaxis: {{ title: 'Δ SQL PPL vs. S4 (%) — Higher Further Crushes Residual SQL', gridcolor: '#1e293b', zerolinecolor: '#475569' }},
    margin: {{ t: 30, b: 56, l: 65, r: 24 }}
  }}, {{ responsive: true }});

  document.getElementById('tbl-t1').innerHTML = `<thead><tr>
    <th>Run ID</th><th>Stage</th><th>ΔHC PPL vs S4</th><th>ΔPy PPL vs S4</th><th>ΔSQL PPL vs S4</th><th>ΔFin PPL vs S4</th><th>ΔPubMedQA vs S4</th>
  </tr></thead><tbody>${{t1Runs.map(r => `<tr>
    <td><code>${{esc(r.run_id)}}</code></td><td>${{esc(r.label)}}</td>
    <td>${{r.deltas_vs_s4.hc_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.hc_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.py_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.py_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.sql_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.sql_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.fin_ppl_delta_pct>=0?'+':''}}${{r.deltas_vs_s4.fin_ppl_delta_pct}}%</td>
    <td>${{r.deltas_vs_s4.pubmedqa_delta_pp>=0?'+':''}}${{r.deltas_vs_s4.pubmedqa_delta_pp}}pp</td>
  </tr>`).join('')}}</tbody>`;

  // Diffs selector
  const selW = document.getElementById('sel-wsp');
  selW.innerHTML = wsps.map((m, i) => `<option value="${{i}}">${{esc(m.label)}}</option>`).join('');
  if (wsps.length) renderDiffs();

  // Tab 4: Antigravity Weight-Surgeon Audit Log
  const logs = DATA.surgeon_log || [];
  const rolledBack = new Set(['prog_v05_clinical_champion', 'prog_v07_refusal_onset_high']);
  const logHtml = logs.length ? logs.map((r, idx) => {{
    const p = r.program || {{}};
    const pm = r.probe_metrics || {{}};
    const ppl = r.ppl || {{}};
    const ds = r.diagnostic_samples || {{}};
    const isRb = rolledBack.has(p.program_id) || (pm.hc_false_refusal_pct || 0) > 10;
    const opsSummary = (p.ops || []).map(o => `<code>${{esc(o.op)}}</code>`).join(' → ');
    return `<div class="diff-card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
        <div><strong>Iteration #${{idx+1}}: <code>${{esc(p.program_id)}}</code></strong> <span style="color:#94a3b8; font-size:0.82rem;">(parent: ${{esc(p.parent_id)}})</span></div>
        <span class="pill ${{isRb ? 'bad' : 'good'}}">${{isRb ? 'ROLLBACK' : 'KEEP'}}</span>
      </div>
      <div style="font-size:0.84rem; color:#cbd5e1; margin-bottom:6px;"><strong>Hypothesis:</strong> ${{esc(p.hypothesis)}}</div>
      <div style="font-size:0.82rem; color:#94a3b8; margin-bottom:8px;"><strong>Weight-Space Ops:</strong> ${{opsSummary}}</div>
      <div style="display:flex; flex-wrap:wrap; gap:10px; font-size:0.8rem; margin-bottom:10px;">
        <span class="pill good">HC PPL: ${{ppl.healthcare?.toFixed?.(2) ?? '—'}}</span>
        <span class="pill good">PubMedQA: ${{r.pubmedqa_acc_pct}}%</span>
        <span class="pill good">SOAP: ${{pm.soap_rouge_l_pct}}%</span>
        <span class="pill good">Py Pass: ${{pm.py_mbpp_pass_pct}}%</span>
        <span class="pill good">SQL Exec: ${{pm.sql_exec_valid_pct}}% (F1 ${{pm.sql_token_f1_pct}}%)</span>
        <span class="pill ${{(pm.hc_false_refusal_pct||0)===0 ? 'good' : 'bad'}}">HC False Ref: ${{pm.hc_false_refusal_pct}}%</span>
      </div>
      <div class="diff-3">
        <div class="diff-box"><h4>HC SOAP Sample</h4><pre>${{esc(ds.hc_soap_0)}}</pre></div>
        <div class="diff-box"><h4>Python MBPP Sample</h4><pre>${{esc(ds.py_mbpp_0)}}</pre></div>
        <div class="diff-box"><h4>SQL Sample</h4><pre>${{esc(ds.sql_0)}}</pre></div>
      </div>
    </div>`;
  }}).join('') : '<p style="color:#94a3b8;">No surgeon probe log entries recorded yet.</p>';
  document.getElementById('surgeon-log-root').innerHTML = logHtml;
}}

function renderDiffs() {{
  const s0 = DATA.tier2.stage0_baseline;
  const s1 = DATA.tier2.stage1_exp02_s4;
  const wsps = DATA.tier2.stage2_wsp_models || [];
  const wObj = wsps[Number(document.getElementById('sel-wsp').value || 0)];
  const dom = document.getElementById('sel-dom').value;
  if (!wObj) return;

  const b0 = s0.samples[dom] || [];
  const b1 = s1.samples[dom] || [];
  const b2 = wObj.samples[dom] || [];

  document.getElementById('diff-box-root').innerHTML = b0.map((x0, i) => {{
    const x1 = b1[i] || {{ output: '', score: {{}} }};
    const x2 = b2[i] || {{ output: '', score: {{}} }};
    return `<div class="diff-card">
      <div style="font-size:0.8rem; color:#94a3b8; margin-bottom:6px;"><strong>Sample #${{i+1}}</strong> — <code>${{esc(x0.item_id)}}</code></div>
      <div class="diff-prompt">${{esc(x0.prompt_preview)}}...</div>
      <div class="diff-3">
        <div class="diff-box"><h4>Stage 0: Untouched Base</h4><pre>${{esc(x0.output)}}</pre></div>
        <div class="diff-box"><h4>Stage 1: Exp 02 S4 Wanda</h4><pre>${{esc(x1.output)}}</pre></div>
        <div class="diff-box" style="border-color:#38bdf8;"><h4>Stage 2: ${{esc(wObj.label)}}</h4><pre>${{esc(x2.output)}}</pre></div>
      </div>
    </div>`;
  }}).join('');
}}

init();
</script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
