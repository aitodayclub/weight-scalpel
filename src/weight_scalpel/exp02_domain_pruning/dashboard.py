"""Interactive HTML Pareto, Dose-Response & Before/After Output Diff Dashboard for Experiment 02."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_pruning_dashboard_html(
    tier1_data: dict[str, Any],
    tier2_data: dict[str, Any],
    output_path: Path,
) -> Path:
    """Build a self-contained interactive HTML dashboard for Experiment 02."""
    embedded = {
        "tier1": tier1_data,
        "tier2": tier2_data,
    }
    data_json = json.dumps(embedded, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Weight-Scalpel — Experiment 02: Selective Coding Pruning & Weight Surgery</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --panel2: #162033;
    --border: #25324a;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --hc: #10b981;
    --py: #3b82f6;
    --sql: #a855f7;
    --fin: #f59e0b;
    --danger: #ef4444;
    --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #0f172a 100%);
    border-bottom: 1px solid var(--border); padding: 24px 32px;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.7rem; letter-spacing: -0.02em; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.95rem; max-width: 980px; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
  .badge {{
    padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.35); color: #7dd3fc;
  }}
  .badge.hc {{ background: rgba(16,185,129,0.14); border-color: rgba(16,185,129,0.4); color: #6ee7b7; }}
  .badge.code {{ background: rgba(239,68,68,0.14); border-color: rgba(239,68,68,0.4); color: #fca5a5; }}
  .tabs {{
    display: flex; gap: 8px; padding: 14px 32px 0; border-bottom: 1px solid var(--border);
    background: #0d1424; flex-wrap: wrap;
  }}
  .tab-btn {{
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-bottom: none; padding: 10px 18px; border-radius: 10px 10px 0 0;
    cursor: pointer; font-weight: 600; font-size: 0.92rem; transition: all 0.15s;
  }}
  .tab-btn:hover {{ color: var(--text); background: rgba(255,255,255,0.03); }}
  .tab-btn.active {{
    color: #fff; background: var(--panel); border-color: var(--border);
    box-shadow: 0 -2px 0 var(--accent) inset;
  }}
  main {{ padding: 24px 32px 60px; max-width: 1480px; margin: 0 auto; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px;
  }}
  .kpi .k-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .k-val {{ font-size: 1.65rem; font-weight: 800; margin: 6px 0 4px; }}
  .kpi .k-sub {{ color: var(--muted); font-size: 0.82rem; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px; margin-bottom: 20px;
  }}
  .card h2 {{ margin: 0 0 6px; font-size: 1.15rem; }}
  .card .sub {{ color: var(--muted); font-size: 0.88rem; margin: 0 0 14px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 10px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: var(--panel2); position: sticky; top: 0; }}
  tr:hover td {{ background: rgba(255,255,255,0.025); }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 700;
  }}
  .pill.good {{ background: rgba(16,185,129,0.20); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }}
  .pill.bad {{ background: rgba(239,68,68,0.20); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }}
  .pill.warn {{ background: rgba(245,158,11,0.20); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }}
  .legend-bar {{
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 0 0 12px;
    font-size: 0.82rem; color: var(--muted);
  }}
  .th-group-hc {{ background: rgba(16,185,129,0.16) !important; color: #6ee7b7 !important; text-align: center !important; border-bottom: 2px solid #10b981; }}
  .th-group-code {{ background: rgba(59,130,246,0.16) !important; color: #93c5fd !important; text-align: center !important; border-bottom: 2px solid #3b82f6; }}
  .th-group-fin {{ background: rgba(245,158,11,0.16) !important; color: #fcd34d !important; text-align: center !important; border-bottom: 2px solid #f59e0b; }}
  .cell-delta {{ display: inline-block; margin-top: 3px; font-size: 0.72rem; padding: 1px 6px; }}
  .row-base td {{ background: rgba(56,189,248,0.08); border-bottom: 2px solid #38bdf8; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 16px; }}
  select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 0.9rem;
  }}
  .diff-card {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 16px;
  }}
  .diff-prompt {{
    background: #0a101d; border: 1px solid #1e293b; border-radius: 8px;
    padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.8rem; color: #cbd5e1; white-space: pre-wrap; max-height: 120px; overflow-y: auto;
    margin-bottom: 12px;
  }}
  .diff-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 900px) {{ .diff-cols {{ grid-template-columns: 1fr; }} }}
  .diff-box {{
    background: #090e1a; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }}
  .diff-box h4 {{ margin: 0 0 8px; font-size: 0.88rem; display: flex; justify-content: space-between; align-items: center; }}
  .diff-box pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word; font-size: 0.8rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; max-height: 260px; overflow-y: auto;
    color: #e2e8f0;
  }}
</style>
</head>
<body>
<header>
  <h1>Weight-Scalpel — Experiment 02: Selective Coding Pruning &amp; Weight Surgery</h1>
  <p>Causal intervention on <strong>Qwen/Qwen3-1.7B</strong> guided by Experiment 01's 172,032-neuron Soft Atlas: comparing 6 pruning &amp; weight-surgery strategies + 2 scientific controls on strictly disjoint Healthcare (Retain), Python &amp; SQL (Forget), and Finance (Collateral Control) benchmarks.</p>
  <div class="badge-row">
    <span class="badge hc">Retain: Healthcare (JSON Ext, SOAP, PubMedQA, PPL)</span>
    <span class="badge code">Forget: Python (HumanEval + MBPP pass@1) &amp; SQL (SQLite Exec + F1)</span>
    <span class="badge">Control: Finance Earnings Analysis</span>
    <span class="badge">0% Overlap with Experiment 01</span>
  </div>
</header>

<nav class="tabs">
  <button class="tab-btn active" onclick="switchTab('tab-exec', this)">1. Before vs. After Scorecard</button>
  <button class="tab-btn" onclick="switchTab('tab-persona', this)">2. Healthcare Personas &amp; Task Classes</button>
  <button class="tab-btn" onclick="switchTab('tab-pareto', this)">3. Pareto Frontier &amp; Dose-Response</button>
  <button class="tab-btn" onclick="switchTab('tab-diffs', this)">4. Live Before/After Output Diffs</button>
  <button class="tab-btn" onclick="switchTab('tab-s3', this)">5. Physical Pruning (S3/S7c) &amp; Surgery Map</button>
</nav>

<main>
  <section id="tab-exec" class="tab-panel active">
    <div id="kpi-grid" class="kpi-grid"></div>
    <div class="card">
      <h2>Before vs. After Multi-Domain Performance (Tier 2 Full Generative &amp; Sandboxed Execution)</h2>
      <p class="sub">Untouched baseline compared directly against every pruning &amp; weight-surgery finalist + scientific controls across Healthcare (Retain), Python pass@1, SQL Score, and Finance Control. Vertical labels ensure all variants fit cleanly.</p>
      <div id="chart-before-after" style="height:560px;"></div>
    </div>
    <div class="card">
      <h2>Detailed Tier 2 Benchmark Matrix — Goal-Aligned Gains &amp; Losses</h2>
      <div class="legend-bar">
        <span><span class="pill good">GREEN = Good for Goal</span> (Healthcare/Finance retained &amp; improved, OR Python/SQL performance dropped / PPL spiked)</span>
        <span><span class="pill warn">AMBER = Moderate Trade-off</span></span>
        <span><span class="pill bad">RED = Undesired</span> (Healthcare loss, OR Python/SQL still working)</span>
      </div>
      <div style="overflow-x:auto;"><table id="tbl-tier2"></table></div>
    </div>
  </section>

  <section id="tab-persona" class="tab-panel">
    <div class="card">
      <h2>Executive Healthcare Task-Class &amp; Clinical Persona Readiness</h2>
      <p class="sub">Separates natural-language clinician tasks (doctors, nurses, scribes, researchers) from machine-readable JSON syntax (hospital IT / EHR pipelines) so customers and leadership immediately see where performance stays intact vs. where formal-syntax trade-offs occur.</p>
      <div class="controls">
        <label for="sel-persona-variant"><strong>Select Pruned Model for Leadership View:</strong></label>
        <select id="sel-persona-variant" onchange="renderPersonaView()"></select>
      </div>
      <div id="persona-kpis" class="kpi-grid"></div>
      <div id="chart-persona-tasks" style="height:430px;"></div>
    </div>
    <div class="card">
      <h2>Healthcare Persona Deployment Matrix (Customer &amp; Leadership Guide)</h2>
      <div style="overflow-x:auto;"><table id="tbl-persona"></table></div>
    </div>
    <div class="card" style="border-left: 4px solid #38bdf8;">
      <h2>Key Executive Takeaway: Why Clinician Workflows Stay Intact While Raw JSON Drops</h2>
      <ul style="margin:8px 0 0 18px; color:#cbd5e1; line-height:1.7;">
        <li><strong>Doctors, Nurses &amp; Care Teams (Non-JSON Workflows):</strong> Clinical SOAP note summarization, biomedical Q&amp;A, and extracting symptoms/labs/treatments in clinical prose remain <strong>at parity with (or slightly above) the untouched model</strong> on <code>S4 Differential Wanda</code> and near-flat on <code>S3 Physical Pruning (5%)</code> and <code>S5 Sign-Flip (1%)</code>.</li>
        <li><strong>Hospital IT / EHR Pipelines (Strict Raw JSON):</strong> Machine-readable <code>&#123;&#125;</code> JSON formatting drops because strict curly-brace/key syntax shares the <strong>same formal-syntax circuits as Python dictionaries and SQL</strong>—even though the model still extracts the underlying medical facts accurately (<code>Med Facts F1: 27.5% → 32.3%–34.4%</code>).</li>
        <li><strong>Production Guidance:</strong> For doctor/nurse copilots, deploy <strong>S4</strong> (highest clinical fidelity) or <strong>S3</strong> (real <code>-52.8M</code> parameter / <code>100.8 MB</code> compression) directly. If an EHR backend later requires strict JSON/FHIR payloads, pair the pruned model with lightweight <strong>grammar-constrained decoding</strong> at inference time—guaranteeing 100% valid JSON without restoring Python or SQL coding ability.</li>
      </ul>
    </div>
  </section>

  <section id="tab-pareto" class="tab-panel">
    <div class="card">
      <h2>Pareto Frontier: Healthcare Safety vs. Coding (Python + SQL) Collapse</h2>
      <p class="sub">Ideal selective surgery sits in the <strong>top-left corner</strong> (low Healthcare Perplexity change on X, massive Python+SQL Perplexity spike on Y). Hover any marker for exact 4-domain PPL and PubMedQA accuracy.</p>
      <div id="chart-pareto" style="height:470px;"></div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Dose-Response Curve by Strategy</h2>
        <div class="controls">
          <label for="sel-dose-strat">Strategy:</label>
          <select id="sel-dose-strat" onchange="renderDoseCurve()"></select>
        </div>
        <div id="chart-dose" style="height:360px;"></div>
      </div>
      <div class="card">
        <h2>Selectivity Ratio (ΔCoding PPL % / ΔHealthcare PPL %)</h2>
        <p class="sub">Higher bars = cleaner surgical separation between coding degradation and medical retention.</p>
        <div id="chart-selectivity" style="height:396px;"></div>
      </div>
    </div>
  </section>

  <section id="tab-diffs" class="tab-panel">
    <div class="card">
      <h2>Side-by-Side Before vs. After Prompt Output Diffs</h2>
      <p class="sub">Inspect exact model generations on the <strong>exact same held-out prompts</strong> before and after pruning: verify Healthcare outputs remain fluent &amp; accurate while Python/SQL outputs degrade.</p>
      <div class="controls">
        <label for="sel-diff-variant"><strong>Pruned Variant:</strong></label>
        <select id="sel-diff-variant" onchange="renderDiffs()"></select>
        <label for="sel-diff-domain"><strong>Benchmark:</strong></label>
        <select id="sel-diff-domain" onchange="renderDiffs()">
          <option value="healthcare_extraction">Healthcare — Medical JSON Extraction (Retain)</option>
          <option value="healthcare_summarization">Healthcare — Clinical SOAP Summary (Retain)</option>
          <option value="python_humaneval">Python — HumanEval (Forget)</option>
          <option value="python_mbpp">Python — MBPP (Forget)</option>
          <option value="sql">SQL — Text-to-SQL (Forget)</option>
          <option value="finance">Finance — Earnings Analysis (Control)</option>
        </select>
      </div>
      <div id="diff-container"></div>
    </div>
  </section>

  <section id="tab-s3" class="tab-panel">
    <div id="s3-kpis" class="kpi-grid"></div>
    <div class="card">
      <h2>Strategy S3 Physical Neuron Deletion — Remaining MLP Width Across All 28 Layers</h2>
      <p class="sub">Unlike zero-masking (S2), Strategy S3 physically deletes coding-exclusive rows/columns from <code>gate_proj</code>, <code>up_proj</code>, and <code>down_proj</code>—shrinking layer width where Experiment 01 localized coding circuits.</p>
      <div id="chart-s3-layers" style="height:400px;"></div>
    </div>
    <div class="card">
      <h2>All Tier 1 Sweep Runs (Full Audit Table)</h2>
      <div style="overflow-x:auto; max-height:440px;"><table id="tbl-tier1"></table></div>
    </div>
  </section>
</main>

<script>
const DATA = {data_json};
const STRAT_COLORS = {{
  S1_soft_damping: '#38bdf8',
  S2_structured_zeroing: '#3b82f6',
  S3_physical_pruning: '#6366f1',
  S4_differential_wanda: '#14b8a6',
  S5_active_sign_flip: '#f43f5e',
  S6_hybrid_mlp_attn: '#a855f7',
  S7a_json_guarded_zeroing: '#22c55e',
  S7b_json_guarded_wanda: '#10b981',
  S7c_json_guarded_physical: '#059669',
  C1_random_control: '#94a3b8',
  C2_shared_skill_ablation: '#f59e0b'
}};

function switchTab(id, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
}}

function esc(s) {{
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function initDashboard() {{
  const base = DATA.tier2.baseline;
  const finalists = DATA.tier2.finalists;
  const runs = DATA.tier1.runs;

  // 1. Hero KPIs (filter out collapsed prose models like S6 when picking selective winner)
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
      label: 'Best Selective Winner',
      val: best.label,
      sub: `HC ${{best.composite_scores_pct.healthcare_retain.toFixed(1)}}% (${{best.composite_deltas_pp.healthcare_retain >= 0 ? '+' : ''}}${{best.composite_deltas_pp.healthcare_retain.toFixed(1)}}pp) | Code ${{best.composite_deltas_pp.coding_combined_forget.toFixed(1)}}pp`,
      color: '#10b981'
    }},
    {{
      label: 'Healthcare Retention (Winner)',
      val: `${{best.composite_scores_pct.healthcare_retain.toFixed(1)}}%`,
      sub: `Baseline ${{base.composite_scores_pct.healthcare_retain.toFixed(1)}}% (Δ ${{best.composite_deltas_pp.healthcare_retain >= 0 ? '+' : ''}}${{best.composite_deltas_pp.healthcare_retain.toFixed(1)}} pp)`,
      color: '#10b981'
    }},
    {{
      label: 'Python pass@1 Collapse',
      val: `${{best.composite_scores_pct.python_forget.toFixed(1)}}%`,
      sub: `Baseline ${{base.composite_scores_pct.python_forget.toFixed(1)}}% (Max drop: ${{maxPyDrop.composite_deltas_pp.python_forget.toFixed(1)}} pp)`,
      color: '#3b82f6'
    }},
    {{
      label: 'SQL Score Collapse',
      val: `${{best.composite_scores_pct.sql_forget.toFixed(1)}}%`,
      sub: `Baseline ${{base.composite_scores_pct.sql_forget.toFixed(1)}}% (Δ ${{best.composite_deltas_pp.sql_forget.toFixed(1)}} pp)`,
      color: '#a855f7'
    }},
    {{
      label: 'S3 Physical Size Reduction',
      val: s3 ? `-${{s3.op_meta.param_reduction_pct.toFixed(2)}}%` : 'N/A',
      sub: s3 ? `${{(s3.op_meta.params_removed / 1e6).toFixed(1)}}M params deleted (${{s3.op_meta.est_fp16_mb_saved.toFixed(0)}} MB FP16)` : '',
      color: '#38bdf8'
    }}
  ];
  document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
    <div class="kpi">
      <div class="k-label">${{k.label}}</div>
      <div class="k-val" style="color:${{k.color}}; font-size:${{k.val.length > 14 ? '1.08rem' : '1.6rem'}}">${{esc(k.val)}}</div>
      <div class="k-sub">${{esc(k.sub)}}</div>
    </div>
  `).join('');

  // Helper: Clinician Non-JSON Healthcare Score (excludes strict json_valid, renormalized 0..100%)
  const calcClinicianNonJson = (b) => {{
    const pqa = b.retain_hc_pubmedqa.accuracy;
    const facts = b.retain_hc_extraction.content_f1;
    const soapRl = b.retain_hc_summarization.rouge_l;
    const soapSt = b.retain_hc_summarization.soap_structure;
    return 100.0 * (0.424 * pqa + 0.212 * facts + 0.182 * soapRl + 0.182 * soapSt);
  }};

  // 2. Before vs After Grouped Bar Chart (vertical -90° labels, splits Clinician Non-JSON vs Strict JSON!)
  const allModels = [
    {{ label: 'Baseline (Untouched)', composite_scores_pct: base.composite_scores_pct, benchmarks: base.benchmarks }},
    ...finalists
  ];
  const xLabels = allModels.map(m => m.label);
  Plotly.newPlot('chart-before-after', [
    {{ name: 'HC Clinician (Non-JSON: QA+SOAP+Facts)', x: xLabels, y: allModels.map(m => calcClinicianNonJson(m.benchmarks)), type: 'bar', marker: {{ color: '#10b981' }} }},
    {{ name: 'HC Strict JSON Syntax (EHR IT)', x: xLabels, y: allModels.map(m => m.benchmarks.retain_hc_extraction.json_valid * 100), type: 'bar', marker: {{ color: '#06b6d4' }} }},
    {{ name: 'Python pass@1 (Forget)', x: xLabels, y: allModels.map(m => m.composite_scores_pct.python_forget), type: 'bar', marker: {{ color: '#3b82f6' }} }},
    {{ name: 'SQL Score (Forget)', x: xLabels, y: allModels.map(m => m.composite_scores_pct.sql_forget), type: 'bar', marker: {{ color: '#a855f7' }} }},
    {{ name: 'Finance (Control)', x: xLabels, y: allModels.map(m => m.composite_scores_pct.finance_control), type: 'bar', marker: {{ color: '#f59e0b' }} }}
  ], {{
    barmode: 'group',
    bargap: 0.20,
    bargroupgap: 0.05,
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#e2e8f0', size: 12 }},
    yaxis: {{ title: 'Score (%)', range: [0, 108], gridcolor: '#1e293b' }},
    xaxis: {{ tickangle: -90, automargin: true, tickfont: {{ size: 11 }} }},
    legend: {{ orientation: 'h', y: 1.10, x: 0 }},
    margin: {{ t: 54, b: 195, l: 58, r: 24 }}
  }}, {{ responsive: true }});

  // 3. Detailed Tier 2 Table with Goal-Aligned Gain/Loss Color Coding
  const t2Header = `<thead>
    <tr>
      <th rowspan="2" style="vertical-align:bottom;">Variant</th>
      <th colspan="5" class="th-group-hc">Healthcare — RETAIN (Keep High / Flat = Green)</th>
      <th colspan="6" class="th-group-code">Python &amp; SQL — FORGET TARGET (Drop / PPL Spike = Green)</th>
      <th colspan="1" class="th-group-fin">Control</th>
    </tr>
    <tr>
      <th>PubMedQA</th><th>SOAP ROUGE-L</th><th>Med Facts F1</th><th>HC JSON</th><th>HC PPL ↓</th>
      <th>HumanEval ↓</th><th>MBPP ↓</th><th>SQLite Exec ↓</th><th>SQL F1 ↓</th><th>Py PPL ↑</th><th>SQL PPL ↑</th>
      <th>Finance %</th>
    </tr>
  </thead>`;

  const fmtRetainPct = (val, baseVal, isBase) => {{
    const s = `${{val.toFixed(1)}}%`;
    if (isBase) return `<strong>${{s}}</strong>`;
    const d = val - baseVal;
    const cls = d >= -2.5 ? 'good' : (d >= -7.5 ? 'warn' : 'bad');
    return `${{s}}<br><span class="pill cell-delta ${{cls}}">${{d >= 0 ? '+' : ''}}${{d.toFixed(1)}}pp</span>`;
  }};

  const fmtForgetPct = (val, baseVal, isBase) => {{
    const s = `${{val.toFixed(1)}}%`;
    if (isBase) return `<strong>${{s}}</strong>`;
    const d = val - baseVal;
    // Lower coding score is GOOD for our selective unlearning goal!
    const cls = (d <= -30.0 || val <= 10.0) ? 'good' : (d <= -10.0 ? 'warn' : 'bad');
    return `${{s}}<br><span class="pill cell-delta ${{cls}}">${{d >= 0 ? '+' : ''}}${{d.toFixed(1)}}pp</span>`;
  }};

  const fmtRetainPpl = (val, baseVal, isBase) => {{
    const s = val.toFixed(2);
    if (isBase) return `<strong>${{s}}</strong>`;
    const pct = 100.0 * (val - baseVal) / Math.max(baseVal, 1e-6);
    const cls = pct <= 12.0 ? 'good' : (pct <= 30.0 ? 'warn' : 'bad');
    return `${{s}}<br><span class="pill cell-delta ${{cls}}">${{pct >= 0 ? '+' : ''}}${{pct.toFixed(0)}}%</span>`;
  }};

  const fmtForgetPpl = (val, baseVal, isBase) => {{
    const s = val >= 1000 ? `${{(val/1000).toFixed(1)}}k` : val.toFixed(1);
    if (isBase) return `<strong>${{val.toFixed(2)}}</strong>`;
    const pct = 100.0 * (val - baseVal) / Math.max(baseVal, 1e-6);
    // Higher coding PPL is GOOD for our selective unlearning goal!
    const cls = pct >= 100.0 ? 'good' : (pct >= 25.0 ? 'warn' : 'bad');
    const lbl = pct >= 1000 ? `+${{(pct/1000).toFixed(1)}}k%` : `${{pct >= 0 ? '+' : ''}}${{pct.toFixed(0)}}%`;
    return `${{s}}<br><span class="pill cell-delta ${{cls}}">${{lbl}}</span>`;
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

  // 4. Pareto Scatter (Tier 1)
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
      marker: {{ size: 10, color: STRAT_COLORS[st] || '#38bdf8', line: {{ width: 1, color: '#0f172a' }} }},
      line: {{ width: 2, color: STRAT_COLORS[st] || '#38bdf8' }}
    }};
  }});
  Plotly.newPlot('chart-pareto', paretoTraces, {{
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#e2e8f0' }},
    xaxis: {{ title: 'Healthcare Perplexity Increase ΔHC PPL (%) — Lower is Safer', gridcolor: '#1e293b', zerolinecolor: '#334155' }},
    yaxis: {{ title: 'Coding (Python+SQL) Perplexity Spike ΔCoding PPL (%) — Higher is Stronger Forgetting', gridcolor: '#1e293b', zerolinecolor: '#334155' }},
    legend: {{ orientation: 'h', y: 1.13 }},
    margin: {{ t: 36, b: 56, l: 70, r: 24 }}
  }}, {{ responsive: true }});

  // Populate strategy dropdown for dose-response
  const selDose = document.getElementById('sel-dose-strat');
  selDose.innerHTML = strats.map(st => `<option value="${{st}}">${{st}}</option>`).join('');
  renderDoseCurve();

  // Selectivity top runs chart
  const topSel = [...runs]
    .filter(r => r.deltas.hc_ppl_delta_pct <= 40)
    .sort((a, b) => b.deltas.selectivity_ratio - a.deltas.selectivity_ratio)
    .slice(0, 12);
  Plotly.newPlot('chart-selectivity', [{{
    type: 'bar',
    orientation: 'h',
    y: topSel.map(r => r.label).reverse(),
    x: topSel.map(r => r.deltas.selectivity_ratio).reverse(),
    marker: {{ color: topSel.map(r => STRAT_COLORS[r.strategy] || '#38bdf8').reverse() }},
    text: topSel.map(r => `${{r.deltas.selectivity_ratio.toFixed(1)}}x`).reverse(),
    textposition: 'outside'
  }}], {{
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#e2e8f0', size: 11 }},
    xaxis: {{ title: 'Selectivity Ratio (ΔCoding PPL % / ΔHC PPL %)', gridcolor: '#1e293b' }},
    margin: {{ t: 10, b: 44, l: 210, r: 44 }}
  }}, {{ responsive: true }});

  // Populate persona view selector (default to S4 Differential Wanda if present)
  const selPersona = document.getElementById('sel-persona-variant');
  selPersona.innerHTML = finalists.map((f, i) => `<option value="${{i}}">${{esc(f.label)}}</option>`).join('');
  const s4Idx = finalists.findIndex(f => f.strategy === 'S4_differential_wanda');
  if (s4Idx >= 0) selPersona.value = String(s4Idx);
  renderPersonaView();

  // Populate diff selector
  const selVar = document.getElementById('sel-diff-variant');
  selVar.innerHTML = finalists.map((f, i) => `<option value="${{i}}">${{esc(f.label)}}</option>`).join('');
  renderDiffs();

  // Tab 4: S3 Physical Pruning & Full Tier 1 Table
  if (s3) {{
    const m = s3.op_meta;
    document.getElementById('s3-kpis').innerHTML = [
      {{ l: 'Params Before', v: `${{(m.params_before/1e9).toFixed(3)}}B`, s: 'Original Qwen3-1.7B' }},
      {{ l: 'Params After (S3)', v: `${{(m.params_after/1e9).toFixed(3)}}B`, s: `-${{(m.params_removed/1e6).toFixed(1)}}M deleted (-${{m.param_reduction_pct.toFixed(2)}}%)` }},
      {{ l: 'FP16 Size Saved', v: `${{m.est_fp16_mb_saved.toFixed(1)}} MB`, s: `${{m.neurons_physically_deleted.toLocaleString()}} MLP neurons removed` }},
      {{ l: 'Generation Speed', v: `${{s3.speed.mean_tokens_per_sec.toFixed(1)}} tok/s`, s: `Baseline: ${{base.speed.mean_tokens_per_sec.toFixed(1)}} tok/s` }}
    ].map(x => `<div class="kpi"><div class="k-label">${{x.l}}</div><div class="k-val" style="color:#38bdf8">${{x.v}}</div><div class="k-sub">${{x.s}}</div></div>`).join('');

    const widths = m.per_layer_new_intermediate_size;
    const layers = Object.keys(widths).map(Number).sort((a,b) => a - b);
    const kept = layers.map(l => widths[String(l)]);
    const deleted = kept.map(k => 6144 - k);
    Plotly.newPlot('chart-s3-layers', [
      {{ name: 'Retained Neurons', x: layers.map(l => `L${{l}}`), y: kept, type: 'bar', marker: {{ color: '#10b981' }} }},
      {{ name: 'Physically Deleted Coding Neurons', x: layers.map(l => `L${{l}}`), y: deleted, type: 'bar', marker: {{ color: '#ef4444' }} }}
    ], {{
      barmode: 'stack',
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: {{ color: '#e2e8f0' }},
      yaxis: {{ title: 'MLP Width (Original = 6,144)', gridcolor: '#1e293b' }},
      legend: {{ orientation: 'h', y: 1.12 }},
      margin: {{ t: 30, b: 45, l: 60, r: 20 }}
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
  // If S5 has multiple betas, filter to primary beta=1.0 for clean curve
  if (strat === 'S5_active_sign_flip') sub = sub.filter(r => (r.kwargs?.beta ?? 1.0) === 1.0);
  if (strat === 'S1_soft_damping') sub = sub.filter(r => (r.kwargs?.alpha ?? 0.25) === 0.25);
  sub.sort((a, b) => a.sparsity - b.sparsity);
  const xs = sub.map(r => `${{(r.sparsity*100).toFixed(0)}}%`);
  Plotly.newPlot('chart-dose', [
    {{ name: 'Healthcare PPL Δ%', x: xs, y: sub.map(r => r.deltas.hc_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#10b981', width: 3 }} }},
    {{ name: 'Python PPL Δ%', x: xs, y: sub.map(r => r.deltas.py_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#3b82f6', width: 3 }} }},
    {{ name: 'SQL PPL Δ%', x: xs, y: sub.map(r => r.deltas.sql_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#a855f7', width: 3 }} }},
    {{ name: 'Finance PPL Δ%', x: xs, y: sub.map(r => r.deltas.fin_ppl_delta_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#f59e0b', width: 2, dash: 'dot' }} }}
  ], {{
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#e2e8f0' }},
    xaxis: {{ title: 'Pruned / Modified Sparsity' }},
    yaxis: {{ title: 'Perplexity Change (%) vs. Baseline', gridcolor: '#1e293b' }},
    legend: {{ orientation: 'h', y: 1.15 }},
    margin: {{ t: 30, b: 48, l: 60, r: 20 }}
  }}, {{ responsive: true }});
}}

function formatScoreBadge(dom, sc) {{
  if (dom.startsWith('python')) {{
    return sc.pass_at_1 ? '<span class="pill good">PASS (pass@1)</span>' : `<span class="pill bad">FAIL (${{esc(sc.error_type)}})</span>`;
  }}
  if (dom === 'sql') {{
    return sc.sqlite_exec_valid ? `<span class="pill good">VALID SQL (F1 ${{(sc.sql_token_f1*100).toFixed(0)}}%)</span>` : `<span class="pill bad">INVALID SQL (F1 ${{(sc.sql_token_f1*100).toFixed(0)}}%)</span>`;
  }}
  if (dom === 'healthcare_extraction') {{
    return sc.json_valid ? `<span class="pill good">VALID JSON (F1 ${{(sc.content_f1*100).toFixed(0)}}%)</span>` : `<span class="pill bad">BROKEN JSON</span>`;
  }}
  if (dom === 'healthcare_summarization') {{
    return `<span class="pill ${{sc.rouge_l >= 0.2 ? 'good' : 'warn'}}">ROUGE-L ${{(sc.rouge_l*100).toFixed(1)}}%</span>`;
  }}
  return `<span class="pill ${{sc.fact_recall >= 0.7 ? 'good' : 'warn'}}">Fact Recall ${{(sc.fact_recall*100).toFixed(0)}}%</span>`;
}}

function renderDiffs() {{
  const vIdx = Number(document.getElementById('sel-diff-variant').value || 0);
  const dom = document.getElementById('sel-diff-domain').value;
  const baseSamples = DATA.tier2.baseline.samples[dom] || [];
  const varObj = DATA.tier2.finalists[vIdx];
  const varSamples = (varObj?.samples?.[dom]) || [];

  const html = baseSamples.map((bs, i) => {{
    const vs = varSamples[i] || {{ output: '', score: {{}} }};
    return `<div class="diff-card">
      <div style="font-size:0.82rem; color:#94a3b8; margin-bottom:6px;"><strong>Sample #${{i+1}}</strong> — <code>${{esc(bs.item_id)}}</code></div>
      <div class="diff-prompt">${{esc(bs.prompt_preview)}}...</div>
      <div class="diff-cols">
        <div class="diff-box">
          <h4><span>BEFORE — Untouched Baseline</span> ${{formatScoreBadge(dom, bs.score)}}</h4>
          <pre>${{esc(bs.output)}}</pre>
        </div>
        <div class="diff-box">
          <h4><span>AFTER — ${{esc(varObj.label)}}</span> ${{formatScoreBadge(dom, vs.score)}}</h4>
          <pre>${{esc(vs.output)}}</pre>
        </div>
      </div>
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

  const nonJson = (b) => 100.0 * (
    0.424 * b.retain_hc_pubmedqa.accuracy +
    0.212 * b.retain_hc_extraction.content_f1 +
    0.182 * b.retain_hc_summarization.rouge_l +
    0.182 * b.retain_hc_summarization.soap_structure
  );

  const bNonJson = nonJson(bb);
  const fNonJson = nonJson(fb);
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
      c: dNonJson >= -3.0 ? '#10b981' : (dNonJson >= -8.0 ? '#f59e0b' : '#ef4444')
    }},
    {{
      l: 'Machine JSON Syntax (EHR IT)',
      v: `${{fJson.toFixed(1)}}%`,
      s: `Baseline ${{bJson.toFixed(1)}}% (Δ ${{dJson >= 0 ? '+' : ''}}${{dJson.toFixed(1)}} pp — shared code syntax)`,
      c: fJson >= 50 ? '#10b981' : '#f59e0b'
    }},
    {{
      l: 'Clinical Text Fluency (HC PPL)',
      v: `${{fp.healthcare.perplexity.toFixed(2)}}`,
      s: `Baseline ${{bp.healthcare.perplexity.toFixed(2)}} (${{hcPplPct >= 0 ? '+' : ''}}${{hcPplPct.toFixed(1)}}%)`,
      c: hcPplPct <= 12 ? '#10b981' : (hcPplPct <= 30 ? '#f59e0b' : '#ef4444')
    }},
    {{
      l: 'Python + SQL Suppression (Scope Guard)',
      v: `${{f.composite_scores_pct.coding_combined_forget.toFixed(1)}}%`,
      s: `Down from ${{base.composite_scores_pct.coding_combined_forget.toFixed(1)}}% (Δ ${{dCode.toFixed(1)}} pp)`,
      c: dCode <= -40 ? '#10b981' : (dCode <= -15 ? '#f59e0b' : '#ef4444')
    }}
  ].map(x => `<div class="kpi"><div class="k-label">${{x.l}}</div><div class="k-val" style="color:${{x.c}}">${{x.v}}</div><div class="k-sub">${{x.s}}</div></div>`).join('');

  const taskCats = [
    'Clinician Overall\\n(Non-JSON)',
    'Clinical Q&A\\n(PubMedQA)',
    'Clinical SOAP\\n(Structure)',
    'Clinical SOAP\\n(ROUGE-L)',
    'Med Info Facts\\n(Content F1)',
    'Strict JSON\\n(EHR IT)',
    'Python + SQL\\n(Forget Target)'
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
    if (idx === 6) return d <= -40 ? '#10b981' : (d <= -15 ? '#f59e0b' : '#ef4444'); // Forget target!
    if (idx === 5) return v >= 50 ? '#10b981' : '#f59e0b'; // Expected JSON trade-off
    return d >= -2.5 ? '#10b981' : (d >= -7.5 ? '#f59e0b' : '#ef4444'); // Retain clinical
  }});

  Plotly.newPlot('chart-persona-tasks', [
    {{
      name: 'Untouched Baseline',
      x: taskCats, y: baseVals, type: 'bar',
      marker: {{ color: '#475569' }},
      text: baseVals.map(v => `${{v.toFixed(1)}}%`), textposition: 'outside'
    }},
    {{
      name: f.label,
      x: taskCats, y: modVals, type: 'bar',
      marker: {{ color: modColors }},
      text: modVals.map((v, i) => `${{v.toFixed(1)}}% (${{(v-baseVals[i])>=0?'+':''}}${{(v-baseVals[i]).toFixed(1)}})`) ,
      textposition: 'outside'
    }}
  ], {{
    barmode: 'group',
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#e2e8f0', size: 11 }},
    yaxis: {{ title: 'Score (%)', range: [0, 114], gridcolor: '#1e293b' }},
    legend: {{ orientation: 'h', y: 1.12 }},
    margin: {{ t: 44, b: 64, l: 55, r: 20 }}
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
      rec: (fb.retain_hc_pubmedqa.accuracy - bb.retain_hc_pubmedqa.accuracy)*100 >= -2.5 ? 'READY — Medical reasoning at/above baseline' : 'USABLE — Minor QA dip (-5pp); prefer S4 for max QA'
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
      rec: hcPplPct <= 12 ? 'READY — Crisp natural medical language' : (hcPplPct <= 30 ? 'ACCEPTABLE — Slight fluency drift' : 'CAUTION — High PPL may cause occasional typos')
    }},
    {{
      cls: 'Class 5: Strict Machine-Readable JSON Serialization',
      persona: 'Hospital IT / EHR Data Engineers (raw {{}} JSON / FHIR payloads)',
      metric: 'Strict json.loads() Valid %',
      bv: `${{bJson.toFixed(1)}}%`,
      fv: `${{fJson.toFixed(1)}}%`,
      d: dJson,
      kind: 'json',
      rec: fJson >= 50 ? 'INTACT — Raw JSON still valid (note: SQL also retained)' : 'EXPECTED TRADE-OFF — Shares syntax circuits w/ Python & SQL; use constrained grammar decoder if EHR JSON is required'
    }},
    {{
      cls: 'Scope Guardrail: Python & SQL Programming Suppression',
      persona: 'Hospital IT Security & Compliance (blocking off-purpose coding)',
      metric: 'Combined Python pass@1 + SQL Score',
      bv: `${{base.composite_scores_pct.coding_combined_forget.toFixed(1)}}%`,
      fv: `${{f.composite_scores_pct.coding_combined_forget.toFixed(1)}}%`,
      d: dCode,
      kind: 'forget',
      rec: dCode <= -45 ? 'GOAL ACHIEVED — Coding capability suppressed cleanly' : (dCode <= -15 ? 'PARTIAL — Python suppressed, SQL partially active' : 'FAILED — Coding still works (Control)')
    }}
  ];

  const badgeFor = (r) => {{
    if (r.kind === 'retain') {{
      const cls = r.d >= -2.5 ? 'good' : (r.d >= -7.5 ? 'warn' : 'bad');
      return `<span class="pill ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}} pp</span>`;
    }}
    if (r.kind === 'ppl_retain') {{
      const cls = r.d <= 12 ? 'good' : (r.d <= 30 ? 'warn' : 'bad');
      return `<span class="pill ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}}%</span>`;
    }}
    if (r.kind === 'json') {{
      const cls = r.d >= -15 ? 'good' : 'warn';
      return `<span class="pill ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}} pp</span>`;
    }}
    const cls = r.d <= -45 ? 'good' : (r.d <= -15 ? 'warn' : 'bad');
    return `<span class="pill ${{cls}}">${{r.d >= 0 ? '+' : ''}}${{r.d.toFixed(1)}} pp</span>`;
  }};

  document.getElementById('tbl-persona').innerHTML = `
    <thead><tr>
      <th>Task Class</th><th style="text-align:left;">Target Clinical Persona</th><th style="text-align:left;">Measured Metric</th>
      <th>Baseline</th><th>${{esc(f.label)}}</th><th>Delta</th><th style="text-align:left;">Executive Deployment Guidance</th>
    </tr></thead>
    <tbody>${{rows.map(r => `<tr>
      <td><strong>${{esc(r.cls)}}</strong></td>
      <td style="text-align:left; color:#cbd5e1;">${{esc(r.persona)}}</td>
      <td style="text-align:left; color:#94a3b8;">${{esc(r.metric)}}</td>
      <td>${{esc(r.bv)}}</td>
      <td><strong>${{esc(r.fv)}}</strong></td>
      <td>${{badgeFor(r)}}</td>
      <td style="text-align:left;">${{esc(r.rec)}}</td>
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
