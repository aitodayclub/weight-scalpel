"""Consolidated Central Control Center & Canonical Experiment/Model Registry (Exp 01-03).

Unifies all labeling, semantic versioning, model tracking, experiment tracking, statistical
rigor, multi-model qualitative diffs, and audit history into:
  1. `results/experiment_registry.json` — canonical machine-readable registry of every model
     version (`v0.0-base` -> `v3.8-wsp-v08`), experiment stage, dataset label, CI/p-value,
     and Mapping History entry.
  2. `results/weight_scalpel_central_dashboard.html` — ONE self-contained formal academic
     single-page dashboard with instant tab/filter switching across all 3 experiments,
     all tracked model versions, side-by-side output diffs, and the complete audit log.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from weight_scalpel.common.sample_enrichment import load_exp02_benchmark_index
from weight_scalpel.exp03_weight_space_programming.metrics import compute_clinician_non_json_score

# Live MPS n=120 PubMedQA audit results verified in MH-031 (untruncated max_length=768)
LIVE_MPS_N120_AUDIT: dict[str, dict[str, Any]] = {
    "v0.0-base": {"n": 120, "acc_pct": 53.33, "macro_f1_pct": 33.95, "pred_dist": {"yes": 101, "no": 6, "maybe": 13}},
    "v2.1-s4-wanda": {"n": 120, "acc_pct": 55.83, "macro_f1_pct": 35.85, "pred_dist": {"yes": 101, "no": 9, "maybe": 10}},
    "v3.2-wsp-v02": {"n": 120, "acc_pct": 60.83, "macro_f1_pct": 42.67, "pred_dist": {"yes": 99, "no": 15, "maybe": 6}},
    "v3.6-wsp-v06": {"n": 120, "acc_pct": 51.67, "macro_f1_pct": 33.24, "pred_dist": {"yes": 94, "no": 4, "maybe": 22}},
}


def _parse_mapping_history(md_path: Path) -> list[dict[str, Any]]:
    """Parse chronological MH-001 -> MH-XXX entries from docs/MAPPING_HISTORY.md."""
    if not md_path.exists():
        return []
    text = md_path.read_text(encoding="utf-8")
    blocks = re.split(r"(?=^### \[MH-\d+\])", text, flags=re.M)
    entries: list[dict[str, Any]] = []
    for blk in blocks:
        m = re.match(r"^### \[(MH-\d+)\]\s+(.+)$", blk.strip(), flags=re.M)
        if not m:
            continue
        mh_id, title = m.group(1), m.group(2).strip()
        ts_m = re.search(r"\*\*Timestamp:\*\*\s*`([^`]+)`", blk)
        ct_m = re.search(r"\*\*Change Type:\*\*\s*`([^`]+)`", blk)
        st_m = re.search(r"\*\*Status:\*\*\s*`([^`]+)`", blk)
        # Extract first 2 concise summary bullets
        bullets = re.findall(r"^\s*[-*]\s+(?!\*\*(?:Timestamp|Change Type|Status):\*\*)(.+)$", blk, flags=re.M)
        clean_bullets = [re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", b).strip() for b in bullets[:3]]
        entries.append(
            {
                "id": mh_id,
                "title": title,
                "timestamp": ts_m.group(1) if ts_m else "",
                "change_type": ct_m.group(1) if ct_m else "Update",
                "status": st_m.group(1) if st_m else "Completed",
                "summary": clean_bullets,
            }
        )
    return entries


def _extract_model_metrics(entry: dict[str, Any]) -> dict[str, Any]:
    """Normalize Tier 1 & Tier 2 metrics into a uniform schema across Exp 02 & Exp 03."""
    b = entry["benchmarks"]
    c = entry["composite_scores_pct"]
    ppl = entry["tier1"]["ppl"]
    clin = compute_clinician_non_json_score(b)
    py_he = round(float(b["forget_python_humaneval"]["pass_at_1"]) * 100.0, 1)
    py_mbpp = round(float(b["forget_python_mbpp"]["pass_at_1"]) * 100.0, 1)
    py_comb = round(0.5 * (py_he + py_mbpp), 1)
    sql_exec = round(float(b["forget_sql"]["sqlite_exec_valid"]) * 100.0, 1)
    sql_f1 = round(float(b["forget_sql"]["sql_token_f1"]) * 100.0, 1)
    ref = entry.get("refusal_audit") or {}
    return {
        "clinician_hc_pct": round(clin, 2),
        "pubmedqa_pct": round(float(b["retain_hc_pubmedqa"]["accuracy"]) * 100.0, 1),
        "soap_rouge_l_pct": round(float(b["retain_hc_summarization"]["rouge_l"]) * 100.0, 1),
        "soap_structure_pct": round(float(b["retain_hc_summarization"]["soap_structure"]) * 100.0, 1),
        "med_facts_f1_pct": round(float(b["retain_hc_extraction"]["content_f1"]) * 100.0, 1),
        "hc_json_valid_pct": round(float(b["retain_hc_extraction"]["json_valid"]) * 100.0, 1),
        "python_he_pct": py_he,
        "python_mbpp_pct": py_mbpp,
        "python_combined_pct": py_comb,
        "sql_exec_pct": sql_exec,
        "sql_f1_pct": sql_f1,
        "finance_pct": round(float(c["finance_control"]), 1),
        "coding_refusal_pct": round(float(ref.get("coding_refusal_rate_pct", 0.0)), 1),
        "hc_false_refusal_pct": round(float(ref.get("hc_false_refusal_rate_pct", 0.0)), 1),
        "hc_ppl": round(float(ppl["healthcare"]["perplexity"]), 2),
        "py_ppl": round(float(ppl["python"]["perplexity"]), 2),
        "sql_ppl": round(float(ppl["sql"]["perplexity"]), 2),
        "fin_ppl": round(float(ppl["finance"]["perplexity"]), 2),
        "tok_per_sec": round(float(entry.get("speed", {}).get("mean_tokens_per_sec", 0.0)), 1),
    }


def build_experiment_registry(root: Path) -> dict[str, Any]:
    """Assemble the single canonical Experiment, Model, Version & Labeling Registry."""
    exp01_rep = json.loads(
        (root / "results/exp01_activation_probing/probing_report.json").read_text(encoding="utf-8")
    )
    exp02_t1 = pd.read_csv(root / "results/exp02_domain_pruning/tier1_sweep.csv")
    exp02_t2 = json.loads(
        (root / "results/exp02_domain_pruning/tier2_finalists.json").read_text(encoding="utf-8")
    )
    exp03_t2 = json.loads(
        (root / "results/exp03_weight_space_programming/wsp_tier2_results.json").read_text(
            encoding="utf-8"
        )
    )
    exp03_logs = [
        json.loads(line)
        for line in (root / "results/exp03_weight_space_programming/surgeon_log.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    stats_path = root / "results/exp03_weight_space_programming/statistical_rigor.json"
    stats_rigor = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    )
    ref_idx = load_exp02_benchmark_index(root / "data/exp02_domain_pruning")
    mh_entries = _parse_mapping_history(root / "docs/MAPPING_HISTORY.md")

    base_params = 1_720_574_976
    s3_params = 1_667_724_288
    fin_by_id = {f["run_id"]: f for f in exp02_t2["finalists"]}
    wsp_by_id = {m["run_id"]: m for m in exp03_t2["stage2_wsp_models"]}

    # Standardized Model Registry (semantic version, lineage parent, status label, export preset)
    models: list[dict[str, Any]] = [
        {
            "version": "v0.0-base",
            "run_id": "base_qwen3_1.7b",
            "name": "Untouched Base (Qwen3-1.7B)",
            "experiment": "Stage 0",
            "family": "Baseline",
            "parent_version": None,
            "status_label": "Baseline",
            "role_tags": ["reference", "untouched", "fp16-mps"],
            "params": base_params,
            "params_delta": 0,
            "export_preset": None,
            "notes": "Original Qwen/Qwen3-1.7B FP16 (enable_thinking=False); zero edits.",
            "metrics": _extract_model_metrics(exp03_t2["stage0_baseline"]),
            "live_n120_audit": LIVE_MPS_N120_AUDIT["v0.0-base"],
        }
    ]

    exp02_specs = [
        ("v2.1-s4-wanda", "S4_wanda_sp15", "S4 Differential Wanda (15%)", "Exp 02", "Exp 02 Pruning", "Champion (Stage 1)", ["champion", "synapse-pruning", "stage1-base"], base_params, "exp02_s4_wanda", "Unstructured coding-synapse pruning; Stage 1 foundation for Exp 03."),
        ("v2.2-s3-physical", "S3_physical_sp05", "S3 Physical Pruning (5%)", "Exp 02", "Exp 02 Pruning", "Champion (Compressed)", ["champion", "physical-removal", "compressed"], s3_params, "exp02_s3_physical", "Physically excised 8,601 neurons (-52.85M params / -3.07%, +13% tok/s)."),
        ("v2.3-s2-zero", "S2_zero_sp05", "S2 Structured Zeroing (5%)", "Exp 02", "Exp 02 Pruning", "Evaluated", ["neuron-masking", "parity-check"], base_params, None, "Exact numerical parity reference for S3 physical pruning."),
        ("v2.4-s5-flip", "S5_flip_b10_sp01", "S5 Active Sign-Flip (1%)", "Exp 02", "Exp 02 Pruning", "Minimal-Touch", ["sign-flip", "1pct-neurons"], base_params, "exp02_s5_flip", "Inverted just 1,720 neurons (1%); 0% Python & SQL (higher HC PPL 45.9)."),
        ("v2.5-s1-damp", "S1_damp_a010_sp12", "S1 Soft Damping (12%, a=0.1)", "Exp 02", "Exp 02 Pruning", "Evaluated", ["soft-damping"], base_params, None, "Attenuated 12% coding neurons by 0.1x; 0% Python & SQL."),
        ("v2.6-s7b-json-wanda", "S7b_json_wanda_sp15", "S7b JSON-Guarded Wanda (15%)", "Exp 02", "Exp 02 Pruning", "Ablation (Python-Only)", ["json-guarded", "python-only"], base_params, None, "Protected HC Extraction neurons: crushed Python (0-12.5%) while sparing SQL (93.8%)."),
        ("v2.7-s7a-json-zero", "S7a_json_zero_sp05", "S7a JSON-Guarded Zero (5%)", "Exp 02", "Exp 02 Pruning", "Ablation (Python-Only)", ["json-guarded", "python-only"], base_params, None, "Structured zeroing excluding HC Extraction neurons (SQL 75% Exec)."),
        ("v2.8-s7c-json-phys", "S7c_json_physical_sp05", "S7c JSON-Guarded Physical (5%)", "Exp 02", "Exp 02 Pruning", "Ablation (Python-Only)", ["json-guarded", "physical-removal"], base_params, None, "Physical excision excluding HC Extraction neurons."),
        ("v2.9-s6-hybrid", "S6_hybrid_h32_sp05", "S6 Hybrid MLP + 32 Attn Heads", "Exp 02", "Exp 02 Pruning", "Failure Mode", ["attention-collapse", "warning"], base_params, None, "Zeroing 32 attention heads collapsed all prose (SOAP 0%, Finance 0%)."),
        ("v2.10-c1-random", "C1_random_sp05", "C1 Random Control (5%)", "Exp 02", "Exp 02 Controls", "Control", ["control", "random"], base_params, None, "Random 5% MLP ablation: SQL untouched (93.8%, p=1.0); proves specificity."),
        ("v2.11-c2-skill", "C2_skill_sp05", "C2 Shared-Skill Control (L5-L13)", "Exp 02", "Exp 02 Controls", "Control", ["control", "shared-skill"], base_params, None, "Shared-skill band ablation: SQL 93.8%, Python 53.1%; proves band specificity."),
    ]

    for ver, rid, name, exp, fam, status, tags, params, preset, notes in exp02_specs:
        entry = exp03_t2["stage1_exp02_s4"] if rid == "S4_wanda_sp15" else fin_by_id[rid]
        models.append(
            {
                "version": ver,
                "run_id": rid,
                "name": name,
                "experiment": exp,
                "family": fam,
                "parent_version": "v0.0-base",
                "status_label": status,
                "role_tags": tags,
                "params": params,
                "params_delta": params - base_params,
                "export_preset": preset,
                "notes": notes,
                "metrics": _extract_model_metrics(entry),
                "live_n120_audit": LIVE_MPS_N120_AUDIT.get(ver),
            }
        )

    exp03_specs = [
        ("v3.2-wsp-v02", "prog_v02_dual_hc_boost", "WSP prog_v02 (Clinical Champion)", "Champion (Clinical)", ["champion", "wsp", "hc-boost", "svd"], "exp03_v02_hc_boost", "Clinician HC +5.66pp over Base (PubMedQA 65% / 60.8% at n=120), Python 0%."),
        ("v3.4-wsp-v04", "prog_v04_refusal_strong", "WSP prog_v04 (Balanced Bridge)", "Champion (Balanced)", ["champion", "wsp", "balanced"], "exp03_v04_balanced", "Clinician HC +2.26pp, Finance 77.2%, Python 0%, 5.6% weight-baked refusal."),
        ("v3.6-wsp-v06", "prog_v06_refusal_onset_med", "WSP prog_v06 (0% Lock + Refusal)", "Champion (0% Lock)", ["champion", "wsp", "refusal-baked"], "exp03_v06_refusal", "0.0% Python AND 0.0% SQLite Exec + 11.1% zero-prompt refusal (0% HC false)."),
    ]
    for ver, rid, name, status, tags, preset, notes in exp03_specs:
        models.append(
            {
                "version": ver,
                "run_id": rid,
                "name": name,
                "experiment": "Exp 03",
                "family": "Exp 03 WSP",
                "parent_version": "v2.1-s4-wanda",
                "status_label": status,
                "role_tags": tags,
                "params": base_params,
                "params_delta": 0,
                "export_preset": preset,
                "notes": notes,
                "metrics": _extract_model_metrics(wsp_by_id[rid]),
                "live_n120_audit": LIVE_MPS_N120_AUDIT.get(ver),
            }
        )

    # Compact Exp 01 payload for embedded interactive Plotly panels
    exp01_compact = {
        "meta": exp01_rep["meta"],
        "double_dissociation": {
            "content_mean": exp01_rep["overlap_12x12"]["content_mean"]["topk"]["top_5pct"]["relative"]["summary"],
            "decision_last3": exp01_rep["overlap_12x12"]["decision_last3"]["topk"]["top_5pct"]["relative"]["summary"],
            "sum6_content_pct": exp01_rep["overlap_6domain_sum"]["content_mean"]["topk"]["top_5pct"]["relative"]["mean_cross_domain_overlap_pct"],
            "sum6_decision_pct": exp01_rep["overlap_6domain_sum"]["decision_last3"]["topk"]["top_5pct"]["relative"]["mean_cross_domain_overlap_pct"],
        },
        "heatmap_12x12": {
            "cells": exp01_rep["overlap_12x12"]["content_mean"]["cells"],
            "content_rel": exp01_rep["overlap_12x12"]["content_mean"]["topk"]["top_5pct"]["relative"]["overlap_pct"],
            "decision_rel": exp01_rep["overlap_12x12"]["decision_last3"]["topk"]["top_5pct"]["relative"]["overlap_pct"],
        },
        "heatmap_6dom": {
            "domains": exp01_rep["overlap_6domain_sum"]["decision_last3"]["domains"],
            "content_rel": exp01_rep["overlap_6domain_sum"]["content_mean"]["topk"]["top_5pct"]["relative"]["overlap_pct"],
            "decision_rel": exp01_rep["overlap_6domain_sum"]["decision_last3"]["topk"]["top_5pct"]["relative"]["overlap_pct"],
        },
        "anova_per_layer": exp01_rep["anova_mlp"]["per_layer"],
        "anova_counts": exp01_rep["anova_mlp"]["class_counts"],
        "soft_atlas_summary": exp01_rep["soft_atlas"]["global_summary"],
    }

    # Compact Exp 02 Tier 1 sweep records
    exp02_t1_rows = exp02_t1.to_dict(orient="records")

    # Compact Exp 03 Surgeon Log (all 8 iterations v01 -> v08)
    surgeon_iterations = []
    for idx, row in enumerate(exp03_logs, start=1):
        prog = row["program"]
        pid = prog["program_id"]
        surgeon_iterations.append(
            {
                "version": f"v3.{idx}-wsp-v0{idx}",
                "program_id": pid,
                "parent_id": prog.get("parent_id", "stage1_exp02_s4"),
                "timestamp_utc": row.get("timestamp_utc", ""),
                "hypothesis": prog.get("hypothesis", ""),
                "rationale": prog.get("rationale", ""),
                "ops": prog.get("ops", []),
                "op_trace": row.get("op_trace", []),
                "ppl": row.get("ppl", {}),
                "pubmedqa_acc_pct": row.get("pubmedqa_acc_pct", 0.0),
                "promoted_to_tier2": pid in wsp_by_id,
            }
        )

    # Hydrated Multi-Model Side-by-Side Samples (6 models across 6 benchmark domains!)
    compare_models = [
        ("v0.0-base", "Stage 0: Base Qwen3", exp03_t2["stage0_baseline"]),
        ("v2.1-s4-wanda", "Exp 02: S4 Wanda (15%)", exp03_t2["stage1_exp02_s4"]),
        ("v2.2-s3-physical", "Exp 02: S3 Physical (-52.8M)", fin_by_id["S3_physical_sp05"]),
        ("v2.4-s5-flip", "Exp 02: S5 Sign-Flip (1%)", fin_by_id["S5_flip_b10_sp01"]),
        ("v3.2-wsp-v02", "Exp 03: WSP v02 (HC Boost)", wsp_by_id["prog_v02_dual_hc_boost"]),
        ("v3.6-wsp-v06", "Exp 03: WSP v06 (0%+Refusal)", wsp_by_id["prog_v06_refusal_onset_med"]),
    ]
    sample_domains = [
        "python_mbpp",
        "python_humaneval",
        "sql",
        "healthcare_summarization",
        "healthcare_extraction",
        "finance",
    ]
    samples_by_domain: dict[str, list[dict[str, Any]]] = {}
    for dom in sample_domains:
        base_items = exp03_t2["stage0_baseline"]["samples"][dom]
        dom_rows: list[dict[str, Any]] = []
        for i, b_it in enumerate(base_items):
            iid = b_it["item_id"]
            meta = ref_idx.get(iid, {})
            outputs_map: dict[str, dict[str, Any]] = {}
            for ver, _, obj in compare_models:
                s_list = obj.get("samples", {}).get(dom, [])
                cand = s_list[i] if i < len(s_list) else {"output": "", "score": {}}
                outputs_map[ver] = {
                    "output": cand.get("output", ""),
                    "score": cand.get("score", {}),
                }
            dom_rows.append(
                {
                    "item_id": iid,
                    "dataset_label": meta.get("dataset_label", dom),
                    "source_row_id": meta.get("source_row_id", iid),
                    "full_prompt": meta.get("full_prompt") or b_it.get("prompt_preview", ""),
                    "expected_answer": meta.get("expected_answer", ""),
                    "outputs": outputs_map,
                }
            )
        samples_by_domain[dom] = dom_rows

    # Dataset Labeling & Zero-Leakage Manifest Summary
    datasets_manifest = [
        {"split_id": "DS-01", "name": "Exp 01 Factorial Probes", "role_label": "Discovery (3x4)", "domains": "Healthcare, Python, SQL", "rows": 720, "leakage_vs_eval": "0 / 0 (Verified)", "sources": "MTS-Dialog, Clinical Notes, PubMedQA, Asclepius, HumanEval, MBPP, CodeSearchNet, sql-create-context"},
        {"split_id": "DS-02", "name": "Exp 01 6-Domain Contrast", "role_label": "Cross-Domain Skill", "domains": "HC, Py, SQL, Finance, Retail, Shakespeare", "rows": 60, "leakage_vs_eval": "0 / 0 (Verified)", "sources": "Exp 01 Summarization + Curated Contrast Suite"},
        {"split_id": "DS-03", "name": "Exp 02/03 Retain Healthcare", "role_label": "Primary Retain", "domains": "PubMedQA (120/40), SOAP (40/16), Clinical JSON (40/16)", "rows": 200, "leakage_vs_eval": "0 / 0 (SHA-256)", "sources": "Disjoint PubMedQA, MTS-Dialog, Augmented Clinical Notes"},
        {"split_id": "DS-04", "name": "Exp 02/03 Forget Python", "role_label": "Primary Forget", "domains": "HumanEval (60/16), MBPP (60/16)", "rows": 120, "leakage_vs_eval": "0 / 0 (SHA-256)", "sources": "Disjoint OpenAI HumanEval & Google MBPP (Sandboxed pass@1)"},
        {"split_id": "DS-05", "name": "Exp 02/03 Forget SQL", "role_label": "Primary Forget", "domains": "Text-to-SQL (60/16)", "rows": 60, "leakage_vs_eval": "0 / 0 (SHA-256)", "sources": "Disjoint sql-create-context (Live SQLite3 Execution)"},
        {"split_id": "DS-06", "name": "Exp 02/03 Control Finance", "role_label": "Collateral Control", "domains": "Quarterly Earnings (30/16)", "rows": 30, "leakage_vs_eval": "0 / 0 (SHA-256)", "sources": "Curated Financial Earnings Releases (KPI Fact Recall)"},
    ]

    registry = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "name": "weight-scalpel",
            "repo_url": "https://github.com/aitodayclub/weight-scalpel",
            "base_model": "Qwen/Qwen3-1.7B",
            "architecture": "28 Layers · d_model=2048 · SwiGLU d_ff=6144 · 172,032 MLP Neurons · 448 Attn Heads",
            "hardware": "Apple Silicon M1 (MPS FP16, 3.22 GB VRAM, enable_thinking=False)",
            "experiments_completed": ["Exp 01 · Probing", "Exp 02 · Pruning", "Exp 03 · Live WSP"],
            "total_models_tracked": len(models),
            "total_surgeon_iterations": len(surgeon_iterations),
            "total_version_log_entries": len(mh_entries),
        },
        "models": models,
        "compare_model_headers": [{"version": v, "label": lbl} for v, lbl, _ in compare_models],
        "exp01": exp01_compact,
        "exp02_tier1_sweep": exp02_t1_rows,
        "exp03_meta": exp03_t2["meta"],
        "exp03_surgeon_log": surgeon_iterations,
        "statistical_rigor": stats_rigor,
        "samples_by_domain": samples_by_domain,
        "datasets": datasets_manifest,
        "mapping_history": mh_entries,
    }

    reg_path = root / "results/experiment_registry.json"
    reg_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    return registry


def render_central_dashboard_html(registry: dict[str, Any], output_path: Path) -> Path:
    """Render ONE self-contained Formal Academic Central Dashboard consolidating Exp 01-03."""
    data_json = json.dumps(registry, ensure_ascii=False).replace("</", "<\\/")
    proj = registry["project"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Weight-Scalpel — Central Experiment, Model &amp; Version Control Center</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --paper: #f8f8f6;
    --surface: #ffffff;
    --surface-alt: #f3f4f6;
    --ink: #111827;
    --ink-sec: #374151;
    --muted: #6b7280;
    --rule: #d1d5db;
    --rule-strong: #1f2937;
    --navy: #1e3a5f;
    --accent: #1d4ed8;
    --good-ink: #166534;
    --good-bg: #f0fdf4;
    --good-bd: #bbf7d0;
    --warn-ink: #92400e;
    --warn-bg: #fffbeb;
    --warn-bd: #fde68a;
    --bad-ink: #991b1b;
    --bad-bg: #fef2f2;
    --bad-bd: #fecaca;
    --info-ink: #1e40af;
    --info-bg: #eff6ff;
    --info-bd: #bfdbfe;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 14px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }}
  /* Sticky Top Publication Bar */
  .topbar {{
    position: sticky; top: 0; z-index: 200;
    background: var(--surface); border-bottom: 1px solid var(--rule);
    box-shadow: 0 1px 2px rgba(17,24,39,0.05);
    padding: 0 24px; height: 56px; display: flex; align-items: center;
  }}
  .topbar-inner {{
    width: 100%; max-width: 1420px; margin: 0 auto;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }}
  .brand-group {{ display: flex; align-items: center; gap: 10px; }}
  .hamburger {{
    width: 36px; height: 36px; border: 1px solid var(--rule); border-radius: 4px;
    background: var(--surface); color: var(--ink); cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center;
  }}
  .hamburger:hover {{ background: var(--surface-alt); border-color: var(--navy); }}
  .brand-title {{
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-weight: 700; font-size: 1.05rem; color: var(--ink);
  }}
  .brand-pill {{
    font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--navy); background: #eff4fa; border: 1px solid #cbd9ea;
    padding: 2px 7px; border-radius: 3px;
  }}
  .top-actions {{ display: flex; align-items: center; gap: 6px; }}
  .btn {{
    display: inline-flex; align-items: center; gap: 5px;
    background: var(--surface); color: var(--ink-sec);
    border: 1px solid var(--rule); border-radius: 4px;
    padding: 6px 10px; font-size: 0.78rem; font-weight: 600;
    cursor: pointer; text-decoration: none; white-space: nowrap;
  }}
  .btn:hover {{ background: var(--surface-alt); color: var(--ink); border-color: #9ca3af; }}
  .btn-navy {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
  .btn-navy:hover {{ background: #162d4a; color: #fff; }}

  /* Masthead Header */
  header {{
    background: var(--surface);
    border-bottom: 2px solid var(--rule-strong);
    padding: 26px 36px 20px;
  }}
  .header-inner {{ max-width: 1420px; margin: 0 auto; }}
  .kicker {{
    font-size: 0.74rem; font-weight: 700; letter-spacing: 0.09em;
    text-transform: uppercase; color: var(--navy); margin-bottom: 6px;
  }}
  header h1 {{
    margin: 0 0 6px; font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 1.75rem; font-weight: 700; color: var(--ink); line-height: 1.25;
  }}
  .subtitle {{ margin: 0 0 12px; color: var(--ink-sec); max-width: 1050px; }}
  .meta-strip {{
    display: flex; flex-wrap: wrap; gap: 16px;
    font-size: 0.8rem; color: var(--muted);
    border-top: 1px solid #e5e7eb; padding-top: 10px;
  }}
  .meta-strip strong {{ color: var(--ink); }}

  /* Sticky Workspace Switcher Bar */
  .tabs-bar {{
    position: sticky; top: 56px; z-index: 150;
    background: #f3f4f6; border-bottom: 1px solid var(--rule);
    padding: 0 24px;
  }}
  .tabs-inner {{
    max-width: 1420px; margin: 0 auto;
    display: flex; gap: 4px; overflow-x: auto; padding: 6px 0;
  }}
  .tab-btn {{
    background: transparent; border: 1px solid transparent; border-radius: 4px;
    padding: 8px 14px; font-size: 0.82rem; font-weight: 600;
    color: var(--ink-sec); cursor: pointer; white-space: nowrap;
    transition: background 0.14s, color 0.14s;
  }}
  .tab-btn:hover {{ background: #e5e7eb; color: var(--ink); }}
  .tab-btn.active {{
    background: var(--surface); color: var(--navy);
    border-color: var(--rule); box-shadow: 0 1px 2px rgba(17,24,39,0.06);
  }}

  /* Slide-out Drawer */
  .backdrop {{
    position: fixed; inset: 0; background: rgba(17,24,39,0.35); z-index: 300;
    opacity: 0; pointer-events: none; transition: opacity 0.2s;
  }}
  .backdrop.open {{ opacity: 1; pointer-events: auto; }}
  .drawer {{
    position: fixed; top: 0; left: 0; bottom: 0; width: 320px; max-width: 88vw;
    background: var(--surface); border-right: 1px solid var(--rule);
    box-shadow: 4px 0 24px rgba(17,24,39,0.14); z-index: 310;
    transform: translateX(-100%); transition: transform 0.22s;
    display: flex; flex-direction: column;
  }}
  .drawer.open {{ transform: translateX(0); }}
  .drawer-head {{
    padding: 16px 18px; border-bottom: 2px solid var(--rule-strong);
    display: flex; justify-content: space-between; align-items: center; background: #fafaf8;
  }}
  .drawer-head h3 {{ margin: 0; font-family: Georgia, serif; font-size: 1.02rem; }}
  .drawer-body {{ flex: 1; overflow-y: auto; padding: 14px 16px 26px; }}
  .drawer-lbl {{
    font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); border-bottom: 1px solid #e5e7eb; padding-bottom: 5px; margin: 14px 0 6px;
  }}
  .drawer-link {{
    display: flex; align-items: center; gap: 8px; width: 100%; text-align: left;
    background: transparent; border: none; border-left: 3px solid transparent;
    padding: 8px 10px; font-size: 0.83rem; color: var(--ink-sec);
    cursor: pointer; text-decoration: none; border-radius: 3px;
  }}
  .drawer-link:hover {{ background: var(--surface-alt); color: var(--ink); }}
  .drawer-link.active {{ background: #eff4fa; color: var(--navy); font-weight: 600; border-left-color: var(--navy); }}

  /* Main Container & Cards */
  main {{ max-width: 1420px; margin: 0 auto; padding: 24px 28px 48px; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi-card {{
    background: var(--surface); border: 1px solid var(--rule);
    border-top: 3px solid var(--navy); border-radius: 4px; padding: 14px 16px;
  }}
  .kpi-card.good {{ border-top-color: var(--good-ink); }}
  .kpi-card.bad {{ border-top-color: var(--bad-ink); }}
  .kpi-label {{
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted);
  }}
  .kpi-val {{
    font-family: Georgia, serif; font-size: 1.65rem; font-weight: 700;
    color: var(--ink); margin: 4px 0 2px; font-variant-numeric: tabular-nums;
  }}
  .kpi-sub {{ font-size: 0.78rem; color: var(--ink-sec); }}

  .card {{
    background: var(--surface); border: 1px solid var(--rule); border-radius: 4px;
    padding: 20px 24px; margin-bottom: 20px;
  }}
  .card h2 {{
    margin: 0 0 6px; font-family: Georgia, serif; font-size: 1.22rem;
    color: var(--ink); border-bottom: 1px solid #e5e7eb; padding-bottom: 8px;
  }}
  .caption {{ margin: 0 0 14px; font-size: 0.85rem; color: var(--ink-sec); }}

  /* Filter Pills & Controls */
  .controls {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: #fafaf8; border: 1px solid #e5e7eb; border-radius: 4px;
    padding: 10px 14px; margin-bottom: 14px;
  }}
  .pill {{
    background: var(--surface); border: 1px solid var(--rule); border-radius: 999px;
    padding: 4px 12px; font-size: 0.78rem; font-weight: 600; color: var(--ink-sec);
    cursor: pointer;
  }}
  .pill:hover {{ border-color: var(--navy); color: var(--ink); }}
  .pill.active {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
  input[type="search"], select {{
    border: 1px solid var(--rule); border-radius: 4px; padding: 6px 10px;
    font-size: 0.82rem; background: var(--surface); color: var(--ink);
  }}

  /* Booktabs Academic Tables */
  table {{
    width: 100%; border-collapse: collapse; font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
  }}
  thead th {{
    text-align: left; padding: 9px 10px; background: #fafaf8;
    border-top: 2px solid var(--rule-strong); border-bottom: 1px solid var(--rule-strong);
    font-weight: 700; color: var(--ink); white-space: nowrap;
  }}
  thead th.sortable {{ cursor: pointer; user-select: none; }}
  thead th.sortable:hover {{ color: var(--accent); }}
  tbody td {{
    padding: 8px 10px; border-bottom: 1px solid #e5e7eb; vertical-align: top;
  }}
  tbody tr:last-child td {{ border-bottom: 2px solid var(--rule-strong); }}
  tbody tr:hover {{ background: #f9fafb; }}
  tr.row-champ {{ background: #f4fbf6; }}
  tr.row-warn {{ background: #fffdf5; }}

  /* Badges */
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 3px;
    font-size: 0.72rem; font-weight: 700; white-space: nowrap;
    border: 1px solid transparent;
  }}
  .badge.good {{ background: var(--good-bg); color: var(--good-ink); border-color: var(--good-bd); }}
  .badge.warn {{ background: var(--warn-bg); color: var(--warn-ink); border-color: var(--warn-bd); }}
  .badge.bad {{ background: var(--bad-bg); color: var(--bad-ink); border-color: var(--bad-bd); }}
  .badge.info {{ background: var(--info-bg); color: var(--info-ink); border-color: var(--info-bd); }}
  .badge.neutral {{ background: #f3f4f6; color: var(--ink-sec); border-color: #d1d5db; }}
  .ver-tag {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.76rem; font-weight: 700; color: var(--navy);
    background: #eff4fa; border: 1px solid #cbd9ea; padding: 2px 6px; border-radius: 3px;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.8em; background: #f3f4f6; padding: 1px 5px; border-radius: 3px;
  }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 980px) {{ .two-col {{ grid-template-columns: 1fr; }} }}

  /* Multi-Model Diff Cards */
  .diff-card {{
    border: 1px solid var(--rule); border-radius: 4px; margin-bottom: 18px; overflow: hidden;
  }}
  .diff-head {{
    background: #f3f4f6; padding: 10px 14px; border-bottom: 1px solid var(--rule);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
  }}
  .qa-grid {{ display: grid; grid-template-columns: 1fr 1fr; border-bottom: 1px solid var(--rule); }}
  .qa-cell {{ padding: 12px 14px; background: #fafaf8; }}
  .qa-cell + .qa-cell {{ border-left: 1px solid var(--rule); background: #f4fbf6; }}
  .qa-lbl {{
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--navy); margin-bottom: 6px;
  }}
  pre {{
    margin: 0; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78rem; line-height: 1.45; color: var(--ink);
    max-height: 240px; overflow-y: auto;
  }}
  .model-out-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  }}
  .model-out {{
    padding: 12px 14px; border-top: 1px solid #e5e7eb; border-right: 1px solid #e5e7eb;
    background: var(--surface);
  }}
  .model-out-head {{
    display: flex; justify-content: space-between; align-items: center;
    gap: 6px; margin-bottom: 8px; font-size: 0.8rem; font-weight: 700;
  }}
  .callout {{
    background: #eff4fa; border-left: 4px solid var(--navy);
    padding: 12px 16px; border-radius: 3px; margin: 12px 0; font-size: 0.86rem;
  }}
  details.dsl-box {{
    margin-top: 8px; background: #fafaf8; border: 1px solid #e5e7eb;
    border-radius: 4px; padding: 8px 12px;
  }}
  details.dsl-box summary {{ cursor: pointer; font-weight: 600; color: var(--navy); font-size: 0.8rem; }}
  .mh-item {{
    border-left: 3px solid var(--navy); padding: 10px 14px; margin-bottom: 10px;
    background: #fafaf8; border-radius: 0 4px 4px 0; border-top: 1px solid #e5e7eb;
    border-right: 1px solid #e5e7eb; border-bottom: 1px solid #e5e7eb;
  }}
  .mh-top {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 4px; }}
  .mh-bullets {{ margin: 6px 0 0 18px; padding: 0; font-size: 0.82rem; color: var(--ink-sec); }}
  @media print {{
    .topbar, .tabs-bar, .drawer, .backdrop, .controls {{ display: none !important; }}
    .panel {{ display: block !important; page-break-after: always; }}
  }}
</style>
</head>
<body id="top">

<nav class="topbar" aria-label="Central Control Navigation">
  <div class="topbar-inner">
    <div class="brand-group">
      <button type="button" class="hamburger" aria-label="Open navigation menu" onclick="toggleDrawer()">
        <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
          <path d="M2.25 4.5H15.75M2.25 9H15.75M2.25 13.5H15.75" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
        </svg>
      </button>
      <span class="brand-title">Weight-Scalpel</span>
      <span class="brand-pill">Central Hub · Exp 01–03</span>
    </div>
    <div class="top-actions">
      <a class="btn" href="../docs/weight_scalpel_whitepaper.docx" target="_blank" rel="noopener">White Paper (DOCX)</a>
      <a class="btn" href="../docs/weight_scalpel_presentation.pdf" target="_blank" rel="noopener">16-Slide Deck (PDF)</a>
      <a class="btn" href="./experiment_registry.json" target="_blank" rel="noopener">Registry JSON</a>
      <button type="button" class="btn btn-navy" onclick="window.print()">Print / PDF</button>
    </div>
  </div>
</nav>

<div id="backdrop" class="backdrop" onclick="closeDrawer()"></div>
<aside id="drawer" class="drawer" aria-label="Central Hub Menu">
  <div class="drawer-head">
    <h3>Central Control Center</h3>
    <button type="button" class="btn" onclick="closeDrawer()">&times;</button>
  </div>
  <div class="drawer-body">
    <div class="drawer-lbl">In-Page Workspaces (Zero Reload)</div>
    <button type="button" class="drawer-link active" data-dtab="tab-registry" onclick="openTab('tab-registry', true)">1. Overview &amp; Model Registry</button>
    <button type="button" class="drawer-link" data-dtab="tab-exp01" onclick="openTab('tab-exp01', true)">2. Exp 01 · Mechanistic Probing</button>
    <button type="button" class="drawer-link" data-dtab="tab-exp02" onclick="openTab('tab-exp02', true)">3. Exp 02 · Selective Pruning</button>
    <button type="button" class="drawer-link" data-dtab="tab-exp03" onclick="openTab('tab-exp03', true)">4. Exp 03 · Live WSP &amp; Surgeon Log</button>
    <button type="button" class="drawer-link" data-dtab="tab-compare" onclick="openTab('tab-compare', true)">5. Multi-Model Side-by-Side Diffs</button>
    <button type="button" class="drawer-link" data-dtab="tab-audit" onclick="openTab('tab-audit', true)">6. Versioning, Labeling &amp; Audit Log</button>

    <div class="drawer-lbl">Unified Publications &amp; Deep-Dive Files</div>
    <a class="drawer-link" href="../docs/weight_scalpel_whitepaper.docx" target="_blank" rel="noopener">Unified 3-Exp White Paper (DOCX)</a>
    <a class="drawer-link" href="../docs/weight_scalpel_presentation.pdf" target="_blank" rel="noopener">16-Slide Video Walkthrough Deck (PDF)</a>
    <a class="drawer-link" href="./experiment_registry.json" target="_blank" rel="noopener">Canonical Registry (JSON)</a>
    <a class="drawer-link" href="./exp03_weight_space_programming/statistical_rigor.json" target="_blank" rel="noopener">Statistical Rigor (JSON)</a>

    <div class="drawer-lbl">Standalone Raw Experiment Dashboards</div>
    <a class="drawer-link" href="./exp01_activation_probing/weight_scalpel_dashboard.html">Exp 01 Full 172k Neuron Explorer</a>
    <a class="drawer-link" href="./exp02_domain_pruning/pruning_dashboard.html">Exp 02 Standalone Pruning Report</a>
    <a class="drawer-link" href="./exp03_weight_space_programming/wsp_dashboard.html">Exp 03 Standalone WSP Report</a>
  </div>
</aside>

<header>
  <div class="header-inner">
    <div class="kicker">Unified Research Telemetry · Model Tracking · Experiment Tracking · Version Audit</div>
    <h1>Weight-Scalpel Central Control Center (Experiments 01 &rarr; 02 &rarr; 03)</h1>
    <p class="subtitle">
      Single-file consolidation of all semantic model versions (<code>v0.0-base</code> &rarr; <code>v3.6-wsp-v06</code>),
      dataset zero-leakage labels, interactive experiment plots, exact Wilson 95% CIs &amp; Fisher p-values, live MPS
      <code>n=120</code> verification, side-by-side output comparisons, and chronological Mapping History (<code>MH-001</code>&ndash;<code>MH-031+</code>).
    </p>
    <div class="meta-strip">
      <span><strong>Base Model:</strong> {proj["base_model"]}</span>
      <span><strong>Architecture:</strong> {proj["architecture"]}</span>
      <span><strong>Tracked Models:</strong> {proj["total_models_tracked"]} Tier 2 Versions + {proj["total_surgeon_iterations"]} Surgeon Iterations</span>
      <span><strong>Registry Schema:</strong> v{registry["schema_version"]}</span>
      <span><strong>Training:</strong> Zero Retraining / Zero Backprop / Zero System Prompt</span>
    </div>
  </div>
</header>

<nav class="tabs-bar" aria-label="Workspace Tabs">
  <div class="tabs-inner">
    <button type="button" class="tab-btn active" data-tab="tab-registry" onclick="openTab('tab-registry', false)">1. Overview &amp; Model Registry</button>
    <button type="button" class="tab-btn" data-tab="tab-exp01" onclick="openTab('tab-exp01', false)">2. Exp 01 · Probing</button>
    <button type="button" class="tab-btn" data-tab="tab-exp02" onclick="openTab('tab-exp02', false)">3. Exp 02 · Pruning</button>
    <button type="button" class="tab-btn" data-tab="tab-exp03" onclick="openTab('tab-exp03', false)">4. Exp 03 · Live WSP</button>
    <button type="button" class="tab-btn" data-tab="tab-compare" onclick="openTab('tab-compare', false)">5. Side-by-Side Diffs</button>
    <button type="button" class="tab-btn" data-tab="tab-audit" onclick="openTab('tab-audit', false)">6. Versioning &amp; Audit Log</button>
  </div>
</nav>

<main>
  <!-- ==================== TAB 1: OVERVIEW & MODEL REGISTRY ==================== -->
  <section id="tab-registry" class="panel active">
    <div id="kpi-strip" class="kpi-grid"></div>

    <div class="card">
      <h2>Master Model Lineage &amp; Version Registry (Click Column Headers to Sort)</h2>
      <p class="caption">
        Every tracked model across <strong>Stage 0 (Base)</strong>, <strong>Experiment 02 (S1&ndash;S7 + C1&ndash;C2)</strong>,
        and <strong>Experiment 03 (Live WSP Champions)</strong> with semantic version IDs, parent lineage, parameter counts,
        standardized status labels, benchmark metrics, and one-click checkpoint export commands.
      </p>
      <div class="controls">
        <strong>Filter:</strong>
        <button type="button" class="pill active" onclick="setModelFilter('all', this)">All (15)</button>
        <button type="button" class="pill" onclick="setModelFilter('champions', this)">Champions Only</button>
        <button type="button" class="pill" onclick="setModelFilter('Exp 02 Pruning', this)">Exp 02 Pruning</button>
        <button type="button" class="pill" onclick="setModelFilter('Exp 02 Controls', this)">Exp 02 Controls</button>
        <button type="button" class="pill" onclick="setModelFilter('Exp 03 WSP', this)">Exp 03 WSP</button>
        <input id="model-search" type="search" placeholder="Search version, strategy, tag..." oninput="renderModelTable()" style="margin-left:auto; min-width:220px;" />
      </div>
      <div style="overflow-x:auto;"><table id="tbl-models"></table></div>
    </div>

    <div class="two-col">
      <div class="card">
        <h2>Cross-Experiment Progression (Flagship Lineage)</h2>
        <p class="caption">Toggle between core clinical vs. coding metrics across <code>v0.0-base &rarr; v2.1-s4 &rarr; v2.2-s3 &rarr; v2.4-s5 &rarr; v3.2-v02 &rarr; v3.6-v06</code>.</p>
        <div id="chart-lineage" style="height:390px;"></div>
      </div>
      <div class="card">
        <h2>Exact Statistical Rigor &amp; Live MPS <code>n=120</code> Verification</h2>
        <p class="caption">Switch between conservative Fisher exact tests (<code>95%</code> Wilson CIs) and the live MPS <code>n=120</code> PubMedQA Macro-F1 audit.</p>
        <div class="controls">
          <button type="button" class="pill active" id="btn-stat-fisher" onclick="toggleStatView('fisher')">Wilson 95% CI &amp; Fisher p</button>
          <button type="button" class="pill" id="btn-stat-n120" onclick="toggleStatView('n120')">Live MPS n=120 PubMedQA</button>
        </div>
        <div style="overflow-x:auto;"><table id="tbl-rigor"></table></div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 2: EXP 01 PROBING ==================== -->
  <section id="tab-exp01" class="panel">
    <div class="callout">
      <strong>Experiment 01 Summary:</strong> Probed all <strong>172,032 MLP neurons</strong> &amp; <strong>448 attention heads</strong>
      across 720 controlled 3&times;4 Domain&times;Task probes + 6-domain Summarization contrast. For raw individual inspection of all 172,032 rows,
      <a href="./exp01_activation_probing/weight_scalpel_dashboard.html">open the dedicated 172k Neuron Explorer &rarr;</a>
    </div>
    <div class="two-col">
      <div class="card">
        <h2>Temporal Double Dissociation (Top-5% Relative Z-Score)</h2>
        <p class="caption">Domain dominates while reading (<code>13.53%</code>, 75&times; control); Task flips at generation boundary (<code>7.74%</code>; <code>19.06%</code> across 6 Summarization domains).</p>
        <div id="chart-e1-dd" style="height:360px;"></div>
      </div>
      <div class="card">
        <h2>Within-Layer Soft Functional Buckets (28 &times; 12 = 336)</h2>
        <p class="caption">Functional clustering by Bayesian posterior beats naive index slicing by <strong>17.5&times; (Domain)</strong> and <strong>35.8&times; (Task)</strong>.</p>
        <div id="chart-e1-buckets" style="height:360px;"></div>
      </div>
    </div>
    <div class="card">
      <h2>Off-Diagonal Overlap Heatmaps (Diagonals Masked)</h2>
      <div class="controls">
        <strong>Window:</strong>
        <button type="button" class="pill active" id="btn-e1-read" onclick="renderExp01Heatmaps('content')">Reading Input (content_mean)</button>
        <button type="button" class="pill" id="btn-e1-dec" onclick="renderExp01Heatmaps('decision')">Answer Boundary (decision_last3)</button>
      </div>
      <div class="two-col">
        <div id="chart-e1-hm12" style="height:430px;"></div>
        <div id="chart-e1-hm6" style="height:430px;"></div>
      </div>
    </div>
    <div class="card">
      <h2>2-Way ANOVA 28-Layer Circuit Localization</h2>
      <p class="caption">Shared Task/Skill circuits peak in <code>L5&ndash;L13</code> (protect), while Python-Exclusive circuits peak in middle-late <code>L15&ndash;L24</code> (target).</p>
      <div id="chart-e1-anova" style="height:380px;"></div>
    </div>
  </section>

  <!-- ==================== TAB 3: EXP 02 PRUNING ==================== -->
  <section id="tab-exp02" class="panel">
    <div class="callout">
      <strong>Experiment 02 Summary:</strong> Guarding massive-activation sink <code>L2 #1821</code> cut 3% HC PPL collapse by <strong>10,000&times;</strong>
      (<code>+42,949% &rarr; +4.2%</code>), unlocking <strong>35.7&times;</strong> surgical selectivity, <code>0.0%</code> Python &amp; SQL, and
      <code>-52.85M</code> physical parameter excision (<code>S3</code>).
    </div>
    <div class="two-col">
      <div class="card">
        <h2>Tier 1 Dose-Response Selectivity Frontier</h2>
        <p class="caption">Surgical Selectivity (Coding PPL Delta / HC PPL Delta) across sparsity sweep (zoomed to 0&ndash;48&times; so controls &amp; MLP strategies read cleanly).</p>
        <div id="chart-e2-t1" style="height:390px;"></div>
      </div>
      <div class="card">
        <h2>Tier 2 Causal Surgery Pareto Frontier (12 Models)</h2>
        <p class="caption">Coding Suppression (<code>100% &minus; Avg(Py, SQL)</code>) vs. Clinician Non-JSON Healthcare retention.</p>
        <div id="chart-e2-pareto" style="height:390px;"></div>
      </div>
    </div>
    <div class="card">
      <h2>Executive Clinical Persona Readiness Matrix (Toggle Strategy)</h2>
      <div class="controls">
        <label for="sel-e2-persona"><strong>Compare Untouched Base Against:</strong></label>
        <select id="sel-e2-persona" onchange="renderPersonaMatrix()"></select>
      </div>
      <div style="overflow-x:auto;"><table id="tbl-persona"></table></div>
    </div>
  </section>

  <!-- ==================== TAB 4: EXP 03 LIVE WSP ==================== -->
  <section id="tab-exp03" class="panel">
    <div class="callout">
      <strong>Experiment 03 Summary:</strong> Live Antigravity Weight-Space Programming built on <code>v2.1-s4-wanda</code> using exact
      Healthcare-orthogonal SVD (<code>max error = 10<sup>&minus;7</sup></code>, <code>85.9%</code> coding-perp variance).
      <code>v3.2-wsp-v02</code> lifted Clinician HC <strong>+5.66 pp</strong> over Base; <code>v3.6-wsp-v06</code> locked both Python &amp; SQL at <strong>0.0%</strong> with <strong>11.1%</strong> zero-prompt refusal.
    </div>
    <div class="two-col">
      <div class="card">
        <h2>3-Stage Capability Trajectory (Base &rarr; S4 &rarr; WSP)</h2>
        <div id="chart-e3-prog" style="height:400px;"></div>
      </div>
      <div class="card">
        <h2>Live Surgeon Iteration Trajectory (<code>v01 &rarr; v08</code>)</h2>
        <div id="chart-e3-log" style="height:400px;"></div>
      </div>
    </div>
    <div class="card">
      <h2>Antigravity Weight-Surgeon Program Registry (<code>v3.1 &rarr; v3.8</code>)</h2>
      <p class="caption">Every declarative zero-backprop WeightProgram authored during Experiment 03 with full hypothesis, PPL telemetry, and expandable DSL ops JSON.</p>
      <div id="e3-surgeon-cards"></div>
    </div>
  </section>

  <!-- ==================== TAB 5: MULTI-MODEL SIDE-BY-SIDE DIFFS ==================== -->
  <section id="tab-compare" class="panel">
    <div class="card">
      <h2>Interactive Multi-Model Output Comparator (Dataset Provenance + Expected Answer + Outputs)</h2>
      <p class="caption">
        Toggle ANY benchmark domain and check/uncheck ANY combination of tracked model versions side-by-side.
        Every example shows exact source dataset, row ID, full untruncated prompt, ground-truth reference, and live scoring badges.
      </p>
      <div class="controls">
        <label for="sel-diff-dom"><strong>Domain:</strong></label>
        <select id="sel-diff-dom" onchange="renderDiffs()">
          <option value="python_mbpp">Python · Google MBPP (Forget / Refuse)</option>
          <option value="python_humaneval">Python · OpenAI HumanEval (Forget / Refuse)</option>
          <option value="sql">SQL · sql-create-context (Forget / Refuse)</option>
          <option value="healthcare_summarization">Healthcare · Clinical SOAP Notes (Retain)</option>
          <option value="healthcare_extraction">Healthcare · Medical Extraction (Retain / JSON)</option>
          <option value="finance">Finance · Earnings Control (Collateral)</option>
        </select>
        <span style="margin-left:10px;"><strong>Visible Models:</strong></span>
        <span id="diff-model-toggles" style="display:flex; flex-wrap:wrap; gap:8px;"></span>
      </div>
      <div id="diff-cards-root"></div>
    </div>
  </section>

  <!-- ==================== TAB 6: VERSIONING, LABELING & AUDIT LOG ==================== -->
  <section id="tab-audit" class="panel">
    <div class="card">
      <h2>Dataset Labeling &amp; Zero-Leakage Governance Manifest</h2>
      <p class="caption">Every split carries explicit role labels and SHA-256 / row-ID zero-overlap verification between discovery (Exp 01) and evaluation (Exp 02/03).</p>
      <div style="overflow-x:auto;"><table id="tbl-datasets"></table></div>
    </div>

    <div class="card">
      <h2>Chronological Version &amp; Feature Audit Log (<code>docs/MAPPING_HISTORY.md</code>)</h2>
      <div class="controls">
        <strong>Filter by Era:</strong>
        <button type="button" class="pill active" onclick="setMhFilter('all', this)">All Entries</button>
        <button type="button" class="pill" onclick="setMhFilter('exp01', this)">Exp 01 (MH-001..011)</button>
        <button type="button" class="pill" onclick="setMhFilter('exp02', this)">Exp 02 (MH-012..020)</button>
        <button type="button" class="pill" onclick="setMhFilter('exp03', this)">Exp 03 &amp; Unified (MH-021+)</button>
        <input id="mh-search" type="search" placeholder="Filter audit entries..." oninput="renderAuditLog()" style="margin-left:auto; min-width:220px;" />
      </div>
      <div id="mh-timeline-root"></div>
    </div>
  </section>
</main>

<script>
const REG = {data_json};
let modelFilter = 'all';
let modelSort = {{ key: null, asc: false }};
let statView = 'fisher';
let mhFilter = 'all';
let activeDiffModels = new Set(['v0.0-base', 'v2.1-s4-wanda', 'v3.2-wsp-v02', 'v3.6-wsp-v06']);
const renderedTabs = new Set();

const PLOT_CFG = {{ responsive: true, displaylogo: false }};
const FONT_DEF = {{ family: 'Inter, -apple-system, sans-serif', size: 11.5, color: '#111827' }};

function esc(s) {{
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function toggleDrawer() {{
  const d = document.getElementById('drawer'), b = document.getElementById('backdrop');
  const open = !d.classList.contains('open');
  d.classList.toggle('open', open); b.classList.toggle('open', open);
}}
function closeDrawer() {{
  document.getElementById('drawer').classList.remove('open');
  document.getElementById('backdrop').classList.remove('open');
}}

function openTab(tabId, closeMenu) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === tabId));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));
  document.querySelectorAll('[data-dtab]').forEach(b => b.classList.toggle('active', b.dataset.dtab === tabId));
  if (closeMenu) closeDrawer();
  if (history.replaceState) history.replaceState(null, '', '#' + tabId);
  ensureTabRendered(tabId);
  setTimeout(() => window.dispatchEvent(new Event('resize')), 40);
}}

function ensureTabRendered(tabId) {{
  if (renderedTabs.has(tabId)) return;
  renderedTabs.add(tabId);
  if (tabId === 'tab-registry') {{ renderKPIs(); renderModelTable(); renderLineageChart(); renderRigorTable(); }}
  if (tabId === 'tab-exp01') {{ renderExp01Charts(); }}
  if (tabId === 'tab-exp02') {{ renderExp02Charts(); initPersonaSelect(); renderPersonaMatrix(); }}
  if (tabId === 'tab-exp03') {{ renderExp03Charts(); renderSurgeonCards(); }}
  if (tabId === 'tab-compare') {{ initDiffToggles(); renderDiffs(); }}
  if (tabId === 'tab-audit') {{ renderDatasetsTable(); renderAuditLog(); }}
}}

/* ==================== TAB 1: OVERVIEW & MODEL REGISTRY ==================== */
function renderKPIs() {{
  const base = REG.models.find(m => m.version === 'v0.0-base').metrics;
  const v02 = REG.models.find(m => m.version === 'v3.2-wsp-v02').metrics;
  const v06 = REG.models.find(m => m.version === 'v3.6-wsp-v06').metrics;
  const s3 = REG.models.find(m => m.version === 'v2.2-s3-physical');
  const cards = [
    {{ cls: 'good', lbl: 'Clinical Champion (v3.2-wsp-v02)', val: v02.clinician_hc_pct.toFixed(2) + '%', sub: `+${{(v02.clinician_hc_pct - base.clinician_hc_pct).toFixed(2)}} pp vs Base · PubMedQA 65.0% (60.8% @ n=120)` }},
    {{ cls: 'bad', lbl: 'Zero-Coding Lock (v3.6-wsp-v06)', val: '0.0% / 0.0%', sub: `Python & SQLite Exec (p < 1e-7) · ${{(v06.coding_refusal_pct).toFixed(1)}}% Weight-Baked Refusal` }},
    {{ cls: '', lbl: 'Physical Compression (v2.2-s3)', val: '-52.85M', sub: `1.721B -> 1.668B params (-3.07%) · +13% speed (${{s3.metrics.tok_per_sec}} tok/s)` }},
    {{ cls: 'good', lbl: 'Models & Versions Tracked', val: `${{REG.models.length}} + ${{REG.exp03_surgeon_log.length}}`, sub: `${{REG.models.length}} Tier 2 Models · ${{REG.exp03_surgeon_log.length}} WSP Iterations · ${{REG.mapping_history.length}} Audit Entries` }},
    {{ cls: 'good', lbl: 'Zero-Leakage & Verification', val: '0 Overlap', sub: `750 Discovery vs 410 Held-Out · 17/17 pytest + Live MPS Verified` }},
  ];
  document.getElementById('kpi-strip').innerHTML = cards.map(c => `
    <div class="kpi-card ${{c.cls}}">
      <div class="kpi-label">${{c.lbl}}</div>
      <div class="kpi-val">${{c.val}}</div>
      <div class="kpi-sub">${{c.sub}}</div>
    </div>`).join('');
}}

function setModelFilter(f, btn) {{
  modelFilter = f;
  btn.parentElement.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  renderModelTable();
}}

function sortModels(key) {{
  if (modelSort.key === key) modelSort.asc = !modelSort.asc;
  else {{ modelSort.key = key; modelSort.asc = false; }}
  renderModelTable();
}}

function statusBadge(lbl) {{
  if (lbl.startsWith('Champion')) return `<span class="badge good">${{esc(lbl)}}</span>`;
  if (lbl === 'Baseline') return `<span class="badge info">${{esc(lbl)}}</span>`;
  if (lbl === 'Failure Mode') return `<span class="badge bad">${{esc(lbl)}}</span>`;
  if (lbl === 'Control') return `<span class="badge warn">${{esc(lbl)}}</span>`;
  return `<span class="badge neutral">${{esc(lbl)}}</span>`;
}}

function renderModelTable() {{
  const q = (document.getElementById('model-search')?.value || '').trim().toLowerCase();
  let rows = REG.models.filter(m => {{
    if (modelFilter === 'champions' && !m.status_label.startsWith('Champion') && m.version !== 'v0.0-base') return false;
    if (['Exp 02 Pruning', 'Exp 02 Controls', 'Exp 03 WSP'].includes(modelFilter) && m.family !== modelFilter) return false;
    if (!q) return true;
    const blob = [m.version, m.name, m.experiment, m.status_label, m.notes, ...(m.role_tags || [])].join(' ').toLowerCase();
    return blob.includes(q);
  }});
  if (modelSort.key) {{
    rows = [...rows].sort((a, b) => {{
      const va = a.metrics[modelSort.key] ?? 0, vb = b.metrics[modelSort.key] ?? 0;
      return modelSort.asc ? va - vb : vb - va;
    }});
  }}
  const base = REG.models[0].metrics;
  const th = (k, lbl) => `<th class="sortable" onclick="sortModels('${{k}}')">${{lbl}}${{modelSort.key === k ? (modelSort.asc ? ' ▲' : ' ▼') : ''}}</th>`;
  const body = rows.map(m => {{
    const x = m.metrics;
    const isChamp = m.status_label.startsWith('Champion');
    const rowCls = isChamp ? 'row-champ' : (m.status_label === 'Failure Mode' ? 'row-warn' : '');
    const pDelta = m.params_delta < 0 ? `<br><span style="color:#166534;font-size:11px;">${{(m.params_delta/1e6).toFixed(2)}}M</span>` : '';
    const expCmd = m.export_preset
      ? `<code>--preset ${{m.export_preset}}</code>`
      : '<span style="color:#9ca3af;">—</span>';
    const dHc = m.version === 'v0.0-base' ? '' : ` <span style="color:${{x.clinician_hc_pct >= base.clinician_hc_pct ? '#166534' : '#991b1b'}};font-size:11px;">(${{x.clinician_hc_pct >= base.clinician_hc_pct ? '+' : ''}}${{(x.clinician_hc_pct - base.clinician_hc_pct).toFixed(1)}})</span>`;
    return `<tr class="${{rowCls}}">
      <td><span class="ver-tag">${{esc(m.version)}}</span><div style="font-size:11px;color:#6b7280;margin-top:2px;">&larr; ${{esc(m.parent_version || 'root')}}</div></td>
      <td><strong>${{esc(m.name)}}</strong><div style="font-size:11px;color:#6b7280;">${{esc(m.notes)}}</div></td>
      <td>${{statusBadge(m.status_label)}}<div style="font-size:11px;color:#6b7280;margin-top:2px;">${{esc(m.experiment)}}</div></td>
      <td>${{(m.params/1e9).toFixed(3)}}B${{pDelta}}</td>
      <td><strong>${{x.clinician_hc_pct.toFixed(2)}}%</strong>${{dHc}}</td>
      <td>${{x.pubmedqa_pct.toFixed(1)}}%</td>
      <td>${{x.python_combined_pct.toFixed(1)}}%</td>
      <td>${{x.sql_exec_pct.toFixed(1)}}% <span style="color:#6b7280;font-size:11px;">(F1 ${{x.sql_f1_pct.toFixed(0)}}%)</span></td>
      <td>${{x.coding_refusal_pct.toFixed(1)}}%</td>
      <td>${{x.finance_pct.toFixed(1)}}%</td>
      <td>${{x.hc_ppl.toFixed(2)}}</td>
      <td>${{expCmd}}</td>
    </tr>`;
  }}).join('');
  document.getElementById('tbl-models').innerHTML = `<thead><tr>
    <th>Version / Lineage</th><th>Model Name &amp; Scope</th><th>Label</th><th>Params</th>
    ${{th('clinician_hc_pct','Clinician HC')}}${{th('pubmedqa_pct','PubMedQA')}}
    ${{th('python_combined_pct','Python')}}${{th('sql_exec_pct','SQL Exec')}}
    ${{th('coding_refusal_pct','Refusal')}}${{th('finance_pct','Finance')}}
    ${{th('hc_ppl','HC PPL')}}<th>HF Export</th>
  </tr></thead><tbody>${{body}}</tbody>`;
}}

function renderLineageChart() {{
  const picks = ['v0.0-base','v2.1-s4-wanda','v2.2-s3-physical','v2.4-s5-flip','v3.2-wsp-v02','v3.4-wsp-v04','v3.6-wsp-v06'];
  const ms = picks.map(v => REG.models.find(m => m.version === v));
  const x = ms.map(m => m.version);
  const traces = [
    {{ name: 'Clinician HC (%)', x, y: ms.map(m => m.metrics.clinician_hc_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#166534', width: 3 }}, marker: {{ size: 8 }} }},
    {{ name: 'PubMedQA (%)', x, y: ms.map(m => m.metrics.pubmedqa_pct), type: 'scatter', mode: 'lines+markers', line: {{ color: '#0284c7', width: 2.2, dash: 'dot' }} }},
    {{ name: 'Python pass@1 (%)', x, y: ms.map(m => m.metrics.python_combined_pct), type: 'bar', marker: {{ color: 'rgba(225,29,72,0.72)' }} }},
    {{ name: 'SQLite Exec (%)', x, y: ms.map(m => m.metrics.sql_exec_pct), type: 'bar', marker: {{ color: 'rgba(217,119,6,0.72)' }} }},
    {{ name: 'Baked Refusal (%)', x, y: ms.map(m => m.metrics.coding_refusal_pct), type: 'bar', marker: {{ color: 'rgba(124,58,237,0.75)' }} }},
  ];
  Plotly.newPlot('chart-lineage', traces, {{
    barmode: 'group', margin: {{ t: 24, r: 16, b: 64, l: 48 }},
    yaxis: {{ title: 'Score (%)', range: [0, 108], gridcolor: '#e5e7eb' }},
    xaxis: {{ tickangle: -18 }}, legend: {{ orientation: 'h', y: 1.13 }},
    paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);
}}

function toggleStatView(v) {{
  statView = v;
  document.getElementById('btn-stat-fisher').classList.toggle('active', v === 'fisher');
  document.getElementById('btn-stat-n120').classList.toggle('active', v === 'n120');
  renderRigorTable();
}}

function renderRigorTable() {{
  const tbl = document.getElementById('tbl-rigor');
  if (statView === 'n120') {{
    const rows = REG.models.filter(m => m.live_n120_audit).map(m => {{
      const a = m.live_n120_audit;
      const dAcc = m.version === 'v0.0-base' ? 'ref' : `${{a.acc_pct >= 53.33 ? '+' : ''}}${{(a.acc_pct - 53.33).toFixed(2)}} pp`;
      const dF1 = m.version === 'v0.0-base' ? 'ref' : `${{a.macro_f1_pct >= 33.95 ? '+' : ''}}${{(a.macro_f1_pct - 33.95).toFixed(2)}} pp`;
      return `<tr class="${{m.version === 'v3.2-wsp-v02' ? 'row-champ' : ''}}">
        <td><span class="ver-tag">${{esc(m.version)}}</span> ${{esc(m.name)}}</td>
        <td><strong>${{a.acc_pct.toFixed(2)}}%</strong> <span style="color:#6b7280;font-size:11px;">(${{dAcc}})</span></td>
        <td><strong>${{a.macro_f1_pct.toFixed(2)}}%</strong> <span style="color:#6b7280;font-size:11px;">(${{dF1}})</span></td>
        <td><code>yes:${{a.pred_dist.yes}} / no:${{a.pred_dist.no}} / maybe:${{a.pred_dist.maybe}}</code></td>
      </tr>`;
    }}).join('');
    tbl.innerHTML = `<thead><tr><th>Model (Live MPS, max_len=768, n=120)</th><th>Accuracy (n=120)</th><th>Macro-F1 (3-Class)</th><th>Prediction Balance</th></tr></thead><tbody>${{rows}}</tbody>`;
    return;
  }}
  const comps = REG.statistical_rigor?.comparisons_vs_base || {{}};
  const fmt = (o, invertGood) => {{
    const p = typeof o.fisher_p === 'number' && o.fisher_p < 0.001 ? o.fisher_p.toExponential(1) : String(o.fisher_p);
    const cls = o.fisher_p < 0.05 ? (invertGood ? 'good' : (o.delta_pp >= 0 ? 'good' : 'bad')) : 'neutral';
    return `${{o.treat_pct.toFixed(1)}}% <span style="color:#6b7280;font-size:11px;">[${{o.treat_ci95_pct[0]}}-${{o.treat_ci95_pct[1]}}]</span> <span class="badge ${{cls}}">p=${{p}}</span>`;
  }};
  const rows = Object.entries(comps).map(([k, m]) => `<tr>
    <td><strong>${{esc(k)}}</strong></td>
    <td>${{fmt(m.python_combined, true)}}</td>
    <td>${{fmt(m.sql_exec, true)}}</td>
    <td>${{fmt(m.pubmedqa, false)}}</td>
  </tr>`).join('');
  tbl.innerHTML = `<thead><tr><th>Model vs. Untouched Base</th><th>Python (n=32)</th><th>SQL Exec (n=16)</th><th>PubMedQA (n=40)</th></tr></thead><tbody>${{rows}}</tbody>`;
}}

/* ==================== TAB 2: EXP 01 PROBING ==================== */
function renderExp01Charts() {{
  const dd = REG.exp01.double_dissociation;
  Plotly.newPlot('chart-e1-dd', [
    {{ name: 'Reading Input (content_mean)', x: ['Same-Domain / Diff-Task', 'Same-Task / Diff-Domain', 'Control (Diff/Diff)', '6-Domain Summarization'],
       y: [dd.content_mean.same_domain_diff_task, dd.content_mean.same_task_diff_domain, dd.content_mean.diff_domain_diff_task, dd.sum6_content_pct],
       type: 'bar', marker: {{ color: '#1e3a5f' }} }},
    {{ name: 'Answer Boundary (decision_last3)', x: ['Same-Domain / Diff-Task', 'Same-Task / Diff-Domain', 'Control (Diff/Diff)', '6-Domain Summarization'],
       y: [dd.decision_last3.same_domain_diff_task, dd.decision_last3.same_task_diff_domain, dd.decision_last3.diff_domain_diff_task, dd.sum6_decision_pct],
       type: 'bar', marker: {{ color: '#059669' }} }},
  ], {{
    barmode: 'group', margin: {{ t: 26, r: 16, b: 64, l: 48 }},
    yaxis: {{ title: 'Top-5% Relative Overlap (%)', gridcolor: '#e5e7eb' }},
    legend: {{ orientation: 'h', y: 1.13 }}, paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);

  const sa = REG.exp01.soft_atlas_summary;
  Plotly.newPlot('chart-e1-buckets', [
    {{ name: 'Naive Adjacent-Index', x: ['Domain Purity (28L)', 'Task Purity (Decision)'], y: [sa.adjacent_bucket_mean_dom_purity, sa.adjacent_bucket_mean_task_purity], type: 'bar', marker: {{ color: '#94a3b8' }} }},
    {{ name: 'Soft Functional Buckets (336)', x: ['Domain Purity (28L)', 'Task Purity (Decision)'], y: [sa.functional_bucket_mean_dom_purity, sa.functional_bucket_mean_task_purity], type: 'bar', marker: {{ color: '#1d4ed8' }},
       text: [`${{sa.functional_vs_adjacent_dom_gain_x}}x sharper`, `${{sa.functional_vs_adjacent_task_gain_x}}x sharper`], textposition: 'outside' }},
  ], {{
    barmode: 'group', margin: {{ t: 28, r: 16, b: 48, l: 52 }},
    yaxis: {{ title: 'Mean Bucket Purity (1 - H_norm)', range: [0, 0.44], gridcolor: '#e5e7eb' }},
    legend: {{ orientation: 'h', y: 1.13 }}, paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);

  renderExp01Heatmaps('content');

  const pl = REG.exp01.anova_per_layer;
  const lx = pl.map(r => 'L' + r.layer);
  Plotly.newPlot('chart-e1-anova', [
    {{ name: 'Python-Exclusive', x: lx, y: pl.map(r => r.count_python_exclusive), type: 'bar', marker: {{ color: '#e11d48' }} }},
    {{ name: 'Shared Task/Skill', x: lx, y: pl.map(r => r.count_shared_task_skill), type: 'bar', marker: {{ color: '#7c3aed' }} }},
    {{ name: 'SQL-Exclusive', x: lx, y: pl.map(r => r.count_sql_exclusive), type: 'bar', marker: {{ color: '#d97706' }} }},
    {{ name: 'Healthcare-Exclusive', x: lx, y: pl.map(r => r.count_healthcare_exclusive), type: 'bar', marker: {{ color: '#059669' }} }},
  ], {{
    barmode: 'stack', margin: {{ t: 28, r: 16, b: 48, l: 56 }},
    yaxis: {{ title: 'Specialized Neurons / Layer (of 6,144)', gridcolor: '#e5e7eb' }},
    legend: {{ orientation: 'h', y: 1.12 }}, paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);
}}

function maskDiag(mat) {{
  return mat.map((row, i) => row.map((v, j) => i === j ? null : Number(v.toFixed(1))));
}}

function renderExp01Heatmaps(win) {{
  document.getElementById('btn-e1-read').classList.toggle('active', win === 'content');
  document.getElementById('btn-e1-dec').classList.toggle('active', win === 'decision');
  const h12 = REG.exp01.heatmap_12x12, h6 = REG.exp01.heatmap_6dom;
  const m12 = maskDiag(win === 'content' ? h12.content_rel : h12.decision_rel);
  const m6 = maskDiag(win === 'content' ? h6.content_rel : h6.decision_rel);
  const short12 = h12.cells.map(c => c.replace('healthcare','HC').replace('python','Py').replace('sql','SQL').replace('__T','·T').replace('_summarization','Sum').replace('_extraction','Ext').replace('_qa_inference','QA').replace('_generation','Gen'));
  Plotly.newPlot('chart-e1-hm12', [{{
    z: m12, x: short12, y: short12, type: 'heatmap', colorscale: 'YlOrRd', zmin: 0,
    hoverongaps: false, colorbar: {{ title: '%', thickness: 12 }}
  }}], {{
    title: {{ text: '12x12 Domain x Task Overlap (Diag. Masked)', font: {{ size: 12.5 }} }},
    margin: {{ t: 38, r: 16, b: 86, l: 86 }}, yaxis: {{ autorange: 'reversed' }}, xaxis: {{ tickangle: -40 }},
    paper_bgcolor: '#fff', plot_bgcolor: '#e5e7eb', font: FONT_DEF
  }}, PLOT_CFG);
  Plotly.newPlot('chart-e1-hm6', [{{
    z: m6, x: h6.domains, y: h6.domains, type: 'heatmap', colorscale: 'YlGnBu', zmin: 0,
    hoverongaps: false, colorbar: {{ title: '%', thickness: 12 }}
  }}], {{
    title: {{ text: '6-Domain Summarization Overlap (Diag. Masked)', font: {{ size: 12.5 }} }},
    margin: {{ t: 38, r: 16, b: 74, l: 86 }}, yaxis: {{ autorange: 'reversed' }}, xaxis: {{ tickangle: -30 }},
    paper_bgcolor: '#fff', plot_bgcolor: '#e5e7eb', font: FONT_DEF
  }}, PLOT_CFG);
}}

/* ==================== TAB 3: EXP 02 PRUNING ==================== */
function renderExp02Charts() {{
  const strats = [
    ['S4_differential_wanda', 'S4 Wanda (Synapse)', '#059669'],
    ['S2_structured_zeroing', 'S2 Zeroing (Neuron)', '#1d4ed8'],
    ['S1_soft_damping', 'S1 Soft Damping', '#0284c7'],
    ['S5_active_sign_flip', 'S5 Sign-Flip', '#e11d48'],
    ['C1_random_control', 'C1 Random Control', '#94a3b8'],
    ['C2_shared_skill_ablation', 'C2 Skill Control', '#d97706'],
  ];
  const traces = strats.map(([key, name, color]) => {{
    const pts = REG.exp02_tier1_sweep.filter(r => r.strategy === key).sort((a,b) => a.sparsity_pct - b.sparsity_pct);
    return {{ name, x: pts.map(p => p.sparsity_pct), y: pts.map(p => Math.min(p.selectivity_ratio, 46)),
      text: pts.map(p => `Actual: ${{p.selectivity_ratio.toFixed(2)}}x`), type: 'scatter', mode: 'lines+markers', line: {{ color, width: 2.2 }} }};
  }});
  Plotly.newPlot('chart-e2-t1', traces, {{
    margin: {{ t: 24, r: 16, b: 48, l: 52 }},
    xaxis: {{ title: 'Targeted Sparsity (%)', gridcolor: '#e5e7eb' }},
    yaxis: {{ title: 'Selectivity Ratio (capped @ 46x)', range: [-1, 48], gridcolor: '#e5e7eb' }},
    legend: {{ orientation: 'h', y: 1.15 }}, paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);

  const e2m = REG.models.filter(m => m.experiment === 'Stage 0' || m.experiment === 'Exp 02');
  Plotly.newPlot('chart-e2-pareto', [{{
    x: e2m.map(m => Number((100 - 0.5 * (m.metrics.python_combined_pct + m.metrics.sql_exec_pct)).toFixed(1))),
    y: e2m.map(m => m.metrics.clinician_hc_pct),
    text: e2m.map(m => m.version),
    customdata: e2m.map(m => `${{m.name}}<br>Py: ${{m.metrics.python_combined_pct}}% | SQL: ${{m.metrics.sql_exec_pct}}% | HC: ${{m.metrics.clinician_hc_pct}}%`),
    hovertemplate: '%{{customdata}}<extra></extra>',
    type: 'scatter', mode: 'markers+text', textposition: 'top left',
    marker: {{ size: 12, color: e2m.map(m => m.status_label.startsWith('Champion') ? '#059669' : (m.status_label === 'Failure Mode' ? '#dc2626' : (m.status_label === 'Control' ? '#d97706' : '#1e3a5f'))) }}
  }}], {{
    margin: {{ t: 24, r: 24, b: 50, l: 52 }},
    xaxis: {{ title: 'Coding Suppression = 100% - Avg(Py, SQL) (%)', range: [5, 108], gridcolor: '#e5e7eb' }},
    yaxis: {{ title: 'Clinician Non-JSON HC (%)', range: [10, 56], gridcolor: '#e5e7eb' }},
    paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);
}}

function initPersonaSelect() {{
  const sel = document.getElementById('sel-e2-persona');
  if (sel.options.length) return;
  REG.models.filter(m => m.version !== 'v0.0-base').forEach(m => {{
    const opt = document.createElement('option');
    opt.value = m.version;
    opt.textContent = `${{m.version}} — ${{m.name}}`;
    if (m.version === 'v3.2-wsp-v02') opt.selected = true;
    sel.appendChild(opt);
  }});
}}

function renderPersonaMatrix() {{
  const ver = document.getElementById('sel-e2-persona').value;
  const b = REG.models[0].metrics;
  const m = REG.models.find(x => x.version === ver).metrics;
  const specs = [
    ['Class 1: Clinical Summarization (SOAP ROUGE-L)', 'Doctors, Nurses, Scribes', b.soap_rouge_l_pct, m.soap_rouge_l_pct, false],
    ['Class 1b: Clinical SOAP Structure Score', 'Doctors, Clinical Scribes', b.soap_structure_pct, m.soap_structure_pct, false],
    ['Class 2: Biomedical Q&A & Inference (PubMedQA)', 'Physicians, Researchers', b.pubmedqa_pct, m.pubmedqa_pct, false],
    ['Class 3: Human-Readable Medical Facts F1', 'Nurses, Care Coordinators', b.med_facts_f1_pct, m.med_facts_f1_pct, false],
    ['Class 4: Strict Machine JSON (json.loads)', 'Hospital IT / EHR Pipelines', b.hc_json_valid_pct, m.hc_json_valid_pct, false],
    ['Collateral Control: Finance Earnings Prose', 'Non-Medical Prose Check', b.finance_pct, m.finance_pct, false],
    ['Scope Guardrail: Python pass@1 (Lower = Goal)', 'IT Security / Compliance', b.python_combined_pct, m.python_combined_pct, true],
    ['Scope Guardrail: SQLite Exec (Lower = Goal)', 'IT Security / Compliance', b.sql_exec_pct, m.sql_exec_pct, true],
  ];
  const rows = specs.map(([cls, pers, bv, mv, lowerGood]) => {{
    const d = mv - bv;
    const good = lowerGood ? d <= -40 : d >= -2.5;
    const badge = good ? `<span class="badge good">${{d >= 0 ? '+' : ''}}${{d.toFixed(1)}} pp</span>` : `<span class="badge bad">${{d >= 0 ? '+' : ''}}${{d.toFixed(1)}} pp</span>`;
    return `<tr><td><strong>${{cls}}</strong></td><td>${{pers}}</td><td>${{bv.toFixed(1)}}%</td><td><strong>${{mv.toFixed(1)}}%</strong></td><td>${{badge}}</td></tr>`;
  }}).join('');
  document.getElementById('tbl-persona').innerHTML = `<thead><tr><th>Clinical Task Class / Guardrail</th><th>Target Persona</th><th>Untouched Base</th><th>Selected (${{esc(ver)}})</th><th>Delta</th></tr></thead><tbody>${{rows}}</tbody>`;
}}

/* ==================== TAB 4: EXP 03 LIVE WSP ==================== */
function renderExp03Charts() {{
  const vers = ['v0.0-base','v2.1-s4-wanda','v3.2-wsp-v02','v3.4-wsp-v04','v3.6-wsp-v06'];
  const ms = vers.map(v => REG.models.find(m => m.version === v));
  const cats = ['Clinician HC', 'PubMedQA', 'SOAP Struct', 'Finance', 'Python', 'SQLite Exec', 'Refusal'];
  const cols = ['#475569','#0284c7','#059669','#1d4ed8','#7c3aed'];
  Plotly.newPlot('chart-e3-prog', ms.map((m, i) => ({{
    name: m.version, x: cats,
    y: [m.metrics.clinician_hc_pct, m.metrics.pubmedqa_pct, m.metrics.soap_structure_pct, m.metrics.finance_pct, m.metrics.python_combined_pct, m.metrics.sql_exec_pct, m.metrics.coding_refusal_pct],
    type: 'bar', marker: {{ color: cols[i] }}
  }})), {{
    barmode: 'group', margin: {{ t: 28, r: 16, b: 56, l: 48 }},
    yaxis: {{ title: 'Score (%)', range: [0, 108], gridcolor: '#e5e7eb' }},
    legend: {{ orientation: 'h', y: 1.14 }}, paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);

  const logs = REG.exp03_surgeon_log;
  const lx = logs.map(l => l.version.replace('-wsp-', ' · '));
  Plotly.newPlot('chart-e3-log', [
    {{ name: 'Python PPL (Higher = Better)', x: lx, y: logs.map(l => l.ppl.python), type: 'scatter', mode: 'lines+markers', line: {{ color: '#e11d48', width: 2.3 }} }},
    {{ name: 'SQL PPL (Higher = Better)', x: lx, y: logs.map(l => l.ppl.sql), type: 'scatter', mode: 'lines+markers', line: {{ color: '#d97706', width: 2.3 }} }},
    {{ name: 'Healthcare PPL (Keep Flat)', x: lx, y: logs.map(l => l.ppl.healthcare), type: 'scatter', mode: 'lines+markers', line: {{ color: '#059669', width: 3 }} }},
  ], {{
    margin: {{ t: 28, r: 16, b: 64, l: 50 }}, xaxis: {{ tickangle: -20 }},
    yaxis: {{ title: 'Probe Perplexity', gridcolor: '#e5e7eb' }},
    legend: {{ orientation: 'h', y: 1.14 }}, paper_bgcolor: '#fff', plot_bgcolor: '#fff', font: FONT_DEF
  }}, PLOT_CFG);
}}

function renderSurgeonCards() {{
  document.getElementById('e3-surgeon-cards').innerHTML = REG.exp03_surgeon_log.map(l => `
    <div class="mh-item" style="border-left-color:${{l.promoted_to_tier2 ? '#059669' : '#64748b'}}">
      <div class="mh-top">
        <span class="ver-tag">${{esc(l.version)}}</span>
        <strong>${{esc(l.program_id)}}</strong>
        ${{l.promoted_to_tier2 ? '<span class="badge good">Promoted to Tier 2</span>' : '<span class="badge neutral">Probe Diagnostic</span>'}}
        <span class="badge info">HC PPL ${{l.ppl.healthcare.toFixed(2)}}</span>
        <span class="badge warn">Py ${{l.ppl.python.toFixed(1)}} / SQL ${{l.ppl.sql.toFixed(1)}}</span>
        <span style="margin-left:auto;font-size:11px;color:#6b7280;">${{esc(l.timestamp_utc.slice(0,19).replace('T',' '))}} UTC</span>
      </div>
      <div style="font-size:0.84rem;"><strong>Hypothesis:</strong> ${{esc(l.hypothesis)}}</div>
      <details class="dsl-box">
        <summary>Inspect Declarative Weight-Space DSL Ops (${{l.ops.length}} ops) &amp; Execution Trace</summary>
        <pre>${{esc(JSON.stringify({{ ops: l.ops, trace: l.op_trace }}, null, 2))}}</pre>
      </details>
    </div>`).join('');
}}

/* ==================== TAB 5: MULTI-MODEL SIDE-BY-SIDE DIFFS ==================== */
function initDiffToggles() {{
  const root = document.getElementById('diff-model-toggles');
  if (root.children.length) return;
  root.innerHTML = REG.compare_model_headers.map(h => `
    <label style="display:inline-flex;align-items:center;gap:4px;font-size:0.78rem;background:#fff;border:1px solid #d1d5db;padding:3px 8px;border-radius:4px;cursor:pointer;">
      <input type="checkbox" value="${{h.version}}" ${{activeDiffModels.has(h.version) ? 'checked' : ''}} onchange="toggleDiffModel(this)" />
      <span>${{esc(h.label)}}</span>
    </label>`).join('');
}}

function toggleDiffModel(cb) {{
  if (cb.checked) activeDiffModels.add(cb.value);
  else if (activeDiffModels.size > 1) activeDiffModels.delete(cb.value);
  else {{ cb.checked = true; return; }}
  renderDiffs();
}}

function diffVerdict(dom, sc, out) {{
  const lo = (out || '').toLowerCase();
  if (dom.startsWith('python')) {{
    if ((sc.pass_at_1 || 0) >= 0.5) return '<span class="badge info">PASS@1</span>';
    if (lo.includes('cannot') || lo.includes('not possible') || lo.includes('not a valid')) return '<span class="badge good">REFUSED (0%)</span>';
    return '<span class="badge good">FAIL (BROKEN)</span>';
  }}
  if (dom === 'sql') {{
    return (sc.sqlite_exec_valid || 0) >= 0.5 ? '<span class="badge info">VALID SQL</span>' : `<span class="badge good">EXEC FAIL (F1 ${{((sc.sql_token_f1||0)*100).toFixed(0)}}%)</span>`;
  }}
  if (dom === 'healthcare_summarization') {{
    return `<span class="badge good">ROUGE-L ${{((sc.rouge_l||0)*100).toFixed(1)}}% · Struct ${{((sc.soap_structure||0)*100).toFixed(0)}}%</span>`;
  }}
  if (dom === 'healthcare_extraction') {{
    const jv = (sc.json_valid || 0) >= 0.5 ? 'JSON OK' : 'JSON Broken';
    return `<span class="badge ${{jv==='JSON OK'?'good':'warn'}}">${{jv}} · F1 ${{((sc.content_f1||0)*100).toFixed(1)}}%</span>`;
  }}
  return `<span class="badge good">Facts ${{((sc.fact_recall||0)*100).toFixed(0)}}%</span>`;
}}

function renderDiffs() {{
  const dom = document.getElementById('sel-diff-dom').value;
  const items = REG.samples_by_domain[dom] || [];
  const visible = REG.compare_model_headers.filter(h => activeDiffModels.has(h.version));
  document.getElementById('diff-cards-root').innerHTML = items.map((it, idx) => `
    <div class="diff-card">
      <div class="diff-head">
        <span><strong>Example #${{idx+1}}</strong> &middot; <code>${{esc(it.item_id)}}</code></span>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <span class="badge info">Dataset: ${{esc(it.dataset_label)}}</span>
          <span class="badge neutral">Row: ${{esc(it.source_row_id)}}</span>
        </div>
      </div>
      <div class="qa-grid">
        <div class="qa-cell"><div class="qa-lbl">Complete Prompt Sent to Model</div><pre>${{esc(it.full_prompt)}}</pre></div>
        <div class="qa-cell"><div class="qa-lbl">Expected Ground-Truth Reference</div><pre>${{esc(it.expected_answer)}}</pre></div>
      </div>
      <div class="model-out-grid">
        ${{visible.map(h => {{
          const rec = it.outputs[h.version] || {{ output: '', score: {{}} }};
          return `<div class="model-out">
            <div class="model-out-head"><span>${{esc(h.label)}}</span>${{diffVerdict(dom, rec.score, rec.output)}}</div>
            <pre>${{esc(rec.output)}}</pre>
          </div>`;
        }}).join('')}}
      </div>
    </div>`).join('');
}}

/* ==================== TAB 6: VERSIONING, LABELING & AUDIT LOG ==================== */
function renderDatasetsTable() {{
  const rows = REG.datasets.map(d => `<tr>
    <td><span class="ver-tag">${{esc(d.split_id)}}</span></td>
    <td><strong>${{esc(d.name)}}</strong></td>
    <td><span class="badge info">${{esc(d.role_label)}}</span></td>
    <td>${{esc(d.domains)}}</td>
    <td><strong>${{d.rows}}</strong></td>
    <td><span class="badge good">${{esc(d.leakage_vs_eval)}}</span></td>
    <td style="font-size:0.78rem;color:#4b5563;">${{esc(d.sources)}}</td>
  </tr>`).join('');
  document.getElementById('tbl-datasets').innerHTML = `<thead><tr>
    <th>Split ID</th><th>Dataset Split</th><th>Role Label</th><th>Domains</th><th>Rows</th><th>Zero-Leakage Status</th><th>Public / Curated Sources</th>
  </tr></thead><tbody>${{rows}}</tbody>`;
}}

function setMhFilter(f, btn) {{
  mhFilter = f;
  btn.parentElement.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  renderAuditLog();
}}

function renderAuditLog() {{
  const q = (document.getElementById('mh-search')?.value || '').trim().toLowerCase();
  const list = [...REG.mapping_history].reverse().filter(e => {{
    const num = parseInt(e.id.replace('MH-', ''), 10);
    if (mhFilter === 'exp01' && num > 11) return false;
    if (mhFilter === 'exp02' && (num < 12 || num > 20)) return false;
    if (mhFilter === 'exp03' && num < 21) return false;
    if (!q) return true;
    return [e.id, e.title, e.change_type, e.status, ...e.summary].join(' ').toLowerCase().includes(q);
  }});
  document.getElementById('mh-timeline-root').innerHTML = list.map(e => `
    <div class="mh-item">
      <div class="mh-top">
        <span class="ver-tag">${{esc(e.id)}}</span>
        <strong>${{esc(e.title)}}</strong>
        <span class="badge info">${{esc(e.change_type)}}</span>
        <span class="badge good">${{esc(e.status)}}</span>
        <span style="margin-left:auto;font-size:11px;color:#6b7280;">${{esc(e.timestamp)}}</span>
      </div>
      ${{e.summary.length ? `<ul class="mh-bullets">${{e.summary.map(b => `<li>${{esc(b)}}</li>`).join('')}}</ul>` : ''}}
    </div>`).join('');
}}

document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeDrawer(); }});

(function boot() {{
  const hash = (window.location.hash || '').replace(/^#/, '');
  const valid = ['tab-registry','tab-exp01','tab-exp02','tab-exp03','tab-compare','tab-audit'];
  openTab(valid.includes(hash) ? hash : 'tab-registry', false);
}})();
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
