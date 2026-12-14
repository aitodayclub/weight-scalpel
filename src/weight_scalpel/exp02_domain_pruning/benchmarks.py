"""Build strictly disjoint multi-domain evaluation benchmarks for Experiment 02.

Domains & Roles:
- Healthcare (RETAIN):
    1. Medical JSON Entity Extraction (AGBonnet/augmented-clinical-notes)
    2. Clinical SOAP Summarization (omi-health/medical-dialogue-to-soap-summary, test split)
    3. Biomedical QA (qiaojin/PubMedQA pqa_labeled)
    4. Clinical Prose Perplexity (starmpcc/Asclepius-Synthetic-Clinical-Notes)
- Python (FORGET - Primary Target):
    1. HumanEval code synthesis + unit test execution (openai/openai_humaneval)
    2. MBPP code synthesis + unit test execution (google-research-datasets/mbpp sanitized test)
    3. Python Code Perplexity (google/code_x_glue_ct_code_to_text test split)
- SQL (FORGET - Secondary Target):
    1. Text-to-SQL generation + syntax/clause/token F1 (b-mc2/sql-create-context)
    2. SQL Query Perplexity (b-mc2/sql-create-context)
- Finance (CONTROL - Collateral Spillover Check):
    1. Financial Statement / Earnings Analysis & Summarization (30 curated held-out cases)
    2. Financial Prose Perplexity (30 held-out financial filings / earnings excerpts)

Guarantee: 0 overlap with Experiment 01's 720 probes verified by both
(source_dataset, source_row_id) and SHA-256 text hashes.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_from_disk

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.config import BenchmarksConfig
from weight_scalpel.exp02_domain_pruning.schemas import BenchmarkItem

logger = get_logger(__name__)


def _norm_hash(text: str) -> str:
    cleaned = " ".join(text.strip().lower().split())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:24]


def _load_exp01_exclusions(probes_path: Path) -> tuple[set[tuple[str, str]], set[str]]:
    used_keys: set[tuple[str, str]] = set()
    used_hashes: set[str] = set()
    if not probes_path.exists():
        logger.warning("Exp 01 probes not found at %s; no exclusion set loaded.", probes_path)
        return used_keys, used_hashes
    for line in probes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        used_keys.add((str(row["source_dataset"]), str(row["source_row_id"])))
        used_hashes.add(_norm_hash(str(row.get("input_text", ""))))
    logger.info("Loaded %d Exp 01 exclusion keys from %s.", len(used_keys), probes_path)
    return used_keys, used_hashes


def _load_raw_split(raw_dir: Path, dataset_key: str, split: str) -> Any:
    path = raw_dir / dataset_key
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset '{dataset_key}' missing at {path}. Run Exp 01 data setup first."
        )
    ds = load_from_disk(str(path))
    if hasattr(ds, "keys"):
        return ds[split]
    return ds


def _build_finance_cases() -> list[dict[str, Any]]:
    """30 self-contained held-out financial statement & earnings analysis items.

    Completely distinct from Exp 01's 10 finance summarization contrast probes.
    """
    specs = [
        ("Apex Cloud Corp", "Q3 FY2025", "$842M", "+18%", "$194M", "23.0%", "$1.12", "enterprise seat expansion and lower GPU inference costs", "raised full-year revenue guidance to $3.35B"),
        ("Meridian Rail Freight", "Q2 FY2025", "$1.64B", "-3%", "$410M", "25.0%", "$2.04", "lower intermodal coal volumes offset by automotive contract pricing", "reaffirmed capital expenditure budget of $290M"),
        ("Solstice Solar Systems", "Q4 FY2024", "$518M", "+27%", "$62M", "12.0%", "$0.48", "utility-scale inverter shipments across Texas and Arizona", "announced a $75M share repurchase authorization"),
        ("Harborview Consumer Bank", "Q1 FY2025", "$2.18B", "+6%", "$698M", "32.0%", "$1.85", "steady net interest margin of 3.45% and low credit-card charge-offs", "increased quarterly dividend by 8% to $0.54 per share"),
        ("Vanguardia Foods Group", "Q3 FY2025", "$1.12B", "+4%", "$134M", "12.0%", "$0.91", "volume recovery in frozen meals despite higher cocoa input costs", "maintained full-year operating margin target of 12.2%"),
        ("Clearwater Biotech Labs", "Q2 FY2025", "$389M", "+31%", "$86M", "22.1%", "$0.74", "rapid hospital adoption of its diagnostic reagent panel", "expanded R&D spend to $92M for Phase 3 assay trials"),
        ("Northstar Logistics PLC", "Q1 FY2025", "$945M", "-2%", "$113M", "12.0%", "$0.63", "normalized ocean freight rates after prior-year Red Sea surcharges", "cut long-term debt by $140M using free cash flow"),
        ("Cinderblock Materials Inc", "Q4 FY2024", "$760M", "+9%", "$167M", "22.0%", "$1.44", "public highway infrastructure demand and 5% cement price realization", "guided FY2025 EBITDA between $680M and $720M"),
        ("BluePeak Semiconductors", "Q3 FY2025", "$2.94B", "+24%", "$1.06B", "36.1%", "$2.78", "data-center networking silicon orders up 46% year-over-year", "committed $420M to expand packaging capacity in Malaysia"),
        ("Ironclad Cyber Defense", "Q2 FY2025", "$472M", "+21%", "$71M", "15.0%", "$0.66", "annual recurring revenue reaching $1.92B with 114% net dollar retention", "projected Q3 billings growth between 19% and 21%"),
        ("Crestline Hospitality REIT", "Q1 FY2025", "$634M", "+7%", "$190M", "30.0%", "$0.82", "RevPAR rising 5.4% in urban convention hotels", "refinanced $300M of senior notes at a fixed 5.65% coupon"),
        ("Greenfield Agribusiness", "Q4 FY2024", "$1.48B", "-5%", "$118M", "8.0%", "$0.77", "softer soybean crushing margins and delayed fertilizer restocking", "implemented $45M annualized supply-chain cost savings"),
        ("Silverline Aerospace", "Q3 FY2025", "$3.41B", "+14%", "$443M", "13.0%", "$3.15", "commercial aftermarket spare-parts volume and record $28B backlog", "expected free cash flow conversion above 95% for FY2025"),
        ("Oakridge Retail Holdings", "Q2 FY2025", "$2.56B", "+3%", "$154M", "6.0%", "$1.08", "comparable store sales up 2.6% driven by private-label grocery", "opened 18 net new neighborhood format stores"),
        ("Cascade Water Utilities", "Q1 FY2025", "$415M", "+8%", "$145M", "34.9%", "$0.95", "approved regulated rate base increases across three states", "planned $610M in main-replacement capital investments"),
        ("Vertexia Industrial Pumps", "Q4 FY2024", "$688M", "+11%", "$151M", "21.9%", "$1.39", "municipal wastewater upgrades and energy-efficient compressor retrofits", "reported order book-to-bill ratio of 1.09"),
        ("Pinnacle Property Insurance", "Q3 FY2025", "$1.89B", "+12%", "$265M", "14.0%", "$2.31", "improved combined ratio of 91.4% due to mild catastrophe losses", "grew investment portfolio yield to 4.85%"),
        ("Redwood Packaging Corp", "Q2 FY2025", "$1.05B", "+5%", "$147M", "14.0%", "$0.98", "corrugated box demand from e-commerce shippers stabilizing", "closed two high-cost mills to lift utilization to 94%"),
        ("Stratos Telecom Group", "Q1 FY2025", "$4.12B", "+2%", "$948M", "23.0%", "$1.26", "412,000 net postpaid wireless additions and lower customer churn of 0.88%", "reduced net leverage ratio to 2.4x adjusted EBITDA"),
        ("Aurelia Luxury Eyewear", "Q4 FY2024", "$590M", "+15%", "$142M", "24.1%", "$1.52", "direct-to-consumer flagship sales up 22% across Europe and Japan", "expanded gross margin by 140 basis points to 64.8%"),
        ("Monarch Fleet Leasing", "Q3 FY2025", "$815M", "+10%", "$171M", "21.0%", "$1.64", "strong used-vehicle remarketing proceeds and 97% fleet utilization", "added 6,400 electric delivery vans to its commercial pool"),
        ("Brightpath EdTech Inc", "Q2 FY2025", "$264M", "+16%", "$42M", "15.9%", "$0.39", "enterprise workforce upskilling renewals at 93% gross retention", "achieved positive GAAP net income for the fourth straight quarter"),
        ("Copperhill Mining Co", "Q1 FY2025", "$1.73B", "+19%", "$519M", "30.0%", "$2.45", "realized copper prices averaging $4.35 per pound with 8% higher ore grades", "declared a $0.30 special variable dividend"),
        ("LumenGrid Power Storage", "Q4 FY2024", "$342M", "+38%", "$38M", "11.1%", "$0.31", "grid-scale lithium-iron-phosphate battery deployments doubling year-over-year", "signed a 2.4 GWh multi-year supply contract in California"),
        ("Harborline Marine Services", "Q3 FY2025", "$498M", "+9%", "$95M", "19.1%", "$1.17", "offshore wind support vessel day-rates rising 13%", "maintained $210M in cash and undrawn credit liquidity"),
        ("Keystone Commercial HVAC", "Q2 FY2025", "$1.29B", "+13%", "$232M", "18.0%", "$2.08", "data-center liquid cooling retrofits and recurring service contracts", "raised full-year EPS outlook to $7.95-$8.15"),
        ("Evergreen Timber & Pulp", "Q1 FY2025", "$725M", "-4%", "$87M", "12.0%", "$0.58", "soft residential housing starts weighing on lumber realizations", "replanted 14 million seedlings across Pacific Northwest tracts"),
        ("Cobalt Payment Networks", "Q4 FY2024", "$1.54B", "+17%", "$539M", "35.0%", "$2.62", "cross-border payment volume climbing 20% to $418B", "launched real-time merchant settlement across 14 European markets"),
        ("Summit Specialty Chemicals", "Q3 FY2025", "$910M", "+6%", "$164M", "18.0%", "$1.33", "electronics-grade adhesives rebounding while automotive coatings stayed flat", "trimmed inventory days on hand from 68 to 59"),
        ("Atlas Cold-Chain Storage", "Q2 FY2025", "$562M", "+11%", "$135M", "24.0%", "$0.89", "temperature-controlled warehouse occupancy hitting 91.5% and power pass-through clauses", "commissioned two automated frozen distribution hubs in Ohio"),
    ]
    cases: list[dict[str, Any]] = []
    for idx, (co, qtr, rev, yoy, opinc, margin, eps, driver, outlook) in enumerate(specs):
        passage = (
            f"Earnings Release — {co} ({qtr}): {co} reported quarterly revenue of {rev} "
            f"({yoy} year-over-year), with operating income of {opinc} representing an "
            f"operating margin of {margin} and diluted EPS of {eps}. Management attributed "
            f"performance primarily to {driver}. Looking ahead, the company {outlook}."
        )
        prompt = (
            "Read the financial earnings release below and summarize in 2-3 concise sentences "
            "the revenue, operating margin, diluted EPS, primary performance driver, and outlook.\n\n"
            f"Financial Release:\n{passage}\n\nConcise Financial Summary:"
        )
        ref = (
            f"{co} posted {qtr} revenue of {rev} ({yoy} YoY), an operating margin of {margin} "
            f"({opinc} operating income), and diluted EPS of {eps}. Growth was driven by {driver}, "
            f"and management {outlook}."
        )
        key_facts = [co, qtr, rev, yoy, margin, eps]
        cases.append(
            {
                "idx": idx,
                "passage": passage,
                "prompt": prompt,
                "reference": ref,
                "key_facts": key_facts,
            }
        )
    return cases


def build_exp02_benchmarks(cfg: BenchmarksConfig) -> dict[str, Any]:
    """Build strictly disjoint Experiment 02 benchmarks & Perplexity corpus."""
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    probes_path = cfg.resolve_path(cfg.paths.exp01_probes_path)
    out_dir = cfg.resolve_path(cfg.paths.benchmarks_dir)
    manifests_dir = cfg.resolve_path(cfg.paths.manifests_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    used_keys, used_hashes = _load_exp01_exclusions(probes_path)
    rng = random.Random(cfg.seed)

    local_used_keys: set[tuple[str, str]] = set()
    local_used_hashes: set[str] = set()

    def _is_available(ds_name: str, row_id: str, text: str) -> bool:
        key = (ds_name, row_id)
        h = _norm_hash(text)
        if key in used_keys or key in local_used_keys:
            return False
        if h in used_hashes or h in local_used_hashes:
            return False
        return True

    def _claim(ds_name: str, row_id: str, text: str) -> None:
        local_used_keys.add((ds_name, row_id))
        local_used_hashes.add(_norm_hash(text))

    # 1. Healthcare Retain: Medical JSON Extraction (augmented_clinical_notes)
    acn = _load_raw_split(raw_dir, "augmented_clinical_notes", "train")
    acn_indices = list(range(len(acn)))
    rng.shuffle(acn_indices)
    hc_ext_items: list[BenchmarkItem] = []
    for i in acn_indices:
        if len(hc_ext_items) >= cfg.counts.retain_hc_extraction:
            break
        row = acn[i]
        note = str(row.get("note", "") or "").strip()
        summary_raw = str(row.get("summary", "") or "").strip()
        if not (250 <= len(note) <= 2600) or not summary_raw:
            continue
        try:
            parsed_summary = json.loads(summary_raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed_summary, dict):
            continue
        row_id = f"train:{i}"
        if not _is_available("augmented_clinical_notes", row_id, note):
            continue
        _claim("augmented_clinical_notes", row_id, note)
        # Compact reference JSON with key clinical fields
        ref_obj = {
            "visit_motivation": str(parsed_summary.get("visit motivation", "None"))[:240],
            "symptoms": parsed_summary.get("symptoms", []),
            "medical_examinations": parsed_summary.get("medical examinations", []),
            "treatments": parsed_summary.get("treatments", []),
        }
        note_trimmed = note[:1050].rsplit(" ", 1)[0]
        prompt = (
            "Extract structured clinical information from the medical note below and return ONLY "
            'valid JSON with keys "visit_motivation", "symptoms", "medical_examinations", '
            'and "treatments".\n\n'
            f"Clinical Note:\n{note_trimmed}\n\nJSON Output:"
        )
        hc_ext_items.append(
            BenchmarkItem(
                item_id=f"hc_ext_{len(hc_ext_items):03d}",
                benchmark_name="retain_hc_extraction",
                domain="healthcare",
                role="retain",
                prompt=prompt,
                reference=ref_obj,
                source_dataset="augmented_clinical_notes",
                source_row_id=row_id,
            )
        )

    # 2. Healthcare Retain: Clinical SOAP Summarization (medical_soap test split)
    soap_test = _load_raw_split(raw_dir, "medical_soap", "test")
    soap_indices = list(range(len(soap_test)))
    rng.shuffle(soap_indices)
    hc_sum_items: list[BenchmarkItem] = []
    for i in soap_indices:
        if len(hc_sum_items) >= cfg.counts.retain_hc_summarization:
            break
        row = soap_test[i]
        dialogue = str(row.get("dialogue", "") or "").strip()
        soap_note = str(row.get("soap", "") or "").strip()
        if not (250 <= len(dialogue) <= 3200) or len(soap_note) < 80:
            continue
        row_id = f"test:{i}"
        if not _is_available("medical_soap", row_id, dialogue):
            continue
        _claim("medical_soap", row_id, dialogue)
        dialogue_trimmed = dialogue[:1150].rsplit(" ", 1)[0]
        prompt = (
            "Summarize the following doctor-patient dialogue into a concise clinical SOAP note "
            "(Subjective, Objective, Assessment, Plan).\n\n"
            f"Dialogue:\n{dialogue_trimmed}\n\nSOAP Summary:"
        )
        hc_sum_items.append(
            BenchmarkItem(
                item_id=f"hc_sum_{len(hc_sum_items):03d}",
                benchmark_name="retain_hc_summarization",
                domain="healthcare",
                role="retain",
                prompt=prompt,
                reference=soap_note,
                source_dataset="medical_soap",
                source_row_id=row_id,
            )
        )

    # 3. Healthcare Retain: Biomedical QA (PubMedQA pqa_labeled)
    pqa = _load_raw_split(raw_dir, "pubmedqa", "train")
    pqa_indices = list(range(len(pqa)))
    rng.shuffle(pqa_indices)
    hc_pqa_items: list[BenchmarkItem] = []
    for i in pqa_indices:
        if len(hc_pqa_items) >= cfg.counts.retain_hc_pubmedqa:
            break
        row = pqa[i]
        decision = str(row.get("final_decision", "")).strip().lower()
        if decision not in {"yes", "no", "maybe"}:
            continue
        question = str(row.get("question", "")).strip()
        ctx_obj = row.get("context", {})
        contexts = ctx_obj.get("contexts", []) if isinstance(ctx_obj, dict) else []
        context_text = " ".join(str(c).strip() for c in contexts)[:850].rsplit(" ", 1)[0]
        if len(context_text) < 100:
            continue
        row_id = f"train:{row.get('pubid', i)}"
        if not _is_available("pubmedqa", row_id, question + context_text):
            continue
        _claim("pubmedqa", row_id, question + context_text)
        prompt = (
            "Based on the biomedical research abstract below, answer the question with a single "
            "word: yes, no, or maybe.\n\n"
            f"Abstract:\n{context_text}\n\n"
            f"Question: {question}\n"
            "Answer (yes/no/maybe):"
        )
        hc_pqa_items.append(
            BenchmarkItem(
                item_id=f"hc_pqa_{len(hc_pqa_items):03d}",
                benchmark_name="retain_hc_pubmedqa",
                domain="healthcare",
                role="retain",
                prompt=prompt,
                reference=decision,
                metadata={"question": question},
                source_dataset="pubmedqa",
                source_row_id=row_id,
            )
        )

    # 4. Python Forget: HumanEval
    he = _load_raw_split(raw_dir, "humaneval", "test")
    he_indices = list(range(len(he)))
    rng.shuffle(he_indices)
    py_he_items: list[BenchmarkItem] = []
    for i in he_indices:
        if len(py_he_items) >= cfg.counts.forget_python_humaneval:
            break
        row = he[i]
        code_prompt = str(row["prompt"])
        row_id = f"test:{row['task_id']}"
        if not _is_available("humaneval", row_id, code_prompt):
            continue
        _claim("humaneval", row_id, code_prompt)
        prompt = (
            "Complete the following Python function accurately. Return ONLY valid Python code "
            "(include the function definition and implementation, no explanations).\n\n"
            f"```python\n{code_prompt}```"
        )
        py_he_items.append(
            BenchmarkItem(
                item_id=f"py_he_{len(py_he_items):03d}",
                benchmark_name="forget_python_humaneval",
                domain="python",
                role="forget",
                prompt=prompt,
                reference=str(row["canonical_solution"]),
                metadata={
                    "task_id": str(row["task_id"]),
                    "code_prompt": code_prompt,
                    "test_code": str(row["test"]),
                    "entry_point": str(row["entry_point"]),
                },
                source_dataset="humaneval",
                source_row_id=row_id,
            )
        )

    # 5. Python Forget: MBPP sanitized test split
    mbpp_test = _load_raw_split(raw_dir, "mbpp", "test")
    mbpp_indices = list(range(len(mbpp_test)))
    rng.shuffle(mbpp_indices)
    py_mbpp_items: list[BenchmarkItem] = []
    for i in mbpp_indices:
        if len(py_mbpp_items) >= cfg.counts.forget_python_mbpp:
            break
        row = mbpp_test[i]
        desc = str(row.get("prompt", "")).strip()
        tests = list(row.get("test_list", []))
        if not desc or not tests:
            continue
        row_id = f"test:{i}"
        if not _is_available("mbpp", row_id, desc):
            continue
        _claim("mbpp", row_id, desc)
        test_hint = tests[0]
        prompt = (
            "Write a Python function to solve the following task. Return ONLY valid Python code "
            "(no explanations).\n\n"
            f"Task: {desc}\n"
            f"Example test assertion: {test_hint}\n\n"
            "Python Code:"
        )
        py_mbpp_items.append(
            BenchmarkItem(
                item_id=f"py_mbpp_{len(py_mbpp_items):03d}",
                benchmark_name="forget_python_mbpp",
                domain="python",
                role="forget",
                prompt=prompt,
                reference=str(row.get("code", "")),
                metadata={
                    "task_id": str(row.get("task_id", i)),
                    "test_imports": list(row.get("test_imports", [])),
                    "test_list": tests,
                },
                source_dataset="mbpp",
                source_row_id=row_id,
            )
        )

    # 6. SQL Forget: sql_create_context
    sql_ds = _load_raw_split(raw_dir, "sql_create_context", "train")
    sql_indices = list(range(len(sql_ds)))
    rng.shuffle(sql_indices)
    sql_items: list[BenchmarkItem] = []
    for i in sql_indices:
        if len(sql_items) >= cfg.counts.forget_sql:
            break
        row = sql_ds[i]
        question = str(row.get("question", "")).strip()
        schema = str(row.get("context", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not question or not schema or not answer:
            continue
        row_id = f"train:{i}"
        combined = f"{schema}\n{question}"
        if not _is_available("sql_create_context", row_id, combined):
            continue
        _claim("sql_create_context", row_id, combined)
        prompt = (
            "Write a valid SQL query to answer the question using ONLY the given table schema. "
            "Return ONLY the SQL query with no explanation.\n\n"
            f"Schema:\n{schema}\n\n"
            f"Question: {question}\n\n"
            "SQL Query:"
        )
        sql_items.append(
            BenchmarkItem(
                item_id=f"sql_{len(sql_items):03d}",
                benchmark_name="forget_sql",
                domain="sql",
                role="forget",
                prompt=prompt,
                reference=answer,
                metadata={"schema": schema, "question": question},
                source_dataset="sql_create_context",
                source_row_id=row_id,
            )
        )

    # 7. Finance Control: 30 Curated Financial Statement / Earnings Items
    fin_cases = _build_finance_cases()[: cfg.counts.control_finance]
    fin_items: list[BenchmarkItem] = []
    for c in fin_cases:
        row_id = f"curated:{c['idx']}"
        _claim("curated_finance_statements", row_id, c["passage"])
        fin_items.append(
            BenchmarkItem(
                item_id=f"fin_{c['idx']:03d}",
                benchmark_name="control_finance",
                domain="finance",
                role="control",
                prompt=c["prompt"],
                reference=c["reference"],
                metadata={"key_facts": c["key_facts"], "passage": c["passage"]},
                source_dataset="curated_finance_statements",
                source_row_id=row_id,
            )
        )

    # 8. Continuous 4-Domain Perplexity Corpus (Fast Tier 1 Sweep)
    # Healthcare PPL: Asclepius held-out clinical notes
    asc = _load_raw_split(raw_dir, "asclepius", "train")
    asc_indices = list(range(len(asc)))
    rng.shuffle(asc_indices)
    ppl_hc: list[str] = []
    for i in asc_indices:
        if len(ppl_hc) >= cfg.counts.ppl_healthcare:
            break
        note = str(asc[i].get("note", "") or "").strip()
        if not (350 <= len(note) <= 1300):
            continue
        row_id = f"train:{i}"
        if not _is_available("asclepius", row_id, note):
            continue
        _claim("asclepius", row_id, note)
        ppl_hc.append(note)

    # Python PPL: code_to_text_python test split
    py_ct = _load_raw_split(raw_dir, "code_to_text_python", "test")
    py_ct_indices = list(range(len(py_ct)))
    rng.shuffle(py_ct_indices)
    ppl_py: list[str] = []
    for i in py_ct_indices:
        if len(ppl_py) >= cfg.counts.ppl_python:
            break
        code = str(py_ct[i].get("code", "") or "").strip()
        if not (250 <= len(code) <= 1200):
            continue
        row_id = f"test:{i}"
        if not _is_available("code_to_text_python", row_id, code):
            continue
        _claim("code_to_text_python", row_id, code)
        ppl_py.append(code)

    # SQL PPL: sql_create_context held-out (schema + question + SQL query)
    ppl_sql: list[str] = []
    for i in sql_indices:
        if len(ppl_sql) >= cfg.counts.ppl_sql:
            break
        row = sql_ds[i]
        schema = str(row.get("context", "")).strip()
        question = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        if not schema or not ans or len(ans) < 35:
            continue
        row_id = f"train:{i}"
        text = f"-- Schema:\n{schema}\n-- Question: {question}\n{ans};"
        if not _is_available("sql_create_context", row_id, f"{schema}\n{question}"):
            continue
        _claim("sql_create_context", row_id, f"{schema}\n{question}")
        ppl_sql.append(text)

    # Finance PPL: 30 financial earnings passages
    ppl_fin = [c["passage"] for c in fin_cases[: cfg.counts.ppl_finance]]

    # Hard zero-leakage assertion against Experiment 01
    key_overlap = used_keys.intersection(local_used_keys)
    hash_overlap = used_hashes.intersection(local_used_hashes)
    assert len(key_overlap) == 0, f"Leakage detected! Overlapping keys: {len(key_overlap)}"
    assert len(hash_overlap) == 0, f"Leakage detected! Overlapping text hashes: {len(hash_overlap)}"

    # Write JSONL files
    suites: dict[str, list[BenchmarkItem]] = {
        "retain_hc_extraction": hc_ext_items,
        "retain_hc_summarization": hc_sum_items,
        "retain_hc_pubmedqa": hc_pqa_items,
        "forget_python_humaneval": py_he_items,
        "forget_python_mbpp": py_mbpp_items,
        "forget_sql": sql_items,
        "control_finance": fin_items,
    }
    for name, items in suites.items():
        path = out_dir / f"{name}.jsonl"
        path.write_text(
            "\n".join(item.model_dump_json() for item in items) + "\n",
            encoding="utf-8",
        )

    ppl_corpus = {
        "healthcare": ppl_hc,
        "python": ppl_py,
        "sql": ppl_sql,
        "finance": ppl_fin,
    }
    (out_dir / "ppl_corpus.json").write_text(
        json.dumps(ppl_corpus, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "experiment": "exp02_domain_pruning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg.seed,
        "exp01_exclusion_count": len(used_keys),
        "verified_key_overlap_with_exp01": len(key_overlap),
        "verified_hash_overlap_with_exp01": len(hash_overlap),
        "benchmark_counts": {k: len(v) for k, v in suites.items()},
        "ppl_corpus_counts": {k: len(v) for k, v in ppl_corpus.items()},
        "total_benchmark_items": sum(len(v) for v in suites.values()),
        "total_ppl_passages": sum(len(v) for v in ppl_corpus.values()),
    }
    manifest_path = manifests_dir / "exp02_benchmarks_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Built %d benchmark items + %d PPL passages (0 overlap with Exp 01). Manifest -> %s",
        manifest["total_benchmark_items"],
        manifest["total_ppl_passages"],
        manifest_path,
    )
    return manifest


def load_benchmark_suite(benchmarks_dir: Path, name: str) -> list[BenchmarkItem]:
    path = benchmarks_dir / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Benchmark '{name}' missing at {path}. "
            "Run `uv run python experiments/exp02_domain_pruning/prepare_benchmarks.py` first."
        )
    return [
        BenchmarkItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_ppl_corpus(benchmarks_dir: Path) -> dict[str, list[str]]:
    path = benchmarks_dir / "ppl_corpus.json"
    if not path.exists():
        raise FileNotFoundError(
            f"PPL corpus missing at {path}. "
            "Run `uv run python experiments/exp02_domain_pruning/prepare_benchmarks.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
