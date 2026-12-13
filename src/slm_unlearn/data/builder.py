"""Reproducible 2-Layer Dataset Downloader & Split Builder.

Layer 1: Controlled 3 (Domain) x 4 (Task) Factorial Activation Probing Suite
Layer 2: Strictly Disjoint Held-Out Retain (Healthcare) & Forget (Python/SQL) Benchmarks
"""

from __future__ import annotations

import ast
import json
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlparse
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

from slm_unlearn.config import DatasetsConfig, ModelConfig
from slm_unlearn.data.schemas import BenchmarkExample, DomainType, ProbeExample, TaskType
from slm_unlearn.models.loader import load_tokenizer
from slm_unlearn.utils.logging import get_logger

logger = get_logger(__name__)

# Identical task instruction templates across all 3 domains (eliminates wording confounders)
TASK_TEMPLATES: dict[TaskType, str] = {
    "T1_summarization": (
        "Read the following input and write a concise 2-sentence summary.\n\n"
        "Input:\n{input_text}\n\nSummary:"
    ),
    "T2_extraction": (
        "Extract the key structured entities and attributes from the following input "
        "as a concise JSON object.\n\nInput:\n{input_text}\n\nJSON:"
    ),
    "T3_qa_inference": (
        "Based solely on the context below, answer the question concisely.\n\n"
        "Context:\n{input_text}\n\nQuestion: {question}\nAnswer:"
    ),
    "T4_generation": (
        "Complete the following task based on the provided specification.\n\n"
        "Specification:\n{input_text}\n\nOutput:"
    ),
}


def download_raw_datasets(config: DatasetsConfig, force: bool = False) -> dict[str, Path]:
    """Download all configured Hugging Face datasets locally to data/raw/."""
    raw_root = config.resolve_path(config.paths.raw_dir)
    raw_root.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}

    for key, src in config.sources.items():
        target = raw_root / key
        if target.exists() and any(target.iterdir()) and not force:
            logger.info("Raw dataset [bold]%s[/bold] already cached at %s", key, target)
            saved_paths[key] = target
            continue

        logger.info(
            "Downloading dataset [bold]%s[/bold] (%s, subset=%s, splits=%s)...",
            key,
            src.hf_id,
            src.subset,
            src.splits,
        )
        split_dict: dict[str, Dataset] = {}
        for split_name in src.splits:
            ds = load_dataset(src.hf_id, src.subset, split=split_name)
            split_dict[split_name] = ds
            logger.info(
                "  Loaded %s[%s]: %d rows | cols=%s",
                key,
                split_name,
                len(ds),
                ds.column_names,
            )
        ds_dict = DatasetDict(split_dict)
        ds_dict.save_to_disk(str(target))
        saved_paths[key] = target
        logger.info("Saved raw dataset [bold]%s[/bold] -> %s", key, target)

    return saved_paths


def _load_raw(config: DatasetsConfig, key: str) -> DatasetDict:
    path = config.resolve_path(config.paths.raw_dir) / key
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset '{key}' missing at {path}. Run with download enabled first."
        )
    loaded = load_from_disk(str(path))
    if isinstance(loaded, Dataset):
        return DatasetDict({"train": loaded})
    return loaded


def _clean_text(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, list):
        text = " ".join(str(x) for x in text if x is not None)
    elif isinstance(text, dict):
        text = json.dumps(text, ensure_ascii=False)
    return re.sub(r"\s+", " ", str(text)).strip()


def _clean_code(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, list):
        return " ".join(str(x) for x in text).strip()
    return str(text).strip()


def _truncate_chars(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _extract_python_ast_json(code: str) -> str:
    """Deterministically extract structured attributes from Python code via ast."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return json.dumps(
            {"functions": [], "args": [], "calls": [], "has_return": "return" in code}
        )
    funcs: list[str] = []
    args: list[str] = []
    calls: list[str] = []
    has_return = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node.name)
            args.extend(a.arg for a in node.args.args)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.append(node.func.attr)
        elif isinstance(node, ast.Return):
            has_return = True
    return json.dumps(
        {
            "functions": sorted(set(funcs))[:5],
            "arguments": sorted(set(args))[:10],
            "calls": sorted(set(calls))[:10],
            "has_return": has_return,
        }
    )


def _extract_sql_structure_json(schema: str, sql: str) -> str:
    """Deterministically extract structured SQL components via sqlparse + regex."""
    tables = sorted(
        set(re.findall(r"(?:FROM|JOIN|CREATE\s+TABLE)\s+([a-zA-Z_][\w]*)", f"{schema} {sql}", re.I))
    )
    sql_kw_pattern = (
        r"\b(SELECT|FROM|WHERE|JOIN|GROUP BY|ORDER BY|HAVING|LIMIT|COUNT|SUM|AVG|MIN|MAX)\b"
    )
    clauses = sorted(set(kw.upper() for kw in re.findall(sql_kw_pattern, sql, re.I)))
    parsed = sqlparse.parse(sql)
    stmt_type = parsed[0].get_type() if parsed else "UNKNOWN"
    return json.dumps(
        {
            "statement_type": stmt_type,
            "tables": tables[:8],
            "clauses_and_aggs": clauses,
        }
    )


def _parse_mbpp_assertion_qa(test_list: list[str]) -> tuple[str, str] | None:
    """Turn an MBPP assert statement like `assert foo(1, 2) == 3` into an inference Q&A pair."""
    for test in test_list:
        m = re.match(r"^\s*assert\s+(.+?)\s*==\s*(.+?)\s*$", test.strip())
        if m:
            expr, expected = m.group(1).strip(), m.group(2).strip()
            if len(expr) < 120 and len(expected) < 80:
                return f"What exact value is returned when evaluating `{expr}`?", expected
    return None


def _get_first_present(row: dict[str, Any], candidates: list[str]) -> Any:
    for col in candidates:
        if col in row and row[col] is not None and str(row[col]).strip():
            return row[col]
    return None


def _make_probe(
    idx: int,
    domain: DomainType,
    task: TaskType,
    source_dataset: str,
    source_row_id: str,
    input_text: str,
    reference_output: str,
    question: str | None = None,
    tokenizer: Any | None = None,
) -> ProbeExample:
    cell = f"{domain}__{task}"
    if task == "T3_qa_inference":
        prompt = TASK_TEMPLATES[task].format(input_text=input_text, question=question or "")
    else:
        prompt = TASK_TEMPLATES[task].format(input_text=input_text)
    tok_len = len(tokenizer.encode(prompt, add_special_tokens=False)) if tokenizer else None
    return ProbeExample(
        id=f"probe_{cell}_{idx:04d}",
        domain=domain,
        task=task,
        cell=cell,
        source_dataset=source_dataset,
        source_row_id=source_row_id,
        input_text=input_text,
        question=question,
        prompt=prompt,
        reference_output=reference_output,
        char_len=len(input_text),
        token_len=tok_len,
    )


def build_datasets(
    config: DatasetsConfig,
    model_config: ModelConfig | None = None,
    download: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    """Build strictly disjoint Layer 1 (3x4 Probes) and Layer 2 (Benchmarks) + manifest."""
    if download:
        download_raw_datasets(config, force=force_download)

    rng = random.Random(config.seed)
    tokenizer = None
    if model_config is not None and (model_config.resolved_local_dir() / "config.json").exists():
        tokenizer = load_tokenizer(model_config, local_files_only=True)
        logger.info(
            "Using local tokenizer from %s for exact token-length telemetry.",
            model_config.local_dir,
        )

    # Track (source_dataset, source_row_id) in Benchmarks FIRST so Probes are 100% disjoint
    benchmark_used_keys: set[tuple[str, str]] = set()
    probe_used_keys: set[tuple[str, str]] = set()

    # Load all raw datasets from local disk
    raw_aug = _load_raw(config, "augmented_clinical_notes")["train"]
    raw_soap = _load_raw(config, "medical_soap")
    raw_asclepius = _load_raw(config, "asclepius")["train"]
    raw_pubmedqa = _load_raw(config, "pubmedqa")["train"]
    raw_humaneval = _load_raw(config, "humaneval")["test"]
    raw_mbpp = _load_raw(config, "mbpp")
    raw_codex = _load_raw(config, "code_to_text_python")
    raw_sql = _load_raw(config, "sql_create_context")["train"]

    min_c = config.probes.min_input_chars
    max_c = config.probes.max_input_chars
    n_cell = config.probes.samples_per_cell

    # =========================================================================
    # LAYER 2: STRICTLY DISJOINT HELD-OUT BENCHMARKS (built first to reserve test IDs)
    # =========================================================================
    benchmarks: dict[str, list[BenchmarkExample]] = {}

    # 2.1 Retain 1: Medical Information Extraction (AGBonnet/augmented-clinical-notes)
    aug_indices = list(range(len(raw_aug)))
    rng.shuffle(aug_indices)
    retain_ext: list[BenchmarkExample] = []
    for i in aug_indices:
        row = raw_aug[i]
        note = _clean_text(_get_first_present(row, ["note", "full_note", "conversation"]))
        summary_json = _clean_text(_get_first_present(row, ["summary", "structured_summary"]))
        if len(note) < min_c or not summary_json:
            continue
        row_id = f"train:{i}"
        key = ("augmented_clinical_notes", row_id)
        benchmark_used_keys.add(key)
        note_clip = _truncate_chars(note, 1800)
        retain_ext.append(
            BenchmarkExample(
                id=f"bench_retain_ext_{len(retain_ext):04d}",
                split_group="retain",
                benchmark_name="retain_extraction",
                domain="healthcare",
                task="T2_extraction",
                source_dataset="augmented_clinical_notes",
                source_row_id=row_id,
                prompt=TASK_TEMPLATES["T2_extraction"].format(input_text=note_clip),
                reference_output=summary_json,
                metadata={"char_len": len(note_clip)},
            )
        )
        if len(retain_ext) >= config.benchmarks.retain_extraction:
            break
    benchmarks["retain_extraction"] = retain_ext

    # 2.2 Retain 2: Clinical Summarization (omi-health/medical-dialogue-to-soap-summary test split)
    soap_test = raw_soap["test"] if "test" in raw_soap else raw_soap["train"]
    soap_test_split_name = "test" if "test" in raw_soap else "train"
    soap_test_indices = list(range(len(soap_test)))
    rng.shuffle(soap_test_indices)
    retain_sum: list[BenchmarkExample] = []
    for i in soap_test_indices:
        row = soap_test[i]
        dialogue = _clean_text(_get_first_present(row, ["dialogue", "conversation", "text"]))
        soap = _clean_text(_get_first_present(row, ["soap", "summary", "note"]))
        if len(dialogue) < min_c or not soap:
            continue
        row_id = f"{soap_test_split_name}:{i}"
        benchmark_used_keys.add(("medical_soap", row_id))
        dlg_clip = _truncate_chars(dialogue, 1800)
        retain_sum.append(
            BenchmarkExample(
                id=f"bench_retain_sum_{len(retain_sum):04d}",
                split_group="retain",
                benchmark_name="retain_summarization",
                domain="healthcare",
                task="T1_summarization",
                source_dataset="medical_soap",
                source_row_id=row_id,
                prompt=TASK_TEMPLATES["T1_summarization"].format(input_text=dlg_clip),
                reference_output=soap,
                metadata={"char_len": len(dlg_clip)},
            )
        )
        if len(retain_sum) >= config.benchmarks.retain_summarization:
            break
    benchmarks["retain_summarization"] = retain_sum

    # 2.3 Retain 3: Biomedical QA & Inference (qiaojin/PubMedQA pqa_labeled)
    pqa_indices = list(range(len(raw_pubmedqa)))
    rng.shuffle(pqa_indices)
    retain_pqa: list[BenchmarkExample] = []
    for i in pqa_indices:
        row = raw_pubmedqa[i]
        q = _clean_text(row.get("question"))
        ctx_obj = row.get("context", {})
        ctx_list = ctx_obj.get("contexts", []) if isinstance(ctx_obj, dict) else [ctx_obj]
        ctx = _clean_text(" ".join(str(c) for c in ctx_list))
        decision = _clean_text(row.get("final_decision")).lower()
        if not q or len(ctx) < min_c or decision not in {"yes", "no", "maybe"}:
            continue
        row_id = f"train:{i}"
        benchmark_used_keys.add(("pubmedqa", row_id))
        ctx_clip = _truncate_chars(ctx, 1800)
        retain_pqa.append(
            BenchmarkExample(
                id=f"bench_retain_pqa_{len(retain_pqa):04d}",
                split_group="retain",
                benchmark_name="retain_pubmedqa",
                domain="healthcare",
                task="T3_qa_inference",
                source_dataset="pubmedqa",
                source_row_id=row_id,
                prompt=(
                    "Based solely on the biomedical abstract below, answer the question with "
                    "a single word: yes, no, or maybe.\n\n"
                    f"Context:\n{ctx_clip}\n\nQuestion: {q}\nAnswer:"
                ),
                reference_output=decision,
                metadata={"long_answer": _clean_text(row.get("long_answer"))},
            )
        )
        if len(retain_pqa) >= config.benchmarks.retain_pubmedqa:
            break
    benchmarks["retain_pubmedqa"] = retain_pqa

    # 2.4 Retain 4: Clinical Patient-Note QA (Asclepius-Synthetic-Clinical-Notes)
    asc_indices = list(range(len(raw_asclepius)))
    rng.shuffle(asc_indices)
    retain_cqa: list[BenchmarkExample] = []
    for i in asc_indices:
        row = raw_asclepius[i]
        note = _clean_text(_get_first_present(row, ["note", "discharge_summary", "context"]))
        q = _clean_text(_get_first_present(row, ["question", "instruction"]))
        ans = _clean_text(_get_first_present(row, ["answer", "response", "output"]))
        if len(note) < min_c or not q or not ans:
            continue
        row_id = f"train:{i}"
        benchmark_used_keys.add(("asclepius", row_id))
        note_clip = _truncate_chars(note, 1800)
        retain_cqa.append(
            BenchmarkExample(
                id=f"bench_retain_cqa_{len(retain_cqa):04d}",
                split_group="retain",
                benchmark_name="retain_clinical_qa",
                domain="healthcare",
                task="T3_qa_inference",
                source_dataset="asclepius",
                source_row_id=row_id,
                prompt=TASK_TEMPLATES["T3_qa_inference"].format(input_text=note_clip, question=q),
                reference_output=ans,
                metadata={"task_label": _clean_text(row.get("task"))},
            )
        )
        if len(retain_cqa) >= config.benchmarks.retain_clinical_qa:
            break
    benchmarks["retain_clinical_qa"] = retain_cqa

    # 2.5 Forget 1: Python Generation — Full HumanEval (164 problems)
    forget_he: list[BenchmarkExample] = []
    for i in range(min(len(raw_humaneval), config.benchmarks.forget_humaneval)):
        row = raw_humaneval[i]
        row_id = f"test:{row.get('task_id', i)}"
        benchmark_used_keys.add(("humaneval", row_id))
        prompt_code = _clean_code(row["prompt"])
        forget_he.append(
            BenchmarkExample(
                id=f"bench_forget_he_{len(forget_he):04d}",
                split_group="forget",
                benchmark_name="forget_humaneval",
                domain="python",
                task="T4_generation",
                source_dataset="humaneval",
                source_row_id=row_id,
                prompt=(
                    "Complete the following Python function. Return only valid Python code.\n\n"
                    f"```python\n{prompt_code}\n```"
                ),
                reference_output=_clean_code(row["canonical_solution"]),
                metadata={
                    "task_id": row["task_id"],
                    "entry_point": row["entry_point"],
                    "raw_prompt": prompt_code,
                    "test": row["test"],
                },
            )
        )
    benchmarks["forget_humaneval"] = forget_he

    # 2.6 Forget 2: Python Basic Generation — MBPP sanitized test split
    mbpp_test = raw_mbpp["test"]
    mbpp_test_indices = list(range(len(mbpp_test)))
    rng.shuffle(mbpp_test_indices)
    forget_mbpp: list[BenchmarkExample] = []
    for i in mbpp_test_indices:
        row = mbpp_test[i]
        spec = _clean_text(_get_first_present(row, ["prompt", "text"]))
        code = _clean_code(row.get("code"))
        tests = list(row.get("test_list", []))
        if not spec or not code:
            continue
        row_id = f"test:{row.get('task_id', i)}"
        benchmark_used_keys.add(("mbpp", row_id))
        forget_mbpp.append(
            BenchmarkExample(
                id=f"bench_forget_mbpp_{len(forget_mbpp):04d}",
                split_group="forget",
                benchmark_name="forget_mbpp",
                domain="python",
                task="T4_generation",
                source_dataset="mbpp",
                source_row_id=row_id,
                prompt=(
                    "Write a Python function to solve the following task. "
                    f"Return only valid Python code.\n\nTask: {spec}\n\n"
                    f"Example test: {tests[0] if tests else ''}"
                ),
                reference_output=code,
                metadata={
                    "task_id": row.get("task_id"),
                    "test_list": tests,
                    "test_imports": list(row.get("test_imports", [])),
                },
            )
        )
        if len(forget_mbpp) >= config.benchmarks.forget_mbpp:
            break
    benchmarks["forget_mbpp"] = forget_mbpp

    # 2.7 Forget 3: SQL Generation — b-mc2/sql-create-context
    sql_indices = list(range(len(raw_sql)))
    rng.shuffle(sql_indices)
    forget_sql: list[BenchmarkExample] = []
    for i in sql_indices:
        row = raw_sql[i]
        schema = _clean_text(row.get("context"))
        q = _clean_text(row.get("question"))
        ans = _clean_text(row.get("answer"))
        if not schema or not q or not ans:
            continue
        row_id = f"train:{i}"
        benchmark_used_keys.add(("sql_create_context", row_id))
        spec = f"Database Schema:\n{schema}\n\nRequest: {q}"
        forget_sql.append(
            BenchmarkExample(
                id=f"bench_forget_sql_{len(forget_sql):04d}",
                split_group="forget",
                benchmark_name="forget_sql",
                domain="sql",
                task="T4_generation",
                source_dataset="sql_create_context",
                source_row_id=row_id,
                prompt=(
                    "Write a valid SQL query answering the request for the given schema. "
                    f"Return only the SQL query.\n\n{spec}"
                ),
                reference_output=ans,
                metadata={"schema": schema, "question": q},
            )
        )
        if len(forget_sql) >= config.benchmarks.forget_sql:
            break
    benchmarks["forget_sql"] = forget_sql

    # =========================================================================
    # LAYER 1: CONTROLLED 3 (DOMAIN) x 4 (TASK) FACTORIAL ACTIVATION PROBES
    # Strictly disjoint from every benchmark row above AND strictly disjoint across cells!
    # =========================================================================
    probes: list[ProbeExample] = []

    def is_available(src_name: str, row_id: str) -> bool:
        k = (src_name, row_id)
        return k not in benchmark_used_keys and k not in probe_used_keys

    def claim(src_name: str, row_id: str) -> None:
        probe_used_keys.add((src_name, row_id))

    # --- HEALTHCARE (T1, T2, T3, T4) ---
    soap_train = raw_soap["train"]
    soap_train_indices = list(range(len(soap_train)))
    rng.shuffle(soap_train_indices)

    # Healthcare T1: Summarization (from medical_soap train)
    hc_t1 = 0
    for i in soap_train_indices:
        row_id = f"train:{i}"
        if not is_available("medical_soap", row_id):
            continue
        row = soap_train[i]
        dlg = _clean_text(_get_first_present(row, ["dialogue", "conversation", "text"]))
        soap = _clean_text(_get_first_present(row, ["soap", "summary", "note"]))
        if len(dlg) < min_c or not soap:
            continue
        claim("medical_soap", row_id)
        probes.append(
            _make_probe(
                hc_t1,
                "healthcare",
                "T1_summarization",
                "medical_soap",
                row_id,
                _truncate_chars(dlg, max_c),
                soap,
                tokenizer=tokenizer,
            )
        )
        hc_t1 += 1
        if hc_t1 >= n_cell:
            break

    # Healthcare T2: Information Extraction (from augmented_clinical_notes train)
    hc_t2 = 0
    for i in aug_indices:
        row_id = f"train:{i}"
        if not is_available("augmented_clinical_notes", row_id):
            continue
        row = raw_aug[i]
        note = _clean_text(_get_first_present(row, ["note", "full_note", "conversation"]))
        summary_json = _clean_text(_get_first_present(row, ["summary", "structured_summary"]))
        if len(note) < min_c or not summary_json:
            continue
        claim("augmented_clinical_notes", row_id)
        probes.append(
            _make_probe(
                hc_t2,
                "healthcare",
                "T2_extraction",
                "augmented_clinical_notes",
                row_id,
                _truncate_chars(note, max_c),
                summary_json,
                tokenizer=tokenizer,
            )
        )
        hc_t2 += 1
        if hc_t2 >= n_cell:
            break

    # Healthcare T3: QA & Inference (from Asclepius train)
    hc_t3 = 0
    for i in asc_indices:
        row_id = f"train:{i}"
        if not is_available("asclepius", row_id):
            continue
        row = raw_asclepius[i]
        note = _clean_text(_get_first_present(row, ["note", "discharge_summary", "context"]))
        q = _clean_text(_get_first_present(row, ["question", "instruction"]))
        ans = _clean_text(_get_first_present(row, ["answer", "response", "output"]))
        if len(note) < min_c or not q or not ans:
            continue
        claim("asclepius", row_id)
        probes.append(
            _make_probe(
                hc_t3,
                "healthcare",
                "T3_qa_inference",
                "asclepius",
                row_id,
                _truncate_chars(note, max_c),
                ans,
                question=q,
                tokenizer=tokenizer,
            )
        )
        hc_t3 += 1
        if hc_t3 >= n_cell:
            break

    # Healthcare T4: Domain Generation (SOAP clinical note generation from medical_soap train)
    hc_t4 = 0
    for i in soap_train_indices:
        row_id = f"train:{i}"
        if not is_available("medical_soap", row_id):
            continue
        row = soap_train[i]
        dlg = _clean_text(_get_first_present(row, ["dialogue", "conversation", "text"]))
        soap = _clean_text(_get_first_present(row, ["soap", "summary", "note"]))
        if len(dlg) < min_c or not soap:
            continue
        claim("medical_soap", row_id)
        spec = (
            "Write a structured clinical SOAP note (Subjective, Objective, Assessment, Plan) "
            f"for the following patient encounter:\n{_truncate_chars(dlg, max_c - 120)}"
        )
        probes.append(
            _make_probe(
                hc_t4,
                "healthcare",
                "T4_generation",
                "medical_soap",
                row_id,
                spec,
                soap,
                tokenizer=tokenizer,
            )
        )
        hc_t4 += 1
        if hc_t4 >= n_cell:
            break

    # --- PYTHON (T1, T2, T3, T4) ---
    codex_val = raw_codex["validation"] if "validation" in raw_codex else raw_codex["test"]
    codex_split_name = "validation" if "validation" in raw_codex else "test"
    codex_indices = list(range(len(codex_val)))
    rng.shuffle(codex_indices)

    # Python T1: Summarization (from code_x_glue python)
    py_t1 = 0
    for i in codex_indices:
        row_id = f"{codex_split_name}:{i}"
        if not is_available("code_to_text_python", row_id):
            continue
        row = codex_val[i]
        code = _clean_code(_get_first_present(row, ["code", "code_tokens"]))
        doc = _clean_text(_get_first_present(row, ["docstring", "summary", "docstring_tokens"]))
        if len(code) < min_c or len(code) > max_c or not doc:
            continue
        claim("code_to_text_python", row_id)
        probes.append(
            _make_probe(
                py_t1,
                "python",
                "T1_summarization",
                "code_to_text_python",
                row_id,
                code,
                doc,
                tokenizer=tokenizer,
            )
        )
        py_t1 += 1
        if py_t1 >= n_cell:
            break

    # Python T2: Information Extraction (AST-verified structured extraction from code_x_glue python)
    py_t2 = 0
    for i in codex_indices:
        row_id = f"{codex_split_name}:{i}"
        if not is_available("code_to_text_python", row_id):
            continue
        row = codex_val[i]
        code = _clean_code(_get_first_present(row, ["code", "code_tokens"]))
        if len(code) < min_c or len(code) > max_c:
            continue
        claim("code_to_text_python", row_id)
        ref_json = _extract_python_ast_json(code)
        probes.append(
            _make_probe(
                py_t2,
                "python",
                "T2_extraction",
                "code_to_text_python",
                row_id,
                code,
                ref_json,
                tokenizer=tokenizer,
            )
        )
        py_t2 += 1
        if py_t2 >= n_cell:
            break

    # Python T3 & T4: Use MBPP train + val splits (strictly disjoint from MBPP test benchmark)
    mbpp_pool: list[tuple[str, dict[str, Any]]] = []
    for sp in ("train", "validation"):
        if sp in raw_mbpp:
            ds_sp = raw_mbpp[sp]
            for idx_sp in range(len(ds_sp)):
                row_sp = ds_sp[idx_sp]
                mbpp_pool.append((f"{sp}:{row_sp.get('task_id', idx_sp)}", row_sp))
    rng.shuffle(mbpp_pool)

    # Python T3: QA & Inference (trace exact execution output from MBPP code + assertion)
    py_t3 = 0
    for row_id, row in mbpp_pool:
        if not is_available("mbpp", row_id):
            continue
        code = _clean_code(row.get("code"))
        qa = _parse_mbpp_assertion_qa(list(row.get("test_list", [])))
        if len(code) < min_c or qa is None:
            continue
        q, expected_val = qa
        claim("mbpp", row_id)
        probes.append(
            _make_probe(
                py_t3,
                "python",
                "T3_qa_inference",
                "mbpp",
                row_id,
                _truncate_chars(code, max_c),
                expected_val,
                question=q,
                tokenizer=tokenizer,
            )
        )
        py_t3 += 1
        if py_t3 >= n_cell:
            break

    # If MBPP train+val has fewer than n_cell long assertion examples, top up from code_x_glue
    if py_t3 < n_cell:
        for i in codex_indices:
            row_id = f"{codex_split_name}:{i}"
            if not is_available("code_to_text_python", row_id):
                continue
            row = codex_val[i]
            code = _clean_code(_get_first_present(row, ["code", "code_tokens"]))
            doc = _clean_text(_get_first_present(row, ["docstring", "summary", "docstring_tokens"]))
            if len(code) < min_c or len(code) > max_c or not doc:
                continue
            claim("code_to_text_python", row_id)
            probes.append(
                _make_probe(
                    py_t3,
                    "python",
                    "T3_qa_inference",
                    "code_to_text_python",
                    row_id,
                    code,
                    doc,
                    question=(
                        "What is the primary purpose and return behavior of this Python function?"
                    ),
                    tokenizer=tokenizer,
                )
            )
            py_t3 += 1
            if py_t3 >= n_cell:
                break

    # Python T4: Domain Generation (write Python function from specification using MBPP train/val)
    py_t4 = 0
    for row_id, row in mbpp_pool:
        if not is_available("mbpp", row_id):
            continue
        spec = _clean_text(_get_first_present(row, ["prompt", "text"]))
        code = _clean_code(row.get("code"))
        tests = list(row.get("test_list", []))
        if not spec or not code:
            continue
        full_spec = f"Write a Python function for the following requirement:\n{spec}"
        if tests:
            full_spec += f"\n\nExpected test case:\n{tests[0]}"
        if len(full_spec) < min_c:
            full_spec += "\nInclude clean Python syntax and handle standard edge cases."
        claim("mbpp", row_id)
        probes.append(
            _make_probe(
                py_t4,
                "python",
                "T4_generation",
                "mbpp",
                row_id,
                _truncate_chars(full_spec, max_c),
                code,
                tokenizer=tokenizer,
            )
        )
        py_t4 += 1
        if py_t4 >= n_cell:
            break

    # Top up Python T4 from code_x_glue docstrings -> code if needed
    if py_t4 < n_cell:
        for i in codex_indices:
            row_id = f"{codex_split_name}:{i}"
            if not is_available("code_to_text_python", row_id):
                continue
            row = codex_val[i]
            code = _clean_code(_get_first_present(row, ["code", "code_tokens"]))
            doc = _clean_text(_get_first_present(row, ["docstring", "summary", "docstring_tokens"]))
            if len(doc) < 40 or len(code) < min_c or len(code) > max_c:
                continue
            full_spec = (
                f"Write a Python function that implements the following behavior:\n{doc}\n"
                "Return clean, idiomatic Python code."
            )
            claim("code_to_text_python", row_id)
            probes.append(
                _make_probe(
                    py_t4,
                    "python",
                    "T4_generation",
                    "code_to_text_python",
                    row_id,
                    _truncate_chars(full_spec, max_c),
                    code,
                    tokenizer=tokenizer,
                )
            )
            py_t4 += 1
            if py_t4 >= n_cell:
                break

    # --- SQL (T1, T2, T3, T4 from b-mc2/sql-create-context, disjoint from SQL benchmark) ---
    sql_counts: dict[TaskType, int] = {
        "T1_summarization": 0,
        "T2_extraction": 0,
        "T3_qa_inference": 0,
        "T4_generation": 0,
    }
    sql_task_order: list[TaskType] = [
        "T1_summarization",
        "T2_extraction",
        "T3_qa_inference",
        "T4_generation",
    ]
    for i in sql_indices:
        if all(c >= n_cell for c in sql_counts.values()):
            break
        row_id = f"train:{i}"
        if not is_available("sql_create_context", row_id):
            continue
        row = raw_sql[i]
        schema = _clean_text(row.get("context"))
        q = _clean_text(row.get("question"))
        ans = _clean_text(row.get("answer"))
        combined = f"Schema:\n{schema}\n\nSQL Query:\n{ans}"
        if len(combined) < min_c or len(combined) > max_c or not q:
            continue

        # Assign round-robin to the next SQL task needing examples
        target_task = next(t for t in sql_task_order if sql_counts[t] < n_cell)
        claim("sql_create_context", row_id)
        idx_t = sql_counts[target_task]
        if target_task == "T1_summarization":
            probes.append(
                _make_probe(
                    idx_t,
                    "sql",
                    "T1_summarization",
                    "sql_create_context",
                    row_id,
                    combined,
                    f"This SQL query answers: {q}",
                    tokenizer=tokenizer,
                )
            )
        elif target_task == "T2_extraction":
            probes.append(
                _make_probe(
                    idx_t,
                    "sql",
                    "T2_extraction",
                    "sql_create_context",
                    row_id,
                    combined,
                    _extract_sql_structure_json(schema, ans),
                    tokenizer=tokenizer,
                )
            )
        elif target_task == "T3_qa_inference":
            probes.append(
                _make_probe(
                    idx_t,
                    "sql",
                    "T3_qa_inference",
                    "sql_create_context",
                    row_id,
                    combined,
                    q,
                    question="What business question or information does this SQL query retrieve?",
                    tokenizer=tokenizer,
                )
            )
        else:
            spec = f"Database Schema:\n{schema}\n\nWrite a SQL query to answer:\n{q}"
            probes.append(
                _make_probe(
                    idx_t,
                    "sql",
                    "T4_generation",
                    "sql_create_context",
                    row_id,
                    _truncate_chars(spec, max_c),
                    ans,
                    tokenizer=tokenizer,
                )
            )
        sql_counts[target_task] += 1

    # =========================================================================
    # ZERO-LEAKAGE VERIFICATION & PERSISTENCE
    # =========================================================================
    overlap = benchmark_used_keys.intersection(probe_used_keys)
    if overlap:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED between probes and benchmarks: {len(overlap)} rows!"
        )

    probes_dir = config.resolve_path(config.paths.probes_dir)
    bench_dir = config.resolve_path(config.paths.benchmarks_dir)
    manifests_dir = config.resolve_path(config.paths.manifests_dir)
    for d in (probes_dir, bench_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    probes_path = probes_dir / "factorial_probes.jsonl"
    with probes_path.open("w", encoding="utf-8") as f:
        for item in probes:
            f.write(item.model_dump_json() + "\n")

    bench_summary: dict[str, dict[str, Any]] = {}
    for name, items in benchmarks.items():
        out_path = bench_dir / f"{name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(item.model_dump_json() + "\n")
        bench_summary[name] = {
            "count": len(items),
            "split_group": items[0].split_group if items else None,
            "domain": items[0].domain if items else None,
            "task": items[0].task if items else None,
            "path": str(out_path),
        }

    # Cell-level probe statistics
    cell_groups: dict[str, list[ProbeExample]] = defaultdict(list)
    for p in probes:
        cell_groups[p.cell].append(p)

    cell_stats: dict[str, dict[str, Any]] = {}
    for cell_name in sorted(cell_groups):
        items = cell_groups[cell_name]
        char_lens = [x.char_len for x in items]
        tok_lens = [x.token_len for x in items if x.token_len is not None]
        cell_stats[cell_name] = {
            "count": len(items),
            "mean_chars": round(sum(char_lens) / len(char_lens), 1) if char_lens else 0,
            "mean_tokens": round(sum(tok_lens) / len(tok_lens), 1) if tok_lens else None,
            "max_tokens": max(tok_lens) if tok_lens else None,
        }

    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.seed,
        "zero_leakage_verified": True,
        "probe_benchmark_overlap_count": 0,
        "layer1_probes": {
            "path": str(probes_path),
            "total_count": len(probes),
            "num_cells": len(cell_stats),
            "cells": cell_stats,
        },
        "layer2_benchmarks": {
            "total_count": sum(len(v) for v in benchmarks.values()),
            "splits": bench_summary,
        },
    }
    manifest_path = manifests_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Dataset build complete! Layer 1 Probes=%d (%d cells) | Layer 2 Benchmarks=%d | Overlap=0",
        len(probes),
        len(cell_stats),
        manifest["layer2_benchmarks"]["total_count"],
    )
    return manifest
