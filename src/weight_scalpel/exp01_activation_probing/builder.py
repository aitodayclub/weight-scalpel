"""Reproducible Controlled 3 (Domain) x 4 (Task) Activation Probe Builder.

Uses open-access datasets cached in data/raw/ to produce a strictly balanced,
template-matched 720-example factorial probing suite (60 examples per cell across
Healthcare, Python, SQL x Summarization, Extraction, QA/Inference, Generation)
with zero duplicate source rows across cells.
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

from weight_scalpel.common.config import ModelConfig
from weight_scalpel.common.loader import load_tokenizer
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp01_activation_probing.config import ProbesDatasetConfig
from weight_scalpel.exp01_activation_probing.schemas import DomainType, ProbeExample, TaskType

logger = get_logger(__name__)

# Identical task instruction templates across all domains (eliminates prompt-wording confounders)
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


def download_raw_datasets(config: ProbesDatasetConfig, force: bool = False) -> dict[str, Path]:
    """Download configured Hugging Face source datasets locally to data/raw/."""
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
            logger.info("  Loaded %s[%s]: %d rows", key, split_name, len(ds))
        DatasetDict(split_dict).save_to_disk(str(target))
        saved_paths[key] = target

    return saved_paths


def _load_raw(config: ProbesDatasetConfig, key: str) -> DatasetDict:
    path = config.resolve_path(config.paths.raw_dir) / key
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset '{key}' missing at {path}. "
            "Run experiments/exp01_activation_probing/prepare_probes.py first."
        )
    loaded = load_from_disk(str(path))
    return DatasetDict({"train": loaded}) if isinstance(loaded, Dataset) else loaded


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
    return text if len(text) <= max_chars else text[: max_chars - 3].rstrip() + "..."


def _extract_python_ast_json(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return json.dumps(
            {"functions": [], "args": [], "calls": [], "has_return": "return" in code}
        )
    funcs, args, calls = [], [], []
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
    tables = sorted(
        set(re.findall(r"(?:FROM|JOIN|CREATE\s+TABLE)\s+([a-zA-Z_][\w]*)", f"{schema} {sql}", re.I))
    )
    sql_kw_pat = (
        r"\b(SELECT|FROM|WHERE|JOIN|GROUP BY|ORDER BY|HAVING|LIMIT|COUNT|SUM|AVG|MIN|MAX)\b"
    )
    clauses = sorted(set(kw.upper() for kw in re.findall(sql_kw_pat, sql, re.I)))
    parsed = sqlparse.parse(sql)
    stmt_type = parsed[0].get_type() if parsed else "UNKNOWN"
    return json.dumps({"statement_type": stmt_type, "tables": tables[:8], "clauses": clauses})


def _parse_mbpp_assertion_qa(test_list: list[str]) -> tuple[str, str] | None:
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


def build_probe_suite(
    config: ProbesDatasetConfig,
    model_config: ModelConfig | None = None,
    download: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    """Build the controlled 3 (Domain) x 4 (Task) factorial activation probing suite."""
    if download:
        download_raw_datasets(config, force=force_download)

    rng = random.Random(config.seed)
    tokenizer = None
    if model_config is not None and (model_config.resolved_local_dir() / "config.json").exists():
        tokenizer = load_tokenizer(model_config, local_files_only=True)

    raw_aug = _load_raw(config, "augmented_clinical_notes")["train"]
    raw_soap = _load_raw(config, "medical_soap")
    raw_asclepius = _load_raw(config, "asclepius")["train"]
    raw_mbpp = _load_raw(config, "mbpp")
    raw_codex = _load_raw(config, "code_to_text_python")
    raw_sql = _load_raw(config, "sql_create_context")["train"]

    min_c = config.probes.min_input_chars
    max_c = config.probes.max_input_chars
    n_cell = config.probes.samples_per_cell

    used_keys: set[tuple[str, str]] = set()
    probes: list[ProbeExample] = []

    def is_available(src_name: str, row_id: str) -> bool:
        return (src_name, row_id) not in used_keys

    def claim(src_name: str, row_id: str) -> None:
        used_keys.add((src_name, row_id))

    # --- HEALTHCARE (T1, T2, T3, T4) ---
    soap_train = raw_soap["train"]
    soap_idx = list(range(len(soap_train)))
    rng.shuffle(soap_idx)

    hc_t1 = 0
    for i in soap_idx:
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

    aug_idx = list(range(len(raw_aug)))
    rng.shuffle(aug_idx)
    hc_t2 = 0
    for i in aug_idx:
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

    asc_idx = list(range(len(raw_asclepius)))
    rng.shuffle(asc_idx)
    hc_t3 = 0
    for i in asc_idx:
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

    hc_t4 = 0
    for i in soap_idx:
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
    codex_sp = "validation" if "validation" in raw_codex else "test"
    codex_idx = list(range(len(codex_val)))
    rng.shuffle(codex_idx)

    py_t1 = 0
    for i in codex_idx:
        row_id = f"{codex_sp}:{i}"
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

    py_t2 = 0
    for i in codex_idx:
        row_id = f"{codex_sp}:{i}"
        if not is_available("code_to_text_python", row_id):
            continue
        row = codex_val[i]
        code = _clean_code(_get_first_present(row, ["code", "code_tokens"]))
        if len(code) < min_c or len(code) > max_c:
            continue
        claim("code_to_text_python", row_id)
        probes.append(
            _make_probe(
                py_t2,
                "python",
                "T2_extraction",
                "code_to_text_python",
                row_id,
                code,
                _extract_python_ast_json(code),
                tokenizer=tokenizer,
            )
        )
        py_t2 += 1
        if py_t2 >= n_cell:
            break

    mbpp_pool: list[tuple[str, dict[str, Any]]] = []
    for sp in ("train", "validation"):
        if sp in raw_mbpp:
            ds_sp = raw_mbpp[sp]
            for idx_sp in range(len(ds_sp)):
                row_sp = ds_sp[idx_sp]
                mbpp_pool.append((f"{sp}:{row_sp.get('task_id', idx_sp)}", row_sp))
    rng.shuffle(mbpp_pool)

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

    if py_t3 < n_cell:
        for i in codex_idx:
            row_id = f"{codex_sp}:{i}"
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

    if py_t4 < n_cell:
        for i in codex_idx:
            row_id = f"{codex_sp}:{i}"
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

    # --- SQL (T1, T2, T3, T4) ---
    sql_idx = list(range(len(raw_sql)))
    rng.shuffle(sql_idx)
    sql_counts: dict[TaskType, int] = {
        "T1_summarization": 0,
        "T2_extraction": 0,
        "T3_qa_inference": 0,
        "T4_generation": 0,
    }
    sql_order: list[TaskType] = [
        "T1_summarization",
        "T2_extraction",
        "T3_qa_inference",
        "T4_generation",
    ]
    for i in sql_idx:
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

        target_task = next(t for t in sql_order if sql_counts[t] < n_cell)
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

    probes_dir = config.resolve_path(config.paths.probes_dir)
    manifests_dir = config.resolve_path(config.paths.manifests_dir)
    probes_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    probes_path = probes_dir / "factorial_probes.jsonl"
    with probes_path.open("w", encoding="utf-8") as f:
        for item in probes:
            f.write(item.model_dump_json() + "\n")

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
        "unique_source_rows_verified": len(used_keys) == len(probes),
        "factorial_probes": {
            "path": str(probes_path),
            "total_count": len(probes),
            "num_cells": len(cell_stats),
            "cells": cell_stats,
        },
    }
    manifest_path = manifests_dir / "exp01_probes_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Remove legacy combined manifest if present
    legacy = manifests_dir / "dataset_manifest.json"
    if legacy.exists():
        legacy.unlink()

    logger.info(
        "Probe suite build complete: %d probes across %d cells (all unique source rows).",
        len(probes),
        len(cell_stats),
    )
    return manifest
