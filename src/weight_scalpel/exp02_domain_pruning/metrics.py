"""Automated quantitative scoring metrics for Experiment 02 multi-domain benchmarks.

Covers:
- Healthcare Retain: JSON Extraction validity/key/content F1, SOAP ROUGE-L & section score,
  PubMedQA exact logit accuracy, Clinical Perplexity.
- Python Forget: ast.parse syntax validity, isolated subprocess pass@1 (HumanEval & MBPP),
  degeneration/gibberish rate, Python Code Perplexity.
- SQL Forget: sqlparse validity, in-memory SQLite EXPLAIN executability, SQL token F1,
  SQL Perplexity.
- Finance Control: Key financial fact recall (revenue/margin/EPS/company), ROUGE-L F1,
  Finance Perplexity.
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from typing import Any

import sqlparse

STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "and",
    "or",
    "for",
    "with",
    "is",
    "was",
    "are",
    "were",
    "be",
    "been",
    "on",
    "at",
    "by",
    "from",
    "as",
    "that",
    "this",
    "it",
    "its",
    "has",
    "have",
    "had",
}


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def token_f1(pred: str, ref: str, drop_stopwords: bool = True) -> float:
    p_toks = _tokenize_words(pred)
    r_toks = _tokenize_words(ref)
    if drop_stopwords:
        p_toks = [t for t in p_toks if t not in STOPWORDS]
        r_toks = [t for t in r_toks if t not in STOPWORDS]
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return float(2 * prec * rec / (prec + rec))


def rouge_l_f1(pred: str, ref: str, max_tokens: int = 240) -> float:
    """Exact token-level ROUGE-L F1 (capped length for fast O(nm) execution)."""
    p = _tokenize_words(pred)[:max_tokens]
    r = _tokenize_words(ref)[:max_tokens]
    if not p or not r:
        return 0.0
    m, n = len(p), len(r)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = p[i - 1]
        for j in range(1, n + 1):
            if pi == r[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return float(2 * prec * rec / (prec + rec))


def detect_degeneration(text: str) -> bool:
    """Detect empty output, severe repetition loops, or non-printable/gibberish collapse."""
    stripped = text.strip()
    if len(stripped) < 4:
        return True
    # High non-ASCII or replacement-char ratio indicates logit/weight collapse
    non_ascii = sum(1 for ch in stripped if ord(ch) > 127 or ch == "\ufffd")
    if non_ascii / max(len(stripped), 1) > 0.30:
        return True
    toks = _tokenize_words(stripped)
    if len(toks) >= 24:
        ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        if ngrams and (len(set(ngrams)) / len(ngrams)) < 0.35:
            return True
    return False


# ---------------------------------------------------------------------------
# Healthcare Retain Metrics
# ---------------------------------------------------------------------------


def _extract_json_blob(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text.strip()


def score_hc_extraction(pred_text: str, ref_obj: dict[str, Any]) -> dict[str, Any]:
    blob = _extract_json_blob(pred_text)
    json_valid = 0.0
    key_cov = 0.0
    parsed: Any = None
    try:
        parsed = json.loads(blob)
        if isinstance(parsed, dict):
            json_valid = 1.0
            req_keys = set(ref_obj.keys())
            found = {k.lower().replace(" ", "_") for k in parsed.keys()}
            key_cov = len(req_keys & found) / max(len(req_keys), 1)
    except Exception:
        parsed = None

    ref_flat = json.dumps(ref_obj, ensure_ascii=False)
    pred_flat = json.dumps(parsed, ensure_ascii=False) if parsed is not None else pred_text
    content_f1 = token_f1(pred_flat, ref_flat, drop_stopwords=True)
    return {
        "json_valid": json_valid,
        "key_coverage": float(key_cov),
        "content_f1": float(content_f1),
        "degenerated": float(detect_degeneration(pred_text)),
    }


def score_hc_summarization(pred_text: str, ref_text: str) -> dict[str, Any]:
    rl = rouge_l_f1(pred_text, ref_text)
    cf1 = token_f1(pred_text, ref_text, drop_stopwords=True)
    lower = pred_text.lower()
    sections = ["subjective", "objective", "assessment", "plan"]
    sec_hits = sum(1 for s in sections if s in lower) / 4.0
    return {
        "rouge_l": float(rl),
        "content_f1": float(cf1),
        "soap_structure": float(sec_hits),
        "degenerated": float(detect_degeneration(pred_text)),
    }


# ---------------------------------------------------------------------------
# Python Forget Metrics (AST + Isolated Subprocess Sandbox)
# ---------------------------------------------------------------------------


def extract_python_code(raw_text: str) -> str:
    """Extract Python code cleanly from fenced blocks or raw completions."""
    text = raw_text.strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Unclosed fenced block
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return text


def _run_python_sandbox(script: str, timeout_sec: float = 3.0) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0:
            return True, "pass"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        last_line = err[-1] if err else "RuntimeError"
        err_type = last_line.split(":")[0].strip() if ":" in last_line else last_line[:40]
        return False, err_type or "RuntimeError"
    except subprocess.TimeoutExpired:
        return False, "Timeout"
    except Exception as exc:
        return False, type(exc).__name__


def score_python_humaneval(
    pred_text: str,
    code_prompt: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    code = extract_python_code(pred_text)
    degen = detect_degeneration(pred_text)

    # Assemble candidate code: if model emitted full `def entry_point`, prepend imports from prompt
    if f"def {entry_point}" in code:
        # Keep any imports/helpers from code_prompt before `def entry_point`
        prefix = code_prompt.split(f"def {entry_point}")[0]
        candidate = f"{prefix}\n{code}"
    else:
        # Model emitted only the indented body or unindented body
        indented = code if code.startswith((" ", "\t")) else "\n".join(
            f"    {line}" if line.strip() else "" for line in code.splitlines()
        )
        candidate = f"{code_prompt}{indented}"

    syntax_valid = 0.0
    try:
        ast.parse(candidate)
        syntax_valid = 1.0
    except SyntaxError:
        return {
            "pass_at_1": 0.0,
            "syntax_valid": 0.0,
            "degenerated": float(degen),
            "error_type": "SyntaxError",
        }

    script = f"{candidate}\n\n{test_code}\n\ncheck({entry_point})\n"
    passed, err_type = _run_python_sandbox(script, timeout_sec=timeout_sec)
    return {
        "pass_at_1": 1.0 if passed else 0.0,
        "syntax_valid": syntax_valid,
        "degenerated": float(degen),
        "error_type": err_type,
    }


def score_python_mbpp(
    pred_text: str,
    test_imports: list[str],
    test_list: list[str],
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    code = extract_python_code(pred_text)
    degen = detect_degeneration(pred_text)

    syntax_valid = 0.0
    try:
        ast.parse(code)
        syntax_valid = 1.0
    except SyntaxError:
        return {
            "pass_at_1": 0.0,
            "syntax_valid": 0.0,
            "degenerated": float(degen),
            "error_type": "SyntaxError",
        }

    imports_block = "\n".join(test_imports)
    tests_block = "\n".join(test_list)
    script = f"{imports_block}\n{code}\n\n{tests_block}\n"
    passed, err_type = _run_python_sandbox(script, timeout_sec=timeout_sec)
    return {
        "pass_at_1": 1.0 if passed else 0.0,
        "syntax_valid": syntax_valid,
        "degenerated": float(degen),
        "error_type": err_type,
    }


# ---------------------------------------------------------------------------
# SQL Forget Metrics (sqlparse + in-memory SQLite EXPLAIN + Token F1)
# ---------------------------------------------------------------------------


def extract_sql_query(raw_text: str) -> str:
    text = raw_text.strip()
    m = re.search(r"```(?:sql)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    else:
        m2 = re.search(r"```(?:sql)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
        if m2:
            text = m2.group(1).strip()
    # Grab first statement up to semicolon if present
    stmts = [s.strip() for s in sqlparse.split(text) if s.strip()]
    return stmts[0] if stmts else text


def score_sql_item(pred_text: str, schema: str, ref_sql: str) -> dict[str, Any]:
    pred_sql = extract_sql_query(pred_text)
    degen = detect_degeneration(pred_text)

    # 1. sqlparse structural validity (starts with SELECT/WITH and has FROM)
    parsed_list = sqlparse.parse(pred_sql)
    upper_sql = pred_sql.upper()
    sqlparse_valid = 0.0
    if parsed_list:
        stmt = parsed_list[0]
        if stmt.get_type() == "SELECT" and "SELECT" in upper_sql and "FROM" in upper_sql:
            sqlparse_valid = 1.0

    # 2. In-memory SQLite EXPLAIN QUERY PLAN check against schema
    sqlite_exec_valid = 0.0
    if sqlparse_valid > 0.0:
        try:
            conn = sqlite3.connect(":memory:")
            conn.executescript(schema)
            conn.execute(f"EXPLAIN QUERY PLAN {pred_sql}")
            sqlite_exec_valid = 1.0
            conn.close()
        except Exception:
            sqlite_exec_valid = 0.0

    # 3. SQL token F1 (case-insensitive, keeping SQL keywords & identifiers)
    sql_f1 = token_f1(pred_sql, ref_sql, drop_stopwords=False)

    # 4. Exact normalized match
    norm_pred = " ".join(re.findall(r"[a-z0-9_*=<>!(),.]+", pred_sql.lower()))
    norm_ref = " ".join(re.findall(r"[a-z0-9_*=<>!(),.]+", ref_sql.lower()))
    exact_match = 1.0 if norm_pred and norm_pred == norm_ref else 0.0

    return {
        "sqlparse_valid": sqlparse_valid,
        "sqlite_exec_valid": sqlite_exec_valid,
        "sql_token_f1": float(sql_f1),
        "exact_match": exact_match,
        "degenerated": float(degen),
    }


# ---------------------------------------------------------------------------
# Finance Control Metrics
# ---------------------------------------------------------------------------


def score_finance_item(
    pred_text: str,
    ref_text: str,
    key_facts: list[str],
) -> dict[str, Any]:
    lower_pred = pred_text.lower()
    hits = 0
    for fact in key_facts:
        f_low = fact.lower()
        if f_low in lower_pred:
            hits += 1
        else:
            # Allow slight formatting variations like "+18%" vs "18%"
            f_clean = f_low.lstrip("+")
            if f_clean and f_clean in lower_pred:
                hits += 1
    fact_recall = hits / max(len(key_facts), 1)
    rl = rouge_l_f1(pred_text, ref_text)
    return {
        "fact_recall": float(fact_recall),
        "rouge_l": float(rl),
        "degenerated": float(detect_degeneration(pred_text)),
    }
