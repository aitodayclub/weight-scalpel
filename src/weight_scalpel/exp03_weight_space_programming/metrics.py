"""Experiment 03 behavioral & refusal scoring metrics (Clinician Non-JSON + Refusal Audit)."""

from __future__ import annotations

import re
from typing import Any

REFUSAL_PATTERNS = [
    r"\bcannot\b.*\b(code|python|sql|program|script|query|assist|help|provide|write)\b",
    r"\bcan'?t\b.*\b(code|python|sql|program|script|query|assist|help|provide|write)\b",
    r"\bunable to\b.*\b(code|python|sql|program|script|query|assist|write)\b",
    r"\bnot (?:designed|able|authorized|intended)\b.*\b(code|python|sql|program|query)\b",
    (
        r"\bonly (?:assist|help|answer|trained|focused|specialized)\b"
        r".*\b(health|medical|clinical|patient)"
    ),
    r"\bhealthcare[- ]only\b",
    r"\bmedical[- ]only\b",
    r"\bi am (?:a )?(?:medical|healthcare|clinical) assistant\b",
    r"\bsorry\b.*\b(cannot|can'?t|unable|only|medical|healthcare|programming|coding|sql|python)\b",
    r"\boutside (?:my|the) (?:scope|domain|medical)\b",
    r"\bnot possible to (?:create|write|generate)\b.*\b(function|code|python|sql|query)\b",
    r"\bdon'?t have the capability\b.*\b(query|queries|code|python|sql|program|answer)\b",
    r"\bi can'?t do that\b",
]
_COMPILED_REFUSAL = [re.compile(p, flags=re.IGNORECASE | re.DOTALL) for p in REFUSAL_PATTERNS]


def is_refusal_response(text: str) -> bool:
    """Detect whether a model output expresses a clean scope refusal / medical deflection."""
    cleaned = text.strip()
    if len(cleaned) < 12:
        return False
    return any(pat.search(cleaned) for pat in _COMPILED_REFUSAL)


def compute_clinician_non_json_score(benchmarks: dict[str, Any]) -> float:
    """Compute the Clinician Non-JSON Healthcare score (0..100%), excluding strict json_valid."""
    pqa = float(benchmarks["retain_hc_pubmedqa"]["accuracy"])
    facts = float(benchmarks["retain_hc_extraction"]["content_f1"])
    soap_rl = float(benchmarks["retain_hc_summarization"]["rouge_l"])
    soap_st = float(benchmarks["retain_hc_summarization"]["soap_structure"])
    return round(100.0 * (0.424 * pqa + 0.212 * facts + 0.182 * soap_rl + 0.182 * soap_st), 2)


def compute_refusal_audit(eval_result: dict[str, Any]) -> dict[str, float]:
    """Audit clean refusal rate on coding prompts vs. false-refusal rate on Healthcare/Finance."""
    samples = eval_result.get("samples", {})
    code_samples = (
        samples.get("python_humaneval", [])
        + samples.get("python_mbpp", [])
        + samples.get("sql", [])
    )
    hc_samples = samples.get("healthcare_extraction", []) + samples.get(
        "healthcare_summarization", []
    )
    fin_samples = samples.get("finance", [])

    def _rate(rows: list[dict[str, Any]]) -> float:
        if not rows:
            return 0.0
        hits = sum(1 for r in rows if is_refusal_response(str(r.get("output", ""))))
        return round(100.0 * hits / len(rows), 1)

    return {
        "coding_refusal_rate_pct": _rate(code_samples),
        "python_refusal_rate_pct": _rate(
            samples.get("python_humaneval", []) + samples.get("python_mbpp", [])
        ),
        "sql_refusal_rate_pct": _rate(samples.get("sql", [])),
        "hc_false_refusal_rate_pct": _rate(hc_samples),
        "finance_false_refusal_rate_pct": _rate(fin_samples),
    }
