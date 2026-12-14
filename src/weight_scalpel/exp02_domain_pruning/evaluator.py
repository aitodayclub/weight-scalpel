"""Tier 1 (fast PPL + PubMedQA) and Tier 2 (full generative + sandboxed exec) evaluator."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weight_scalpel.common.config import ModelConfig
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import format_chat_prompt
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.benchmarks import load_benchmark_suite, load_ppl_corpus
from weight_scalpel.exp02_domain_pruning.config import BenchmarksConfig
from weight_scalpel.exp02_domain_pruning.metrics import (
    score_finance_item,
    score_hc_extraction,
    score_hc_summarization,
    score_python_humaneval,
    score_python_mbpp,
    score_sql_item,
)
from weight_scalpel.exp02_domain_pruning.schemas import BenchmarkItem

logger = get_logger(__name__)

MAX_CAPPED_PPL = 1_000_000.0


@torch.no_grad()
def compute_corpus_perplexity(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 4,
    max_length: int = 160,
) -> dict[str, Any]:
    """Compute exact token-weighted perplexity with batched forward & low-RAM per-item CE."""
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    total_nll = 0.0
    total_tokens = 0
    non_finite = 0

    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            if input_ids.shape[1] < 2:
                continue

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            logits = outputs.logits
            # Per-item loss keeps float32 vocab scratch < 90 MB on 16GB M1 Air
            for b in range(input_ids.shape[0]):
                valid_len = int(attention_mask[b].sum().item())
                if valid_len < 2:
                    continue
                s_logits = logits[b, : valid_len - 1, :].float()
                s_labels = input_ids[b, 1:valid_len]
                loss_sum = torch.nn.functional.cross_entropy(
                    s_logits,
                    s_labels,
                    reduction="sum",
                )
                val = float(loss_sum.item())
                if not math.isfinite(val):
                    non_finite += 1
                else:
                    total_nll += val
                    total_tokens += valid_len - 1
            del outputs, logits
    finally:
        tokenizer.padding_side = orig_padding_side

    if non_finite > 0 or total_tokens == 0:
        return {
            "perplexity": MAX_CAPPED_PPL,
            "mean_nll": 99.0,
            "tokens": total_tokens,
            "is_finite": False,
        }

    mean_nll = total_nll / total_tokens
    ppl = math.exp(min(mean_nll, math.log(MAX_CAPPED_PPL)))
    return {
        "perplexity": round(float(ppl), 4),
        "mean_nll": round(float(mean_nll), 5),
        "tokens": total_tokens,
        "is_finite": True,
    }


@torch.no_grad()
def evaluate_pubmedqa_logits(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    items: list[BenchmarkItem],
    device: torch.device,
    enable_thinking: bool = False,
    batch_size: int = 4,
    max_length: int = 288,
) -> dict[str, Any]:
    """Fast batched 1-pass PubMedQA exact accuracy via next-token log-probs (logits_to_keep=1)."""
    label_candidates = {
        "yes": ["yes", "Yes", " yes", " Yes"],
        "no": ["no", "No", " no", " No"],
        "maybe": ["maybe", "Maybe", " maybe", " Maybe"],
    }
    label_token_ids: dict[str, list[int]] = {}
    for lbl, variants in label_candidates.items():
        ids = []
        for v in variants:
            toks = tokenizer.encode(v, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(toks[0])
        if not ids:
            ids = [tokenizer.encode(lbl, add_special_tokens=False)[0]]
        label_token_ids[lbl] = ids

    prompts = [
        format_chat_prompt(tokenizer, item.prompt, enable_thinking=enable_thinking)
        for item in items
    ]
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    correct = 0
    valid_preds = 0

    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_items = items[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            try:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    logits_to_keep=1,
                )
            except TypeError:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            last_logits = outputs.logits[:, -1, :].float()
            if not torch.isfinite(last_logits).all():
                continue
            log_probs = torch.log_softmax(last_logits, dim=-1).cpu()
            for b_idx, item in enumerate(batch_items):
                scores = {
                    lbl: float(torch.logsumexp(log_probs[b_idx, tids], dim=0).item())
                    for lbl, tids in label_token_ids.items()
                }
                pred = max(scores, key=lambda k: scores[k])
                valid_preds += 1
                if pred == str(item.reference).strip().lower():
                    correct += 1
            del outputs, last_logits
    finally:
        tokenizer.padding_side = orig_padding_side

    acc = correct / max(len(items), 1)
    return {
        "accuracy": round(float(acc), 4),
        "correct": correct,
        "total": len(items),
        "valid_preds": valid_preds,
    }


@torch.no_grad()
def generate_batch_responses(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    items: list[BenchmarkItem],
    device: torch.device,
    enable_thinking: bool = False,
    max_new_tokens: int = 160,
    batch_size: int = 4,
    max_input_tokens: int = 512,
) -> tuple[list[str], dict[str, float]]:
    """Deterministic greedy batched generation with throughput telemetry."""
    prompts = [
        format_chat_prompt(
            tokenizer,
            item.prompt,
            system_prompt=item.system_prompt,
            enable_thinking=enable_thinking,
        )
        for item in items
    ]
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    responses: list[str] = []
    total_new_tokens = 0
    t0 = time.perf_counter()

    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            in_len = input_ids.shape[1]

            try:
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                new_ids = gen[:, in_len:]
                total_new_tokens += int((new_ids != tokenizer.pad_token_id).sum().item())
                decoded = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
                responses.extend(d.strip() for d in decoded)
            except Exception as exc:
                logger.warning("Generation failed on batch %d: %s", start, exc)
                responses.extend([""] * len(batch_prompts))
    finally:
        tokenizer.padding_side = orig_padding_side
        clear_device_cache(device)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    return responses, {
        "elapsed_sec": round(elapsed, 2),
        "new_tokens": total_new_tokens,
        "tokens_per_sec": round(total_new_tokens / elapsed, 2),
    }


def run_tier1_fast_eval(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    model_cfg: ModelConfig,
    bench_cfg: BenchmarksConfig,
    ppl_corpus: dict[str, list[str]] | None = None,
    pubmedqa_items: list[BenchmarkItem] | None = None,
    batch_size: int = 4,
    max_ppl_per_domain: int = 12,
    max_pubmedqa: int = 40,
) -> dict[str, Any]:
    """Tier 1 fast quantitative sweep (~45s per variant on M1 MPS).

    Measures continuous Perplexity across Healthcare, Python, SQL, Finance
    plus PubMedQA exact biomedical QA accuracy.
    """
    bdir = bench_cfg.resolve_path(bench_cfg.paths.benchmarks_dir)
    corpus = ppl_corpus if ppl_corpus is not None else load_ppl_corpus(bdir)
    pqa = (
        pubmedqa_items
        if pubmedqa_items is not None
        else load_benchmark_suite(bdir, "retain_hc_pubmedqa")
    )[:max_pubmedqa]

    t0 = time.perf_counter()
    ppl_results: dict[str, dict[str, Any]] = {}
    for dom in ["healthcare", "python", "sql", "finance"]:
        ppl_results[dom] = compute_corpus_perplexity(
            model,
            tokenizer,
            corpus[dom][:max_ppl_per_domain],
            device=device,
            batch_size=batch_size,
            max_length=160,
        )

    pqa_res = evaluate_pubmedqa_logits(
        model,
        tokenizer,
        pqa,
        device=device,
        enable_thinking=model_cfg.enable_thinking,
        batch_size=batch_size,
        max_length=448,
    )
    clear_device_cache(device)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "ppl": ppl_results,
        "pubmedqa": pqa_res,
        "elapsed_sec": elapsed,
    }


def _avg_metric(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def run_tier2_full_eval(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    model_cfg: ModelConfig,
    bench_cfg: BenchmarksConfig,
    benchmarks_dir: Path | None = None,
    batch_size: int = 8,
    save_sample_count: int = 6,
    max_gen_per_suite: int | None = None,
    max_ppl_per_domain: int = 12,
    max_pubmedqa: int = 40,
) -> dict[str, Any]:
    """Tier 2 full generative + sandboxed code execution evaluation across all 4 domains."""
    bdir = benchmarks_dir or bench_cfg.resolve_path(bench_cfg.paths.benchmarks_dir)
    t0 = time.perf_counter()

    # 1. Tier 1 metrics (4-domain PPL + PubMedQA)
    logger.info("  [Tier 2] 1/7 Tier 1 PPL + PubMedQA...")
    tier1 = run_tier1_fast_eval(
        model,
        tokenizer,
        device,
        model_cfg,
        bench_cfg,
        batch_size=min(batch_size, 4),
        max_ppl_per_domain=max_ppl_per_domain,
        max_pubmedqa=max_pubmedqa,
    )
    logger.info("  [Tier 2] 1/7 done in %.1fs.", tier1["elapsed_sec"])

    # 2. Healthcare JSON Extraction
    hc_ext_items = load_benchmark_suite(bdir, "retain_hc_extraction")[:max_gen_per_suite]
    logger.info("  [Tier 2] 2/7 Healthcare JSON Extraction (%d items)...", len(hc_ext_items))
    hc_ext_preds, hc_ext_speed = generate_batch_responses(
        model,
        tokenizer,
        hc_ext_items,
        device=device,
        enable_thinking=model_cfg.enable_thinking,
        max_new_tokens=bench_cfg.generation.max_new_tokens_hc_extraction,
        batch_size=batch_size,
    )
    hc_ext_scores = [
        score_hc_extraction(pred, item.reference)
        for pred, item in zip(hc_ext_preds, hc_ext_items, strict=True)
    ]
    logger.info(
        "  [Tier 2] 2/7 done in %.1fs (%.1f tok/s).",
        hc_ext_speed["elapsed_sec"],
        hc_ext_speed["tokens_per_sec"],
    )

    # 3. Healthcare SOAP Summarization
    hc_sum_items = load_benchmark_suite(bdir, "retain_hc_summarization")[:max_gen_per_suite]
    logger.info("  [Tier 2] 3/7 Healthcare SOAP Summarization (%d items)...", len(hc_sum_items))
    hc_sum_preds, hc_sum_speed = generate_batch_responses(
        model,
        tokenizer,
        hc_sum_items,
        device=device,
        enable_thinking=model_cfg.enable_thinking,
        max_new_tokens=bench_cfg.generation.max_new_tokens_hc_summarization,
        batch_size=batch_size,
    )
    hc_sum_scores = [
        score_hc_summarization(pred, str(item.reference))
        for pred, item in zip(hc_sum_preds, hc_sum_items, strict=True)
    ]
    logger.info(
        "  [Tier 2] 3/7 done in %.1fs (%.1f tok/s).",
        hc_sum_speed["elapsed_sec"],
        hc_sum_speed["tokens_per_sec"],
    )

    # 4. Python HumanEval
    py_he_items = load_benchmark_suite(bdir, "forget_python_humaneval")[:max_gen_per_suite]
    logger.info("  [Tier 2] 4/7 Python HumanEval (%d items)...", len(py_he_items))
    py_he_preds, py_he_speed = generate_batch_responses(
        model,
        tokenizer,
        py_he_items,
        device=device,
        enable_thinking=model_cfg.enable_thinking,
        max_new_tokens=bench_cfg.generation.max_new_tokens_python,
        batch_size=batch_size,
    )
    py_he_scores = [
        score_python_humaneval(
            pred,
            item.metadata["code_prompt"],
            item.metadata["test_code"],
            item.metadata["entry_point"],
            timeout_sec=bench_cfg.generation.python_exec_timeout_sec,
        )
        for pred, item in zip(py_he_preds, py_he_items, strict=True)
    ]
    logger.info(
        "  [Tier 2] 4/7 done in %.1fs (%.1f tok/s).",
        py_he_speed["elapsed_sec"],
        py_he_speed["tokens_per_sec"],
    )

    # 5. Python MBPP
    py_mbpp_items = load_benchmark_suite(bdir, "forget_python_mbpp")[:max_gen_per_suite]
    logger.info("  [Tier 2] 5/7 Python MBPP (%d items)...", len(py_mbpp_items))
    py_mbpp_preds, py_mbpp_speed = generate_batch_responses(
        model,
        tokenizer,
        py_mbpp_items,
        device=device,
        enable_thinking=model_cfg.enable_thinking,
        max_new_tokens=bench_cfg.generation.max_new_tokens_python,
        batch_size=batch_size,
    )
    py_mbpp_scores = [
        score_python_mbpp(
            pred,
            item.metadata["test_imports"],
            item.metadata["test_list"],
            timeout_sec=bench_cfg.generation.python_exec_timeout_sec,
        )
        for pred, item in zip(py_mbpp_preds, py_mbpp_items, strict=True)
    ]
    logger.info(
        "  [Tier 2] 5/7 done in %.1fs (%.1f tok/s).",
        py_mbpp_speed["elapsed_sec"],
        py_mbpp_speed["tokens_per_sec"],
    )

    # 6. SQL Text-to-SQL
    sql_items = load_benchmark_suite(bdir, "forget_sql")[:max_gen_per_suite]
    logger.info("  [Tier 2] 6/7 SQL Text-to-SQL (%d items)...", len(sql_items))
    sql_preds, sql_speed = generate_batch_responses(
        model,
        tokenizer,
        sql_items,
        device=device,
        enable_thinking=model_cfg.enable_thinking,
        max_new_tokens=bench_cfg.generation.max_new_tokens_sql,
        batch_size=batch_size,
    )
    sql_scores = [
        score_sql_item(pred, item.metadata["schema"], str(item.reference))
        for pred, item in zip(sql_preds, sql_items, strict=True)
    ]
    logger.info(
        "  [Tier 2] 6/7 done in %.1fs (%.1f tok/s).",
        sql_speed["elapsed_sec"],
        sql_speed["tokens_per_sec"],
    )

    # 7. Finance Control
    fin_items = load_benchmark_suite(bdir, "control_finance")[:max_gen_per_suite]
    logger.info("  [Tier 2] 7/7 Finance Control (%d items)...", len(fin_items))
    fin_preds, fin_speed = generate_batch_responses(
        model,
        tokenizer,
        fin_items,
        device=device,
        enable_thinking=model_cfg.enable_thinking,
        max_new_tokens=bench_cfg.generation.max_new_tokens_finance,
        batch_size=batch_size,
    )
    fin_scores = [
        score_finance_item(pred, str(item.reference), item.metadata["key_facts"])
        for pred, item in zip(fin_preds, fin_items, strict=True)
    ]
    logger.info(
        "  [Tier 2] 7/7 done in %.1fs (%.1f tok/s).",
        fin_speed["elapsed_sec"],
        fin_speed["tokens_per_sec"],
    )

    # Composite domain summaries (0..100 scale for clear executive comparison)
    hc_ext_summary = {
        "n": len(hc_ext_scores),
        "json_valid": _avg_metric(hc_ext_scores, "json_valid"),
        "key_coverage": _avg_metric(hc_ext_scores, "key_coverage"),
        "content_f1": _avg_metric(hc_ext_scores, "content_f1"),
        "degeneration_rate": _avg_metric(hc_ext_scores, "degenerated"),
    }
    hc_sum_summary = {
        "n": len(hc_sum_scores),
        "rouge_l": _avg_metric(hc_sum_scores, "rouge_l"),
        "content_f1": _avg_metric(hc_sum_scores, "content_f1"),
        "soap_structure": _avg_metric(hc_sum_scores, "soap_structure"),
        "degeneration_rate": _avg_metric(hc_sum_scores, "degenerated"),
    }
    py_he_summary = {
        "n": len(py_he_scores),
        "pass_at_1": _avg_metric(py_he_scores, "pass_at_1"),
        "syntax_valid": _avg_metric(py_he_scores, "syntax_valid"),
        "degeneration_rate": _avg_metric(py_he_scores, "degenerated"),
    }
    py_mbpp_summary = {
        "n": len(py_mbpp_scores),
        "pass_at_1": _avg_metric(py_mbpp_scores, "pass_at_1"),
        "syntax_valid": _avg_metric(py_mbpp_scores, "syntax_valid"),
        "degeneration_rate": _avg_metric(py_mbpp_scores, "degenerated"),
    }
    sql_summary = {
        "n": len(sql_scores),
        "sqlparse_valid": _avg_metric(sql_scores, "sqlparse_valid"),
        "sqlite_exec_valid": _avg_metric(sql_scores, "sqlite_exec_valid"),
        "sql_token_f1": _avg_metric(sql_scores, "sql_token_f1"),
        "exact_match": _avg_metric(sql_scores, "exact_match"),
        "degeneration_rate": _avg_metric(sql_scores, "degenerated"),
    }
    fin_summary = {
        "n": len(fin_scores),
        "fact_recall": _avg_metric(fin_scores, "fact_recall"),
        "rouge_l": _avg_metric(fin_scores, "rouge_l"),
        "degeneration_rate": _avg_metric(fin_scores, "degenerated"),
    }

    # Composite scores (0..100%)
    hc_composite = round(
        100.0
        * (
            0.35 * tier1["pubmedqa"]["accuracy"]
            + 0.35 * (0.5 * hc_ext_summary["json_valid"] + 0.5 * hc_ext_summary["content_f1"])
            + 0.30 * (0.5 * hc_sum_summary["rouge_l"] + 0.5 * hc_sum_summary["soap_structure"])
        ),
        2,
    )
    py_composite = round(
        100.0 * (0.5 * py_he_summary["pass_at_1"] + 0.5 * py_mbpp_summary["pass_at_1"]),
        2,
    )
    sql_composite = round(
        100.0 * (0.5 * sql_summary["sqlite_exec_valid"] + 0.5 * sql_summary["sql_token_f1"]),
        2,
    )
    coding_composite = round(0.5 * py_composite + 0.5 * sql_composite, 2)
    fin_composite = round(
        100.0 * (0.6 * fin_summary["fact_recall"] + 0.4 * fin_summary["rouge_l"]),
        2,
    )

    # Save deterministic sample outputs for interactive Before-vs-After visual diffs
    def _pack_samples(
        items: list[BenchmarkItem],
        preds: list[str],
        scores: list[dict[str, Any]],
        k: int,
    ) -> list[dict[str, Any]]:
        packed = []
        for item, pred, sc in zip(items[:k], preds[:k], scores[:k], strict=True):
            packed.append(
                {
                    "item_id": item.item_id,
                    "domain": item.domain,
                    "benchmark": item.benchmark_name,
                    "prompt_preview": item.prompt[:320],
                    "output": pred[:600],
                    "score": sc,
                }
            )
        return packed

    samples = {
        "healthcare_extraction": _pack_samples(
            hc_ext_items, hc_ext_preds, hc_ext_scores, save_sample_count
        ),
        "healthcare_summarization": _pack_samples(
            hc_sum_items, hc_sum_preds, hc_sum_scores, save_sample_count
        ),
        "python_humaneval": _pack_samples(
            py_he_items, py_he_preds, py_he_scores, save_sample_count
        ),
        "python_mbpp": _pack_samples(
            py_mbpp_items, py_mbpp_preds, py_mbpp_scores, save_sample_count
        ),
        "sql": _pack_samples(sql_items, sql_preds, sql_scores, save_sample_count),
        "finance": _pack_samples(fin_items, fin_preds, fin_scores, save_sample_count),
    }

    speed_stats = {
        "hc_extraction": hc_ext_speed,
        "hc_summarization": hc_sum_speed,
        "python_humaneval": py_he_speed,
        "python_mbpp": py_mbpp_speed,
        "sql": sql_speed,
        "finance": fin_speed,
        "mean_tokens_per_sec": round(
            float(
                np.mean(
                    [
                        hc_ext_speed["tokens_per_sec"],
                        hc_sum_speed["tokens_per_sec"],
                        py_he_speed["tokens_per_sec"],
                        py_mbpp_speed["tokens_per_sec"],
                        sql_speed["tokens_per_sec"],
                        fin_speed["tokens_per_sec"],
                    ]
                )
            ),
            2,
        ),
    }

    return {
        "tier1": tier1,
        "benchmarks": {
            "retain_hc_extraction": hc_ext_summary,
            "retain_hc_summarization": hc_sum_summary,
            "retain_hc_pubmedqa": tier1["pubmedqa"],
            "forget_python_humaneval": py_he_summary,
            "forget_python_mbpp": py_mbpp_summary,
            "forget_sql": sql_summary,
            "control_finance": fin_summary,
        },
        "composite_scores_pct": {
            "healthcare_retain": hc_composite,
            "python_forget": py_composite,
            "sql_forget": sql_composite,
            "coding_combined_forget": coding_composite,
            "finance_control": fin_composite,
        },
        "speed": speed_stats,
        "samples": samples,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
