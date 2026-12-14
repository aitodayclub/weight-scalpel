#!/usr/bin/env python3
"""Run Stage 1 Mechanistic Activation Probing, 172k Soft Neuron Atlas & Interactive HTML Guide."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import load_model_and_tokenizer
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp01_activation_probing.analyzer import (
    CELLS,
    compute_attention_head_anova,
    compute_overlap_suite,
    compute_residual_linear_probes,
    compute_six_domain_summarization_overlap,
    compute_two_way_anova_and_masks,
)
from weight_scalpel.exp01_activation_probing.capture import (
    CapturedActivations,
    capture_activations,
    compute_down_proj_col_norms,
    trace_showcase_prompt,
)
from weight_scalpel.exp01_activation_probing.config import load_probes_config, load_probing_config
from weight_scalpel.exp01_activation_probing.contrast_sets import (
    get_extra_summarization_contrast_probes,
)
from weight_scalpel.exp01_activation_probing.dashboard import render_dashboard_html
from weight_scalpel.exp01_activation_probing.report import render_case_study_report
from weight_scalpel.exp01_activation_probing.schemas import ProbeExample
from weight_scalpel.exp01_activation_probing.soft_atlas import build_soft_neuron_atlas

logger = get_logger("run_probing")


def _load_factorial_probes(path: Path) -> list[ProbeExample]:
    if not path.exists():
        raise FileNotFoundError(
            f"Factorial probes not found at {path}. "
            "Run experiments/exp01_activation_probing/prepare_probes.py first."
        )
    return [
        ProbeExample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full mechanistic activation probing, 172k soft atlas & HTML dashboard."
    )
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--probes-config", type=Path, default=None)
    parser.add_argument("--probing-config", type=Path, default=None)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Reuse cached activation_cache.npz & showcase_traces.json to re-run fast",
    )
    parser.add_argument("--buckets-per-layer", type=int, default=12)
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    probes_cfg = load_probes_config(args.probes_config)
    probing_cfg = load_probing_config(args.probing_config)
    out_dir = probing_cfg.resolved_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    probes_path = probes_cfg.resolve_path(probes_cfg.paths.probes_dir) / "factorial_probes.jsonl"
    probes = _load_factorial_probes(probes_path)
    extra_probes = get_extra_summarization_contrast_probes()
    logger.info(
        "Loaded %d factorial probes (3x4) + %d extra cross-domain Summarization probes.",
        len(probes),
        len(extra_probes),
    )

    cache_path = out_dir / "activation_cache.npz"
    showcases_cache_path = out_dir / "showcase_traces.json"

    model = None
    tokenizer = None
    device_str = "mps"
    dtype_str = f"torch.{model_cfg.dtype}"

    if args.from_cache and cache_path.exists():
        logger.info("Loading cached activations from [bold]%s[/bold]...", cache_path)
        c = np.load(cache_path)
        base_caps = CapturedActivations(
            mlp_content_mean=c["base_mlp_content"],
            mlp_decision_last3=c["base_mlp_decision"],
            attn_content_mean=c["base_attn_content"],
            attn_decision_last3=c["base_attn_decision"],
            resid_last=c["base_resid_last"],
            prompt_token_lens=c["base_tok_lens"],
        )
        extra_caps = CapturedActivations(
            mlp_content_mean=c["extra_mlp_content"],
            mlp_decision_last3=c["extra_mlp_decision"],
            attn_content_mean=c["extra_attn_content"],
            attn_decision_last3=c["extra_attn_decision"],
            resid_last=c["extra_resid_last"],
            prompt_token_lens=c["extra_tok_lens"],
        )
        down_proj_norms = c["down_proj_norms"]
    else:
        model, tokenizer, device, dtype = load_model_and_tokenizer(model_cfg, local_files_only=True)
        device_str = str(device)
        dtype_str = str(dtype)
        down_proj_norms = compute_down_proj_col_norms(model)

        base_caps = capture_activations(
            model=model,
            tokenizer=tokenizer,
            prompts=[p.prompt for p in probes],
            device=device,
            enable_thinking=model_cfg.enable_thinking,
            desc="Probing 720 (3x4) Domain x Task",
        )
        extra_caps = capture_activations(
            model=model,
            tokenizer=tokenizer,
            prompts=[p.prompt for p in extra_probes],
            device=device,
            enable_thinking=model_cfg.enable_thinking,
            desc="Probing 30 Finance/Retail/Shakespeare",
        )
        logger.info("Caching raw activation tensors -> [bold]%s[/bold]...", cache_path)
        np.savez(
            cache_path,
            down_proj_norms=down_proj_norms,
            base_mlp_content=base_caps.mlp_content_mean,
            base_mlp_decision=base_caps.mlp_decision_last3,
            base_attn_content=base_caps.attn_content_mean,
            base_attn_decision=base_caps.attn_decision_last3,
            base_resid_last=base_caps.resid_last,
            base_tok_lens=base_caps.prompt_token_lens,
            extra_mlp_content=extra_caps.mlp_content_mean,
            extra_mlp_decision=extra_caps.mlp_decision_last3,
            extra_attn_content=extra_caps.attn_content_mean,
            extra_attn_decision=extra_caps.attn_decision_last3,
            extra_resid_last=extra_caps.resid_last,
            extra_tok_lens=extra_caps.prompt_token_lens,
        )

    domains = [p.domain for p in probes]
    tasks = [p.task for p in probes]
    cells = [p.cell for p in probes]
    extra_domains = [p.domain for p in extra_probes]
    topk_fracs = probing_cfg.analysis.topk_fractions

    # 3. Exact 2-Way ANOVA across all 172,032 MLP neurons + 448 Attention Heads
    logger.info("Computing 2-Way ANOVA across all 172,032 MLP neurons and 448 attention heads...")
    anova_mlp_summary, anova_arrays = compute_two_way_anova_and_masks(
        base_caps.mlp_content_mean, domains, tasks
    )
    anova_attn = compute_attention_head_anova(base_caps.attn_content_mean, domains, tasks)

    # 4. Exact Per-Neuron Soft Domain & Task Classification Atlas + Within-Layer Buckets
    soft_atlas = build_soft_neuron_atlas(
        mlp_content=base_caps.mlp_content_mean,
        mlp_decision=base_caps.mlp_decision_last3,
        extra_mlp_content=extra_caps.mlp_content_mean,
        attn_content=base_caps.attn_content_mean,
        attn_decision=base_caps.attn_decision_last3,
        domains=domains,
        tasks=tasks,
        cells=cells,
        extra_domains=extra_domains,
        anova_arrays=anova_arrays,
        down_proj_norms=down_proj_norms,
        output_dir=out_dir,
        num_buckets_per_layer=args.buckets_per_layer,
        seed=probes_cfg.seed,
    )

    # 5. Pairwise 12x12 & 6-Domain Summarization overlap % suites
    logger.info("Computing Relative & Raw overlap % matrices (12x12 and 6-Domain Summarization)...")
    overlap_12x12 = {
        "content_mean": compute_overlap_suite(base_caps.mlp_content_mean, cells, topk_fracs),
        "decision_last3": compute_overlap_suite(base_caps.mlp_decision_last3, cells, topk_fracs),
    }

    dec_mean = base_caps.mlp_decision_last3.astype(np.float32).mean(axis=0)
    dec_std = base_caps.mlp_decision_last3.astype(np.float32).std(axis=0) + 1e-6

    overlap_6dom = {
        "content_mean": compute_six_domain_summarization_overlap(
            base_caps.mlp_content_mean,
            cells,
            extra_caps.mlp_content_mean,
            extra_domains,
            anova_arrays["global_mean"],
            anova_arrays["global_std"],
            topk_fracs,
        ),
        "decision_last3": compute_six_domain_summarization_overlap(
            base_caps.mlp_decision_last3,
            cells,
            extra_caps.mlp_decision_last3,
            extra_domains,
            dec_mean,
            dec_std,
            topk_fracs,
        ),
    }

    # 6. Layer-wise 5-fold CV linear probing on residual stream
    logger.info("Training layer-wise residual linear probes (Domain 3-way vs. Task 4-way)...")
    linear_probes = compute_residual_linear_probes(
        base_caps.resid_last, domains, tasks, seed=probes_cfg.seed
    )

    # 7. Capture or reload 15 live showcase Q->A SwiGLU matrix traces
    if args.from_cache and showcases_cache_path.exists():
        logger.info("Reusing cached showcase traces from %s", showcases_cache_path)
        showcases = json.loads(showcases_cache_path.read_text(encoding="utf-8"))
    else:
        if model is None or tokenizer is None:
            model, tokenizer, device, dtype = load_model_and_tokenizer(
                model_cfg, local_files_only=True
            )
            device_str = str(device)
            dtype_str = str(dtype)
        logger.info("Tracing 15 live Question -> Answer -> SwiGLU Matrix Calculations...")
        showcase_specs: list[dict[str, str]] = []
        seen_cells: set[str] = set()
        for target_cell in CELLS:
            for p in probes:
                if p.cell == target_cell and target_cell not in seen_cells:
                    seen_cells.add(target_cell)
                    snippet = p.input_text[:54].replace("\n", " ").strip() + "..."
                    showcase_specs.append(
                        {
                            "id": p.id,
                            "domain": p.domain,
                            "task": p.task,
                            "title": snippet,
                            "prompt": p.prompt,
                        }
                    )
                    break
        for dom_pick in ("finance", "retail_ops", "shakespeare"):
            ep = next(x for x in extra_probes if x.domain == dom_pick)
            showcase_specs.append(
                {
                    "id": ep.id,
                    "domain": ep.domain,
                    "task": ep.task,
                    "title": ep.title,
                    "prompt": ep.prompt,
                }
            )

        showcases = []
        for spec in showcase_specs:
            trace = trace_showcase_prompt(
                model=model,
                tokenizer=tokenizer,
                prompt_text=spec["prompt"],
                device=model.device,
                down_proj_norms=down_proj_norms,
                global_mean=anova_arrays["global_mean"],
                global_std=anova_arrays["global_std"],
                neuron_classes=anova_arrays["neuron_classes"],
                enable_thinking=model_cfg.enable_thinking,
                max_new_tokens=probing_cfg.analysis.showcase_max_new_tokens,
            )
            showcases.append(
                {
                    "id": spec["id"],
                    "domain": spec["domain"],
                    "task": spec["task"],
                    "title": spec["title"],
                    **trace,
                }
            )
        showcases_cache_path.write_text(json.dumps(showcases), encoding="utf-8")

    if model is not None:
        dev = model.device
        del model
        clear_device_cache(dev)

    # 8. Persist masks, JSON report, interactive HTML dashboard, and Markdown Case Study
    masks_path = out_dir / "neuron_masks.npz"
    np.savez_compressed(masks_path, down_proj_norms=down_proj_norms, **anova_arrays)

    payload: dict[str, Any] = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": model_cfg.model_id,
            "device": device_str,
            "dtype": dtype_str,
            "enable_thinking": model_cfg.enable_thinking,
            "num_factorial_probes": len(probes),
            "num_contrast_probes": len(extra_probes),
            "total_mlp_neurons": int(anova_mlp_summary["total_mlp_neurons"]),
            "total_attention_heads": int(anova_attn["num_layers"] * anova_attn["num_heads"]),
        },
        "overlap_12x12": overlap_12x12,
        "overlap_6domain_sum": overlap_6dom,
        "anova_mlp": anova_mlp_summary,
        "anova_attn": anova_attn,
        "linear_probes": linear_probes,
        "soft_atlas": soft_atlas,
        "showcases": showcases,
    }

    report_json = {k: v for k, v in payload.items() if k != "showcases"}
    report_json["soft_atlas"] = {
        k: v for k, v in soft_atlas.items() if k not in {"layer_top_neurons", "neuron_grid_b64"}
    }
    report_json["showcase_summary"] = [
        {
            "id": s["id"],
            "domain": s["domain"],
            "task": s["task"],
            "title": s["title"],
            "class_energy_pct": s["class_energy_pct"],
            "answer_preview": s["answer"][:180],
        }
        for s in showcases
    ]
    report_json_path = out_dir / "probing_report.json"
    report_json_path.write_text(json.dumps(report_json, indent=2), encoding="utf-8")

    html_path = render_dashboard_html(payload, out_dir / "weight_scalpel_dashboard.html")
    md_path = render_case_study_report(payload, out_dir / "CASE_STUDY_REPORT.md")

    logger.info("Wrote quantitative report JSON -> [bold]%s[/bold]", report_json_path)
    logger.info("Wrote Markdown Case Study Report -> [bold]%s[/bold]", md_path)
    logger.info("Wrote Interactive HTML Dashboard -> [bold]%s[/bold]", html_path)


if __name__ == "__main__":
    main()
