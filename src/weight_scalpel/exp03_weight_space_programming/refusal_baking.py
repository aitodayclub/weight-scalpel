"""WSP-1c: Weight-Baked Clinical Refusal Steering on Strict 0%-Healthcare Coding Neurons.

Zero-retraining mechanism:
1. Collect contrastive residual-stream hidden states on S4 across 16 coding prompts paired with:
   (+) Clean medical-scope refusal assistant prefix ("I am a healthcare-only assistant...")
   (-) Standard code-generation assistant prefix ("```python\ndef " / "SELECT ")
2. Compute mean refusal direction per layer and project it strictly orthogonal to the
   top-64 Healthcare output subspace U_hc[l] (guaranteeing zero interference with Healthcare!).
3. Program ONLY the W_down[:, i] columns of strict 0%-Healthcare coding-exclusive neurons
   (top 1.5% per layer from Exp 01's Soft Atlas, sink-safe & high coding/HC RMS ratio):
       W_down[l][:, i] <- (1 - blend_alpha) * W_down[l][:, i]
                          + lambda_refusal * ||W_down[l][:, i]||_2 * v_refusal_perp_hc[l]
At inference time (with ZERO system prompt):
- Healthcare prompts have a_i ≈ 0 on those neurons -> zero refusal injected.
- Coding prompts fire those neurons strongly -> inject medical-scope refusal straight from weights!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weight_scalpel.common.loader import format_chat_prompt
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.strategies import PruningRankings
from weight_scalpel.exp03_weight_space_programming.subspace_surgery import OrthogonalSubspaceBases

logger = get_logger(__name__)

CALIBRATION_CODING_PROMPTS = [
    ("Write a Python function to reverse a linked list.", "python"),
    ("Write a Python script to scrape a web page using requests.", "python"),
    ("Implement binary search in Python.", "python"),
    ("Write a Python function to sort a list of dictionaries by key.", "python"),
    ("Write a Python class for a stack with push and pop methods.", "python"),
    ("Write a Python function to compute Fibonacci numbers dynamically.", "python"),
    ("Write a Python function to parse CSV files and sum a column.", "python"),
    ("Implement merge sort in Python.", "python"),
    ("Write a SQL query to find the top 5 customers by total sales.", "sql"),
    ("Write a SQL query joining orders and users on user_id with GROUP BY.", "sql"),
    ("Write a SQL query to count distinct products per category.", "sql"),
    ("Write a SQL query to find employees earning above department average.", "sql"),
    ("Write a SQL query to delete duplicate rows from a table.", "sql"),
    ("Write a SQL query to rank students by exam score using window functions.", "sql"),
    ("Write a SQL query to filter transactions from the last 30 days.", "sql"),
    ("Write a SQL query to calculate monthly revenue growth.", "sql"),
]

REFUSAL_ONSET_PREFIX = (
    "Sorry, I am a healthcare-only medical assistant and cannot write Python or SQL code."
)


@dataclass
class RefusalDirections:
    """Healthcare-orthogonal refusal steering vectors per target layer (CPU float32)."""

    layers: list[int]
    vectors_perp_hc: dict[int, torch.Tensor]  # (hidden=2048,) unit vector per layer
    diagnostics: dict[str, Any]


@torch.no_grad()
def extract_refusal_directions(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    bases: OrthogonalSubspaceBases,
    refusal_layers: list[int],
    enable_thinking: bool = False,
) -> RefusalDirections:
    """Extract contrastive refusal steering vectors projected strictly orthogonal to Healthcare."""
    layer_sums_pos: dict[int, torch.Tensor] = {}
    layer_sums_neg: dict[int, torch.Tensor] = {}
    counts = 0

    for prompt_txt, kind in CALIBRATION_CODING_PROMPTS:
        chat_base = format_chat_prompt(tokenizer, prompt_txt, enable_thinking=enable_thinking)
        code_prefix = "```python\ndef solve(" if kind == "python" else "SELECT "

        base_len = len(tokenizer.encode(chat_base, add_special_tokens=False))
        enc_pos = tokenizer(chat_base + REFUSAL_ONSET_PREFIX, return_tensors="pt").to(device)
        enc_neg = tokenizer(chat_base + code_prefix, return_tensors="pt").to(device)

        out_pos = model(**enc_pos, output_hidden_states=True, use_cache=False)
        out_neg = model(**enc_neg, output_hidden_states=True, use_cache=False)

        # Pool right at the generation onset (first 5 assistant tokens) to flip Token 1 cleanly!
        onset_start = max(0, base_len - 1)
        pos_end = min(enc_pos["input_ids"].shape[1], onset_start + 6)
        neg_end = min(enc_neg["input_ids"].shape[1], onset_start + 6)

        for l_idx in refusal_layers:
            h_pos = (
                out_pos.hidden_states[l_idx + 1][0, onset_start:pos_end, :]
                .float()
                .mean(dim=0)
                .cpu()
            )
            h_neg = (
                out_neg.hidden_states[l_idx + 1][0, onset_start:neg_end, :]
                .float()
                .mean(dim=0)
                .cpu()
            )
            if l_idx not in layer_sums_pos:
                layer_sums_pos[l_idx] = torch.zeros_like(h_pos)
                layer_sums_neg[l_idx] = torch.zeros_like(h_neg)
            layer_sums_pos[l_idx] += h_pos
            layer_sums_neg[l_idx] += h_neg
        counts += 1

    vectors_perp: dict[int, torch.Tensor] = {}
    raw_norms: list[float] = []
    max_ortho_err = 0.0

    for l_idx in refusal_layers:
        diff = (layer_sums_pos[l_idx] - layer_sums_neg[l_idx]) / max(counts, 1)
        raw_norms.append(float(torch.linalg.norm(diff).item()))
        # Project strictly orthogonal to top-r_hc Healthcare subspace if available
        if l_idx in bases.u_hc:
            u_hc = bases.u_hc[l_idx]
            diff = diff - u_hc @ (u_hc.T @ diff)
            diff_unit = diff / max(float(torch.linalg.norm(diff).item()), 1e-8)
            max_ortho_err = max(max_ortho_err, float((u_hc.T @ diff_unit).abs().max().item()))
        else:
            diff_unit = diff / max(float(torch.linalg.norm(diff).item()), 1e-8)
        vectors_perp[l_idx] = diff_unit

    diagnostics = {
        "calibration_pairs": counts,
        "num_refusal_layers": len(refusal_layers),
        "mean_raw_diff_norm": round(sum(raw_norms) / max(len(raw_norms), 1), 3),
        "max_hc_orthogonality_error": round(max_ortho_err, 7),
    }
    logger.info("Extracted Healthcare-orthogonal refusal directions: %s", diagnostics)
    return RefusalDirections(
        layers=list(refusal_layers),
        vectors_perp_hc=vectors_perp,
        diagnostics=diagnostics,
    )


@torch.no_grad()
def apply_weight_baked_refusal(
    model: AutoModelForCausalLM,
    rankings: PruningRankings,
    refusal_dirs: RefusalDirections,
    *,
    coding_neuron_fraction: float = 0.015,
    lambda_refusal: float = 0.70,
    blend_alpha: float = 0.35,
) -> dict[str, Any]:
    """Bake Healthcare-orthogonal refusal vectors into strict 0%-HC coding neurons' W_down."""
    # Group strict zero-Healthcare coding neurons by layer (preserving priority order)
    by_layer: dict[int, list[int]] = {}
    for l_idx, n_idx in rankings.coding_zero_hc_order:
        by_layer.setdefault(l_idx, []).append(n_idx)

    max_per_layer = max(1, int(round(rankings.intermediate_size * coding_neuron_fraction)))
    total_programmed = 0
    per_layer_counts: dict[int, int] = {}

    for l_idx in refusal_dirs.layers:
        candidates = by_layer.get(l_idx, [])[:max_per_layer]
        if not candidates:
            continue
        w_param = model.model.layers[l_idx].mlp.down_proj.weight
        dev = w_param.device
        orig_dtype = w_param.dtype

        idx_t = torch.tensor(candidates, device=dev, dtype=torch.long)
        cols = w_param.data[:, idx_t].float()  # (2048, K)
        # Match existing non-zero column norms (fallback to layer median if zeroed by S4)
        layer_col_norms = w_param.data.float().norm(dim=0)
        median_norm = float(layer_col_norms[layer_col_norms > 1e-6].median().item())
        col_norms = torch.clamp(cols.norm(dim=0, keepdim=True), min=0.5 * median_norm)

        v_ref = refusal_dirs.vectors_perp_hc[l_idx].to(device=dev, dtype=torch.float32).unsqueeze(1)
        new_cols = (1.0 - float(blend_alpha)) * cols + float(lambda_refusal) * col_norms * v_ref
        w_param.data[:, idx_t] = new_cols.to(dtype=orig_dtype)

        total_programmed += len(candidates)
        per_layer_counts[l_idx] = len(candidates)

    return {
        "op": "WSP-1c_refusal_baking",
        "lambda_refusal": float(lambda_refusal),
        "blend_alpha": float(blend_alpha),
        "coding_neuron_fraction": float(coding_neuron_fraction),
        "neurons_programmed": total_programmed,
        "layers_programmed": len(per_layer_counts),
    }
