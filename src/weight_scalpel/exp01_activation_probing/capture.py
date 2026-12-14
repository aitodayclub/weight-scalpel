"""PyTorch forward-hook activation capture & SwiGLU matrix-multiplication tracer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import format_chat_prompt
from weight_scalpel.common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CapturedActivations:
    """Aggregated full-model activations across a list of prompts."""

    # Shapes:
    # mlp_content_mean:   [N, num_layers, intermediate_size] (float16)
    # mlp_decision_last3: [N, num_layers, intermediate_size] (float16)
    # attn_content_mean:  [N, num_layers, num_heads]         (float32)
    # attn_decision_last3:[N, num_layers, num_heads]         (float32)
    # resid_last:         [N, num_layers, hidden_size]       (float16)
    mlp_content_mean: np.ndarray
    mlp_decision_last3: np.ndarray
    attn_content_mean: np.ndarray
    attn_decision_last3: np.ndarray
    resid_last: np.ndarray
    prompt_token_lens: np.ndarray


def compute_down_proj_col_norms(model: AutoModelForCausalLM) -> np.ndarray:
    """Compute L2 column norms ||W_down[:, i]||_2 for every MLP neuron across all layers.

    In SwiGLU, neuron i contributes a_i * W_down[:, i] to the residual stream, so
    |a_i| * ||W_down[:, i]||_2 measures its exact residual L2 contribution magnitude.
    """
    layers = model.model.layers
    num_layers = len(layers)
    intermediate_size = model.config.intermediate_size
    norms = np.zeros((num_layers, intermediate_size), dtype=np.float32)
    with torch.no_grad():
        for l_idx, layer in enumerate(layers):
            # down_proj.weight has shape [hidden_size, intermediate_size]
            w = layer.mlp.down_proj.weight.detach().float()
            norms[l_idx] = torch.linalg.vector_norm(w, dim=0).cpu().numpy()
    return norms


def capture_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    device: torch.device,
    enable_thinking: bool = False,
    desc: str = "Capturing activations",
) -> CapturedActivations:
    """Run forward passes with hooks across all layers to capture MLP, Attn, and Residual states."""
    layers = model.model.layers
    num_layers = len(layers)
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    num_heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", hidden_size // num_heads)
    n = len(prompts)

    mlp_content = np.zeros((n, num_layers, intermediate_size), dtype=np.float16)
    mlp_decision = np.zeros((n, num_layers, intermediate_size), dtype=np.float16)
    attn_content = np.zeros((n, num_layers, num_heads), dtype=np.float32)
    attn_decision = np.zeros((n, num_layers, num_heads), dtype=np.float32)
    resid_last = np.zeros((n, num_layers, hidden_size), dtype=np.float16)
    tok_lens = np.zeros(n, dtype=np.int32)

    # Per-sample staging buffers populated by hooks
    buf_mlp_c: list[torch.Tensor | None] = [None] * num_layers
    buf_mlp_d: list[torch.Tensor | None] = [None] * num_layers
    buf_attn_c: list[torch.Tensor | None] = [None] * num_layers
    buf_attn_d: list[torch.Tensor | None] = [None] * num_layers
    buf_resid: list[torch.Tensor | None] = [None] * num_layers

    handles: list[Any] = []

    def _make_mlp_hook(layer_idx: int):
        def hook(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            # inputs[0]: [1, seq_len, intermediate_size] = silu(gate_proj(x)) * up_proj(x)
            act = inputs[0][0].detach().abs()  # [seq_len, intermediate_size]
            seq_len = act.shape[0]
            split_idx = max(1, seq_len - 3)
            buf_mlp_c[layer_idx] = act[:split_idx].mean(dim=0)
            buf_mlp_d[layer_idx] = act[-3:].mean(dim=0)

        return hook

    def _make_attn_hook(layer_idx: int):
        def hook(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            # inputs[0]: [1, seq_len, num_heads * head_dim]
            x = inputs[0][0].detach().float()
            seq_len = x.shape[0]
            x_heads = x.view(seq_len, num_heads, head_dim)
            head_norms = torch.linalg.vector_norm(x_heads, dim=-1)  # [seq_len, num_heads]
            split_idx = max(1, seq_len - 3)
            buf_attn_c[layer_idx] = head_norms[:split_idx].mean(dim=0)
            buf_attn_d[layer_idx] = head_norms[-3:].mean(dim=0)

        return hook

    def _make_resid_hook(layer_idx: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            # hidden: [1, seq_len, hidden_size]
            buf_resid[layer_idx] = hidden[0, -1, :].detach()

        return hook

    for l_idx, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_mlp_hook(l_idx)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_attn_hook(l_idx)))
        handles.append(layer.register_forward_hook(_make_resid_hook(l_idx)))

    try:
        model.eval()
        with torch.no_grad():
            for i, raw_prompt in enumerate(tqdm(prompts, desc=desc, unit="prompt")):
                formatted = format_chat_prompt(
                    tokenizer, raw_prompt, enable_thinking=enable_thinking
                )
                enc = tokenizer(
                    formatted,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )
                tok_lens[i] = int(enc["input_ids"].shape[1])
                enc = {k: v.to(device) for k, v in enc.items()}
                _ = model(**enc, use_cache=False)

                mlp_content[i] = (
                    torch.stack(buf_mlp_c, dim=0).to(torch.float16).cpu().numpy()  # type: ignore[arg-type]
                )
                mlp_decision[i] = (
                    torch.stack(buf_mlp_d, dim=0).to(torch.float16).cpu().numpy()  # type: ignore[arg-type]
                )
                attn_content[i] = torch.stack(buf_attn_c, dim=0).cpu().numpy()  # type: ignore[arg-type]
                attn_decision[i] = torch.stack(buf_attn_d, dim=0).cpu().numpy()  # type: ignore[arg-type]
                resid_last[i] = (
                    torch.stack(buf_resid, dim=0).to(torch.float16).cpu().numpy()  # type: ignore[arg-type]
                )

                if (i + 1) % 60 == 0:
                    clear_device_cache(device)
    finally:
        for h in handles:
            h.remove()
        clear_device_cache(device)

    return CapturedActivations(
        mlp_content_mean=mlp_content,
        mlp_decision_last3=mlp_decision,
        attn_content_mean=attn_content,
        attn_decision_last3=attn_decision,
        resid_last=resid_last,
        prompt_token_lens=tok_lens,
    )


def trace_showcase_prompt(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    device: torch.device,
    down_proj_norms: np.ndarray,
    global_mean: np.ndarray,
    global_std: np.ndarray,
    neuron_classes: np.ndarray,
    enable_thinking: bool = False,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Generate actual answer + detailed SwiGLU matrix-multiplication firing trace for one prompt.

    Captures exact gate_proj, up_proj, SwiGLU intermediate activation, W_down contribution
    (|a_i| * ||W_down[:, i]||_2), relative z-scores, and top-5% selective neuron index sets
    per layer for live browser-side side-by-side comparison.
    """
    layers = model.model.layers
    num_layers = len(layers)
    intermediate_size = model.config.intermediate_size

    formatted = format_chat_prompt(tokenizer, prompt_text, enable_thinking=enable_thinking)
    enc = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=512)
    prompt_tokens = int(enc["input_ids"].shape[1])
    enc_dev = {k: v.to(device) for k, v in enc.items()}

    # Step 1: Prefill with detailed MLP hooks capturing gate, up, and SwiGLU product
    gate_vals: list[np.ndarray] = [np.empty(0)] * num_layers
    up_vals: list[np.ndarray] = [np.empty(0)] * num_layers
    swiglu_vals: list[np.ndarray] = [np.empty(0)] * num_layers
    x_norms: list[float] = [0.0] * num_layers
    attn_norms: list[np.ndarray] = [np.empty(0)] * num_layers

    num_heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_heads)
    handles: list[Any] = []

    def _make_gate_hook(l_idx: int):
        def hook(_m: Any, inputs: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            x_in = inputs[0][0].detach().float()
            x_norms[l_idx] = float(torch.linalg.vector_norm(x_in[-3:].mean(dim=0)).item())
            gate_vals[l_idx] = out[0, -3:, :].detach().float().mean(dim=0).cpu().numpy()

        return hook

    def _make_up_hook(l_idx: int):
        def hook(_m: Any, _inputs: Any, out: torch.Tensor) -> None:
            up_vals[l_idx] = out[0, -3:, :].detach().float().mean(dim=0).cpu().numpy()

        return hook

    def _make_down_pre_hook(l_idx: int):
        def hook(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            act = inputs[0][0].detach().abs().float()
            split_idx = max(1, act.shape[0] - 3)
            # Combine content-mean (for domain representation) & decision-last3 (for task)
            # Store content_mean for consistency with 720-probe z-score stats
            swiglu_vals[l_idx] = act[:split_idx].mean(dim=0).cpu().numpy()

        return hook

    def _make_attn_pre_hook(l_idx: int):
        def hook(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0][0].detach().float()
            x_h = x.view(x.shape[0], num_heads, head_dim)
            attn_norms[l_idx] = torch.linalg.vector_norm(x_h, dim=-1).mean(dim=0).cpu().numpy()

        return hook

    for l_idx, layer in enumerate(layers):
        handles.append(layer.mlp.gate_proj.register_forward_hook(_make_gate_hook(l_idx)))
        handles.append(layer.mlp.up_proj.register_forward_hook(_make_up_hook(l_idx)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l_idx)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_attn_pre_hook(l_idx)))

    try:
        with torch.no_grad():
            _ = model(**enc_dev, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Step 2: Generate actual model answer (deterministic greedy)
    with torch.no_grad():
        out_ids = model.generate(
            **enc_dev,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(out_ids[0][prompt_tokens:], skip_special_tokens=True).strip()

    # Step 3: Build compact per-layer visual payload & top-5% selective signature
    # Top 5% of 6,144 = 307 neurons per layer; we store top-120 selective neurons per layer
    # (~2% of layer) so live browser Venn/Jaccard comparator is exact and fast!
    top_k_sig = 120
    class_names = [
        "general",
        "healthcare_exclusive",
        "python_exclusive",
        "sql_exclusive",
        "shared_task_skill",
    ]
    class_energy = {c: 0.0 for c in class_names}
    layer_summaries: list[dict[str, Any]] = []
    # Compact global signature: list of 28 lists of neuron indices (top-120 z-scored per layer)
    selective_signature: list[list[int]] = []

    for l_idx in range(num_layers):
        act = swiglu_vals[l_idx]  # [6144]
        z = (act - global_mean[l_idx]) / (global_std[l_idx] + 1e-6)
        contrib = act * down_proj_norms[l_idx]  # |a_i| * ||W_down[:, i]||_2
        cls_arr = neuron_classes[l_idx]  # int codes 0..4

        # Top selective neurons by z-score
        top_z_idx = np.argpartition(z, -top_k_sig)[-top_k_sig:]
        top_z_idx = top_z_idx[np.argsort(z[top_z_idx])[::-1]]
        selective_signature.append([int(idx) for idx in top_z_idx])

        # Energy contribution by surgical class (among positively selective neurons z > 1.0)
        pos_mask = z > 1.0
        layer_cls_energy = {}
        for cid, cname in enumerate(class_names):
            e = float(contrib[(cls_arr == cid) & pos_mask].sum())
            layer_cls_energy[cname] = round(e, 3)
            class_energy[cname] += e

        # Downsample 6,144 neurons into 96 visual bins (64 neurons/bin) for fast interactive heatmap
        bins = 96
        bin_size = intermediate_size // bins
        z_binned = z.reshape(bins, bin_size).max(axis=1)
        # Dominant non-general class in each bin
        bin_dom_cls = []
        for b in range(bins):
            sl = slice(b * bin_size, (b + 1) * bin_size)
            local_z = z[sl]
            peak_local = int(np.argmax(local_z))
            bin_dom_cls.append(int(cls_arr[b * bin_size + peak_local]))

        # Top 12 matrix-multiplication neurons (ranked by z-score * residual contribution)
        score = np.maximum(z, 0.0) * contrib
        top12_idx = np.argpartition(score, -12)[-12:]
        top12_idx = top12_idx[np.argsort(score[top12_idx])[::-1]]
        top_neurons = []
        for n_i in top12_idx:
            ni = int(n_i)
            top_neurons.append(
                {
                    "neuron": ni,
                    "gate": round(float(gate_vals[l_idx][ni]), 3),
                    "up": round(float(up_vals[l_idx][ni]), 3),
                    "act": round(float(act[ni]), 4),
                    "w_down_norm": round(float(down_proj_norms[l_idx, ni]), 3),
                    "resid_contrib": round(float(contrib[ni]), 4),
                    "z_score": round(float(z[ni]), 2),
                    "class": class_names[int(cls_arr[ni])],
                }
            )

        layer_summaries.append(
            {
                "layer": l_idx,
                "x_norm": round(x_norms[l_idx], 2),
                "mean_act": round(float(act.mean()), 4),
                "max_z": round(float(z.max()), 2),
                "class_energy": layer_cls_energy,
                "bin_max_z": [round(float(v), 2) for v in z_binned],
                "bin_dom_class": bin_dom_cls,
                "top_neurons": top_neurons,
                "attn_head_norms": [round(float(v), 2) for v in attn_norms[l_idx]],
            }
        )

    total_e = sum(class_energy.values()) + 1e-8
    class_energy_pct = {k: round(100.0 * v / total_e, 2) for k, v in class_energy.items()}

    return {
        "prompt": prompt_text,
        "answer": answer,
        "prompt_tokens": prompt_tokens,
        "class_energy_pct": class_energy_pct,
        "selective_signature": selective_signature,
        "layers": layer_summaries,
    }
