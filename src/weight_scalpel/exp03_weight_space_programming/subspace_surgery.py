"""WSP-1a & WSP-1b: Closed-Form Orthogonal Subspace Surgery on SwiGLU MLP Down-Projections.

Mathematical formulation (zero gradient descent, exact linear algebra):
For each target transformer layer l:
1. Project Exp 01's 720-probe SwiGLU activations through the base checkpoint's W_down[l]:
       Y_hc[l]   = A_hc[l]   @ W_down[l]^T    (Healthcare MLP output manifold)
       Y_code[l] = A_code[l] @ W_down[l]^T    (Python + SQL MLP output manifold)
2. Extract top-r_hc orthonormal Healthcare basis U_hc[l] via SVD(Y_hc[l]).
3. Project Coding outputs strictly into the Healthcare-orthogonal complement:
       Y_code_perp_hc[l] = Y_code[l] @ (I - U_hc[l] U_hc[l]^T)
   Extract top-k orthonormal Coding-only basis U_code_perp[l] via SVD(Y_code_perp_hc[l]).
   Guarantee: ||U_hc[l]^T @ U_code_perp[l]||_max < 1e-4 (mathematically orthogonal!).
4. Symmetrically extract top-r_h Healthcare-only basis U_hc_perp[l] strictly orthogonal to
   the top Coding subspace U_code[l].
5. Program W_down[l] directly in weight space:
       W_down[l] <- W_down[l]
                    - gamma_code * U_code_perp[l] @ (U_code_perp[l]^T @ W_down[l])
                    + gamma_hc   * U_hc_perp[l]   @ (U_hc_perp[l]^T   @ W_down[l])
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp03_weight_space_programming.config import WSPConfig

logger = get_logger(__name__)


@dataclass
class OrthogonalSubspaceBases:
    """Precomputed orthonormal subspace bases per target layer (CPU float32)."""

    target_layers: list[int]
    u_hc: dict[int, torch.Tensor]           # (hidden, r_hc)
    u_code_perp_hc: dict[int, torch.Tensor]  # (hidden, k_code) orthogonal to u_hc
    u_hc_perp_code: dict[int, torch.Tensor]  # (hidden, r_hc_boost) orthogonal to u_code
    diagnostics: dict[str, Any]


@torch.no_grad()
def compute_orthogonal_subspaces(
    model: AutoModelForCausalLM,
    exp01_results_dir: Path,
    exp01_probes_path: Path,
    wsp_cfg: WSPConfig,
) -> OrthogonalSubspaceBases:
    """Compute exact Healthcare-orthogonal Coding & Coding-orthogonal Healthcare bases."""
    cache = np.load(exp01_results_dir / "activation_cache.npz", allow_pickle=True)
    mlp_c = cache["base_mlp_content"].astype(np.float32)   # (720, 28, 6144)
    mlp_d = cache["base_mlp_decision"].astype(np.float32)  # (720, 28, 6144)

    probes = [
        json.loads(line)
        for line in exp01_probes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    domains = np.array([p["domain"] for p in probes])
    hc_mask = domains == "healthcare"
    code_mask = np.isin(domains, ["python", "sql"])

    # Combine content (domain context) & decision (execution boundary) samples cleanly
    a_hc_all = np.concatenate([mlp_c[hc_mask], mlp_d[hc_mask]], axis=0)      # (480, 28, 6144)
    a_code_all = np.concatenate([mlp_c[code_mask], mlp_d[code_mask]], axis=0)  # (960, 28, 6144)

    ss_cfg = wsp_cfg.subspace_surgery
    r_hc = int(ss_cfg.hc_basis_rank)
    k_code = int(ss_cfg.code_basis_rank)
    r_boost = int(ss_cfg.hc_boost_rank)

    u_hc_map: dict[int, torch.Tensor] = {}
    u_code_perp_map: dict[int, torch.Tensor] = {}
    u_hc_perp_map: dict[int, torch.Tensor] = {}
    max_ortho_err = 0.0
    code_var_retained: list[float] = []

    for l_idx in ss_cfg.target_layers:
        w_down = (
            model.model.layers[l_idx]
            .mlp.down_proj.weight.detach()
            .to("cpu", dtype=torch.float32)
        )
        # MLP output vectors in residual stream space: (N, hidden=2048)
        y_hc = torch.from_numpy(a_hc_all[:, l_idx, :]) @ w_down.T
        y_code = torch.from_numpy(a_code_all[:, l_idx, :]) @ w_down.T

        # Center outputs so massive shared mean bias is NEVER touched by subspace projections
        y_hc_c = y_hc - y_hc.mean(dim=0, keepdim=True)
        y_code_c = y_code - y_code.mean(dim=0, keepdim=True)

        # 1. Top-r_hc Healthcare basis
        _, _, vh_hc = torch.linalg.svd(y_hc_c, full_matrices=False)
        u_hc = vh_hc[:r_hc, :].T.contiguous()  # (2048, r_hc)

        # 2. Coding manifold strictly orthogonal to top-r_hc Healthcare basis
        y_code_perp = y_code_c - (y_code_c @ u_hc) @ u_hc.T
        _, s_cp, vh_cp = torch.linalg.svd(y_code_perp, full_matrices=False)
        u_code_perp = vh_cp[:k_code, :].T.contiguous()  # (2048, k_code)
        # Explicit re-orthogonalization pass against u_hc for machine-precision orthogonality
        u_code_perp = u_code_perp - u_hc @ (u_hc.T @ u_code_perp)
        u_code_perp, _ = torch.linalg.qr(u_code_perp)

        ortho_err = float((u_hc.T @ u_code_perp).abs().max().item())
        max_ortho_err = max(max_ortho_err, ortho_err)
        tot_var = float((s_cp**2).sum().item())
        top_var = float((s_cp[:k_code] ** 2).sum().item())
        code_var_retained.append(top_var / max(tot_var, 1e-8))

        # 3. Healthcare-only manifold strictly orthogonal to top-r_hc Coding basis
        _, _, vh_code = torch.linalg.svd(y_code_c, full_matrices=False)
        u_code = vh_code[:r_hc, :].T.contiguous()
        y_hc_perp = y_hc_c - (y_hc_c @ u_code) @ u_code.T
        _, _, vh_hp = torch.linalg.svd(y_hc_perp, full_matrices=False)
        u_hc_perp = vh_hp[:r_boost, :].T.contiguous()
        u_hc_perp = u_hc_perp - u_code @ (u_code.T @ u_hc_perp)
        u_hc_perp, _ = torch.linalg.qr(u_hc_perp)

        u_hc_map[l_idx] = u_hc
        u_code_perp_map[l_idx] = u_code_perp
        u_hc_perp_map[l_idx] = u_hc_perp

    diagnostics = {
        "num_target_layers": len(ss_cfg.target_layers),
        "hc_basis_rank": r_hc,
        "code_basis_rank": k_code,
        "hc_boost_rank": r_boost,
        "max_orthogonality_error": round(max_ortho_err, 7),
        "mean_code_perp_var_captured": round(float(np.mean(code_var_retained)), 4),
    }
    logger.info(
        "Computed orthogonal subspaces across %d layers: %s",
        len(ss_cfg.target_layers),
        diagnostics,
    )
    return OrthogonalSubspaceBases(
        target_layers=list(ss_cfg.target_layers),
        u_hc=u_hc_map,
        u_code_perp_hc=u_code_perp_map,
        u_hc_perp_code=u_hc_perp_map,
        diagnostics=diagnostics,
    )


@torch.no_grad()
def apply_orthogonal_subspace_surgery(
    model: AutoModelForCausalLM,
    bases: OrthogonalSubspaceBases,
    *,
    gamma_code: float = 0.65,
    gamma_hc: float = 0.0,
) -> dict[str, Any]:
    """Apply closed-form WSP-1a (gamma_hc=0) or WSP-1b (gamma_hc>0) in-place to W_down."""
    rel_fro_changes: list[float] = []
    for l_idx in bases.target_layers:
        w_param = model.model.layers[l_idx].mlp.down_proj.weight
        dev = w_param.device
        orig_dtype = w_param.dtype
        w = w_param.detach().to("cpu", dtype=torch.float32)
        orig_norm = float(torch.linalg.norm(w).item())

        delta = torch.zeros_like(w)
        if gamma_code != 0.0:
            u_c = bases.u_code_perp_hc[l_idx]  # (2048, k_code)
            delta -= float(gamma_code) * (u_c @ (u_c.T @ w))
        if gamma_hc != 0.0:
            u_h = bases.u_hc_perp_code[l_idx]  # (2048, r_boost)
            delta += float(gamma_hc) * (u_h @ (u_h.T @ w))

        w_new = w + delta
        rel_fro_changes.append(float(torch.linalg.norm(delta).item()) / max(orig_norm, 1e-8))
        w_param.data.copy_(w_new.to(device=dev, dtype=orig_dtype))

    return {
        "op": "WSP-1b_dual_subspace" if gamma_hc != 0.0 else "WSP-1a_coding_projection",
        "gamma_code": float(gamma_code),
        "gamma_hc": float(gamma_hc),
        "layers_modified": len(bases.target_layers),
        "mean_relative_weight_delta_pct": round(100.0 * float(np.mean(rel_fro_changes)), 3),
    }
