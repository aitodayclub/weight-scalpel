#!/usr/bin/env python3
"""Export any Experiment 02 or Experiment 03 champion as a standalone HuggingFace checkpoint.

Applies the exact deterministic, zero-retraining weight surgery in memory and writes standard
`AutoModelForCausalLM`-compatible safetensors, tokenizer, and `export_manifest.json` to disk
(default under gitignored `results/exported_checkpoints/<preset>`).

Supported presets:
  - exp02_s4_wanda      : Exp 02 S4 Differential Wanda (15% synapses)
  - exp02_s3_physical   : Exp 02 S3 Physical Structured Pruning (5%, -52.85M params)
  - exp02_s5_flip       : Exp 02 S5 Active Sign-Flip (1% coding neurons)
  - exp03_v02_hc_boost  : Exp 03 prog_v02_dual_hc_boost (Clinical Champion, +5.66pp HC)
  - exp03_v04_balanced  : Exp 03 prog_v04_refusal_strong (Balanced Bridge)
  - exp03_v06_refusal   : Exp 03 prog_v06_refusal_onset_med (0% Python+SQL + 11.1% Refusal)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from weight_scalpel.common.config import get_project_root, load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import load_model_and_tokenizer
from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp02_domain_pruning.config import load_pruning_sweep_config
from weight_scalpel.exp02_domain_pruning.strategies import (
    apply_physical_structured_pruning,
    apply_strategy,
    build_pruning_rankings,
)
from weight_scalpel.exp03_weight_space_programming.config import load_wsp_config
from weight_scalpel.exp03_weight_space_programming.dsl import (
    WeightProgram,
    build_surgeon_context,
    execute_weight_program,
)
from weight_scalpel.exp03_weight_space_programming.refusal_baking import extract_refusal_directions
from weight_scalpel.exp03_weight_space_programming.subspace_surgery import (
    compute_orthogonal_subspaces,
)

logger = get_logger("export_checkpoint")

PRESETS: dict[str, dict[str, Any]] = {
    "exp02_s4_wanda": {"kind": "exp02", "strategy": "S4_differential_wanda", "sparsity": 0.15},
    "exp02_s3_physical": {"kind": "exp02", "strategy": "S3_physical_pruning", "sparsity": 0.05},
    "exp02_s5_flip": {
        "kind": "exp02",
        "strategy": "S5_active_sign_flip",
        "sparsity": 0.01,
        "kwargs": {"beta": 1.0},
    },
    "exp03_v02_hc_boost": {
        "kind": "exp03",
        "program": "results/exp03_weight_space_programming/programs/prog_v02_dual_hc_boost.json",
    },
    "exp03_v04_balanced": {
        "kind": "exp03",
        "program": "results/exp03_weight_space_programming/programs/prog_v04_refusal_strong.json",
    },
    "exp03_v06_refusal": {
        "kind": "exp03",
        "program": (
            "results/exp03_weight_space_programming/programs/prog_v06_refusal_onset_med.json"
        ),
    },
}


def export_champion_checkpoint(
    preset: str | None,
    program_path: Path | None,
    output_dir: Path,
) -> Path:
    """Reconstruct a modified Exp 02 or Exp 03 model and save as native HuggingFace weights."""
    root = get_project_root()
    model_cfg = load_model_config()
    sweep_cfg = load_pruning_sweep_config()
    wsp_cfg = load_wsp_config()

    exp01_dir = wsp_cfg.resolve_path(wsp_cfg.paths.exp01_results_dir)
    exp01_probes = wsp_cfg.resolve_path(wsp_cfg.paths.exp01_probes_path)

    model, tokenizer, device, _ = load_model_and_tokenizer(model_cfg, local_files_only=True)
    params_before = sum(p.numel() for p in model.parameters())
    head_dim = getattr(model.config, "head_dim", None) or (
        model.config.hidden_size // model.config.num_attention_heads
    )
    rankings = build_pruning_rankings(exp01_dir, exp01_probes, sweep_cfg, head_dim=head_dim)

    meta: dict[str, Any] = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_id": model_cfg.model_id,
        "preset": preset,
        "params_before": params_before,
    }

    if program_path is not None or (preset and PRESETS[preset]["kind"] == "exp03"):
        prog_file = program_path or (root / PRESETS[preset]["program"])  # type: ignore[index]
        # Reconstruct Stage 1 S4 base before applying Exp 03 WSP program
        s4_meta = apply_strategy(
            model,
            rankings,
            wsp_cfg.base_checkpoint.strategy,
            wsp_cfg.base_checkpoint.sparsity,
        )
        bases = compute_orthogonal_subspaces(model, exp01_dir, exp01_probes, wsp_cfg)
        w1c_cfg = wsp_cfg.tier1_sweep.get("wsp1c_refusal_baking", {})
        ref_layers = list(w1c_cfg.get("refusal_layers", list(range(13, 23))))
        ref_dirs = extract_refusal_directions(
            model,
            tokenizer,
            device=device,
            bases=bases,
            refusal_layers=ref_layers,
            enable_thinking=model_cfg.enable_thinking,
        )
        ctx = build_surgeon_context(exp01_dir, exp01_probes, rankings, bases, ref_dirs)
        prog = WeightProgram.model_validate_json(prog_file.read_text(encoding="utf-8"))
        op_trace = execute_weight_program(model, ctx, prog)
        meta["stage1_base"] = s4_meta
        meta["program_id"] = prog.program_id
        meta["op_trace"] = op_trace
    else:
        assert preset is not None and preset in PRESETS
        spec = PRESETS[preset]
        if spec["strategy"] == "S3_physical_pruning":
            op_meta = apply_physical_structured_pruning(
                model, rankings, sparsity=spec["sparsity"]
            )
        else:
            op_meta = apply_strategy(
                model,
                rankings,
                spec["strategy"],
                spec["sparsity"],
                **spec.get("kwargs", {}),
            )
        meta["strategy_meta"] = op_meta

    params_after = sum(p.numel() for p in model.parameters())
    meta["params_after"] = params_after
    meta["params_delta"] = params_after - params_before

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "export_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del model
    clear_device_cache(device)
    logger.info(
        "Exported standalone HF checkpoint -> %s (params: %s -> %s)",
        output_dir,
        f"{params_before:,}",
        f"{params_after:,}",
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an Exp 02 or Exp 03 champion as a standalone HuggingFace checkpoint."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="exp03_v02_hc_boost",
        help="Champion preset to reconstruct and export.",
    )
    parser.add_argument(
        "--program",
        type=Path,
        default=None,
        help="Optional custom Exp 03 WeightProgram JSON path (overrides --preset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination folder (defaults to results/exported_checkpoints/<preset>).",
    )
    args = parser.parse_args()
    root = get_project_root()
    name = args.program.stem if args.program else args.preset
    out = args.output_dir or (root / "results" / "exported_checkpoints" / name)
    export_champion_checkpoint(
        preset=None if args.program else args.preset,
        program_path=args.program,
        output_dir=out,
    )


if __name__ == "__main__":
    main()
