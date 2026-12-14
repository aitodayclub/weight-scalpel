#!/usr/bin/env python3
"""Download and verify the configured open-weight SLM locally into models/."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from weight_scalpel.common.config import load_model_config
from weight_scalpel.common.device import clear_device_cache
from weight_scalpel.common.loader import (
    download_model_snapshot,
    format_chat_prompt,
    load_model_and_tokenizer,
)
from weight_scalpel.common.logging import get_logger

logger = get_logger("download_model")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify local SLM snapshot.")
    parser.add_argument("--config", type=Path, default=None, help="Path to model.yaml")
    parser.add_argument("--force", action="store_true", help="Force re-download from Hugging Face")
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="Skip MPS/device forward-pass smoke test after download",
    )
    args = parser.parse_args()

    cfg = load_model_config(args.config)
    local_dir = download_model_snapshot(cfg, force=args.force)
    logger.info("Local snapshot verified at: %s", local_dir)

    if not args.skip_smoke_test:
        model, tokenizer, device, dtype = load_model_and_tokenizer(cfg, local_files_only=True)
        prompt = format_chat_prompt(
            tokenizer,
            "In one sentence, state the primary function of hemoglobin.",
            enable_thinking=cfg.enable_thinking,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_text = tokenizer.decode(
            out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        logger.info("Smoke-test generation (%s, %s): [green]%s[/green]", device, dtype, gen_text)
        del model
        clear_device_cache(device)


if __name__ == "__main__":
    main()
