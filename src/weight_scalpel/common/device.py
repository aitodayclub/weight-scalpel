"""Hardware device detection, dtype verification, and memory utilities."""

from __future__ import annotations

import torch

from weight_scalpel.common.logging import get_logger

logger = get_logger(__name__)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve execution device (prefers Apple MPS, then CUDA, then CPU)."""
    req = requested.lower()
    if req == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(req)


def _supports_dtype_on_device(device: torch.device, dtype: torch.dtype) -> bool:
    """Verify via a tiny tensor matmul that the requested dtype executes cleanly."""
    try:
        a = torch.ones((4, 4), device=device, dtype=dtype)
        b = torch.ones((4, 4), device=device, dtype=dtype)
        _ = (a @ b).sum().item()
        return True
    except Exception:
        return False


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    """Resolve and validate torch dtype for the target device."""
    key = requested.lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{requested}'. Choose from {list(_DTYPE_MAP)}.")
    dtype = _DTYPE_MAP[key]

    if _supports_dtype_on_device(device, dtype):
        return dtype

    if dtype == torch.bfloat16 and _supports_dtype_on_device(device, torch.float16):
        logger.warning(
            "Requested bfloat16 is unsupported on %s; falling back safely to float16.", device
        )
        return torch.float16

    logger.warning("Requested %s is unsupported on %s; falling back to float32.", dtype, device)
    return torch.float32


def clear_device_cache(device: torch.device) -> None:
    """Release cached accelerator memory."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def get_allocated_memory_gb(device: torch.device) -> float | None:
    """Return currently allocated accelerator memory in GB if supported."""
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / (1024**3)
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device) / (1024**3)
    return None
