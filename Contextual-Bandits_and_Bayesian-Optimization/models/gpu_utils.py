"""CUDA device manager and batched linear-algebra helpers (automatic CPU fallback)."""
from __future__ import annotations

import contextlib
import os
import random

import numpy as np
import torch

_DEVICE: torch.device | None = None


def get_device(prefer: str | None = None, refresh: bool = False) -> torch.device:
    """Return the compute device. `PRICING_DEVICE=cpu|cuda` overrides; falls back to CPU."""
    global _DEVICE
    if _DEVICE is not None and not refresh:
        return _DEVICE
    want = (os.environ.get("PRICING_DEVICE") or prefer or "cuda").lower()
    if want.startswith("cuda") and torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")  # force context init; catches broken drivers
            _DEVICE = torch.device("cuda")
        except Exception:  # pragma: no cover - driver problems
            _DEVICE = torch.device("cpu")
    else:
        _DEVICE = torch.device("cpu")
    return _DEVICE


def device_info() -> dict:
    dev = get_device()
    info = {"device": str(dev), "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__, "device_name": "CPU"}
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        info.update(device_name=torch.cuda.get_device_name(0),
                    vram_total_mb=round(total / 2**20), vram_used_mb=round((total - free) / 2**20),
                    torch_allocated_mb=round(torch.cuda.memory_allocated() / 2**20, 1))
    return info


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def amp_autocast(enabled: bool = True):
    """bf16 autocast on CUDA for the neural encoder only; no-op on CPU.
    Bandit linear algebra stays in fp32/fp64 for numerical stability."""
    dev = get_device()
    if enabled and dev.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            yield
    else:
        yield


def batched_cholesky(A: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    """Cholesky of a (..., d, d) SPD batch with escalating jitter on failure."""
    eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
    j = 0.0
    for _ in range(6):
        L, info = torch.linalg.cholesky_ex(A + j * eye)
        if not bool(info.any()):
            return L
        j = jitter if j == 0.0 else j * 10
    raise RuntimeError("Cholesky failed: matrix not positive definite")


def batched_solve(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Solve A X = B for a batch of SPD A via Cholesky."""
    L = batched_cholesky(A)
    return torch.cholesky_solve(B, L)


def spd_inverse(A: torch.Tensor) -> torch.Tensor:
    """Inverse of a batch of SPD matrices through Cholesky."""
    eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype).expand_as(A)
    return batched_solve(A, eye.contiguous())
