"""GPU/CPU auto-detection, backend helpers and logging setup."""
from __future__ import annotations

import logging
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path_str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


def setup_logging(name: str = "pricing", log_file=None, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # torch missing or broken
        return False


def get_torch_device():
    import torch
    return torch.device("cuda" if cuda_available() else "cpu")


def device_name() -> str:
    return "cuda" if cuda_available() else "cpu"


def xgboost_params(force_cpu: bool = False) -> dict:
    """tree_method=hist always; device=cuda when a GPU is present."""
    return {"tree_method": "hist", "device": "cpu" if force_cpu or not cuda_available() else "cuda"}


def lightgbm_params(use_gpu: bool = False) -> dict:
    p = {"n_jobs": -1}
    p["device_type"] = "gpu" if (use_gpu and cuda_available()) else "cpu"
    return p


def get_array_module():
    """CuPy when CUDA + cupy are present, otherwise NumPy."""
    if cuda_available():
        try:
            import cupy as cp  # type: ignore
            cp.zeros(1)
            return cp
        except Exception:
            pass
    return np


def to_numpy(a):
    if hasattr(a, "get"):  # cupy array
        return a.get()
    return np.asarray(a)


def gpu_info() -> dict:
    info = {"device": device_name(), "gpu_name": None, "gpu_memory_total_mb": None,
            "gpu_memory_used_mb": None, "gpu_utilization_pct": None, "torch_cuda": None,
            "array_backend": "cupy" if get_array_module() is not np else "numpy"}
    if not cuda_available():
        return info
    import torch
    info["gpu_name"] = torch.cuda.get_device_name(0)
    info["torch_cuda"] = torch.version.cuda
    props = torch.cuda.get_device_properties(0)
    info["gpu_memory_total_mb"] = round(props.total_memory / 2 ** 20)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3).stdout.strip().splitlines()[0]
        util, used, total = [float(x) for x in out.split(",")]
        info.update(gpu_utilization_pct=util, gpu_memory_used_mb=used, gpu_memory_total_mb=total)
    except Exception:
        info["gpu_memory_used_mb"] = round(torch.cuda.memory_allocated(0) / 2 ** 20)
    return info


if __name__ == "__main__":
    print(gpu_info())
