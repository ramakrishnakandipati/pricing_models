"""CUDA detection, device contexts and GBDT GPU parameter builders with CPU fallback."""
from __future__ import annotations

import functools
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.utils.logger import get_logger

ROOT = Path(__file__).resolve().parents[2]
log = get_logger("gpu")

try:  # optional
    import cupy as cp  # type: ignore
    HAS_CUPY = True
except Exception:  # pragma: no cover - environment dependent
    cp = None
    HAS_CUPY = False


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(p, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@functools.lru_cache(maxsize=1)
def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover
        return False


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_cuda and cuda_available() else "cpu")


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_available": cuda_available(), "cupy": HAS_CUPY, "torch": torch.__version__}
    if cuda_available():
        props = torch.cuda.get_device_properties(0)
        info.update(device_name=props.name, vram_gb=round(props.total_memory / 1024**3, 1),
                    compute_capability=f"{props.major}.{props.minor}", cuda_version=torch.version.cuda)
    else:
        info.update(device_name="CPU", vram_gb=0.0, compute_capability=None, cuda_version=None)
    return info


def xgb_params(cfg: dict[str, Any] | None = None, **over: Any) -> dict[str, Any]:
    cfg = cfg or load_config()
    base = dict(cfg["models"]["xgb"])
    base.update(tree_method="hist", random_state=cfg["seed"], n_jobs=4,
                device="cuda" if cuda_available() and cfg["gpu"]["prefer_cuda"] else "cpu")
    base.update(over)
    return base


@functools.lru_cache(maxsize=1)
def _lgbm_gpu_works() -> bool:
    """Probe LightGBM GPU support; Windows wheels are frequently CPU-only."""
    if not cuda_available():
        return False
    try:
        import lightgbm as lgb
        X = np.random.RandomState(0).rand(256, 4)
        y = X[:, 0]
        for dev in ("cuda", "gpu"):
            try:
                lgb.LGBMRegressor(n_estimators=2, device=dev, verbose=-1).fit(X, y)
                _lgbm_gpu_works.device = dev  # type: ignore[attr-defined]
                return True
            except Exception:
                continue
    except Exception:
        pass
    return False


def lgbm_params(cfg: dict[str, Any] | None = None, **over: Any) -> dict[str, Any]:
    cfg = cfg or load_config()
    x = cfg["models"]["xgb"]
    p: dict[str, Any] = dict(n_estimators=x["n_estimators"], max_depth=x["max_depth"],
                             learning_rate=x["learning_rate"], random_state=cfg["seed"], verbose=-1, n_jobs=4)
    if _lgbm_gpu_works():
        p["device"] = getattr(_lgbm_gpu_works, "device", "gpu")
    else:
        if cuda_available():
            log.warning("LightGBM GPU build unavailable -> using CPU for LightGBM")
        p["device"] = "cpu"
    p.update(over)
    return p


def catboost_params(cfg: dict[str, Any] | None = None, **over: Any) -> dict[str, Any]:
    cfg = cfg or load_config()
    x = cfg["models"]["xgb"]
    p: dict[str, Any] = dict(iterations=x["n_estimators"], depth=min(x["max_depth"], 8),
                             learning_rate=x["learning_rate"], random_seed=cfg["seed"], verbose=False,
                             task_type="GPU" if cuda_available() and cfg["gpu"]["prefer_cuda"] else "CPU")
    p.update(over)
    return p


def make_regressor(kind: str = "xgb", cfg: dict[str, Any] | None = None, **over: Any):
    """GPU-backed regressor factory (xgb | lgbm | catboost)."""
    if kind == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(**xgb_params(cfg, **over))
    if kind == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**lgbm_params(cfg, **over))
    if kind == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**catboost_params(cfg, **over))
    raise ValueError(f"unknown regressor kind {kind}")


def make_classifier(kind: str = "xgb", cfg: dict[str, Any] | None = None, **over: Any):
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**xgb_params(cfg, **over))
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**lgbm_params(cfg, **over))
    raise ValueError(f"unknown classifier kind {kind}")


def to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if HAS_CUPY and isinstance(x, cp.ndarray):  # pragma: no cover
        return cp.asnumpy(x)
    return np.asarray(x)
