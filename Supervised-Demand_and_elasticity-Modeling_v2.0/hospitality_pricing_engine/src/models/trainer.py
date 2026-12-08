"""Unified training, comparison and artifact persistence for the demand models."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib

from src.data.pipeline import FeatureBuilder
from src.models.baselines import DemandModel, LogLogRidge
from src.models.gbdt_models import LightGBMDemand, XGBoostDemand
from src.models.monotonic_nn import MonotonicNNDemand
from src.utils.device import get_device_info, log_event

CANDIDATES = ["loglog_glm", "xgboost", "lightgbm", "monotonic_nn"]
CONTROL = "xgboost_unconstrained"      # audit control only, never eligible to be champion


def train_all(features: FeatureBuilder, train, val, cfg: dict, models_dir: Path) -> dict[str, DemandModel]:
    device = get_device_info(cfg)
    X, y = features.transform(train), train["demand"].to_numpy(float)
    X_val, y_val = features.transform(val), val["demand"].to_numpy(float)
    m, seed = cfg["models"], cfg["seed"]
    models: dict[str, DemandModel] = {
        "loglog_glm": LogLogRidge(m["glm"]),
        "xgboost": XGBoostDemand(m["xgboost"], device, seed),
        "lightgbm": LightGBMDemand(m["lightgbm"], device, cfg["compute"]["lightgbm_try_gpu"], seed),
        "monotonic_nn": MonotonicNNDemand(m["monotonic_nn"], device, seed),
        CONTROL: XGBoostDemand(m["xgboost"], device, seed, monotone=False),
    }
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X, y, X_val, y_val)
        model.fit_seconds = round(time.perf_counter() - start, 2)
        log_event(f"trained {name} in {model.fit_seconds}s on {getattr(model, 'trained_on', 'cpu')}", model=name)
        if name == "monotonic_nn":
            model.save(models_dir / "monotonic_nn.pt")
        else:
            joblib.dump(model, models_dir / f"{name}.joblib")
    joblib.dump(features, models_dir / "preprocessor.joblib")
    return models


def register_champion(name: str, models_dir: Path, details: dict) -> None:
    (models_dir / "champion.json").write_text(json.dumps({"champion": name, **details}, indent=2), encoding="utf-8")


def load_model(name: str, models_dir: Path) -> DemandModel:
    if name == "monotonic_nn":
        return MonotonicNNDemand.load(models_dir / "monotonic_nn.pt")
    return joblib.load(models_dir / f"{name}.joblib")


def load_champion(models_dir: Path) -> tuple[str, DemandModel, FeatureBuilder]:
    """Load only artifacts written by this pipeline: joblib files execute code when unpickled."""
    models_dir = Path(models_dir)
    name = json.loads((models_dir / "champion.json").read_text(encoding="utf-8"))["champion"]
    return name, load_model(name, models_dir), joblib.load(models_dir / "preprocessor.joblib")
