"""Shared artifact loading/prediction helpers used by the Flask API and the Streamlit UI."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.generator import CHANNELS, TIERS, price_reference, true_elasticity
from src.utils.gpu_utils import load_config

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "output" / "models"
METRIC_DIR = ROOT / "output" / "metrics"

ELASTICITY_MODELS = ["OrthoIV", "DeepIV", "CausalForestDML", "LinearDML", "NonParamDML", "Biased XGBoost"]
DEFAULT_MODEL = "OrthoIV"


def frame_from_records(records: list[dict[str, Any]], cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Turn user-friendly session JSON into the model feature frame (with sensible defaults)."""
    cfg = cfg or load_config()
    rows = []
    for r in records:
        tier = r["room_tier"]
        channel = r["channel"]
        base = cfg["hotel"]["base_adr"][tier]
        row = {
            "lead_time_days": float(r["lead_time_days"]),
            "length_of_stay": float(r.get("length_of_stay", 1 if r["is_business"] else 3)),
            "day_of_week": int(r.get("day_of_week", 2 if r["is_business"] else 5)),
            "seasonality_index": float(r.get("seasonality_index", 1.0)),
            "competitor_adr": float(r.get("competitor_adr", base)),
            "occupancy_on_books": float(r.get("occupancy_on_books", 0.7)),
            "loyalty_tier": int(r.get("loyalty_tier", 0)),
            "is_business": int(r["is_business"]),
            "room_tier_code": TIERS.index(tier),
            "channel_ota": int(channel == "OTA"),
            "channel_gds": int(channel == "Corporate GDS"),
            "base_adr": float(base),
            "promo_treated": 0,
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    df["price_ref"] = price_reference(df)
    given = [r.get("current_price") for r in records]
    df["ln_price"] = np.log(np.where([g is None for g in given], df["price_ref"],
                                     [g if g is not None else 0 for g in given]).astype(float))
    return df


class ModelStore:
    """Lazy, thread-safe loader for every serialised model + metrics JSON."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self.cfg = load_config()

    # -- loading -------------------------------------------------------------------------------
    def available(self) -> list[str]:
        names = []
        for n in ELASTICITY_MODELS + ["PromoCausalForest", "X-Learner"]:
            if (MODEL_DIR / f"{n.replace(' ', '_')}.joblib").exists() or (MODEL_DIR / "DeepIV.pt").exists() and n == "DeepIV":
                names.append(n)
        return names

    def get(self, name: str) -> Any:
        with self._lock:
            if name not in self._models:
                if name == "DeepIV":
                    from src.models.iv_models import DeepIVEstimator
                    self._models[name] = DeepIVEstimator.load(MODEL_DIR / "DeepIV.pt", self.cfg)
                else:
                    p = MODEL_DIR / f"{name.replace(' ', '_')}.joblib"
                    if not p.exists():
                        raise FileNotFoundError(f"model '{name}' not found; run the training pipeline first")
                    self._models[name] = joblib.load(p)
            return self._models[name]

    def metrics(self) -> dict[str, Any]:
        p = METRIC_DIR / "metrics.json"
        if not p.exists():
            raise FileNotFoundError("metrics.json not found; run the training pipeline first")
        return json.loads(p.read_text(encoding="utf-8"))

    def versions(self) -> dict[str, str]:
        out = {}
        for p in sorted(MODEL_DIR.glob("*")):
            if p.suffix in (".joblib", ".pt") and "scalers" not in p.name:
                out[p.stem] = pd.Timestamp(p.stat().st_mtime, unit="s").strftime("%Y-%m-%dT%H:%M:%S")
        return out

    # -- inference -----------------------------------------------------------------------------
    def elasticity(self, df: pd.DataFrame, model: str = DEFAULT_MODEL) -> pd.DataFrame:
        return self.get(model).predict(df)

    def demand_curve(self, df: pd.DataFrame, model: str, prices: np.ndarray) -> np.ndarray:
        """Relative demand index D(P)/D(P_ref) for each row over ``prices`` (constant-elasticity form)."""
        eps = self.elasticity(df, model)["eps"].to_numpy()
        ref = df["price_ref"].to_numpy()[:, None]
        return (prices[None, :] / ref) ** eps[:, None]


def truth_for(df: pd.DataFrame) -> np.ndarray:
    return true_elasticity(df)
