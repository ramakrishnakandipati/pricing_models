"""Biased supervised baselines: predict booking from (X, price) and read off the implied elasticity.

Because the legacy RMS raised prices when the hidden shock U was high, price proxies for U and the
fitted dependence on price comes out flat or *positive* -- the classic endogeneity failure.
Elasticity is the log-log slope d ln P(book) / d ln price, which matches the DGP's elasticity exactly.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.generator import FEATURE_COLS
from src.utils.gpu_utils import load_config, make_classifier
from src.utils.logger import get_logger

log = get_logger("baseline")


def _logp(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-4, 1.0))


class BiasedSupervisedBaseline:
    def __init__(self, kind: str = "xgb", cfg: dict[str, Any] | None = None) -> None:
        self.kind = kind
        self.cfg = cfg or load_config()
        self.model = make_classifier(kind, self.cfg)
        self.cols = FEATURE_COLS + ["ln_price"]
        self.name = f"Biased {'XGBoost' if kind == 'xgb' else 'LightGBM'}"

    def fit(self, df: pd.DataFrame) -> "BiasedSupervisedBaseline":
        self.model.fit(df[self.cols].to_numpy(dtype=np.float32), df["booked"].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame, ln_price: np.ndarray | None = None) -> np.ndarray:
        d = df[self.cols].copy()
        if ln_price is not None:
            d["ln_price"] = ln_price
        return self.model.predict_proba(d.to_numpy(dtype=np.float32))[:, 1]

    def implied_elasticity(self, df: pd.DataFrame, span: float = 0.25, points: int = 9) -> np.ndarray:
        """Least-squares slope of ln(predicted booking prob.) against ln price over +/-``span`` around quote.

        Fitting the slope over a price window (rather than a single tiny step) smooths the staircase
        response surface of tree ensembles and is how an analyst would read elasticity off the model.
        """
        base = df["ln_price"].to_numpy()
        offsets = np.linspace(-span, span, points)
        curve = np.column_stack([_logp(self.predict_proba(df, base + o)) for o in offsets])
        oc = offsets - offsets.mean()
        return ((curve - curve.mean(1, keepdims=True)) * oc).sum(1) / (oc ** 2).sum()

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        e = self.implied_elasticity(df)
        return pd.DataFrame({"eps": e, "lo": np.full_like(e, np.nan), "hi": np.full_like(e, np.nan)})


def fit_baselines(obs: pd.DataFrame, cfg: dict[str, Any] | None = None) -> dict[str, BiasedSupervisedBaseline]:
    out = {}
    for kind in ("xgb", "lgbm"):
        m = BiasedSupervisedBaseline(kind, cfg).fit(obs)
        out[m.name] = m
        log.info(f"fitted {m.name}")
    return out
