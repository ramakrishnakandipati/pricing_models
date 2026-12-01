"""GPU-backed meta-learners (S, T, X, R) for the discrete promo / rate-fence treatment.

Outcome: log-demand index. Treatment: ``promo_treated`` (~12%, propensity depends on X).
All base learners are XGBoost on CUDA (CPU fallback via ``make_regressor``/``make_classifier``).
The covariate matrix includes the quoted ln-price because price is pre-treatment and drives demand.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.data.generator import FEATURE_COLS
from src.utils.gpu_utils import load_config, make_classifier, make_regressor
from src.utils.logger import get_logger

log = get_logger("meta")
COLS = FEATURE_COLS + ["ln_price"]


def _xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (df[COLS].to_numpy(dtype=np.float32), df["promo_treated"].to_numpy().astype(int),
            df["log_demand_index"].to_numpy(dtype=np.float32))


def _crossfit(make, X: np.ndarray, y: np.ndarray, proba: bool, folds: int, seed: int) -> np.ndarray:
    out = np.zeros(len(y), dtype=np.float64)
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = make().fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
    return out


class MetaLearner:
    name = "base"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.prop: Any = None

    def _reg(self):
        return make_regressor("xgb", self.cfg)

    def _clf(self):
        return make_classifier("xgb", self.cfg)

    def fit(self, df: pd.DataFrame) -> "MetaLearner":
        raise NotImplementedError

    def predict_X(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_X(df[COLS].to_numpy(dtype=np.float32))

    def propensity(self, df: pd.DataFrame) -> np.ndarray:
        return self.prop.predict_proba(df[COLS].to_numpy(dtype=np.float32))[:, 1]


class SLearner(MetaLearner):
    name = "S-Learner"

    def fit(self, df: pd.DataFrame) -> "SLearner":
        X, t, y = _xy(df)
        self.mu = self._reg().fit(np.column_stack([X, t]), y)
        return self

    def predict_X(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        return (self.mu.predict(np.column_stack([X, np.ones(n)])) - self.mu.predict(np.column_stack([X, np.zeros(n)])))


class TLearner(MetaLearner):
    name = "T-Learner"

    def fit(self, df: pd.DataFrame) -> "TLearner":
        X, t, y = _xy(df)
        self.mu0 = self._reg().fit(X[t == 0], y[t == 0])
        self.mu1 = self._reg().fit(X[t == 1], y[t == 1])
        return self

    def predict_X(self, X: np.ndarray) -> np.ndarray:
        return self.mu1.predict(X) - self.mu0.predict(X)


class XLearner(MetaLearner):
    name = "X-Learner"

    def fit(self, df: pd.DataFrame) -> "XLearner":
        X, t, y = _xy(df)
        self.prop = self._clf().fit(X, t)
        mu0 = self._reg().fit(X[t == 0], y[t == 0])
        mu1 = self._reg().fit(X[t == 1], y[t == 1])
        d1 = y[t == 1] - mu0.predict(X[t == 1])      # imputed effects for treated
        d0 = mu1.predict(X[t == 0]) - y[t == 0]      # imputed effects for controls
        small = dict(n_estimators=150, max_depth=3)
        self.tau1 = make_regressor("xgb", self.cfg, **small).fit(X[t == 1], d1)
        self.tau0 = make_regressor("xgb", self.cfg, **small).fit(X[t == 0], d0)
        return self

    def predict_X(self, X: np.ndarray) -> np.ndarray:
        e = np.clip(self.prop.predict_proba(X)[:, 1], 0.01, 0.99)
        return e * self.tau0.predict(X) + (1 - e) * self.tau1.predict(X)


class RLearner(MetaLearner):
    name = "R-Learner"

    def fit(self, df: pd.DataFrame) -> "RLearner":
        X, t, y = _xy(df)
        k, seed = self.cfg["models"]["n_folds"], self.cfg["seed"]
        m_hat = _crossfit(self._reg, X, y, False, k, seed)
        e_hat = np.clip(_crossfit(self._clf, X, t, True, k, seed), 0.01, 0.99)
        self.prop = self._clf().fit(X, t)
        t_res = t - e_hat
        pseudo = (y - m_hat) / np.where(np.abs(t_res) < 1e-3, 1e-3, t_res)
        w = t_res ** 2
        self.tau = make_regressor("xgb", self.cfg, n_estimators=150, max_depth=3).fit(X, pseudo, sample_weight=w)
        return self

    def predict_X(self, X: np.ndarray) -> np.ndarray:
        return self.tau.predict(X)


def fit_meta_learners(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> dict[str, MetaLearner]:
    out: dict[str, MetaLearner] = {}
    for cls in (SLearner, TLearner, XLearner, RLearner):
        m = cls(cfg).fit(df)
        out[m.name] = m
        log.info(f"fitted {m.name}")
    return out
