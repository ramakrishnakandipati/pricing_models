"""Monotonic GPU XGBoost, monotonic LightGBM and the unconstrained XGBoost baseline."""
from __future__ import annotations

import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

from src.models.base import DemandModel
from src.utils.device import lightgbm_params, xgboost_params
from src.utils.features import PRICE_FEATURE_CONSTRAINTS, FeatureEncoder

log = logging.getLogger("pricing.gbdt")


def _constraints(dc: int, constrained: bool):
    """-1 on quoted_adr & price_ratio_vs_comp; +1 on discount_from_rack (it falls as price rises)."""
    return tuple([0] * dc + (list(PRICE_FEATURE_CONSTRAINTS) if constrained else [0, 0, 0]))


class MonotonicXGBoost(DemandModel):
    key = "xgboost"
    display_name = "Monotonic_XGBoost"
    constrained = True

    def __init__(self, params: dict | None = None):
        super().__init__()
        self.params = dict(params or {})
        self.model: xgb.XGBClassifier | None = None

    def _make(self, force_cpu=False):
        p = dict(self.params)
        esr = p.pop("early_stopping_rounds", 50)
        return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                 early_stopping_rounds=esr, random_state=42,
                                 monotone_constraints=_constraints(self.encoder.n_ctx, self.constrained),
                                 **xgboost_params(force_cpu), **p)

    def fit(self, train, val, encoder: FeatureEncoder):
        self.encoder = encoder
        Xt = np.hstack(encoder.transform(train))
        Xv = np.hstack(encoder.transform(val))
        yt, yv = train["booked"].to_numpy(), val["booked"].to_numpy()
        try:
            self.model = self._make()
            self.model.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
        except xgb.core.XGBoostError as exc:  # CUDA build missing etc.
            log.warning("XGBoost GPU failed (%s); falling back to CPU", exc)
            self.model = self._make(force_cpu=True)
            self.model.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
        self.meta = {"device": self.model.get_params().get("device"), "best_iteration": int(self.model.best_iteration)}
        self.model.get_booster().set_param({"device": "cpu"})  # host numpy inference: avoid GPU round-trip warnings
        return self

    def _predict_raw(self, Xc, Xp):
        return self.model.predict_proba(np.hstack([Xc, Xp]))[:, 1]

    def save(self, directory):
        self.model.save_model(str(Path(directory) / f"{self.key}.json"))

    @classmethod
    def load(cls, directory, encoder):
        m = cls()
        m.encoder = encoder
        m.model = xgb.XGBClassifier()
        m.model.load_model(str(Path(directory) / f"{cls.key}.json"))
        m.model.get_booster().set_param({"device": "cpu"})
        return m


class UnconstrainedXGBoost(MonotonicXGBoost):
    key = "xgboost_unconstrained"
    display_name = "Unconstrained_XGBoost"
    constrained = False


class MonotonicLightGBM(DemandModel):
    key = "lightgbm"
    display_name = "Monotonic_LightGBM"
    constrained = True

    def __init__(self, params: dict | None = None):
        super().__init__()
        self.params = dict(params or {})
        self.model = None

    def fit(self, train, val, encoder: FeatureEncoder):
        self.encoder = encoder
        p = dict(self.params)
        esr = p.pop("early_stopping_rounds", 50)
        use_gpu = p.pop("use_gpu", False)
        self.model = lgb.LGBMClassifier(
            objective="binary", random_state=42, verbosity=-1,
            monotone_constraints=list(_constraints(encoder.n_ctx, True)),
            monotone_constraints_method="intermediate", **lightgbm_params(use_gpu), **p)
        Xt, Xv = np.hstack(encoder.transform(train)), np.hstack(encoder.transform(val))
        self.model.fit(Xt, train["booked"].to_numpy(), eval_set=[(Xv, val["booked"].to_numpy())],
                       eval_metric="binary_logloss",
                       callbacks=[lgb.early_stopping(esr, verbose=False)])
        self.meta = {"device": self.model.get_params().get("device_type"),
                     "best_iteration": int(self.model.best_iteration_ or 0)}
        return self

    def _predict_raw(self, Xc, Xp):
        return self.model.predict_proba(np.hstack([Xc, Xp]))[:, 1]

    def save(self, directory):
        self.model.booster_.save_model(str(Path(directory) / "lightgbm.txt"))

    @classmethod
    def load(cls, directory, encoder):
        m = cls()
        m.encoder = encoder
        booster = lgb.Booster(model_file=str(Path(directory) / "lightgbm.txt"))
        m.model = _BoosterProba(booster)
        return m


class _BoosterProba:
    """Minimal predict_proba adapter around a loaded LightGBM Booster."""

    def __init__(self, booster):
        self.booster = booster

    def predict_proba(self, X):
        p = self.booster.predict(X)
        return np.column_stack([1 - p, p])
