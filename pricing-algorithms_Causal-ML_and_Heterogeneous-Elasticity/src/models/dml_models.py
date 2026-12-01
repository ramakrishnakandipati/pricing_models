"""Double ML estimators of heterogeneous price elasticity: LinearDML, NonParamDML, CausalForestDML.

Outcome Y = log-demand index, treatment T = ln(price). First-stage nuisance models are GPU GBDTs
(q(X)=E[Y|X], p(X)=E[lnP|X]) fitted with K-fold cross-fitting inside EconML.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.generator import FEATURE_COLS
from src.utils.gpu_utils import load_config, make_regressor
from src.utils.logger import get_logger

log = get_logger("dml")
warnings.filterwarnings("ignore")


def linear_het_features(df: pd.DataFrame) -> np.ndarray:
    """Engineered heterogeneity basis for LinearDML (booking-window decay is domain knowledge)."""
    lead = df["lead_time_days"].to_numpy()
    cols = [df["is_business"], df["channel_ota"], df["channel_gds"], df["loyalty_tier"], df["room_tier_code"],
            lead / 120.0, np.log1p(lead), np.exp(-lead / 15.0), df["seasonality_index"],
            df["occupancy_on_books"], df["is_business"] * np.exp(-lead / 15.0)]
    return np.column_stack([np.asarray(c, dtype=float) for c in cols])


class CausalElasticityEstimator:
    """Common interface: fit(obs_df) / predict(df) -> DataFrame[eps, lo, hi]."""

    name = "base"

    def __init__(self, cfg: dict[str, Any] | None = None, nuisance: str = "xgb") -> None:
        self.cfg = cfg or load_config()
        self.nuisance = nuisance
        self.est: Any = None

    def _mk(self, **over: Any):
        return make_regressor(self.nuisance, self.cfg, **over)

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return df[FEATURE_COLS].to_numpy(dtype=np.float64)

    def fit(self, obs: pd.DataFrame) -> "CausalElasticityEstimator":
        raise NotImplementedError

    def predict(self, df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        X = self._x(df)
        eps = np.asarray(self.est.effect(X)).ravel()
        try:
            lo, hi = self.est.effect_interval(X, alpha=alpha)
            lo, hi = np.asarray(lo).ravel(), np.asarray(hi).ravel()
        except Exception:
            lo = hi = np.full_like(eps, np.nan)
        return pd.DataFrame({"eps": eps, "lo": lo, "hi": hi})


class LinearDMLEstimator(CausalElasticityEstimator):
    name = "LinearDML"

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return self._scaler.transform(linear_het_features(df))

    def fit(self, obs: pd.DataFrame) -> "LinearDMLEstimator":
        from econml.dml import LinearDML
        self._scaler = StandardScaler().fit(linear_het_features(obs))
        self.est = LinearDML(model_y=self._mk(), model_t=self._mk(), discrete_treatment=False,
                             cv=self.cfg["models"]["n_folds"], random_state=self.cfg["seed"])
        W = obs[FEATURE_COLS].to_numpy(dtype=np.float64)
        self.est.fit(obs["log_demand_index"].to_numpy(), obs["ln_price"].to_numpy(), X=self._x(obs), W=W)
        return self


class NonParamDMLEstimator(CausalElasticityEstimator):
    name = "NonParamDML"

    def fit(self, obs: pd.DataFrame) -> "NonParamDMLEstimator":
        from econml.dml import NonParamDML
        from econml.inference import BootstrapInference
        n_boot = self.cfg["models"].get("nonparam_bootstrap", 12)
        final = make_regressor(self.nuisance, self.cfg, n_estimators=150, max_depth=3, learning_rate=0.05)
        self.est = NonParamDML(model_y=self._mk(), model_t=self._mk(), model_final=final,
                               discrete_treatment=False, cv=self.cfg["models"]["n_folds"],
                               random_state=self.cfg["seed"])
        sub = obs.sample(n=min(len(obs), 40000), random_state=self.cfg["seed"])
        self.est.fit(sub["log_demand_index"].to_numpy(), sub["ln_price"].to_numpy(), X=self._x(sub),
                     inference=BootstrapInference(n_bootstrap_samples=n_boot, n_jobs=1))
        return self


class CausalForestDMLEstimator(CausalElasticityEstimator):
    name = "CausalForestDML"

    def fit(self, obs: pd.DataFrame) -> "CausalForestDMLEstimator":
        from econml.dml import CausalForestDML
        fc = self.cfg["models"]["forest"]
        self.est = CausalForestDML(model_y=self._mk(), model_t=self._mk(), discrete_treatment=False,
                                   n_estimators=fc["n_estimators"], min_samples_leaf=fc["min_samples_leaf"],
                                   max_samples=fc["max_samples"], cv=self.cfg["models"]["n_folds"],
                                   random_state=self.cfg["seed"], n_jobs=-1, honest=True)
        sub = obs.sample(n=min(len(obs), fc["fit_subsample"]), random_state=self.cfg["seed"])
        self.est.fit(sub["log_demand_index"].to_numpy(), sub["ln_price"].to_numpy(), X=self._x(sub))
        return self


def fit_dml_models(obs: pd.DataFrame, cfg: dict[str, Any] | None = None, nuisance: str = "xgb"
                   ) -> dict[str, CausalElasticityEstimator]:
    models: dict[str, CausalElasticityEstimator] = {}
    for cls in (LinearDMLEstimator, NonParamDMLEstimator, CausalForestDMLEstimator):
        m = cls(cfg, nuisance)
        log.info(f"fitting {m.name} (nuisance={nuisance})")
        models[m.name] = m.fit(obs)
    return models


class PromoCausalForest:
    """CausalForestDML with a *discrete* promo treatment (CATE of the rate-fence discount)."""

    name = "PromoCausalForest"
    COLS = FEATURE_COLS + ["ln_price"]

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.est: Any = None

    def fit(self, df: pd.DataFrame) -> "PromoCausalForest":
        from econml.dml import CausalForestDML
        from src.utils.gpu_utils import make_classifier
        fc = self.cfg["models"]["forest"]
        self.est = CausalForestDML(model_y=make_regressor("xgb", self.cfg), model_t=make_classifier("xgb", self.cfg),
                                   discrete_treatment=True, n_estimators=fc["n_estimators"],
                                   min_samples_leaf=fc["min_samples_leaf"], max_samples=fc["max_samples"],
                                   cv=self.cfg["models"]["n_folds"], random_state=self.cfg["seed"], n_jobs=-1)
        sub = df.sample(n=min(len(df), fc["fit_subsample"]), random_state=self.cfg["seed"])
        self.est.fit(sub["log_demand_index"].to_numpy(), sub["promo_treated"].to_numpy(),
                     X=sub[self.COLS].to_numpy(dtype=np.float64))
        return self

    def predict(self, df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        X = df[self.COLS].to_numpy(dtype=np.float64)
        tau = np.asarray(self.est.effect(X)).ravel()
        lo, hi = self.est.effect_interval(X, alpha=alpha)
        return pd.DataFrame({"tau": tau, "lo": np.asarray(lo).ravel(), "hi": np.asarray(hi).ravel()})
