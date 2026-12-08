"""Monotone-constrained XGBoost and LightGBM demand models (Poisson objective)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from scipy.special import xlogy

from src.data.pipeline import PRICE_FEATURES
from src.models.baselines import DemandModel
from src.utils.device import DeviceInfo, log_event


def _constraints(columns) -> list[int]:
    return [-1 if c in PRICE_FEATURES else 0 for c in columns]


class XGBoostDemand(DemandModel):
    name = "xgboost"

    def __init__(self, params: dict, device: DeviceInfo, seed: int = 42, monotone: bool = True):
        self.params = dict(params)
        self.device = device.xgboost_device
        self.seed = seed
        self.monotone = monotone
        if not monotone:
            self.name = "xgboost_unconstrained"

    def fit(self, X, y, X_val, y_val):
        extra = {"monotone_constraints": "(" + ",".join(map(str, _constraints(X.columns))) + ")"} if self.monotone else {}
        model = xgb.XGBRegressor(
            objective="count:poisson", tree_method="hist", device=self.device, random_state=self.seed, **self.params, **extra
        )
        model.fit(X, y, eval_set=[(X, y), (X_val, y_val)], verbose=False)
        history = model.evals_result()
        self.history = {"train": history["validation_0"]["poisson-nloglik"], "val": history["validation_1"]["poisson-nloglik"]}
        self.trained_on = self.device
        self.booster = model.get_booster()[: model.best_iteration + 1]
        # CPU inference: single-request latency is lower and the artifact loads on machines without CUDA.
        self.booster.set_param({"device": "cpu"})
        return self

    def predict_features(self, X):
        return self.booster.inplace_predict(X.to_numpy(np.float32)).astype(float)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """TreeSHAP contributions in log-demand space (last column is the bias)."""
        return self.booster.predict(xgb.DMatrix(X), pred_contribs=True)


def probe_lightgbm_gpu() -> tuple[str, str]:
    """Return ('gpu', reason) when a tiny monotone GPU fit works, otherwise ('cpu', reason)."""
    rng = np.random.default_rng(0)
    X = rng.random((400, 3))
    y = rng.poisson(3, 400)
    try:
        lgb.train(
            {"objective": "poisson", "device": "gpu", "monotone_constraints": [-1, 0, 0], "verbosity": -1, "min_data_in_leaf": 5},
            lgb.Dataset(X, label=y),
            num_boost_round=3,
        )
        return "gpu", "GPU probe fit succeeded"
    except Exception as exc:
        return "cpu", f"GPU probe failed: {str(exc).splitlines()[0][:160]}"


class LightGBMDemand(DemandModel):
    name = "lightgbm"

    def __init__(self, params: dict, device: DeviceInfo, try_gpu: bool = True, seed: int = 42):
        self.params = dict(params)
        self.seed = seed
        if device.cuda and try_gpu:
            self.device, self.device_reason = probe_lightgbm_gpu()
        else:
            self.device, self.device_reason = "cpu", "GPU disabled or unavailable"
        log_event(f"LightGBM device: {self.device} ({self.device_reason})")

    def fit(self, X, y, X_val, y_val):
        params = dict(self.params)
        rounds = params.pop("n_estimators")
        patience = params.pop("early_stopping_rounds")
        params.update(
            objective="poisson", metric="poisson", device=self.device, seed=self.seed, verbosity=-1, bagging_freq=1,
            monotone_constraints=_constraints(X.columns), monotone_constraints_method="basic",
        )
        history: dict = {}
        train_set = lgb.Dataset(X, label=y)
        booster = lgb.train(
            params, train_set, num_boost_round=rounds,
            valid_sets=[train_set, lgb.Dataset(X_val, label=y_val, reference=train_set)], valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(patience, verbose=False), lgb.record_evaluation(history)],
        )
        # LightGBM reports mu - y*log(mu); adding y*log(y) - y gives half-deviance, comparable across splits.
        self.history = {
            name: (np.asarray(history[name]["poisson"]) + np.mean(xlogy(target, target) - target)).tolist()
            for name, target in (("train", y), ("val", y_val))
        }
        self.trained_on = self.device
        self.booster = lgb.Booster(model_str=booster.model_to_string(num_iteration=booster.best_iteration))
        return self

    def predict_features(self, X):
        return np.asarray(self.booster.predict(X.to_numpy(float), num_threads=1 if len(X) < 5000 else 0), float)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X.to_numpy(float), pred_contrib=True)
