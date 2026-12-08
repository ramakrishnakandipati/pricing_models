"""Common demand-model interface and the sign-constrained log-log ridge baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear


class DemandModel:
    """All models predict expected demand from the feature frame built by FeatureBuilder."""

    name = "base"
    monotone = True

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray) -> "DemandModel":
        raise NotImplementedError

    def predict_features(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def demand_grid(self, features: pd.DataFrame, prices: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        """Demand for each context row at each of its candidate prices; prices is (n_contexts, k)."""
        prices = np.asarray(prices, float)
        n, k = prices.shape
        values = np.repeat(features.to_numpy(float), k, axis=0)
        columns = list(features.columns)
        flat = prices.reshape(-1)
        values[:, columns.index("offered_adr")] = flat
        values[:, columns.index("price_to_comp")] = flat / values[:, columns.index("competitor_adr")]
        out = np.concatenate(
            [self.predict_features(pd.DataFrame(values[i : i + chunk], columns=columns)) for i in range(0, len(flat), chunk)]
        )
        return out.reshape(n, k)


class LogLogRidge(DemandModel):
    """log(D + 0.5) = f(x) + b_channel*log(p) + b_room*log(p), every price coefficient constrained <= 0."""

    name = "loglog_glm"

    def __init__(self, params: dict):
        self.alpha = float(params.get("alpha", 1.0))

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        ratio = np.log(X["price_to_comp"].to_numpy())
        price_columns = [ratio * X[c].to_numpy() for c in self.price_dummies]
        context = (X[self.context_columns].to_numpy(float) - self.mean_) / self.scale_
        return np.column_stack(price_columns + [context, np.log(X["competitor_adr"].to_numpy()), np.ones(len(X))])

    def fit(self, X, y, X_val=None, y_val=None):
        self.price_dummies = [c for c in X.columns if c.startswith(("channel_", "room_"))]
        self.context_columns = [c for c in X.columns if c not in ("offered_adr", "price_to_comp", "competitor_adr")]
        raw = X[self.context_columns].to_numpy(float)
        self.mean_ = raw.mean(axis=0)
        self.scale_ = np.where(raw.std(axis=0) > 1e-9, raw.std(axis=0), 1.0)
        design = self._design(X)
        target = np.log(y + 0.5)
        n_features = design.shape[1]
        penalty = np.sqrt(self.alpha) * np.eye(n_features)
        penalty[-1, -1] = 0.0
        upper = np.full(n_features, np.inf)
        upper[: len(self.price_dummies)] = 0.0
        result = lsq_linear(
            np.vstack([design, penalty]),
            np.concatenate([target, np.zeros(n_features)]),
            bounds=(np.full(n_features, -np.inf), upper),
        )
        self.coef_ = result.x
        self.smear_ = float(np.mean(y + 0.5) / np.mean(np.exp(design @ self.coef_)))
        return self

    def predict_features(self, X):
        return np.clip(self.smear_ * np.exp(self._design(X) @ self.coef_) - 0.5, 0.0, None)
