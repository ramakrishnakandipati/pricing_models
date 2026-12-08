"""Cross-fitted Double Machine Learning elasticity (partially linear model with heterogeneous effects).

    Y = log(D + 0.5),  T = log(price)
    Y - E[Y|X] = theta(x) * (T - E[T|X]) + noise,     theta(x) = phi(x)' coef

DML removes bias from confounders contained in X. It cannot remove the hidden demand shock that the
synthetic logging policy also reacts to; that residual bias is reported by the elasticity evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data.generator import season_index
from src.data.pipeline import PRICE_FEATURES, lead_bucket


def naive_ols_elasticity(df: pd.DataFrame, by: list[str] | None = None):
    """Slope of log(D+0.5) on log(p) with no controls, pooled or per segment."""
    def slope(frame):
        return float(np.polyfit(np.log(frame["offered_adr"]), np.log(frame["demand"] + 0.5), 1)[0])

    if by is None:
        return slope(df)
    return {tuple(key): slope(group) for key, group in df.groupby(by, sort=True)}


class DMLElasticity:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.channels = list(cfg["channels"])
        self.rooms = list(cfg["room_types"])

    def _phi(self, df: pd.DataFrame) -> np.ndarray:
        """Effect modifiers: channel x lead bucket cells, room type, event and season."""
        buckets = lead_bucket(df["lead_time"])
        channel = df["channel"].to_numpy()
        room = df["room_type"].to_numpy()
        columns = [((channel == c) & (buckets == b)).astype(float) for c in self.channels for b in ("0-7d", "8-30d", "31-90d", "91d+")]
        columns += [(room == r).astype(float) for r in self.rooms[1:]]
        columns.append(df["event_intensity"].to_numpy(float))
        columns.append(season_index(df["property_id"].to_numpy(), df["stay_date"], self.cfg) - 1.0)
        return np.column_stack(columns)

    def fit(self, features, df: pd.DataFrame) -> "DMLElasticity":
        df = df.sort_values("stay_date", kind="stable").reset_index(drop=True)
        X = features.transform(df).drop(columns=PRICE_FEATURES).to_numpy(float)
        y = np.log(df["demand"].to_numpy(float) + 0.5)
        t = np.log(df["offered_adr"].to_numpy(float))
        res_y, res_t = np.empty_like(y), np.empty_like(t)
        # Contiguous time blocks as folds, so near-duplicate neighbouring days do not leak across folds.
        folds = np.array_split(np.arange(len(df)), self.cfg["evaluation"]["dml_folds"])
        for held in folds:
            train = np.setdiff1d(np.arange(len(df)), held, assume_unique=True)
            for target, residual in ((y, res_y), (t, res_t)):
                nuisance = HistGradientBoostingRegressor(
                    max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60, random_state=self.cfg["seed"]
                )
                nuisance.fit(X[train], target[train])
                residual[held] = target[held] - nuisance.predict(X[held])
        phi = self._phi(df)
        design = phi * res_t[:, None]
        gram = design.T @ design + 1e-4 * np.eye(design.shape[1])
        self.coef_ = np.linalg.solve(gram, design.T @ res_y)
        self.average_elasticity_ = float(res_t @ res_y / (res_t @ res_t))
        self.residuals_ = pd.DataFrame({
            "channel": df["channel"], "lead_bucket": lead_bucket(df["lead_time"]), "res_y": res_y, "res_t": res_t,
        })
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._phi(df) @ self.coef_

    def segment_bootstrap(self, samples: int, seed: int) -> dict:
        """95% bootstrap CI of the debiased slope per channel x lead bucket (nuisances held fixed)."""
        rng = np.random.default_rng(seed)
        out = {}
        for key, group in self.residuals_.groupby(["channel", "lead_bucket"], sort=True):
            ry, rt = group["res_y"].to_numpy(), group["res_t"].to_numpy()
            idx = rng.integers(0, len(group), size=(samples, len(group)))
            draws = (rt[idx] * ry[idx]).sum(axis=1) / (rt[idx] ** 2).sum(axis=1)
            out[tuple(key)] = {
                "estimate": float(rt @ ry / (rt @ rt)),
                "ci_low": float(np.quantile(draws, 0.025)),
                "ci_high": float(np.quantile(draws, 0.975)),
                "n": int(len(group)),
            }
        return out
