"""Net contribution margin:  R = p*y*(1-c) - C_var*y - C_disp(inv)*y.

NOTE (deliberate deviation from the brief's formula): the displacement cost is charged when the
room is actually sold (y=1). Charged unconditionally it would be independent of the price and could
never influence which arm wins.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import ROOM_TYPES, load_config


def displacement_cost(inv_pct, room_type, cfg: dict | None = None):
    """Convex opportunity cost of selling a unit that is likely to sell later at a higher rate."""
    cfg = cfg or load_config()
    scale = np.vectorize(lambda r: cfg["rooms"][r]["disp_scale"])(np.asarray(room_type))
    scarcity = 1.0 - np.asarray(inv_pct, dtype=float)
    return scale * scarcity ** 2


def variable_cost(room_type, cfg: dict | None = None):
    cfg = cfg or load_config()
    return np.vectorize(lambda r: cfg["rooms"][r]["c_var"])(np.asarray(room_type))


def net_margin(price, booked, cancel, inv_pct, room_type, cfg: dict | None = None):
    """Vectorised net margin. `cancel` is P(cancel) (expected, c_hat) or a 0/1 realised indicator."""
    price, booked, cancel = (np.asarray(a, dtype=float) for a in (price, booked, cancel))
    cvar = variable_cost(room_type, cfg)
    cdisp = displacement_cost(inv_pct, room_type, cfg)
    return price * booked * (1.0 - cancel) - cvar * booked - cdisp * booked


def reward_scale(room_type, cfg: dict | None = None):
    """Rack rate used to normalise rewards so one alpha/v works across room types."""
    cfg = cfg or load_config()
    return np.vectorize(lambda r: cfg["rooms"][r]["base_rate"])(np.asarray(room_type))


class CancelRiskModel:
    """Online logistic regression for c_hat (the agent never sees the oracle's cancel model)."""

    def __init__(self, lr: float = 0.05, l2: float = 1e-3):
        self.w = np.zeros(7)
        self.lr, self.l2, self.n = lr, l2, 0
        self.w[0] = -1.0  # prior: ~27% cancellation

    @staticmethod
    def _phi(df: pd.DataFrame, price) -> np.ndarray:
        from .features import base_rates
        u = np.log(np.asarray(price, float) / base_rates(df))
        return np.stack([np.ones(len(df)), df["lead_time_days"].to_numpy(float) / 90.0,
                         (df["booking_channel"] == "OTA").to_numpy(float),
                         (df["booking_channel"] == "Corporate").to_numpy(float),
                         df["loyalty_tier"].map({"None": 0, "Silver": 1, "Gold": 2, "Platinum": 3}).to_numpy(float) / 3.0,
                         u * 5.0, df["length_of_stay"].to_numpy(float) / 7.0], axis=1)

    def predict(self, df: pd.DataFrame, price) -> np.ndarray:
        z = self._phi(df, price) @ self.w
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def update(self, df: pd.DataFrame, price, cancelled) -> None:
        """One SGD step on a mini-batch of *booked* sessions with observed cancellation outcomes."""
        if len(df) == 0:
            return
        X = self._phi(df, price)
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ self.w, -30, 30)))
        grad = X.T @ (p - np.asarray(cancelled, float)) / len(df) + self.l2 * self.w
        self.n += len(df)
        self.w -= self.lr * grad / np.sqrt(1.0 + self.n / 500.0)
