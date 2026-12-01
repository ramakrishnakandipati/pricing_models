"""Common interface for all Stage 1 price-response models D(p, x)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.features import FeatureEncoder
from src.utils.metrics import clip_prob


class DemandModel:
    key = "base"
    display_name = "Base"
    constrained = True

    def __init__(self):
        self.encoder: FeatureEncoder | None = None
        self.meta: dict = {}

    # ---- to implement -------------------------------------------------
    def fit(self, train: pd.DataFrame, val: pd.DataFrame, encoder: FeatureEncoder) -> "DemandModel":
        raise NotImplementedError

    def _predict_raw(self, Xc: np.ndarray, Xp: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, directory) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, directory, encoder: FeatureEncoder) -> "DemandModel":
        raise NotImplementedError

    # ---- shared -------------------------------------------------------
    def predict_xy(self, Xc, Xp) -> np.ndarray:
        return clip_prob(self._predict_raw(Xc, Xp))

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        Xc, Xp = self.encoder.transform(df)
        return self.predict_xy(Xc, Xp)

    def predict_prices(self, Xc, price, comp, rack) -> np.ndarray:
        """Low-level: one price per context row (all arrays length n)."""
        return self.predict_xy(Xc, self.encoder.price_block(price, comp, rack))

    def predict_grid(self, ctx: pd.DataFrame, prices) -> np.ndarray:
        """ctx: n context rows. prices: (m,) shared grid or (n, m) per-row grid -> (n, m) demand."""
        Xc = self.encoder.encode_context(ctx)
        return self._grid_from_xc(Xc, ctx["comp_median_adr"].to_numpy(float),
                                  ctx["rack_rate"].to_numpy(float), prices)

    def _grid_from_xc(self, Xc, comp, rack, prices, fn=None) -> np.ndarray:
        n = len(Xc)
        prices = np.asarray(prices, dtype=np.float64)
        P = np.broadcast_to(prices, (n, prices.shape[-1])) if prices.ndim == 1 else prices
        m = P.shape[1]
        fn = fn or self.predict_prices
        out = np.empty((n, m))
        chunk = max(1, 400_000 // m)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            xc = np.repeat(Xc[s:e], m, axis=0)
            out[s:e] = fn(xc, P[s:e].reshape(-1), np.repeat(comp[s:e], m), np.repeat(rack[s:e], m)).reshape(e - s, m)
        return out

    def elasticity_xc(self, Xc, price, comp, rack, h: float = 0.03) -> np.ndarray:
        """Point elasticity eps = dlnD/dlnp via symmetric log-difference (price (n,))."""
        price = np.asarray(price, dtype=np.float64)
        up = self.predict_prices(Xc, price * (1 + h), comp, rack)
        dn = self.predict_prices(Xc, price * (1 - h), comp, rack)
        return (np.log(up) - np.log(dn)) / (np.log1p(h) - np.log1p(-h))

    def elasticity_df(self, ctx: pd.DataFrame, price) -> np.ndarray:
        Xc = self.encoder.encode_context(ctx)
        return self.elasticity_xc(Xc, np.asarray(price, float), ctx["comp_median_adr"].to_numpy(float),
                                  ctx["rack_rate"].to_numpy(float))
