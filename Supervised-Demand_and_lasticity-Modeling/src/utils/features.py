"""Shared feature encoding. Context features x and price features p are kept separate
so every model can enforce dD/dp <= 0 on the price block only.

Price block columns (always derived from ONE price so they stay consistent):
    0: quoted_adr / 100          (increasing in p)
    1: price_ratio_vs_comp       (increasing in p)
    2: discount_from_rack        (decreasing in p)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATS = {
    "room_type": ["Standard", "Deluxe", "Suite"],
    "booking_channel": ["Direct", "OTA", "GDS"],
    "segment": ["Leisure", "Corporate", "Group"],
}
NUM_COLS = ["lead_time_days", "length_of_stay", "day_of_week", "occupancy_pct", "rooms_available",
            "booking_pace_7d", "comp_median_adr", "loyalty_tier"]
BIN_COLS = ["is_weekend", "is_local_event"]
PRICE_COLS = ["quoted_adr", "price_ratio_vs_comp", "discount_from_rack"]
ADR_SCALE = 100.0
EPS = 1e-6
# sign of dD/dfeature for [adr, ratio, discount]
PRICE_FEATURE_CONSTRAINTS = (-1, -1, +1)


class FeatureEncoder:
    def __init__(self):
        self.mean_: dict = {}
        self.std_: dict = {}
        self.ctx_names: list = []

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        for c in NUM_COLS:
            self.mean_[c] = float(df[c].mean())
            self.std_[c] = float(df[c].std() or 1.0)
        names = list(NUM_COLS) + list(BIN_COLS) + ["last_minute", "hi_loyalty"]
        for col, vals in CATS.items():
            names += [f"{col}={v}" for v in vals]
        self.ctx_names = names
        return self

    def idx(self, name: str) -> int:
        return self.ctx_names.index(name)

    @property
    def n_ctx(self) -> int:
        return len(self.ctx_names)

    def encode_context(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        out = np.zeros((n, self.n_ctx), dtype=np.float32)
        for c in NUM_COLS:
            out[:, self.idx(c)] = (df[c].to_numpy(dtype=float) - self.mean_[c]) / self.std_[c]
        for c in BIN_COLS:
            out[:, self.idx(c)] = df[c].to_numpy(dtype=float)
        out[:, self.idx("last_minute")] = (df["lead_time_days"].to_numpy() <= 3).astype(np.float32)
        out[:, self.idx("hi_loyalty")] = (df["loyalty_tier"].to_numpy() >= 2).astype(np.float32)
        for col, vals in CATS.items():
            arr = df[col].to_numpy()
            for v in vals:
                out[:, self.idx(f"{col}={v}")] = (arr == v).astype(np.float32)
        return out

    @staticmethod
    def price_block(price, comp, rack) -> np.ndarray:
        price = np.maximum(np.asarray(price, dtype=np.float64), EPS)
        comp = np.maximum(np.asarray(comp, dtype=np.float64), EPS)
        rack = np.maximum(np.asarray(rack, dtype=np.float64), EPS)
        return np.stack([price / ADR_SCALE, price / comp, 1.0 - price / rack], axis=1).astype(np.float32)

    def transform(self, df: pd.DataFrame):
        Xc = self.encode_context(df)
        Xp = self.price_block(df["quoted_adr"].to_numpy(), df["comp_median_adr"].to_numpy(),
                              df["rack_rate"].to_numpy())
        return Xc, Xp
