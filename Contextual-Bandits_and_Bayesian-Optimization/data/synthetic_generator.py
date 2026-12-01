"""Hospitality booking simulator with a hidden structural demand + cancellation oracle.

Historical logs only contain prices inside a *narrow* band per room type (e.g. Standard $180-195),
so models trained on them cannot extrapolate to the full guardrail range explored online.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.features import CHANNELS, LOYALTY, OUT, ROOM_TYPES, base_rates, load_config, tiers  # noqa: E402
from models.reward_engine import displacement_cost, net_margin, variable_cost  # noqa: E402

_LOY = {"None": 0, "Silver": 1, "Gold": 2, "Platinum": 3}


def sample_contexts(n: int, rng: np.random.Generator, room_probs=(0.45, 0.25, 0.15, 0.15)) -> pd.DataFrame:
    channel = rng.choice(CHANNELS, n, p=[0.28, 0.22, 0.32, 0.18])
    lead = np.where(channel == "Corporate", rng.gamma(2.0, 4.0, n), rng.gamma(2.2, 14.0, n))
    lead = np.clip(np.round(lead), 0, 90)
    dow = rng.integers(0, 7, n)
    season = np.clip(1.0 + 0.18 * np.sin(rng.uniform(0, 2 * np.pi, n)) + rng.normal(0, 0.05, n), 0.7, 1.4)
    return pd.DataFrame({
        "lead_time_days": lead.astype(int), "day_of_week": dow,
        "length_of_stay": np.clip(rng.poisson(1.8, n) + 1, 1, 7),
        "remaining_inventory_pct": np.clip(rng.beta(2.2, 2.0, n), 0.05, 1.0),
        "booking_channel": channel, "loyalty_tier": rng.choice(LOYALTY, n, p=[0.5, 0.25, 0.17, 0.08]),
        "competitor_rate_index": np.clip(rng.normal(1.0, 0.07, n), 0.8, 1.25),
        "seasonality_index": season, "room_type": rng.choice(ROOM_TYPES, n, p=room_probs)})


class HospitalityOracle:
    """Ground truth P(book | x, p) and P(cancel | x, p). Hidden from every agent."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.mult, self.labels = tiers(self.cfg)

    # -- structural pieces -------------------------------------------------------------------
    def _parts(self, df: pd.DataFrame):
        lead = df["lead_time_days"].to_numpy(float) / 90.0
        ch = df["booking_channel"]
        ota, corp = (ch == "OTA").to_numpy(float), (ch == "Corporate").to_numpy(float)
        app = (ch == "Mobile_App").to_numpy(float)
        loy = df["loyalty_tier"].map(_LOY).to_numpy(float) / 3.0
        inv, season = df["remaining_inventory_pct"].to_numpy(float), df["seasonality_index"].to_numpy(float)
        weekend = (df["day_of_week"].to_numpy() >= 4).astype(float)
        room = df["room_type"]
        suite, anc = (room == "Suite").to_numpy(float), (room == "Ancillary_Bundle").to_numpy(float)
        # heterogeneous elasticity: corporate & short lead inelastic, OTA & long-lead leisure elastic
        e = (1.9 + 1.5 * ota * (0.4 + lead) + 0.5 * app + 0.6 * lead * (1 - corp) - 0.9 * corp * (1 - lead)
             - 0.5 * loy + 0.3 * weekend - 0.3 * suite + 0.5 * anc)
        e = np.clip(e * 1.6, 0.9, 9.0)          # steeper price response -> larger revenue gap between tiers
        a = (0.35 + 1.4 * (season - 1.0) + 0.7 * (1.0 - inv) + 0.45 * corp * (1 - lead) - 0.35 * lead
             + 0.25 * loy + 0.2 * weekend - 0.25 * suite + 0.4 * anc)
        a = 0.35 + 2.0 * (a - 0.35)
        return e, a, lead, ota, corp, loy

    def _u(self, df, price):
        pref = base_rates(df, self.cfg) * df["competitor_rate_index"].to_numpy(float)
        return np.log(np.asarray(price, float) / pref)

    def book_prob(self, df: pd.DataFrame, price) -> np.ndarray:
        e, a, *_ = self._parts(df)
        u = self._u(df, price)
        logit = a - e * u - 6.0 * np.maximum(u, 0.0) ** 2        # convex "sticker shock" above reference
        return 1.0 / (1.0 + np.exp(-logit))

    def cancel_prob(self, df: pd.DataFrame, price) -> np.ndarray:
        _, _, lead, ota, corp, loy = self._parts(df)
        u = self._u(df, price)
        z = -2.0 + 1.7 * lead + 0.9 * ota - 0.7 * corp - 0.4 * loy + 1.6 * u
        return 1.0 / (1.0 + np.exp(-z))

    def expected_margin(self, df: pd.DataFrame, price) -> np.ndarray:
        """E[R | x, p] with the TRUE cancellation probability."""
        p = np.asarray(price, float)
        pb = self.book_prob(df, p)
        c = self.cancel_prob(df, p)
        unit = p * (1 - c) - variable_cost(df["room_type"], self.cfg) - displacement_cost(
            df["remaining_inventory_pct"], df["room_type"], self.cfg)
        return pb * unit

    def segment_curve(self, df: pd.DataFrame, grid) -> np.ndarray:
        """True latent revenue curve: mean E[R] per session at each absolute rate, over a context sample."""
        return np.array([self.expected_margin(df, np.full(len(df), p)).mean() for p in np.asarray(grid, float)])

    def tier_prices(self, df: pd.DataFrame) -> np.ndarray:
        return base_rates(df, self.cfg)[:, None] * (1.0 + self.mult[None, :])

    def margins_over_tiers(self, df: pd.DataFrame, clip: bool = True) -> np.ndarray:
        prices = self.tier_prices(df)
        if clip:
            from models.features import room_bounds
            lo, hi = room_bounds(df, self.cfg)
            prices = np.clip(prices, lo[:, None], hi[:, None])
        return np.stack([self.expected_margin(df, prices[:, k]) for k in range(prices.shape[1])], axis=1)

    def best_tier(self, df: pd.DataFrame) -> np.ndarray:
        return self.margins_over_tiers(df).argmax(axis=1)

    def sample_outcome(self, df: pd.DataFrame, price, rng: np.random.Generator):
        booked = (rng.random(len(df)) < self.book_prob(df, price)).astype(int)
        cancelled = ((rng.random(len(df)) < self.cancel_prob(df, price)) & (booked == 1)).astype(int)
        return booked, cancelled


def generate_history(n: int, seed: int = 7, cfg: dict | None = None) -> pd.DataFrame:
    """Logged data with NARROW price variation (uniform inside each room's historical band)."""
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    df = sample_contexts(n, rng)
    lo = df["room_type"].map({r: cfg["rooms"][r]["hist_band"][0] for r in ROOM_TYPES}).to_numpy(float)
    hi = df["room_type"].map({r: cfg["rooms"][r]["hist_band"][1] for r in ROOM_TYPES}).to_numpy(float)
    price = rng.uniform(lo, hi)
    oracle = HospitalityOracle(cfg)
    booked, cancelled = oracle.sample_outcome(df, price, rng)
    df["price"], df["booked"], df["cancelled"] = price, booked, cancelled
    df["net_margin"] = net_margin(price, booked, cancelled, df["remaining_inventory_pct"], df["room_type"], cfg)
    return df


def generate_online_stream(n: int, seed: int = 11) -> pd.DataFrame:
    return sample_contexts(n, np.random.default_rng(seed))


def main() -> None:  # python data/synthetic_generator.py
    cfg = load_config()
    out = OUT / "data"
    out.mkdir(parents=True, exist_ok=True)
    hist = generate_history(cfg["simulation"]["n_history"], cfg["seed"], cfg)
    hist.to_csv(out / "historical_bookings.csv", index=False)
    print(hist.groupby("room_type")[["price", "booked", "net_margin"]].agg(["mean", "min", "max"]).round(2))


if __name__ == "__main__":
    main()
