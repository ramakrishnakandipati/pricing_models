"""Point-in-time feature engineering and chronological splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.generator import season_index

SERIES_KEYS = ["property_id", "room_type", "channel"]
PRICE_FEATURES = ["offered_adr", "price_to_comp"]          # both increase with price: constrained to -1
LEAD_BUCKETS = [(-1, 7, "0-7d"), (7, 30, "8-30d"), (30, 90, "31-90d"), (90, 10_000, "91d+")]


def lead_bucket(lead_time) -> np.ndarray:
    lead = np.asarray(lead_time)
    return np.select([(lead > lo) & (lead <= hi) for lo, hi, _ in LEAD_BUCKETS], [b[2] for b in LEAD_BUCKETS], "91d+")


def chronological_split(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split on stay date so no date appears in two splits."""
    dates = np.sort(df["stay_date"].unique())
    train_end = dates[int(len(dates) * cfg["data"]["train_frac"])]
    val_end = dates[int(len(dates) * (cfg["data"]["train_frac"] + cfg["data"]["val_frac"]))]
    train = df[df["stay_date"] < train_end]
    val = df[(df["stay_date"] >= train_end) & (df["stay_date"] < val_end)]
    test = df[df["stay_date"] >= val_end]
    return tuple(part.reset_index(drop=True) for part in (train, val, test))


class FeatureBuilder:
    """Turns raw contexts into model features. Only information known at the booking snapshot is used."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.properties = list(cfg["properties"])
        self.room_types = list(cfg["room_types"])
        self.channels = list(cfg["channels"])
        self.history: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.fallback_demand = 0.0
        self.price_support = (0.7, 1.35)

    @property
    def context_features(self) -> list[str]:
        numeric = [
            "lead_time", "dow", "is_weekend", "doy_sin", "doy_cos", "season_index", "event_intensity",
            "competitor_adr", "remaining_inventory", "capacity", "trailing_demand",
        ]
        # Commission and servicing cost are deliberately absent: guests do not see them, so they must not move demand.
        dummies = [f"property_{p}" for p in self.properties]
        dummies += [f"room_{r}" for r in self.room_types]
        dummies += [f"channel_{c}" for c in self.channels]
        return numeric + dummies

    @property
    def feature_names(self) -> list[str]:
        return PRICE_FEATURES + self.context_features

    def fit(self, history: pd.DataFrame, train: pd.DataFrame) -> "FeatureBuilder":
        """`history` is the full observed log (used only through strictly-past lookups); `train` sets statistics."""
        daily = history.groupby(SERIES_KEYS + ["stay_date"], sort=True)["demand"].agg(["sum", "count"]).reset_index()
        for key, group in daily.groupby(SERIES_KEYS, sort=False):
            days = group["stay_date"].to_numpy().astype("datetime64[D]")
            self.history[tuple(key)] = (
                days,
                np.concatenate([[0.0], np.cumsum(group["sum"].to_numpy(float))]),
                np.concatenate([[0.0], np.cumsum(group["count"].to_numpy(float))]),
            )
        self.fallback_demand = float(train["demand"].mean())
        ratio = train["offered_adr"] / train["competitor_adr"]
        self.price_support = (float(ratio.quantile(0.005)), float(ratio.quantile(0.995)))
        return self

    def _trailing_demand(self, df: pd.DataFrame) -> np.ndarray:
        """Mean demand of the same series over stay dates strictly before the booking snapshot."""
        out = np.full(len(df), self.fallback_demand)
        window = np.timedelta64(self.cfg["data"]["trailing_window_days"], "D")
        snapshot = (pd.to_datetime(df["stay_date"]) - pd.to_timedelta(df["lead_time"], unit="D")).to_numpy().astype("datetime64[D]")
        positions = df.reset_index(drop=True).groupby(SERIES_KEYS, sort=False).indices
        for key, idx in positions.items():
            if tuple(key) not in self.history:
                continue
            days, total, count = self.history[tuple(key)]
            # A snapshot beyond the observed history (serving) uses the latest available window.
            end_date = np.minimum(snapshot[idx], days[-1] + np.timedelta64(1, "D"))
            end = np.searchsorted(days, end_date, side="left")
            start = np.searchsorted(days, end_date - window, side="left")
            n = count[end] - count[start]
            out[idx] = np.where(n > 0, (total[end] - total[start]) / np.maximum(n, 1), self.fallback_demand)
        return out

    def complete(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill derivable columns so serving requests and training rows share one schema."""
        df = df.copy().reset_index(drop=True)
        df["stay_date"] = pd.to_datetime(df["stay_date"])
        defaults = {
            "capacity": df["room_type"].map({k: v["capacity"] for k, v in self.cfg["room_types"].items()}),
            "commission_rate": df["channel"].map({k: v["commission"] for k, v in self.cfg["channels"].items()}),
            "marginal_cost": df["room_type"].map({k: v["marginal_cost"] for k, v in self.cfg["room_types"].items()})
            * df["property_id"].map({k: v["cost_factor"] for k, v in self.cfg["properties"].items()}),
        }
        for column, value in defaults.items():
            df[column] = value if column not in df else df[column].fillna(value)
        if "remaining_inventory" not in df:
            df["remaining_inventory"] = df["capacity"]
        df["remaining_inventory"] = df["remaining_inventory"].fillna(df["capacity"])
        if "event_intensity" not in df:
            df["event_intensity"] = 0.0
        if "offered_adr" not in df:
            df["offered_adr"] = df["competitor_adr"]
        df["offered_adr"] = df["offered_adr"].fillna(df["competitor_adr"])
        if "trailing_demand" not in df:
            df["trailing_demand"] = self._trailing_demand(df)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        needed = {"trailing_demand", "capacity", "commission_rate", "remaining_inventory"}
        if not needed.issubset(df.columns):
            df = self.complete(df)
        dates = pd.DatetimeIndex(pd.to_datetime(df["stay_date"]))
        out = {
            "offered_adr": df["offered_adr"].to_numpy(float),
            "price_to_comp": df["offered_adr"].to_numpy(float) / df["competitor_adr"].to_numpy(float),
            "lead_time": df["lead_time"].to_numpy(float),
            "dow": dates.dayofweek.to_numpy(float),
            "is_weekend": np.isin(dates.dayofweek, [4, 5]).astype(float),
            "doy_sin": np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25),
            "doy_cos": np.cos(2 * np.pi * dates.dayofyear.to_numpy() / 365.25),
            "season_index": season_index(df["property_id"].to_numpy(), dates, self.cfg),
        }
        for column in ["event_intensity", "competitor_adr", "remaining_inventory", "capacity", "trailing_demand"]:
            out[column] = df[column].to_numpy(float)
        for prefix, column, values in (("property", "property_id", self.properties), ("room", "room_type", self.room_types), ("channel", "channel", self.channels)):
            raw = df[column].to_numpy()
            for value in values:
                out[f"{prefix}_{value}"] = (raw == value).astype(float)
        return pd.DataFrame(out)[self.feature_names]
