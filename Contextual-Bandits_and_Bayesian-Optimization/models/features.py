"""Shared constants, config loader and context encoder (single source of truth)."""
from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "pricing_config.yaml"
OUT = ROOT / "outputs"

ROOM_TYPES = ["Standard", "Deluxe", "Suite", "Ancillary_Bundle"]
CHANNELS = ["Direct_Web", "Mobile_App", "OTA", "Corporate"]
LOYALTY = ["None", "Silver", "Gold", "Platinum"]
CONTEXT_COLUMNS = ["lead_time_days", "day_of_week", "length_of_stay", "remaining_inventory_pct",
                   "booking_channel", "loyalty_tier", "competitor_rate_index", "seasonality_index", "room_type"]


@functools.lru_cache(maxsize=1)
def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: str | os.PathLike | None = None) -> dict:
    return _load(str(path or CONFIG_PATH))


def tiers(cfg: dict | None = None) -> tuple[np.ndarray, list[str]]:
    cfg = cfg or load_config()
    return np.asarray(cfg["tiers"]["multipliers"], dtype=np.float64), list(cfg["tiers"]["labels"])


def feature_names() -> list[str]:
    return (["lead", "dow_sin", "dow_cos", "weekend", "los", "inventory", "comp_idx", "season"]
            + [f"ch_{c}" for c in CHANNELS] + [f"loy_{l}" for l in LOYALTY] + [f"room_{r}" for r in ROOM_TYPES]
            + ["corp_x_shortlead", "ota_x_longlead", "scarcity_x_season", "bias"])


def feature_dim() -> int:
    return len(feature_names())


def encode(ctx: pd.DataFrame | dict) -> np.ndarray:
    """Context -> (n, d) float32 matrix. Engineered interactions give the linear bandits
    access to the key heterogeneity (corporate/short-lead, OTA/long-lead, scarcity x season)."""
    df = pd.DataFrame([ctx]) if isinstance(ctx, dict) else ctx
    lead = df["lead_time_days"].to_numpy(float) / 90.0
    dow = df["day_of_week"].to_numpy(float)
    inv = df["remaining_inventory_pct"].to_numpy(float)
    season = df["seasonality_index"].to_numpy(float)
    cols = [lead, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), (dow >= 4).astype(float),
            (df["length_of_stay"].to_numpy(float) - 1) / 6.0, inv,
            df["competitor_rate_index"].to_numpy(float) - 1.0, season - 1.0]
    cols += [(df["booking_channel"] == c).to_numpy(float) for c in CHANNELS]
    cols += [(df["loyalty_tier"] == l).to_numpy(float) for l in LOYALTY]
    cols += [(df["room_type"] == r).to_numpy(float) for r in ROOM_TYPES]
    corp = (df["booking_channel"] == "Corporate").to_numpy(float)
    ota = (df["booking_channel"] == "OTA").to_numpy(float)
    cols += [corp * (1 - lead), ota * lead, (1 - inv) * (season - 1.0), np.ones(len(df))]
    return np.stack(cols, axis=1).astype(np.float32)


def base_rates(df: pd.DataFrame, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    return df["room_type"].map({r: cfg["rooms"][r]["base_rate"] for r in ROOM_TYPES}).to_numpy(float)


def room_bounds(df: pd.DataFrame, cfg: dict | None = None, floor_scale: float = 1.0,
                ceil_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    cfg = cfg or load_config()
    lo = df["room_type"].map({r: cfg["rooms"][r]["floor"] for r in ROOM_TYPES}).to_numpy(float) * floor_scale
    hi = df["room_type"].map({r: cfg["rooms"][r]["ceiling"] for r in ROOM_TYPES}).to_numpy(float) * ceil_scale
    return lo, hi
