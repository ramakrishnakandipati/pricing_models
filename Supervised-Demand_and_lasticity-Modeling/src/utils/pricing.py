"""Context construction & defaults shared by the API, UI fallback and optimizers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.features import CATS

CONTEXT_DEFAULTS = {
    "room_type": "Standard", "booking_channel": "Direct", "segment": "Leisure",
    "lead_time_days": 14, "length_of_stay": 2, "day_of_week": 2, "is_local_event": 0,
    "occupancy_pct": 0.70, "loyalty_tier": 0,
}


def commission_for(channel: str, cfg: dict) -> float:
    return float(cfg["channels"][channel]["commission"])


def build_context(payload: dict, cfg: dict) -> pd.DataFrame:
    """Builds a single-row context frame from a (partial) payload, filling derived fields."""
    p = {**CONTEXT_DEFAULTS, **{k: v for k, v in payload.items() if v is not None}}
    room = cfg["rooms"][p["room_type"]]
    dow = int(p["day_of_week"])
    wk = int(p["is_weekend"]) if "is_weekend" in p and p["is_weekend"] is not None else int(dow in (4, 5))
    event = int(p["is_local_event"])
    occ = float(p["occupancy_pct"])
    comp = p.get("comp_median_adr")
    if comp is None:
        comp = cfg["data"]["base_adr"] * room["adr_mult"] * (1 + 0.12 * wk + 0.18 * event)
    rack = p.get("rack_rate") or room["rack_rate"] * (1 + 0.10 * wk)
    rooms_avail = p.get("rooms_available")
    if rooms_avail is None:
        rooms_avail = max(1, round(cfg["data"]["total_rooms"] * (1 - occ)))
    pace = p.get("booking_pace_7d")
    if pace is None:
        pace = float(np.clip(round(40 * (occ + 0.3)), 1, 400))
    row = {
        "room_type": p["room_type"], "booking_channel": p["booking_channel"], "segment": p["segment"],
        "lead_time_days": int(p["lead_time_days"]), "length_of_stay": int(p["length_of_stay"]),
        "day_of_week": dow, "is_weekend": wk, "is_local_event": event, "occupancy_pct": occ,
        "rooms_available": int(rooms_avail), "booking_pace_7d": float(pace),
        "comp_median_adr": float(comp), "loyalty_tier": int(p["loyalty_tier"]), "rack_rate": float(rack),
    }
    return pd.DataFrame([row])


def historical_price(ctx: pd.DataFrame) -> np.ndarray:
    """What a human revenue manager would have quoted (raises rates with occupancy/events)."""
    occ = ctx["occupancy_pct"].to_numpy(float)
    ev = ctx["is_local_event"].to_numpy(float)
    wk = ctx["is_weekend"].to_numpy(float)
    chan = ctx["booking_channel"].to_numpy()
    adj = np.where(chan == "OTA", 0.03, np.where(chan == "Direct", -0.02, 0.0))
    lnr = 0.60 * (occ - 0.6) + 0.10 * ev + 0.04 * wk + adj
    return np.round(ctx["comp_median_adr"].to_numpy(float) * np.exp(lnr))


def default_bounds(ctx: pd.DataFrame, cfg: dict):
    o = cfg["optimization"]
    comp = ctx["comp_median_adr"].to_numpy(float)
    return np.floor(comp * o["guardrail_min_ratio"]), np.ceil(comp * o["guardrail_max_ratio"])


def validate_choice(name: str, value: str) -> bool:
    return value in CATS[name]
