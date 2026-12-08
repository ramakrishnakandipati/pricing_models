"""Synthetic hospitality data with a known structural demand curve.

True expected booking requests:   D(p, x) = A(x) * exp(-beta(x) * (p / comp - 1))
True point elasticity:            e(p, x) = -beta(x) * p / comp

Historical prices respond to season, events, occupancy and channel (observed confounders), to a small
hidden demand shock (unobserved confounder) and, for a share of rows, are randomised price tests.
Calendar quantities (season) are deterministic functions of property and date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src import load_config

CONTEXT_COLUMNS = ["property_id", "room_type", "channel", "stay_date", "lead_time", "event_intensity", "competitor_adr"]


def season_index(property_ids, stay_dates, cfg: dict) -> np.ndarray:
    phases = pd.Series(property_ids).map({k: v["season_phase"] for k, v in cfg["properties"].items()}).to_numpy(float)
    doy = pd.DatetimeIndex(pd.to_datetime(stay_dates)).dayofyear.to_numpy(float)
    return 1.0 + 0.25 * np.sin(2 * np.pi * (doy - phases) / 365.25)


def reference_rate(property_ids, room_types, cfg: dict) -> np.ndarray:
    base = pd.Series(property_ids).map({k: v["base_rate"] for k, v in cfg["properties"].items()}).to_numpy(float)
    mult = pd.Series(room_types).map({k: v["rate_mult"] for k, v in cfg["room_types"].items()}).to_numpy(float)
    return base * mult


def _as_frame(x) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x
    return pd.DataFrame([x])


def _structural_terms(x: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (A, beta): demand at price == competitor ADR, and the price sensitivity."""
    prop, room, chan = x["property_id"], x["room_type"], x["channel"]
    dates = pd.DatetimeIndex(pd.to_datetime(x["stay_date"]))
    lead = x["lead_time"].to_numpy(float)
    event = x["event_intensity"].to_numpy(float)
    comp = x["competitor_adr"].to_numpy(float)
    season = season_index(prop, dates, cfg)
    weekend = np.isin(dates.dayofweek, [4, 5])
    corporate = (chan == "Corporate").to_numpy()
    dow_factor = np.where(corporate, np.where(weekend, 0.65, 1.12), np.where(weekend, 1.22, 0.94))

    base = chan.map({k: v["base_demand"] for k, v in cfg["channels"].items()}).to_numpy(float)
    room_f = room.map({k: v["demand_factor"] for k, v in cfg["room_types"].items()}).to_numpy(float)
    prop_f = prop.map({k: v["demand_factor"] for k, v in cfg["properties"].items()}).to_numpy(float)
    market = (comp / reference_rate(prop, room, cfg)) ** 0.3
    amplitude = base * room_f * prop_f * season**1.5 * dow_factor * (1 + 0.5 * event) * (0.6 + 0.8 * np.exp(-lead / 60)) * market

    sens = chan.map({k: v["sensitivity"] for k, v in cfg["channels"].items()}).to_numpy(float)
    room_s = room.map({k: v["sensitivity_mult"] for k, v in cfg["room_types"].items()}).to_numpy(float)
    beta = sens * room_s * (0.75 + 0.5 * np.minimum(lead, 120) / 120) * (1 - 0.25 * event) * season**-0.5
    return amplitude, beta


def _broadcast(price, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    price = np.asarray(price, float)
    if price.ndim == 2:
        values = values[:, None]
    return price, values


def true_demand_oracle(p, x, cfg: dict | None = None) -> np.ndarray:
    """Expected unconstrained demand. p is scalar, (n,) or (n, k); x is a dict or DataFrame of n contexts."""
    cfg = cfg or load_config()
    frame = _as_frame(x)
    amplitude, beta = _structural_terms(frame, cfg)
    price, amplitude = _broadcast(p, amplitude)
    _, beta = _broadcast(p, beta)
    _, comp = _broadcast(p, frame["competitor_adr"].to_numpy(float))
    return amplitude * np.exp(-beta * (price / comp - 1.0))


def true_elasticity_oracle(p, x, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    frame = _as_frame(x)
    _, beta = _structural_terms(frame, cfg)
    price, beta = _broadcast(p, beta)
    _, comp = _broadcast(p, frame["competitor_adr"].to_numpy(float))
    return -beta * price / comp


def generate_dataset(cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    d = cfg["data"]
    dates = pd.date_range(d["start_date"], periods=d["n_days"], freq="D")
    index = pd.MultiIndex.from_product(
        [list(cfg["properties"]), list(cfg["room_types"]), list(cfg["channels"]), dates, range(d["snapshots_per_series_day"])],
        names=["property_id", "room_type", "channel", "stay_date", "snapshot"],
    )
    df = index.to_frame(index=False).drop(columns="snapshot")
    n = len(df)

    # Lead times skew short, as in real booking curves.
    df["lead_time"] = np.floor(rng.beta(1.1, 2.4, n) * (d["max_lead_time"] + 1)).astype(int)
    events = pd.MultiIndex.from_product([list(cfg["properties"]), dates], names=["property_id", "stay_date"]).to_frame(index=False)
    events["event_intensity"] = np.where(rng.random(len(events)) < 0.07, rng.uniform(0.3, 1.0, len(events)).round(2), 0.0)
    df = df.merge(events, on=["property_id", "stay_date"], how="left")

    season = season_index(df["property_id"], df["stay_date"], cfg)
    event = df["event_intensity"].to_numpy()
    lead = df["lead_time"].to_numpy(float)
    ref = reference_rate(df["property_id"], df["room_type"], cfg)
    df["competitor_adr"] = (ref * (1 + 0.45 * (season - 1)) * (1 + 0.15 * event) * np.exp(rng.normal(0, 0.08, n))).round(2)

    capacity = df["room_type"].map({k: v["capacity"] for k, v in cfg["room_types"].items()}).to_numpy(float)
    free = np.clip(0.2 + 0.75 * lead / d["max_lead_time"] + rng.normal(0, 0.12, n) - 0.3 * (season - 1) - 0.2 * event, 0.08, 1.0)
    df["capacity"] = capacity.astype(int)
    df["remaining_inventory"] = np.maximum(1, np.round(capacity * free)).astype(int)
    df["commission_rate"] = df["channel"].map({k: v["commission"] for k, v in cfg["channels"].items()})
    cost = df["room_type"].map({k: v["marginal_cost"] for k, v in cfg["room_types"].items()})
    df["marginal_cost"] = (cost * df["property_id"].map({k: v["cost_factor"] for k, v in cfg["properties"].items()})).round(2)

    # Logging (historical) pricing policy, expressed on u = price / competitor ADR.
    shock = rng.normal(0, d["hidden_shock_sd"], n)
    offset = df["channel"].map({k: v["price_offset"] for k, v in cfg["channels"].items()}).to_numpy(float)
    log_mean = (
        0.02 + 0.30 * (season - 1) + 0.08 * event + 0.10 * ((1 - free) - 0.5) + offset
        - 0.0004 * (lead - 45) + d["hidden_shock_price_loading"] * shock
    )
    sd = d["rule_price_noise_sd"]
    lo, hi = d["randomized_ratio_range"]
    share = d["randomized_price_share"]
    randomized = rng.random(n) < share
    u = np.where(randomized, rng.uniform(lo, hi, n), np.exp(log_mean + rng.normal(0, sd, n)))
    df["is_price_test"] = randomized
    df["offered_adr"] = (u * df["competitor_adr"]).round(2)
    u = (df["offered_adr"] / df["competitor_adr"]).to_numpy()
    lognormal_pdf = norm.pdf((np.log(u) - log_mean) / sd) / (sd * u)
    uniform_pdf = np.where((u >= lo) & (u <= hi), 1.0 / (hi - lo), 0.0)
    df["price_density"] = share * uniform_pdf + (1 - share) * lognormal_pdf

    expected = true_demand_oracle(df["offered_adr"].to_numpy(), df, cfg)
    realized_mean = expected * np.exp(shock - 0.5 * d["hidden_shock_sd"] ** 2)
    df["demand"] = rng.poisson(realized_mean).astype(int)
    df["rooms_sold"] = np.minimum(df["demand"], df["remaining_inventory"])
    df["snapshot_date"] = df["stay_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    return df.sort_values(["stay_date", "property_id", "room_type", "channel", "lead_time"], kind="stable").reset_index(drop=True)
