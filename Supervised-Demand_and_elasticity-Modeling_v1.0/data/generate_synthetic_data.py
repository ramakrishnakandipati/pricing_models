"""Synthetic hospitality quote/booking simulator with price-demand confounding.

Historical quoted_adr rises with occupancy / local events (and an unobserved latent shock),
while the TRUE conversion probability strictly decreases in price. Naive unconstrained
models therefore learn a spurious positive price->conversion relationship.

Usage:  python data/generate_synthetic_data.py [--n-rows N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.device import load_config, resolve, setup_logging  # noqa: E402
from src.utils.truth import true_prob  # noqa: E402


def simulate(cfg: dict, n_rows: int | None = None, seed: int | None = None) -> pd.DataFrame:
    d = cfg["data"]
    n = int(n_rows or d["n_rows"])
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    n_days = d["n_days"]
    dates = pd.date_range(d["start_date"], periods=n_days, freq="D")
    dow_d = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    season_d = np.sin(2 * np.pi * (doy - 100) / 365.0)
    weekend_d = np.isin(dow_d, [4, 5]).astype(int)  # Fri/Sat nights
    event_d = (rng.random(n_days) < (0.08 + 0.06 * weekend_d)).astype(int)
    occ_d = np.clip(0.60 + 0.10 * season_d + 0.12 * weekend_d + 0.12 * event_d
                    + rng.normal(0, 0.08, n_days), 0.10, 0.98)

    day = np.sort(rng.integers(0, n_days, n))  # chronological rows
    seg = rng.choice(["Leisure", "Corporate", "Group"], n, p=[0.55, 0.30, 0.15])
    room_names = list(cfg["rooms"].keys())
    room = rng.choice(room_names, n, p=[cfg["rooms"][r]["share"] for r in room_names])
    chan = rng.choice(["Direct", "OTA", "GDS"], n, p=[0.40, 0.45, 0.15])
    loyalty = rng.choice([0, 1, 2, 3], n, p=[0.50, 0.25, 0.15, 0.10])

    lead = np.where(seg == "Leisure", rng.gamma(2.0, 20.0, n),
                    np.where(seg == "Corporate", rng.exponential(6.0, n), rng.gamma(3.0, 30.0, n)))
    lead = np.clip(np.round(lead), 0, 180).astype(int)
    los = np.where(seg == "Leisure", 1 + rng.poisson(2.0, n),
                   np.where(seg == "Corporate", 1 + rng.poisson(0.8, n), 1 + rng.poisson(1.5, n)))
    los = np.clip(los, 1, 14).astype(int)

    occ = np.clip(occ_d[day] + rng.normal(0, 0.03, n), 0.10, 0.98)
    event = event_d[day]
    wk = weekend_d[day]
    rooms_avail = np.maximum(1, np.round(d["total_rooms"] * (1 - occ))).astype(int)
    pace = np.clip(np.round(rng.lognormal(np.log(40 * (occ + 0.3)), 0.25)), 1, 400).astype(int)

    mult = np.array([cfg["rooms"][r]["adr_mult"] for r in room])
    rack_base = np.array([cfg["rooms"][r]["rack_rate"] for r in room])
    comp = d["base_adr"] * mult * (1 + 0.12 * wk + 0.18 * event + 0.25 * season_d[day] * 0.5) \
        * (1 + rng.normal(0, 0.03, n))
    comp = np.round(comp, 2)
    rack = np.round(rack_base * (1 + 0.10 * wk), 2)

    shock = rng.normal(0, 1, n)  # unobserved demand knowledge used by human revenue managers
    chan_adj = np.where(chan == "OTA", 0.03, np.where(chan == "Direct", -0.02, 0.0))
    lnr = (0.60 * (occ - 0.6) + 0.10 * event + 0.04 * wk + 0.04 * shock + chan_adj
           + rng.normal(0, 0.10, n))
    # a small share of quotes are randomized price tests (A/B experiments) -> exogenous price variation
    is_test = rng.random(n) < d.get("price_test_share", 0.12)
    lnr = np.where(is_test, np.log(rng.uniform(0.70, 1.60, n)), lnr)
    quoted = np.round(np.maximum(comp * np.exp(lnr), 20.0))

    df = pd.DataFrame({
        "stay_date": dates[day], "room_type": room, "booking_channel": chan, "segment": seg,
        "lead_time_days": lead, "length_of_stay": los, "day_of_week": dow_d[day],
        "is_weekend": wk, "is_local_event": event, "occupancy_pct": occ.round(4),
        "rooms_available": rooms_avail, "booking_pace_7d": pace, "comp_median_adr": comp,
        "loyalty_tier": loyalty, "rack_rate": rack, "quoted_adr": quoted.astype(float),
        "latent_shock": shock, "is_price_test": is_test.astype(int),
    })
    df["price_ratio_vs_comp"] = df["quoted_adr"] / df["comp_median_adr"]
    df["discount_from_rack"] = 1.0 - df["quoted_adr"] / df["rack_rate"]
    df["true_prob"] = true_prob(df, df["quoted_adr"].to_numpy())
    df["booked"] = (rng.random(n) < df["true_prob"].to_numpy()).astype(int)
    df["room_nights"] = df["booked"] * df["length_of_stay"]
    return df


def temporal_split(df: pd.DataFrame, split: dict):
    df = df.sort_values("stay_date", kind="stable").reset_index(drop=True)
    n = len(df)
    i1 = int(n * split["train"])
    i2 = int(n * (split["train"] + split["val"]))
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rows", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = setup_logging("data", resolve(cfg["paths"]["logs_dir"]) / "data_generation.log")
    df = simulate(cfg, args.n_rows)
    tr, va, te = temporal_split(df, cfg["data"]["split"])
    out = resolve(cfg["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        part.to_parquet(out / f"{name}.parquet", index=False)

    corr_occ = float(np.corrcoef(df["quoted_adr"] / df["comp_median_adr"], df["occupancy_pct"])[0, 1])
    naive = float(np.corrcoef(df["price_ratio_vs_comp"], df["booked"])[0, 1])
    summary = {"rows": len(df), "train": len(tr), "val": len(va), "test": len(te),
               "conversion_rate": float(df["booked"].mean()),
               "corr_price_ratio_vs_occupancy": corr_occ,
               "naive_corr_price_ratio_vs_booked": naive,
               "date_range": [str(df["stay_date"].min().date()), str(df["stay_date"].max().date())]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Wrote %d rows -> %s | conversion=%.3f | corr(price_ratio, occupancy)=%.2f | "
             "naive corr(price_ratio, booked)=%+.3f (positive = confounded)",
             len(df), out, summary["conversion_rate"], corr_occ, naive)


if __name__ == "__main__":
    main()
