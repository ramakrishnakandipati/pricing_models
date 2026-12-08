"""Cost of channel parity (OTA >= Direct >= Corporate) in the end-to-end backtest.

Each triple (one Direct, OTA and Corporate row) is solved jointly and exactly on the price grid. Two views:
  matched_test_rows  real test rows matched on property, room, stay date and booking order; same baseline as the headline
  same_moment        each Direct row's context copied to all channels; parity-compliant rule price as baseline
As in the portfolio optimizer, a parity pair is dropped when the guardrail bounds of its two rows make it impossible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.generator import true_demand_oracle
from src.optimizer.price_optimizer import objective_value, optimize_batch

ORDER = ["Direct", "OTA", "Corporate"]
TOL = 0.01


def match_triples(frame: pd.DataFrame) -> pd.DataFrame:
    """Reorder rows into consecutive (Direct, OTA, Corporate) triples."""
    keys = ["property_id", "room_type", "stay_date"]
    ranked = frame.sort_values(keys + ["channel", "lead_time"], kind="stable").copy()
    ranked["rank"] = ranked.groupby(keys + ["channel"]).cumcount()
    ranked["order"] = ranked["channel"].map({c: i for i, c in enumerate(ORDER)})
    ranked = ranked.sort_values(keys + ["rank", "order"], kind="stable")
    complete = ranked.groupby(keys + ["rank"])["order"].transform("size") == len(ORDER)
    return ranked[complete].drop(columns=["rank", "order"]).reset_index(drop=True)


def same_moment_triples(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    direct = frame[frame["channel"] == "Direct"].reset_index(drop=True)
    out = direct.loc[direct.index.repeat(len(ORDER))].reset_index(drop=True)
    out["channel"] = np.tile(ORDER, len(direct))
    out["commission_rate"] = out["channel"].map({c: v["commission"] for c, v in cfg["channels"].items()})
    offset = out["channel"].map({c: v["price_offset"] for c, v in cfg["channels"].items()})
    out["offered_adr"] = (out["competitor_adr"] * np.exp(offset)).round(2)
    return out.drop(columns="trailing_demand")          # channel-specific, so recomputed


def violation_pct(price: np.ndarray) -> float:
    p = price.reshape(-1, 3)
    return float(((p[:, 1] < p[:, 0] - TOL) | (p[:, 0] < p[:, 2] - TOL)).mean() * 100)


def joint_parity_prices(demand_fn, frame: pd.DataFrame, cfg: dict, objective: str = "profit", chunk: int = 400):
    """Return (prices, share of triples with a dropped parity pair)."""
    bounds = optimize_batch(demand_fn, frame, cfg, objective)
    lo, hi = bounds["lo"].to_numpy(), bounds["hi"].to_numpy()
    k = cfg["optimizer"]["grid_points"]
    grid = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, k)[None, :]
    col = lambda name: frame[name].to_numpy(float)[:, None]
    # Totals in currency, so segments with different capacity add up correctly.
    value = objective_value(objective, grid, demand_fn(grid), col("remaining_inventory"), col("commission_rate"),
                            col("marginal_cost"), col("capacity"))
    if objective != "profit":
        value = value * col("capacity")
    price = np.empty(len(frame))
    relaxed = 0
    n = len(frame) // 3
    for start in range(0, n, chunk):
        idx = np.arange(start, min(start + chunk, n)) * 3
        d, o, c = grid[idx], grid[idx + 1], grid[idx + 2]
        vd, vo, vc = value[idx], value[idx + 1], value[idx + 2]
        use_ota = (hi[idx + 1] >= lo[idx] - TOL)[:, None]
        use_corp = (hi[idx] >= lo[idx + 2] - TOL)[:, None]

        def best_partner(other, other_value, allowed):
            table = np.where(allowed, other_value[:, None, :], -np.inf)
            return table.max(axis=2), table.argmax(axis=2)

        ota_ok = (o[:, None, :] >= d[:, :, None] - TOL) | ~use_ota[:, :, None]
        corp_ok = (c[:, None, :] <= d[:, :, None] + TOL) | ~use_corp[:, :, None]
        ota_value, ota_index = best_partner(o, vo, ota_ok)
        corp_value, corp_index = best_partner(c, vc, corp_ok)
        total = vd + ota_value + corp_value
        # Both pairs possible alone but not together: price the three rows independently.
        impossible = ~np.isfinite(total.max(axis=1))
        i = total.argmax(axis=1)
        rows = np.arange(len(idx))
        jo, jc = ota_index[rows, i], corp_index[rows, i]
        i = np.where(impossible, vd.argmax(axis=1), i)
        jo = np.where(impossible, vo.argmax(axis=1), jo)
        jc = np.where(impossible, vc.argmax(axis=1), jc)
        price[idx], price[idx + 1], price[idx + 2] = d[rows, i], o[rows, jo], c[rows, jc]
        relaxed += int((impossible | ~use_ota[:, 0] | ~use_corp[:, 0]).sum())
    return price, float(relaxed / n * 100)


def evaluate_parity(model, features, frame: pd.DataFrame, cfg: dict, outcomes, compare) -> dict:
    report = {}
    views = {"matched_test_rows": match_triples(frame),
             "same_moment": features.complete(same_moment_triples(frame, cfg))}
    for name, part in views.items():
        X = features.transform(part)
        model_fn = lambda p: model.demand_grid(X, p)
        oracle_fn = lambda p: true_demand_oracle(p, part, cfg)
        base_price = part["offered_adr"].to_numpy(float)
        free_price = optimize_batch(model_fn, part, cfg, "profit")["price"].to_numpy()
        parity_price, relaxed = joint_parity_prices(model_fn, part, cfg)
        oracle_price, _ = joint_parity_prices(oracle_fn, part, cfg)
        baseline = outcomes(base_price, part, cfg)
        free, parity, best = (outcomes(p, part, cfg) for p in (free_price, parity_price, oracle_price))
        channels = {}
        for position, channel in enumerate(ORDER):
            rows = np.arange(position, len(part), 3)
            sub = part.iloc[rows].reset_index(drop=True)
            base = outcomes(base_price[rows], sub, cfg)
            channels[channel] = {
                label: compare(outcomes(p[rows], sub, cfg), base)["contribution_profit_lift_pct"]
                for label, p in (("without_parity", free_price), ("with_parity", parity_price))
            }
        report[name] = {
            "rows": len(part),
            "without_parity": compare(free, baseline), "with_parity": compare(parity, baseline),
            "profit_lift_by_channel": channels,
            "parity_violation_pct": {"baseline": violation_pct(base_price), "without_parity": violation_pct(free_price),
                                     "with_parity": violation_pct(parity_price)},
            "triples_with_relaxed_parity_pct": relaxed,
            "regret_vs_parity_oracle_pct": float((best["contribution_profit"] - parity["contribution_profit"])
                                                 / best["contribution_profit"] * 100),
        }
    return report
