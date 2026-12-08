"""Single-context constrained price optimization.

Guardrails are intersected in priority order (cost floor, brand floor/ceiling, parity, step cap, competitor band).
A guardrail that would empty the feasible interval is relaxed and reported instead of silently applied.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

from src.data.generator import reference_rate

OBJECTIVES = ("profit", "revpar", "net_revpar")
GUARDRAIL_KEYS = ("min_margin_over_cost", "brand_floor_mult", "brand_ceiling_mult", "max_step_change", "comp_band", "enforce_parity")


def objective_value(objective: str, price, demand, inventory, commission, cost, capacity):
    sold = np.minimum(demand, inventory)
    if objective == "profit":
        return (price * (1 - commission) - cost) * sold
    if objective == "revpar":
        return price * sold / capacity
    if objective == "net_revpar":
        return price * (1 - commission) * sold / capacity
    raise ValueError(f"Unknown objective '{objective}'. Expected one of {OBJECTIVES}.")


def guardrail_settings(cfg: dict, overrides: dict | None = None) -> dict:
    settings = {k: cfg["optimizer"][k] for k in GUARDRAIL_KEYS}
    settings.update({k: v for k, v in (overrides or {}).items() if k in GUARDRAIL_KEYS and v is not None})
    return settings


def compute_bounds(ctx: dict, cfg: dict, overrides: dict | None = None, ref_rate: float | None = None) -> dict:
    g = guardrail_settings(cfg, overrides)
    if ref_rate is None:
        ref_rate = float(reference_rate([ctx["property_id"]], [ctx["room_type"]], cfg)[0])
    cost_floor = ctx["marginal_cost"] / (1 - ctx["commission_rate"]) * (1 + g["min_margin_over_cost"])
    rules = [
        ("cost_floor", cost_floor, np.inf),
        ("brand_floor", ref_rate * g["brand_floor_mult"], np.inf),
        ("brand_ceiling", 0.0, ref_rate * g["brand_ceiling_mult"]),
    ]
    parity = ctx.get("parity_reference_price")
    if g["enforce_parity"] and parity is not None and np.isfinite(parity):
        # OTA must not undercut Direct; Direct must not exceed OTA; Corporate must not exceed Direct.
        rules.append(("parity", parity, np.inf) if ctx["channel"] == "OTA" else ("parity", 0.0, parity))
    current = ctx.get("current_price")
    if current is not None and np.isfinite(current):
        rules.append(("step_cap", current * (1 - g["max_step_change"]), current * (1 + g["max_step_change"])))
    comp = ctx["competitor_adr"]
    rules.append(("competitor_band", comp * g["comp_band"][0], comp * g["comp_band"][1]))

    lo, hi, lo_source, hi_source, relaxed = 0.0, np.inf, None, None, []
    for name, floor, ceiling in rules:
        if max(lo, floor) <= min(hi, ceiling):
            if floor > lo:
                lo, lo_source = floor, name
            if ceiling < hi:
                hi, hi_source = ceiling, name
            continue
        relaxed.append(name)
        # Move as close to the lower-priority rule as the higher-priority rules allow.
        if floor > hi:
            lo, lo_source = hi, hi_source
        else:
            hi, hi_source = lo, lo_source
    if not np.isfinite(hi):
        hi, hi_source = lo, lo_source
    return {"lo": float(lo), "hi": float(hi), "lo_source": lo_source, "hi_source": hi_source, "relaxed": relaxed}


def _activation(price: float, bounds: dict, demand: float, inventory: float) -> list[str]:
    tolerance = max(price * 1e-3, 0.05)
    active = []
    if price - bounds["lo"] <= tolerance and bounds["lo_source"]:
        active.append(bounds["lo_source"])
    if bounds["hi"] - price <= tolerance and bounds["hi_source"]:
        active.append(bounds["hi_source"])
    # The optimum often sits exactly on the sell-out kink, a hair below inventory.
    if demand >= inventory * 0.995:
        active.append("inventory")
    return sorted(set(active))


class PriceOptimizer:
    def __init__(self, model, features, cfg: dict):
        self.model, self.features, self.cfg = model, features, cfg

    def optimize(self, context: dict, objective: str | None = None, guardrails: dict | None = None,
                 curve_points: int = 0) -> dict:
        objective = objective or self.cfg["optimizer"]["default_objective"]
        if objective not in OBJECTIVES:
            raise ValueError(f"Unknown objective '{objective}'. Expected one of {OBJECTIVES}.")
        frame = self.features.complete(pd.DataFrame([context]))
        row = frame.iloc[0].to_dict()
        row["current_price"] = context.get("current_price") or row["offered_adr"]
        bounds = compute_bounds(row, self.cfg, guardrails)
        X = self.features.transform(frame)
        inventory, commission = float(row["remaining_inventory"]), float(row["commission_rate"])
        cost, capacity = float(row["marginal_cost"]), float(row["capacity"])

        def demand_at(prices):
            return self.model.demand_grid(X, np.asarray(prices, float)[None, :])[0]

        def value(prices, demand):
            return objective_value(objective, np.asarray(prices), demand, inventory, commission, cost, capacity)

        lo, hi = bounds["lo"], bounds["hi"]
        converged = True
        if hi - lo < 1e-6:
            best_price = lo
        else:
            grid = np.linspace(lo, hi, self.cfg["optimizer"]["grid_points"])
            demand = demand_at(grid)
            values = value(grid, demand)
            index = int(np.argmax(values))
            smooth = PchipInterpolator(grid, demand)
            refined = minimize_scalar(
                lambda p: -float(value(p, smooth(p))),
                bounds=(grid[max(index - 1, 0)], grid[min(index + 1, len(grid) - 1)]),
                method="bounded", options={"xatol": 1e-4},
            )
            converged = bool(refined.success)
            # Keep whichever candidate is better on the model itself, not on the interpolant.
            candidates = np.array([grid[index], refined.x])
            best_price = float(candidates[int(np.argmax(value(candidates, demand_at(candidates))))])

        current = float(row["current_price"])
        both = np.array([best_price, current])
        demand = demand_at(both)

        def outcome(price, units):
            sold = min(float(units), inventory)
            return {
                "price": round(float(price), 2), "expected_demand": float(units), "expected_rooms_sold": sold,
                "gross_revenue": float(price * sold), "net_revenue": float(price * (1 - commission) * sold),
                "profit": float((price * (1 - commission) - cost) * sold),
                "gross_revpar": float(price * sold / capacity), "net_revpar": float(price * (1 - commission) * sold / capacity),
                "objective_value": float(value(price, units)),
            }

        result = {
            "objective": objective,
            "optimal": outcome(best_price, demand[0]),
            "current": outcome(current, demand[1]),
            "price_change_pct": float((best_price - current) / current * 100),
            "bounds": bounds,
            "active_guardrails": _activation(best_price, bounds, demand[0], inventory),
            "converged": converged,
        }
        if curve_points:
            prices = np.linspace(min(lo, current) * 0.85, max(hi, current) * 1.15, curve_points)
            units = demand_at(prices)
            result["curve"] = {
                "price": prices.tolist(), "demand": units.tolist(), "objective": value(prices, units).tolist(),
                "profit": objective_value("profit", prices, units, inventory, commission, cost, capacity).tolist(),
            }
        return result


def optimize_batch(demand_fn, frame: pd.DataFrame, cfg: dict, objective: str = "profit", points: int | None = None,
                   guardrails: dict | None = None) -> pd.DataFrame:
    """Vectorised grid optimization. demand_fn(price_matrix) returns demand of the same shape.

    `frame` must already be completed by FeatureBuilder; the current price is `offered_adr`.
    """
    points = points or cfg["optimizer"]["grid_points"]
    refs = reference_rate(frame["property_id"].to_numpy(), frame["room_type"].to_numpy(), cfg)
    records = frame[["property_id", "room_type", "channel", "competitor_adr", "marginal_cost", "commission_rate", "offered_adr"]]
    bounds = [
        compute_bounds({**r, "current_price": r["offered_adr"]}, cfg, guardrails, ref)
        for r, ref in zip(records.to_dict("records"), refs)
    ]
    lo = np.array([b["lo"] for b in bounds])
    hi = np.array([b["hi"] for b in bounds])
    prices = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, points)[None, :]
    demand = demand_fn(prices)
    column = lambda name: frame[name].to_numpy(float)[:, None]
    values = objective_value(objective, prices, demand, column("remaining_inventory"), column("commission_rate"),
                             column("marginal_cost"), column("capacity"))
    index = np.argmax(values, axis=1)
    rows = np.arange(len(frame))
    best_price, best_demand = prices[rows, index], demand[rows, index]
    inventory = frame["remaining_inventory"].to_numpy(float)
    return pd.DataFrame({
        "price": best_price, "demand": best_demand, "objective_value": values[rows, index], "lo": lo, "hi": hi,
        "active": [_activation(p, b, d, i) for p, b, d, i in zip(best_price, bounds, best_demand, inventory)],
        "relaxed": [b["relaxed"] for b in bounds],
    })
