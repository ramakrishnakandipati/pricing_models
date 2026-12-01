"""Stage 2: constrained revenue optimization.

    p* = argmax_{p in [pmin, pmax]}  (p (1 - tau) - c_v) * D(p, x)

Solvers
  1. grid_search / optimize_batch : batched grid evaluation (CuPy on CUDA when installed, else NumPy)
  2. optimize_portfolio           : joint multi-room / multi-channel SLSQP (trust-constr fallback)
                                    with a shared inventory cap, rate-parity and tier-spread constraints.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize

from src.utils.device import get_array_module, to_numpy
from src.utils.metrics import safe_div
from src.utils.pricing import build_context, commission_for, default_bounds, historical_price


# ---------------------------------------------------------------- grid search
def grid_search(model, ctx, tau: float, cv: float, pmin: float, pmax: float, step: float = 1.0,
                baseline_price: float | None = None) -> dict:
    """Single-quote solver: evaluates every candidate price in one batched forward pass."""
    t0 = time.perf_counter()
    if pmax < pmin:
        raise ValueError("price_max must be >= price_min")
    prices = np.arange(pmin, pmax + 1e-9, step, dtype=np.float64)
    if len(prices) == 0:
        prices = np.array([pmin])
    D = model.predict_grid(ctx.iloc[[0]], prices)[0]
    xp = get_array_module()
    Pg, Dg = xp.asarray(prices), xp.asarray(D)
    profit_g = (Pg * (1.0 - tau) - cv) * Dg
    k = int(xp.argmax(profit_g))
    profit = to_numpy(profit_g)
    if baseline_price is None:
        baseline_price = float(historical_price(ctx)[0])
    base_p = float(np.clip(baseline_price, pmin, pmax)) if baseline_price is not None else float(prices[0])
    base_D = float(model.predict_grid(ctx.iloc[[0]], np.array([base_p]))[0, 0])
    base_profit = (base_p * (1 - tau) - cv) * base_D
    opt_profit = float(profit[k])
    eps = model.elasticity_df(ctx.iloc[np.zeros(len(prices), dtype=int)].reset_index(drop=True), prices)
    return {
        "optimal_price": float(prices[k]), "optimal_conversion": float(D[k]),
        "expected_net_profit": opt_profit, "expected_room_nights": float(D[k] * ctx["length_of_stay"].iloc[0]),
        "baseline_price": base_p, "baseline_conversion": base_D, "baseline_profit": float(base_profit),
        "revenue_lift_pct": float(safe_div(opt_profit - base_profit, abs(base_profit)) * 100.0),
        "elasticity_at_optimum": float(eps[k]),
        "at_floor": bool(k == 0), "at_ceiling": bool(k == len(prices) - 1),
        "price_grid": prices, "demand_curve": D, "profit_curve": profit, "elasticity_curve": eps,
        "n_candidates": int(len(prices)), "compute_ms": (time.perf_counter() - t0) * 1000.0,
        "backend": "cupy" if xp is not np else "numpy",
    }


def optimize_batch(model, ctx, tau, cv: float, pmin, pmax, n_points: int = 61):
    """Vectorized per-row optimization used for counterfactual evaluation.
    tau/pmin/pmax are arrays of length n. Returns (p_star, D_star) for n rows."""
    n = len(ctx)
    frac = np.linspace(0.0, 1.0, n_points)
    P = np.asarray(pmin)[:, None] + (np.asarray(pmax) - np.asarray(pmin))[:, None] * frac[None, :]
    D = model.predict_grid(ctx, P)
    profit = (P * (1.0 - np.asarray(tau)[:, None]) - cv) * D
    k = profit.argmax(axis=1)
    r = np.arange(n)
    return P[r, k], D[r, k]


# ---------------------------------------------------------------- portfolio
def _cells(rooms, channels):
    return [(r, c) for r in rooms for c in channels]


def optimize_portfolio(model, base: dict, cfg: dict, capacity: float, cv: float | None = None,
                       quote_volume: dict | None = None, rooms=None, channels=None,
                       min_ratio: float | None = None, max_ratio: float | None = None,
                       demand_multiplier: float = 1.0, compute_shadow: bool = True) -> dict:
    """Jointly price Room x Channel cells under C_avail, rate parity and tier spreads."""
    t0 = time.perf_counter()
    o = cfg["optimization"]
    pf = o["portfolio"]
    rooms = rooms or pf["rooms"]
    channels = channels or pf["channels"]
    cv = o["variable_cost"] if cv is None else cv
    qv = quote_volume or pf["quote_volume"]
    spread = o["tier_spread"]
    cells = _cells(rooms, channels)
    n = len(cells)

    import pandas as pd
    ctx = pd.concat([build_context({**base, "room_type": r, "booking_channel": c}, cfg) for r, c in cells],
                    ignore_index=True)
    Xc = model.encoder.encode_context(ctx)
    comp = ctx["comp_median_adr"].to_numpy(float)
    rack = ctx["rack_rate"].to_numpy(float)
    tau = np.array([commission_for(c, cfg) for _, c in cells])
    Q = np.array([float(qv[r][c]) for r, c in cells]) * demand_multiplier
    lo = np.floor(comp * (min_ratio or o["guardrail_min_ratio"]))
    hi = np.ceil(comp * (max_ratio or pf.get("max_ratio", o["guardrail_max_ratio"])))
    S = 100.0  # variable scaling x = p / S

    def demand(x):
        return model.predict_prices(Xc, x * S, comp, rack)

    def profit_vec(x):
        return Q * (x * S * (1 - tau) - cv) * demand(x)

    def neg_obj(x):
        return -profit_vec(x).sum() / 100.0

    def d_demand_dx(x, h=1.0):
        """Cells are separable: dD_i/dp_i by one batched central difference (2 model calls)."""
        up = model.predict_prices(Xc, x * S + h, comp, rack)
        dn = model.predict_prices(Xc, np.maximum(x * S - h, 1.0), comp, rack)
        return (up - dn) / (2 * h) * S

    def neg_obj_jac(x):
        D, dD = demand(x), d_demand_dx(x)
        m = x * S * (1 - tau) - cv
        return -Q * ((1 - tau) * S * D + m * dD) / 100.0

    # constraint rows
    ix = {cell: i for i, cell in enumerate(cells)}
    parity, tiers = [], []
    if "Direct" in channels and "OTA" in channels:
        for r in rooms:
            a = np.zeros(n); a[ix[(r, "OTA")]] = 1; a[ix[(r, "Direct")]] = -1   # OTA - Direct >= 0
            parity.append(a)
    for c in channels:
        for lower, upper in zip(rooms[:-1], rooms[1:]):
            a = np.zeros(n); a[ix[(upper, c)]] = 1; a[ix[(lower, c)]] = -spread  # upper - 1.25 lower >= 0
            tiers.append(a)
    A_lin = np.array(parity + tiers) if (parity or tiers) else np.zeros((0, n))

    def cap_slack(x):
        return capacity - float((Q * demand(x)).sum())

    def solve(cap, x0):
        def cap_fun(x):
            return (cap - (Q * demand(x)).sum()) / max(cap, 1.0)
        cons = [{"type": "ineq", "fun": cap_fun,
                 "jac": lambda x: -(Q * d_demand_dx(x)) / max(cap, 1.0)}]
        if len(A_lin):
            cons.append({"type": "ineq", "fun": lambda x: A_lin @ x, "jac": lambda x: A_lin})
        bnds = list(zip(lo / S, hi / S))
        res = minimize(neg_obj, x0, jac=neg_obj_jac, method="SLSQP", bounds=bnds, constraints=cons,
                       options={"maxiter": 300, "ftol": 1e-7})
        method = "SLSQP"
        if not _feasible(res.x, cap):
            nl = [NonlinearConstraint(lambda x: cap_fun(x), 0.0, np.inf)]
            if len(A_lin):
                nl.append(LinearConstraint(A_lin, 0.0, np.inf))
            res2 = minimize(neg_obj, res.x, method="trust-constr", bounds=list(zip(lo / S, hi / S)),
                            constraints=nl, options={"maxiter": 400})
            if _feasible(res2.x, cap) and (not _feasible(res.x, cap) or res2.fun < res.fun):
                res, method = res2, "trust-constr"
        return res, method

    def _feasible(x, cap, tol=1e-3):
        x = np.asarray(x)
        ok = np.all(x >= lo / S - tol) and np.all(x <= hi / S + tol)
        ok = ok and (len(A_lin) == 0 or np.all(A_lin @ x >= -tol))
        return bool(ok and (Q * demand(x)).sum() <= cap * (1 + 1e-3) + 1e-3)

    import warnings
    warnings.filterwarnings("ignore", module="scipy")
    capacity_feasible = bool((Q * demand(hi / S)).sum() <= capacity + 1e-6)

    # multi-start: grid-informed, high-price (capacity-safe), mid
    starts = []
    D_grid = np.linspace(0, 1, 41)
    P = lo[:, None] + (hi - lo)[:, None] * D_grid[None, :]
    Dm = model.predict_grid(ctx, P)
    kbest = ((P * (1 - tau[:, None]) - cv) * Dm).argmax(axis=1)
    starts.append(P[np.arange(n), kbest] / S)
    starts.append((comp * 1.0) / S)
    starts.append(np.minimum(hi * 0.92, hi - 1) / S)
    best, best_m = None, None
    for x0 in starts if capacity_feasible else []:
        x0 = np.clip(x0, lo / S, hi / S)
        try:
            res, m = solve(capacity, x0)
        except Exception:
            continue
        if _feasible(res.x, capacity) and (best is None or res.fun < best.fun):
            best, best_m = res, m
    if best is None:  # last resort: highest-priced feasible-by-construction start
        x = hi / S  # capacity cannot be rationed by price inside the guardrails -> price at ceilings
        class _R: pass
        best = _R(); best.x, best.fun, best.success, best.message, best.nit = x, neg_obj(x), False, (
            "infeasible: even at ceiling prices expected bookings exceed capacity; raise ceilings or capacity"
            if not capacity_feasible else "no feasible solution found"), 0
        best_m = "fallback"
    x = np.asarray(best.x)
    D = demand(x)
    bookings = Q * D
    total_profit = float(profit_vec(x).sum())
    slack = float(capacity - bookings.sum())
    binding = capacity_feasible and slack < max(0.02 * capacity, 0.25)

    shadow = 0.0
    unconstrained_profit = None
    if compute_shadow and capacity_feasible:
        d_cap = max(1.0, 0.05 * capacity)
        try:
            res_up, _ = solve(capacity + d_cap, x)
            if _feasible(res_up.x, capacity + d_cap):
                shadow = max(0.0, (-res_up.fun * 100.0 - total_profit) / d_cap)
            res_inf, _ = solve(1e9, x)
            unconstrained_profit = float(-res_inf.fun * 100.0)
            x_unc = np.asarray(res_inf.x)
        except Exception:
            x_unc = None
    else:
        x_unc = None

    rows = []
    for i, (r, c) in enumerate(cells):
        rows.append({"room_type": r, "booking_channel": c, "optimal_price": float(round(x[i] * S, 2)),
                     "conversion": float(D[i]), "quote_volume": float(Q[i]), "expected_bookings": float(bookings[i]),
                     "net_profit": float(profit_vec(x)[i]), "commission": float(tau[i]),
                     "price_floor": float(lo[i]), "price_ceiling": float(hi[i]),
                     "unconstrained_price": None if x_unc is None else float(round(x_unc[i] * S, 2))})
    return {
        "cells": rows, "total_expected_profit": total_profit, "total_expected_bookings": float(bookings.sum()),
        "capacity": float(capacity), "capacity_feasible": capacity_feasible, "capacity_slack": slack, "capacity_binding": bool(binding),
        "shadow_price_per_room": float(shadow), "unconstrained_profit": unconstrained_profit,
        "solver": best_m, "solver_success": bool(best.success), "solver_message": str(best.message),
        "iterations": int(getattr(best, "nit", 0) or 0), "compute_ms": (time.perf_counter() - t0) * 1000.0,
        "constraints": {"parity_ok": bool(len(parity) == 0 or np.all(np.array(parity) @ x >= -1e-3)),
                        "tier_ok": bool(len(tiers) == 0 or np.all(np.array(tiers) @ x >= -1e-3))},
    }
