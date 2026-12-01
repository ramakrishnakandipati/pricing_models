"""Constrained multi-segment revenue / profit optimiser driven by causal elasticities.

    max_{P_t}  sum_{cells c in tier t} (P_t (1 - comm_c) - hk_t) * D0_c * (P_t / P0_t)^{eps_c}
    s.t.       sum_{c in t} D_c(P_t) <= C_t          (physical inventory)
               Pmin_t <= P_t <= Pmax_t               (fences / competitor band)
               P_{t+1} >= P_t + gap                  (monotone tier ordering)
Rate parity: one price per room tier across channels; channel cost differences enter via commission.

Solver strategy: exact dynamic programme on a fine log-price grid (handles the ordering chain, capacity
feasibility and inelastic cells eps >= -1 that push the price to its upper fence) followed by an
SLSQP polish; the better feasible solution is returned.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.data.generator import CHANNELS, FEATURE_COLS, TIERS, true_elasticity
from src.utils.gpu_utils import load_config
from src.utils.logger import get_logger

log = get_logger("optimizer")
SEGMENTS = ["Leisure", "Business"]


# ----------------------------------------------------------------------------------------------
@dataclass
class TierState:
    name: str
    p0: float                 # current / historical rate
    p_min: float
    p_max: float
    capacity: float           # remaining rooms (room-nights) available to sell
    hk_cost: float


@dataclass
class Cell:
    tier: str
    channel: str
    segment: str
    d0: float                 # baseline demand (room-nights) at the current rate p0
    eps: float                # price elasticity of demand
    commission: float


@dataclass
class OptimizationResult:
    prices: dict[str, float]
    metrics: dict[str, Any]
    status: str
    flags: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
# Demand / profit primitives
# ----------------------------------------------------------------------------------------------
def tier_cells(cells: list[Cell], tier: str) -> list[Cell]:
    return [c for c in cells if c.tier == tier]


def tier_demand(p: np.ndarray | float, cs: list[Cell], p0: float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return sum(c.d0 * (p / p0) ** c.eps for c in cs) if cs else np.zeros_like(p)


def tier_profit(p: np.ndarray | float, cs: list[Cell], st: TierState) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return sum((p * (1 - c.commission) - st.hk_cost) * c.d0 * (p / st.p0) ** c.eps for c in cs) if cs \
        else np.zeros_like(p)


def evaluate_prices(states: list[TierState], cells: list[Cell], prices: dict[str, float],
                    eps_override: dict[tuple[str, str, str], float] | None = None) -> dict[str, Any]:
    """Realised economics at ``prices`` (sales are capped at remaining capacity, pro-rata across cells)."""
    rev = cost = rooms = cap = 0.0
    per_tier: dict[str, dict[str, float]] = {}
    for st in states:
        cs = tier_cells(cells, st.name)
        p = prices[st.name]
        d = np.array([c.d0 * (p / st.p0) ** (eps_override[(c.tier, c.channel, c.segment)] if eps_override else c.eps)
                      for c in cs])
        scale = min(1.0, st.capacity / d.sum()) if d.sum() > 0 else 0.0
        sold = d * scale
        t_rev = float((p * sold).sum())
        t_cost = float(sum((st.hk_cost + c.commission * p) * s for c, s in zip(cs, sold)))
        per_tier[st.name] = {"price": p, "demand": float(d.sum()), "sold": float(sold.sum()),
                             "occupancy": float(sold.sum() / st.capacity) if st.capacity else 0.0,
                             "revenue": t_rev, "profit": t_rev - t_cost}
        rev, cost, rooms, cap = rev + t_rev, cost + t_cost, rooms + sold.sum(), cap + st.capacity
    return {"revenue": rev, "profit": rev - cost, "rooms_sold": float(rooms), "capacity": cap,
            "adr": rev / rooms if rooms else 0.0, "occupancy": rooms / cap if cap else 0.0,
            "revpar": rev / cap if cap else 0.0, "net_margin": (rev - cost) / rev if rev else 0.0,
            "net_profit": rev - cost, "per_tier": per_tier}


# ----------------------------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------------------------
def _grid(st: TierState, n: int) -> np.ndarray:
    return np.exp(np.linspace(np.log(st.p_min), np.log(st.p_max), n))


def _dp(states: list[TierState], cells: list[Cell], gap: float, n: int, enforce_cap: bool) -> tuple[list[float], float] | None:
    grids, vals = [], []
    for st in states:
        g = _grid(st, n)
        cs = tier_cells(cells, st.name)
        v = tier_profit(g, cs, st)
        if enforce_cap:
            ok = tier_demand(g, cs, st.p0) <= st.capacity * (1 + 1e-9)
            if not ok.any():      # even the price ceiling cannot clear demand: price at the ceiling, flag it
                ok[-1] = True
            v = np.where(ok, v, -np.inf)
        grids.append(g)
        vals.append(v)
    best, back = vals[0].copy(), []
    for k in range(1, len(states)):
        prev_g, g = grids[k - 1], grids[k]
        # for each price in tier k, best prefix value among tier k-1 prices <= g - gap
        pos = np.searchsorted(prev_g, g - gap, side="right") - 1
        cummax = np.maximum.accumulate(best)
        arg = np.maximum.accumulate(np.where(best == cummax, np.arange(len(best)), 0))
        valid = pos >= 0
        pref = np.where(valid, cummax[np.clip(pos, 0, None)], -np.inf)
        back.append(np.where(valid, arg[np.clip(pos, 0, None)], -1))
        best = vals[k] + pref
    j = int(np.argmax(best))
    if not np.isfinite(best[j]):
        return None
    idx = [j]
    for k in range(len(states) - 1, 0, -1):
        j = int(back[k - 1][j])
        idx.append(j)
    idx = idx[::-1]
    return [float(grids[k][i]) for k, i in enumerate(idx)], float(sum(vals[k][i] for k, i in enumerate(idx)))


def _slsqp(states: list[TierState], cells: list[Cell], gap: float, x0: np.ndarray) -> tuple[np.ndarray, float] | None:
    n = len(states)
    css = [tier_cells(cells, s.name) for s in states]
    scale = max(1.0, sum(float(tier_profit(s.p0, cs, s)) for s, cs in zip(states, css)))

    def obj(p: np.ndarray) -> float:
        return -sum(float(tier_profit(p[i], css[i], states[i])) for i in range(n)) / scale

    cons = [{"type": "ineq", "fun": (lambda p, i=i: (states[i].capacity - float(tier_demand(p[i], css[i], states[i].p0)))
                                                     / max(states[i].capacity, 1.0))} for i in range(n)]
    cons += [{"type": "ineq", "fun": (lambda p, i=i: (p[i + 1] - p[i] - gap) / 100.0)} for i in range(n - 1)]
    bounds = [(s.p_min, s.p_max) for s in states]
    try:
        r = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
    except Exception:
        return None
    p = np.clip(r.x, [b[0] for b in bounds], [b[1] for b in bounds])
    feas = all(c["fun"](p) >= -1e-6 for c in cons)
    return (p, -obj(p) * scale) if feas else None


def optimize_prices(states: list[TierState], cells: list[Cell], gap: float = 15.0, grid_points: int = 600
                    ) -> OptimizationResult:
    """Solve the constrained pricing problem; always returns a price vector (with status flags).

    A tier whose demand cannot be cleared even at its price ceiling is priced at the ceiling and reported in
    ``flags["capacity_short_tiers"]``; if the fences cannot satisfy the tier-ordering gap it is relaxed to 0.
    """
    flags: dict[str, Any] = {"relaxed_gap": False}
    status, used_gap = "optimal", gap
    sol = _dp(states, cells, gap, grid_points, True)
    if sol is None:
        flags["relaxed_gap"], used_gap, status = True, 0.0, "relaxed_ordering"
        sol = _dp(states, cells, 0.0, grid_points, True)
    if sol is None:  # fences are inconsistent with tier ordering even without a gap: take each tier's best price
        sol = _dp(states, cells, -1e9, grid_points, True)
        status = "ordering_ignored"
    prices, obj_dp = np.array(sol[0]), sol[1]
    pol = _slsqp(states, cells, used_gap, prices)           # continuous polish of the grid solution
    if pol is not None and pol[1] > obj_dp + 1e-6:
        prices, status = pol[0], status + "+slsqp"
    prices_d = {s.name: float(p) for s, p in zip(states, prices)}
    m = evaluate_prices(states, cells, prices_d)
    flags["capacity_short_tiers"] = [s.name for s in states if m["per_tier"][s.name]["demand"] > s.capacity * (1 + 1e-6)]
    flags["capacity_infeasible"] = bool(flags["capacity_short_tiers"])
    flags["at_price_ceiling"] = [s.name for s in states if prices_d[s.name] >= s.p_max * 0.999]
    flags["at_price_floor"] = [s.name for s in states if prices_d[s.name] <= s.p_min * 1.001]
    flags["inelastic_cells"] = [f"{c.tier}/{c.channel}/{c.segment}" for c in cells if c.eps >= -1.0]
    return OptimizationResult(prices_d, m, status, flags)


# ----------------------------------------------------------------------------------------------
# Building optimisation inputs from config + model elasticities
# ----------------------------------------------------------------------------------------------
_SEG_P = {"Business": 0.34, "Leisure": 0.66}
_CH_P = {"Leisure": [0.45, 0.50, 0.05], "Business": [0.35, 0.20, 0.45]}
_TIER_P = {"Leisure": [0.50, 0.33, 0.14, 0.03], "Business": [0.22, 0.40, 0.30, 0.08]}
_LEAD_SCEN = {"Leisure": [10, 30, 60, 90], "Business": [1, 3, 7, 14]}


def default_states(cfg: dict[str, Any] | None = None, competitor_adr: dict[str, float] | None = None,
                   capacity: dict[str, float] | None = None, current_rates: dict[str, float] | None = None,
                   band: float = 0.35) -> list[TierState]:
    cfg = cfg or load_config()
    h = cfg["hotel"]
    out = []
    for t in TIERS:
        comp = (competitor_adr or {}).get(t, h["base_adr"][t])
        p0 = (current_rates or {}).get(t, h["base_adr"][t])
        lo = max(h["p_min"][t], comp * (1 - band))
        hi = min(h["p_max"][t], comp * (1 + band))
        if lo >= hi:
            lo, hi = h["p_min"][t], max(h["p_max"][t], lo * 1.05)
        out.append(TierState(t, float(p0), float(lo), float(hi), float((capacity or {}).get(t, h["capacity"][t])),
                             float(h["housekeeping_cost"][t])))
    return out


def cell_scenario_frame(states: list[TierState], competitor_adr: dict[str, float] | None = None,
                        occupancy: float = 0.70, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """One row per (tier, channel, segment, representative lead time) with all model input columns."""
    cfg = cfg or load_config()
    rows = []
    for st, ch, seg in itertools.product(states, CHANNELS, SEGMENTS):
        biz = int(seg == "Business")
        for lead in _LEAD_SCEN[seg]:
            comp = (competitor_adr or {}).get(st.name, cfg["hotel"]["base_adr"][st.name])
            rows.append({"tier": st.name, "channel": ch, "segment": seg, "lead_time_days": float(lead),
                         "length_of_stay": 1.0 if biz else 3.0, "day_of_week": 2 if biz else 5,
                         "seasonality_index": 1.0, "competitor_adr": comp, "occupancy_on_books": occupancy,
                         "loyalty_tier": 1, "is_business": biz, "room_tier_code": TIERS.index(st.name),
                         "channel_ota": int(ch == "OTA"), "channel_gds": int(ch == "Corporate GDS"),
                         "base_adr": cfg["hotel"]["base_adr"][st.name], "price_ref": st.p0,
                         "ln_price": float(np.log(st.p0)), "promo_treated": 0})
    return pd.DataFrame(rows)


def build_cells(states: list[TierState], scen: pd.DataFrame, eps_pred: np.ndarray, cfg: dict[str, Any] | None = None,
                demand_multiplier: float = 1.0, commission: dict[str, float] | None = None) -> list[Cell]:
    cfg = cfg or load_config()
    comm = commission or cfg["hotel"]["commission"]
    scen = scen.assign(eps=np.asarray(eps_pred, dtype=float))
    agg = scen.groupby(["tier", "channel", "segment"], sort=False)["eps"].mean()
    cells = []
    for (t, ch, seg), e in agg.items():
        share = _SEG_P[seg] * _CH_P[seg][CHANNELS.index(ch)] * _TIER_P[seg][TIERS.index(t)]
        tier_mass = sum(_SEG_P[s] * _TIER_P[s][TIERS.index(t)] for s in SEGMENTS)
        d0 = cfg["hotel"]["base_demand"][t] * demand_multiplier * share / tier_mass
        cells.append(Cell(t, ch, seg, float(d0), float(e), float(comm[ch])))
    return cells


def true_cell_eps(scen: pd.DataFrame) -> dict[tuple[str, str, str], float]:
    s = scen.assign(eps=true_elasticity(scen))
    return {k: float(v) for k, v in s.groupby(["tier", "channel", "segment"], sort=False)["eps"].mean().items()}


def simulate_counterfactual(states: list[TierState], scen: pd.DataFrame, eps_by_policy: dict[str, np.ndarray],
                            cfg: dict[str, Any] | None = None, gap: float | None = None,
                            demand_multiplier: float = 1.0, commission: dict[str, float] | None = None
                            ) -> tuple[pd.DataFrame, dict[str, OptimizationResult]]:
    """Compare Historical RMS vs model-driven pricing, all scored under the ground-truth elasticities."""
    cfg = cfg or load_config()
    gap = cfg["optimizer"]["tier_gap"] if gap is None else gap
    truth = true_cell_eps(scen)
    truth_cells = build_cells(states, scen, np.array([truth[(r.tier, r.channel, r.segment)] for r in scen.itertuples()]),
                              cfg, demand_multiplier, commission)
    hist = {s.name: s.p0 for s in states}
    results: dict[str, OptimizationResult] = {}
    rows = [{"policy": "Historical RMS", **{k: v for k, v in evaluate_prices(states, truth_cells, hist).items()
                                           if k != "per_tier"}, **{f"P_{t}": hist[t] for t in hist}}]
    for name, eps in eps_by_policy.items():
        cells = build_cells(states, scen, eps, cfg, demand_multiplier, commission)
        res = optimize_prices(states, cells, gap)
        score = evaluate_prices(states, truth_cells, res.prices)
        results[name] = OptimizationResult(res.prices, score, res.status, res.flags)
        rows.append({"policy": name, **{k: v for k, v in score.items() if k != "per_tier"},
                     **{f"P_{t}": res.prices[t] for t in res.prices}})
    # oracle upper bound
    orc = optimize_prices(states, truth_cells, gap)
    results["Oracle (true elasticity)"] = OptimizationResult(orc.prices, orc.metrics, orc.status, orc.flags)
    rows.append({"policy": "Oracle (true elasticity)", **{k: v for k, v in orc.metrics.items() if k != "per_tier"},
                 **{f"P_{t}": orc.prices[t] for t in orc.prices}})
    df = pd.DataFrame(rows)
    base = df.loc[df["policy"] == "Historical RMS"].iloc[0]
    df["revpar_lift_pct"] = 100 * (df["revpar"] / base["revpar"] - 1)
    df["profit_lift_pct"] = 100 * (df["net_profit"] / base["net_profit"] - 1)
    return df, results
