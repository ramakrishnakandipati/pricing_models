"""Joint pricing of several room-type / channel segments that share one inventory pool (SLSQP).

    max  sum_k value_k(p_k)   s.t.  sum_k D_k(p_k) <= R,  lo_k <= p_k <= hi_k,  rate parity

Demand curves are monotone PCHIP interpolants of the model so the solver sees a smooth problem. The shadow price is
the finite-difference value of one extra room, obtained by re-solving at R +/- delta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from src.optimizer.price_optimizer import OBJECTIVES, compute_bounds, guardrail_settings


class PortfolioOptimizer:
    def __init__(self, model, features, cfg: dict):
        self.model, self.features, self.cfg = model, features, cfg

    def _prepare(self, contexts: list[dict], objective: str, guardrails: dict | None):
        frame = self.features.complete(pd.DataFrame(contexts))
        records = frame.to_dict("records")
        items = []
        for raw, row in zip(contexts, records):
            row["current_price"] = raw.get("current_price") or row["offered_adr"]
            row["parity_reference_price"] = None          # parity is a joint constraint here
            items.append({"row": row, "bounds": compute_bounds(row, self.cfg, guardrails)})
        lo = np.array([i["bounds"]["lo"] for i in items])
        hi = np.array([i["bounds"]["hi"] for i in items])
        grid = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, self.cfg["optimizer"]["grid_points"])[None, :]
        demand = self.model.demand_grid(self.features.transform(frame), grid)
        curves = [
            PchipInterpolator(grid[k], demand[k]) if hi[k] - lo[k] > 1e-6 else (lambda p, d=demand[k, 0]: np.full(np.shape(p), d))
            for k in range(len(items))
        ]
        commission = frame["commission_rate"].to_numpy(float)
        cost = frame["marginal_cost"].to_numpy(float)
        # Totals in currency; RevPAR variants share the argmax because total capacity is a constant.
        margin_factor = 1.0 if objective == "revpar" else 1 - commission
        unit_cost = cost if objective == "profit" else 0.0
        margin = lambda p: p * margin_factor - unit_cost
        grid_margin = grid * np.reshape(np.broadcast_to(margin_factor, lo.shape), (-1, 1)) - np.reshape(np.broadcast_to(unit_cost, lo.shape), (-1, 1))
        return frame, items, lo, hi, grid, demand, grid_margin, curves, margin

    def _parity_pairs(self, items, lo, hi, enforce: bool):
        """(high, low) index pairs requiring p[high] >= p[low]."""
        pairs, relaxed = [], []
        if not enforce:
            return pairs, relaxed
        index = {(i["row"]["property_id"], i["row"]["room_type"], i["row"]["channel"]): k for k, i in enumerate(items)}
        for (prop, room, channel), k in index.items():
            if channel != "Direct":
                continue
            ota, corporate = index.get((prop, room, "OTA")), index.get((prop, room, "Corporate"))
            for high, low in ((ota, k), (k, corporate)):
                if high is None or low is None:
                    continue
                if hi[high] >= lo[low]:
                    pairs.append((high, low))
                else:
                    relaxed.append(f"parity {prop}/{room}: guardrail bounds do not overlap")
        return pairs, relaxed

    def _solve(self, capacity: float, problem, pairs, current) -> dict:
        _, _, lo, hi, grid, demand, grid_margin, curves, margin = problem
        n = len(lo)
        price_of = lambda x: lo + np.clip(x, 0, 1) * (hi - lo)
        units = lambda p: np.array([float(curves[k](p[k])) for k in range(n)])
        total_value = lambda p: float(np.sum(margin(p) * units(p)))

        if units(hi).sum() > capacity + 1e-6:
            return {"price": hi.copy(), "value": total_value(hi) * capacity / units(hi).sum(), "feasible": False,
                    "converged": False, "method": "ceiling_rationed"}

        # Warm start: bisection on the Lagrange multiplier over the grid.
        def lagrangian(multiplier):
            index = np.argmax((grid_margin - multiplier) * demand, axis=1)
            return grid[np.arange(n), index], demand[np.arange(n), index].sum()

        price, used = lagrangian(0.0)
        if used > capacity:
            low, high = 0.0, float(np.max(grid)) * 2
            for _ in range(50):
                mid = (low + high) / 2
                _, used = lagrangian(mid)
                low, high = (mid, high) if used > capacity else (low, mid)
            price, used = lagrangian(high)
            if used > capacity + 1e-6:
                price = hi.copy()

        scale = max(abs(total_value(price)), 1.0)
        constraints = [{"type": "ineq", "fun": lambda x: (capacity - units(price_of(x)).sum()) / max(capacity, 1.0)}]
        for high, low in pairs:
            constraints.append({"type": "ineq", "fun": lambda x, a=high, b=low: (price_of(x)[a] - price_of(x)[b]) / 100.0})

        def feasible(p):
            return units(p).sum() <= capacity + 1e-3 and all(p[a] >= p[b] - 0.01 for a, b in pairs)

        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
        starts = [price, np.clip(current, lo, hi), (lo + hi) / 2]
        best = None
        for start in starts:
            result = minimize(lambda x: -total_value(price_of(x)) / scale, (start - lo) / span, method="SLSQP",
                              bounds=[(0.0, 1.0)] * n, constraints=constraints, options={"maxiter": 200, "ftol": 1e-9})
            candidate = price_of(result.x)
            if feasible(candidate):
                value = total_value(candidate)
                if best is None or value > best["value"] + 1e-9:
                    best = {"price": candidate, "value": value, "feasible": True, "converged": bool(result.success), "method": "slsqp"}
                if result.success:
                    break
        if best is None:
            fallback = price.copy()
            for high, low in pairs:
                fallback[high] = min(max(fallback[high], fallback[low]), hi[high])
            if not feasible(fallback):
                fallback = hi.copy()
            best = {"price": fallback, "value": total_value(fallback), "feasible": feasible(fallback), "converged": False,
                    "method": "lagrangian_grid"}
        return best

    def optimize(self, contexts: list[dict], total_inventory: float, objective: str | None = None,
                 guardrails: dict | None = None, shadow_price: bool = True) -> dict:
        objective = objective or self.cfg["optimizer"]["default_objective"]
        if objective not in OBJECTIVES:
            raise ValueError(f"Unknown objective '{objective}'. Expected one of {OBJECTIVES}.")
        if not contexts:
            raise ValueError("contexts must not be empty")
        if total_inventory <= 0:
            raise ValueError("total_inventory must be positive")
        problem = self._prepare(contexts, objective, guardrails)
        frame, items, lo, hi, *_, curves, margin = problem
        pairs, relaxed = self._parity_pairs(items, lo, hi, guardrail_settings(self.cfg, guardrails)["enforce_parity"])
        current = np.array([i["row"]["current_price"] for i in items], float)
        solution = self._solve(total_inventory, problem, pairs, current)
        price = solution["price"]
        units = np.array([float(curves[k](price[k])) for k in range(len(items))])
        demand_total = units.sum()
        sold = units * min(1.0, total_inventory / max(demand_total, 1e-9))
        binding = demand_total >= total_inventory * 0.999

        # Undefined (None) when infeasible: zero would wrongly read as "spare capacity".
        multiplier = 0.0 if solution["feasible"] else None
        if shadow_price and binding and solution["feasible"]:
            delta = max(1.0, 0.02 * total_inventory)
            upper = self._solve(total_inventory + delta, problem, pairs, current)
            lower = self._solve(max(total_inventory - delta, 0.5), problem, pairs, current)
            if lower["feasible"]:
                multiplier = (upper["value"] - lower["value"]) / (total_inventory + delta - max(total_inventory - delta, 0.5))
            else:
                multiplier = (upper["value"] - solution["value"]) / delta
            multiplier = max(float(multiplier), 0.0)

        allocations = []
        for k, item in enumerate(items):
            row = item["row"]
            commission, cost = float(row["commission_rate"]), float(row["marginal_cost"])
            allocations.append({
                "property_id": row["property_id"], "room_type": row["room_type"], "channel": row["channel"],
                "current_price": round(float(current[k]), 2), "optimal_price": round(float(price[k]), 2),
                "price_change_pct": float((price[k] - current[k]) / current[k] * 100),
                "expected_demand": float(units[k]), "expected_rooms_sold": float(sold[k]),
                "gross_revenue": float(price[k] * sold[k]), "net_revenue": float(price[k] * (1 - commission) * sold[k]),
                "profit": float((price[k] * (1 - commission) - cost) * sold[k]),
                "price_floor": float(lo[k]), "price_ceiling": float(hi[k]), "relaxed_guardrails": item["bounds"]["relaxed"],
            })
        capacity = frame.drop_duplicates(["property_id", "room_type"])["capacity"].sum()
        totals = {key: float(sum(a[key] for a in allocations)) for key in ("expected_rooms_sold", "gross_revenue", "net_revenue", "profit")}
        totals["gross_revpar"] = totals["gross_revenue"] / capacity
        totals["net_revpar"] = totals["net_revenue"] / capacity
        return {
            "objective": objective, "total_inventory": float(total_inventory), "total_expected_demand": float(demand_total),
            "inventory_binding": bool(binding), "feasible": bool(solution["feasible"]), "converged": solution["converged"],
            "solver": solution["method"], "shadow_price_per_room": multiplier, "allocations": allocations, "totals": totals,
            "relaxed_constraints": relaxed,
        }
