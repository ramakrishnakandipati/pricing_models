"""Worked end-to-end flows: each example is traced through every stage with the metrics of that stage.

Stages: input -> Stage 1 demand -> elasticity -> guardrails -> optimisation -> outcome on the true (simulator) curve.
`python -m src.evaluation.flows` writes outputs/evaluations/flow_report.json.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src import load_config, output_dir
from src.data.generator import true_demand_oracle, true_elasticity_oracle
from src.elasticity.simulator import demand_curve, point_elasticity
from src.optimizer.portfolio_optimizer import PortfolioOptimizer
from src.optimizer.price_optimizer import PriceOptimizer, objective_value
from src.utils.metrics import to_native

STAGES = ["1. Input", "2. Demand (Stage 1)", "3. Elasticity", "4. Guardrails", "5. Optimisation (Stage 2)", "6. True outcome"]


def _ctx(prop, room, channel, stay, lead, comp, current, inventory=None, event=0.0, **extra) -> dict:
    out = {"property_id": prop, "room_type": room, "channel": channel, "stay_date": stay, "lead_time": lead,
           "event_intensity": event, "competitor_adr": float(comp), "current_price": float(current),
           "offered_adr": float(current), **extra}
    if inventory is not None:
        out["remaining_inventory"] = inventory
    return out


def _portfolio(prop, rooms, stay, lead, cfg) -> list[dict]:
    out = []
    for room in rooms:
        comp = cfg["properties"][prop]["base_rate"] * cfg["room_types"][room]["rate_mult"]
        for channel, spec in cfg["channels"].items():
            out.append(_ctx(prop, room, channel, stay, lead, comp, round(comp * float(np.exp(spec["price_offset"])), 2)))
    return out


def flow_definitions(cfg: dict) -> list[dict]:
    return [
        {"id": "single_quote", "kind": "single", "title": "Single-quote pricing", "examples": [
            {"name": "City Centre, Standard, OTA: priced above market",
             "story": "Ordinary November Friday, 21 days out. We charge $205 against a $180 competitor with 30 rooms left.",
             "context": _ctx("P001", "Standard", "OTA", "2025-11-14", 21, 180, 205, 30)},
            {"name": "Beach Resort, Suite, Direct: event week, few rooms",
             "story": "Summer Saturday with a local event, 5 days out. Only 4 suites left and we charge $480 against $560.",
             "context": _ctx("P003", "Suite", "Direct", "2025-07-12", 5, 560, 480, 4, event=0.8)},
        ]},
        {"id": "portfolio", "kind": "portfolio", "title": "Portfolio with shared inventory", "examples": [
            {"name": "City Centre, 2 room types x 3 channels: spare rooms",
             "story": "Six rates priced together against 200 shared rooms.",
             "contexts": _portfolio("P001", ["Standard", "Deluxe"], "2025-11-14", 21, cfg), "inventory": 200},
            {"name": "City Centre, 3 room types x 3 channels: scarce rooms",
             "story": "Nine rates priced together against 110 shared rooms.",
             "contexts": _portfolio("P001", ["Standard", "Deluxe", "Suite"], "2025-11-14", 21, cfg), "inventory": 110},
        ]},
        {"id": "guardrails", "kind": "single", "title": "Guardrail conflicts and rate parity", "examples": [
            {"name": "Competitor crashes its rate: step cap beats competitor band",
             "story": "Competitor drops to $150 while we charge $260. The 20% daily cap and the competitor band cannot both hold. Both prices are above the range the model was trained on, "
                      "so the curve stops short of them and the demand error is larger.",
             "context": _ctx("P001", "Standard", "Direct", "2025-11-14", 21, 150, 260, 30)},
            {"name": "OTA quote with a Direct rate of $215: parity floor",
             "story": "The OTA rate may not undercut the $215 Direct rate.",
             "context": _ctx("P001", "Standard", "OTA", "2025-11-14", 21, 180, 220, 30, parity_reference_price=215.0)},
        ]},
    ]


class _OracleFeatures:
    """Lets the optimisers run on the true demand curve, to get the best achievable answer."""

    def __init__(self, features):
        self.complete = features.complete

    @staticmethod
    def transform(frame):
        return frame


class _OracleModel:
    def __init__(self, cfg):
        self.cfg = cfg

    def demand_grid(self, frame, prices):
        return true_demand_oracle(prices, frame, self.cfg)


def _pct(new: float, old: float) -> float:
    return float((new - old) / abs(old) * 100) if abs(old) > 1e-9 else 0.0


def run_single(example: dict, service, cfg: dict) -> dict:
    context = example["context"]
    frame = service.features.complete(pd.DataFrame([context]))
    row = frame.iloc[0]
    p0, comp = float(context["current_price"]), float(context["competitor_adr"])
    inventory, commission = float(row["remaining_inventory"]), float(row["commission_rate"])
    cost, capacity = float(row["marginal_cost"]), float(row["capacity"])
    low, high = service.features.price_support

    predicted = float(demand_curve(service.model, service.features, frame, np.array([p0]))[0])
    truth = float(true_demand_oracle(p0, frame, cfg)[0])
    curve_prices = np.linspace(low, high, 60) * comp
    curve = demand_curve(service.model, service.features, frame, curve_prices)

    elasticity = float(point_elasticity(service.model, service.features, frame, np.array([p0]),
                                        cfg["evaluation"]["elasticity_window"])[0])
    dml = float(service.dml.predict(frame)[0]) if service.dml else None
    true_elasticity = float(true_elasticity_oracle(p0, frame, cfg)[0])

    service.single.optimize(context)                                  # warm-up so latency excludes first-call setup
    start = time.perf_counter()
    result = service.single.optimize(context, "profit")
    latency = (time.perf_counter() - start) * 1000
    best, bounds = result["optimal"], result["bounds"]
    p_star = best["price"]

    grid = np.linspace(bounds["lo"], bounds["hi"], cfg["optimizer"]["brute_force_points"])
    model_values = objective_value("profit", grid, demand_curve(service.model, service.features, frame, grid),
                                   inventory, commission, cost, capacity)
    top = float(model_values.max())
    gap = max((top - best["objective_value"]) / abs(top) * 100, 0.0) if abs(top) > 1e-9 else 0.0

    def true_profit(prices):
        prices = np.atleast_1d(np.asarray(prices, float))
        demand = true_demand_oracle(prices[None, :], frame, cfg)[0]
        return objective_value("profit", prices, demand, inventory, commission, cost, capacity)

    before, after = (float(v) for v in true_profit([p0, p_star]))
    achievable = true_profit(grid)
    oracle_price, oracle_profit = float(grid[achievable.argmax()]), float(achievable.max())

    stages = {
        STAGES[0]: {"Current price ($)": p0, "Competitor rate ($)": comp, "Price / competitor": p0 / comp,
                    "Rooms left": inventory, "Lead time (days)": context["lead_time"]},
        STAGES[1]: {"Predicted demand at current price": predicted, "True demand at current price": truth,
                    "Demand error (%)": _pct(predicted, truth),
                    "Curve monotonicity violations": int((np.diff(curve) > cfg["evaluation"]["monotonicity_tolerance"]).sum())},
        STAGES[2]: {"Model elasticity": elasticity, "DML elasticity": dml, "True elasticity": true_elasticity,
                    "Model abs. error": abs(elasticity - true_elasticity),
                    "DML abs. error": abs(dml - true_elasticity) if dml is not None else None},
        STAGES[3]: {"Price floor ($)": bounds["lo"], "Floor set by": bounds["lo_source"],
                    "Price ceiling ($)": bounds["hi"], "Ceiling set by": bounds["hi_source"],
                    "Relaxed guardrails": ", ".join(bounds["relaxed"]) or "none"},
        STAGES[4]: {"Recommended price ($)": p_star, "Price change (%)": result["price_change_pct"],
                    "Expected rooms sold": best["expected_rooms_sold"], "Expected profit ($)": best["profit"],
                    "Active guardrails": ", ".join(result["active_guardrails"]) or "none",
                    "Gap to 500-point search (%)": gap, "Solve time (ms)": latency},
        STAGES[5]: {"True profit at current price ($)": before, "True profit at recommended price ($)": after,
                    "True profit change (%)": _pct(after, before), "Best achievable price ($)": oracle_price,
                    "Regret vs best achievable (%)": (oracle_profit - after) / abs(oracle_profit) * 100 if oracle_profit else 0.0},
    }
    return {
        "name": example["name"], "story": example["story"], "stages": stages,
        "summary": {"demand_abs_error_pct": abs(_pct(predicted, truth)), "elasticity_abs_error": abs(elasticity - true_elasticity),
                    "true_profit_before": before, "true_profit_after": after, "true_profit_oracle": oracle_profit,
                    "solve_ms": latency},
        "chart": {"price": curve_prices.tolist(), "predicted": curve.tolist(),
                  "true": true_demand_oracle(curve_prices[None, :], frame, cfg)[0].tolist(),
                  "current": p0, "recommended": p_star},
    }


def run_portfolio(example: dict, service, cfg: dict) -> dict:
    contexts, inventory = example["contexts"], float(example["inventory"])
    frame = service.features.complete(pd.DataFrame(contexts))
    current = frame["offered_adr"].to_numpy(float)
    commission, cost = frame["commission_rate"].to_numpy(float), frame["marginal_cost"].to_numpy(float)

    predicted = np.diag(service.model.demand_grid(service.features.transform(frame), np.tile(current, (len(frame), 1))))
    truth = true_demand_oracle(current, frame, cfg)
    elasticity = point_elasticity(service.model, service.features, frame, current, cfg["evaluation"]["elasticity_window"])
    true_elasticity = true_elasticity_oracle(current, frame, cfg)
    dml = service.dml.predict(frame) if service.dml else None

    service.portfolio.optimize(contexts, inventory)
    start = time.perf_counter()
    result = service.portfolio.optimize(contexts, inventory, "profit")
    latency = (time.perf_counter() - start) * 1000
    sheet = pd.DataFrame(result["allocations"])
    recommended = sheet["optimal_price"].to_numpy(float)

    def true_profit(prices):
        demand = true_demand_oracle(prices, frame, cfg)
        sold = demand * min(1.0, inventory / max(demand.sum(), 1e-9))
        return float(np.sum((prices * (1 - commission) - cost) * sold)), float(demand.sum())

    before, demand_before = true_profit(current)
    after, demand_after = true_profit(recommended)
    oracle = PortfolioOptimizer(_OracleModel(cfg), _OracleFeatures(service.features), cfg).optimize(contexts, inventory, "profit")
    best, _ = true_profit(np.array([a["optimal_price"] for a in oracle["allocations"]]))

    violations = 0
    for _, group in sheet.groupby("room_type"):
        price = dict(zip(group["channel"], group["optimal_price"]))
        violations += int(price["OTA"] < price["Direct"] - 0.01) + int(price["Direct"] < price["Corporate"] - 0.01)

    shadow = result["shadow_price_per_room"]
    stages = {
        STAGES[0]: {"Rates priced together": len(frame), "Shared rooms": inventory, "Mean current price ($)": float(current.mean())},
        STAGES[1]: {"Predicted demand at current prices": float(predicted.sum()), "True demand at current prices": float(truth.sum()),
                    "Total demand error (%)": _pct(predicted.sum(), truth.sum()),
                    "Mean abs. error per rate (%)": float(np.mean(np.abs(predicted - truth) / truth) * 100)},
        STAGES[2]: {"Mean model elasticity": float(elasticity.mean()),
                    "Mean DML elasticity": float(dml.mean()) if dml is not None else None,
                    "Mean true elasticity": float(true_elasticity.mean()),
                    "Model mean abs. error": float(np.mean(np.abs(elasticity - true_elasticity))),
                    "DML mean abs. error": float(np.mean(np.abs(dml - true_elasticity))) if dml is not None else None},
        STAGES[3]: {"Mean price floor ($)": float(sheet["price_floor"].mean()), "Mean price ceiling ($)": float(sheet["price_ceiling"].mean()),
                    "Parity violations in result": violations,
                    "Relaxed constraints": "; ".join(result["relaxed_constraints"]) or "none"},
        STAGES[4]: {"Mean recommended price ($)": float(recommended.mean()), "Expected demand": result["total_expected_demand"],
                    "Inventory binding": "yes" if result["inventory_binding"] else "no", "Feasible": "yes" if result["feasible"] else "no",
                    "Value of one more room ($)": shadow, "Expected profit ($)": result["totals"]["profit"], "Solve time (ms)": latency},
        STAGES[5]: {"True demand at recommended prices": demand_after, "True profit at current prices ($)": before,
                    "True profit at recommended prices ($)": after, "True profit change (%)": _pct(after, before),
                    "Regret vs best achievable (%)": (best - after) / abs(best) * 100 if best else 0.0},
    }
    return {
        "name": example["name"], "story": example["story"], "stages": stages,
        "summary": {"demand_abs_error_pct": float(np.mean(np.abs(predicted - truth) / truth) * 100),
                    "elasticity_abs_error": float(np.mean(np.abs(elasticity - true_elasticity))),
                    "true_profit_before": before, "true_profit_after": after, "true_profit_oracle": best, "solve_ms": latency,
                    "current_demand_exceeds_inventory": bool(demand_before > inventory)},
        "chart": {"rate": (sheet["room_type"] + " / " + sheet["channel"]).tolist(), "current": current.tolist(),
                  "recommended": recommended.tolist()},
    }


def _overall(examples: list[dict]) -> dict:
    s = [e["summary"] for e in examples]
    before, after, oracle = (sum(x[k] for x in s) for k in ("true_profit_before", "true_profit_after", "true_profit_oracle"))
    return {
        "Examples": len(s),
        "Mean demand error (%)": float(np.mean([x["demand_abs_error_pct"] for x in s])),
        "Mean elasticity abs. error": float(np.mean([x["elasticity_abs_error"] for x in s])),
        "True profit before ($)": float(before), "True profit after ($)": float(after),
        "True profit change (%)": _pct(after, before),
        "Regret vs best achievable (%)": float((oracle - after) / abs(oracle) * 100),
        "Examples that gained profit": int(sum(x["true_profit_after"] > x["true_profit_before"] + 1e-6 for x in s)),
        "Slowest solve (ms)": float(max(x["solve_ms"] for x in s)),
    }


def pipeline_metrics(out) -> dict:
    """Test-set metrics of the full pipeline, read from the evaluation reports."""
    load = lambda name: json.loads((out / "evaluations" / f"{name}_eval_report.json").read_text(encoding="utf-8"))
    s1, el, s2, e2e = load("stage1"), load("elasticity"), load("stage2"), load("e2e")
    champion = s1["models"][s1["champion"]]
    lift = e2e["policies"]["profit"]["lift_vs_historical"]
    return {
        "2. Demand (Stage 1)": {"Test WQL": champion["test"]["wql"],
                                "Monotonicity violations (%)": champion["monotonicity_test"]["violation_rate_pct"]},
        "3. Elasticity": {"Model MAE": el["methods"]["stage1_simulated"]["mae"], "DML MAE": el["methods"]["causal_dml"]["mae"],
                          "Naive regression MAE": el["methods"]["naive_ols_segment"]["mae"]},
        "5. Optimisation (Stage 2)": {"Single-quote p95 (ms)": s2["single_context"]["latency_ms"]["p95"],
                                      "Portfolio p95 (ms)": s2["portfolio"]["latency_ms"]["p95"],
                                      "Portfolio cases feasible (%)": s2["portfolio"]["feasible_rate_pct"]},
        "6. True outcome": {"Profit lift (%)": lift["contribution_profit_lift_pct"], "Gross RevPAR lift (%)": lift["gross_revpar_lift_pct"],
                            "Regret vs oracle policy (%)": e2e["policies"]["profit"]["regret"]["pct_of_oracle"],
                            "Doubly robust lift (%)": e2e["off_policy_profit"]["dr_lift_pct"],
                            "Profit lift with parity, same moment (%)": e2e["parity"]["same_moment"]["with_parity"]["contribution_profit_lift_pct"]},
    }


def run_flows(service, cfg: dict, out) -> dict:
    flows = []
    for flow in flow_definitions(cfg):
        runner = run_single if flow["kind"] == "single" else run_portfolio
        examples = [runner(example, service, cfg) for example in flow["examples"]]
        flows.append({"id": flow["id"], "kind": flow["kind"], "title": flow["title"], "examples": examples,
                      "overall": _overall(examples)})
    return to_native({
        "model": service.name, "flows": flows,
        "overall_examples": _overall([e for f in flows for e in f["examples"]]),
        "overall_pipeline": pipeline_metrics(out),
    })


def write_flow_report(cfg: dict, out) -> dict:
    from api.app import PricingService

    report = run_flows(PricingService(cfg, out), cfg, out)
    (out / "evaluations" / "flow_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    config = load_config()
    write_flow_report(config, output_dir(config))
