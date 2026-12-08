"""End-to-end counterfactual policy evaluation: oracle simulator, kernel IPS / doubly robust and regret."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.generator import true_demand_oracle
from src.evaluation.parity_eval import evaluate_parity
from src.evaluation.stage2_eval import to_context
from src.optimizer.price_optimizer import OBJECTIVES, PriceOptimizer, objective_value, optimize_batch
from src.utils.metrics import kernel_ips_dr, pct_lift, save_json


def policy_outcomes(price: np.ndarray, frame: pd.DataFrame, cfg: dict) -> dict:
    """Realised (oracle expected) business KPIs when `price` is charged."""
    demand = true_demand_oracle(price, frame, cfg)
    sold = np.minimum(demand, frame["remaining_inventory"].to_numpy(float))
    commission = frame["commission_rate"].to_numpy(float)
    cost = frame["marginal_cost"].to_numpy(float)
    capacity = frame["capacity"].to_numpy(float)
    gross = price * sold
    net = gross * (1 - commission)
    return {
        "gross_revpar": float(gross.sum() / capacity.sum()),
        "net_revpar": float(net.sum() / capacity.sum()),
        "contribution_profit": float((net - cost * sold).sum()),
        "occupancy_rate": float(sold.sum() / capacity.sum()),     # share of capacity booked per snapshot-segment
        "adr": float(gross.sum() / sold.sum()),
        "rooms_sold": float(sold.sum()),
    }


def compare(policy: dict, baseline: dict) -> dict:
    return {
        "gross_revpar_lift_pct": pct_lift(policy["gross_revpar"], baseline["gross_revpar"]),
        "net_revpar_lift_pct": pct_lift(policy["net_revpar"], baseline["net_revpar"]),
        "contribution_profit_lift_pct": pct_lift(policy["contribution_profit"], baseline["contribution_profit"]),
        "occupancy_change_pts": float((policy["occupancy_rate"] - baseline["occupancy_rate"]) * 100),
        "adr_change_pct": pct_lift(policy["adr"], baseline["adr"]),
    }


def evaluate_e2e(champion: str, models: dict, features, test: pd.DataFrame, cfg: dict, out: Path) -> dict:
    frame = features.complete(test)
    X = features.transform(frame)
    model = models[champion]
    baseline_price = frame["offered_adr"].to_numpy(float)
    baseline = policy_outcomes(baseline_price, frame, cfg)
    oracle_fn = lambda p: true_demand_oracle(p, frame, cfg)

    policies, prices_by_objective, oracle_by_objective = {}, {}, {}
    value_key = {"profit": "contribution_profit", "revpar": "gross_revpar", "net_revpar": "net_revpar"}
    for objective in OBJECTIVES:
        pipeline = optimize_batch(lambda p: model.demand_grid(X, p), frame, cfg, objective)
        oracle = optimize_batch(oracle_fn, frame, cfg, objective)
        chosen = pipeline["price"].to_numpy()
        prices_by_objective[objective], oracle_by_objective[objective] = chosen, oracle["price"].to_numpy()
        outcome = policy_outcomes(chosen, frame, cfg)
        best = policy_outcomes(oracle["price"].to_numpy(), frame, cfg)
        key = value_key[objective]
        gain = best[key] - baseline[key]
        policies[objective] = {
            "pipeline": outcome, "oracle_optimal": best,
            "lift_vs_historical": compare(outcome, baseline), "oracle_lift_vs_historical": compare(best, baseline),
            "regret": {
                "metric": key, "absolute": float(best[key] - outcome[key]),
                "pct_of_oracle": float((best[key] - outcome[key]) / best[key] * 100),
                "share_of_achievable_gain_captured_pct": float((outcome[key] - baseline[key]) / gain * 100) if gain > 0 else None,
            },
        }

    # Regret of every candidate model shows how Stage 1 estimation error turns into lost profit.
    oracle_profit = policies["profit"]["oracle_optimal"]["contribution_profit"]
    by_model = {}
    for name, candidate in models.items():
        chosen = optimize_batch(lambda p: candidate.demand_grid(X, p), frame, cfg, "profit")["price"].to_numpy()
        profit = policy_outcomes(chosen, frame, cfg)["contribution_profit"]
        by_model[name] = {"contribution_profit_lift_pct": pct_lift(profit, baseline["contribution_profit"]),
                          "profit_regret": float(oracle_profit - profit),
                          "profit_regret_pct": float((oracle_profit - profit) / oracle_profit * 100)}

    # Off-policy estimators use only logged outcomes, prices and propensities.
    comp = frame["competitor_adr"].to_numpy(float)
    inventory = frame["remaining_inventory"].to_numpy(float)
    commission, cost = frame["commission_rate"].to_numpy(float), frame["marginal_cost"].to_numpy(float)
    capacity = frame["capacity"].to_numpy(float)
    target = prices_by_objective["profit"]
    profit_of = lambda p, d: objective_value("profit", p, d, inventory, commission, cost, capacity)
    reward = profit_of(baseline_price, frame["demand"].to_numpy(float))
    dm_logged = profit_of(baseline_price, model.demand_grid(X, baseline_price[:, None])[:, 0])
    dm_target = profit_of(target, model.demand_grid(X, target[:, None])[:, 0])
    off_policy = kernel_ips_dr(reward, baseline_price / comp, target / comp, frame["price_density"].to_numpy(float),
                               dm_logged, dm_target, cfg["evaluation"]["e2e_ips_bandwidth"])
    off_policy["ips_lift_pct"] = pct_lift(off_policy["ips_value"], off_policy["logged_value"])
    off_policy["dr_lift_pct"] = pct_lift(off_policy["dr_value"], off_policy["logged_value"])
    off_policy["oracle_value"] = float(policies["profit"]["pipeline"]["contribution_profit"] / len(frame))

    segments = []
    for channel in cfg["channels"]:
        mask = (frame["channel"] == channel).to_numpy()
        part = frame[mask].reset_index(drop=True)
        segments.append({"channel": channel, "n": int(mask.sum()),
                         **compare(policy_outcomes(target[mask], part, cfg), policy_outcomes(baseline_price[mask], part, cfg))})

    # Randomised price tests are poor prices by design; this removes them from the baseline comparison.
    rule = ~frame["is_price_test"].to_numpy(bool)
    rule_part = frame[rule].reset_index(drop=True)
    rule_only = {"n": int(rule.sum()),
                 **compare(policy_outcomes(target[rule], rule_part, cfg), policy_outcomes(baseline_price[rule], rule_part, cfg))}

    parity = evaluate_parity(model, features, frame, cfg, policy_outcomes, compare)

    # Flow check: one raw context through the live single-request path.
    raw = to_context(frame.iloc[0].to_dict())
    raw.pop("trailing_demand", None)
    single = PriceOptimizer(model, features, cfg).optimize(raw, "profit")
    checks = {
        "price_is_finite": bool(np.isfinite(single["optimal"]["price"])),
        "price_within_bounds": bool(single["bounds"]["lo"] - 0.01 <= single["optimal"]["price"] <= single["bounds"]["hi"] + 0.01),
        "demand_non_negative": bool(single["optimal"]["expected_demand"] >= 0),
        "objective_not_worse_than_current_when_current_feasible": bool(
            not (single["bounds"]["lo"] <= single["current"]["price"] <= single["bounds"]["hi"])
            or single["optimal"]["objective_value"] >= single["current"]["objective_value"] - 1e-6),
    }

    report = {
        "champion": champion, "test_rows": len(frame), "baseline_historical": baseline, "policies": policies,
        "lift_excluding_price_tests": rule_only, "parity": parity, "regret_by_model": by_model, "off_policy_profit": off_policy, "segment_lift_profit_objective": segments,
        "flow_check": {"checks": checks, "passed": all(checks.values())},
        "notes": "Oracle KPIs use min(expected demand, remaining inventory) per snapshot-segment. Lift is measured inside "
                 "a synthetic simulator and is not a forecast of real-world lift.",
    }
    save_json(report, out / "evaluations" / "e2e_eval_report.json")
    pd.DataFrame([{"objective": o, **v["lift_vs_historical"], "regret_pct_of_oracle": v["regret"]["pct_of_oracle"]}
                  for o, v in policies.items()]).to_csv(out / "evaluations" / "e2e_policy_lift.csv", index=False)
    return report
