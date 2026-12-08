"""Stage 2 evaluation: convergence, optimality gap, latency, guardrail activation and shadow-price sanity."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.optimizer.portfolio_optimizer import PortfolioOptimizer
from src.optimizer.price_optimizer import PriceOptimizer, objective_value, optimize_batch
from src.utils.metrics import save_json

CONTEXT_KEYS = ["property_id", "room_type", "channel", "stay_date", "lead_time", "event_intensity", "competitor_adr",
                "remaining_inventory", "capacity", "commission_rate", "marginal_cost", "trailing_demand"]


def _percentiles(values) -> dict:
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 95, 99)}


def to_context(row: dict) -> dict:
    context = {k: row[k] for k in CONTEXT_KEYS if k in row}
    context["stay_date"] = str(pd.Timestamp(row["stay_date"]).date())
    context["current_price"] = float(row["offered_adr"])
    context["offered_adr"] = float(row["offered_adr"])
    return context


def portfolio_case(row: dict, features, cfg: dict) -> list[dict]:
    """Expand one test row into every room type x channel of that property and stay date."""
    base_ratio = row["competitor_adr"] / (cfg["properties"][row["property_id"]]["base_rate"] * cfg["room_types"][row["room_type"]]["rate_mult"])
    contexts = []
    for room, spec in cfg["room_types"].items():
        comp = cfg["properties"][row["property_id"]]["base_rate"] * spec["rate_mult"] * base_ratio
        for channel, channel_spec in cfg["channels"].items():
            contexts.append({
                "property_id": row["property_id"], "room_type": room, "channel": channel,
                "stay_date": str(pd.Timestamp(row["stay_date"]).date()), "lead_time": int(row["lead_time"]),
                "event_intensity": float(row["event_intensity"]), "competitor_adr": round(float(comp), 2),
                "current_price": round(float(comp * np.exp(channel_spec["price_offset"])), 2),
                "offered_adr": round(float(comp * np.exp(channel_spec["price_offset"])), 2),
            })
    return contexts


def evaluate_stage2(model, features, test: pd.DataFrame, cfg: dict, out: Path) -> dict:
    ev = cfg["evaluation"]
    frame = features.complete(test)
    optimizer = PriceOptimizer(model, features, cfg)
    objective = cfg["optimizer"]["default_objective"]
    sample = frame.sample(min(ev["stage2_single_contexts"], len(frame)), random_state=cfg["seed"]).reset_index(drop=True)
    optimizer.optimize(to_context(sample.iloc[0].to_dict()), objective)          # warm-up, excluded from timing

    results, latency = [], []
    for row in sample.to_dict("records"):
        context = to_context(row)
        start = time.perf_counter()
        results.append(optimizer.optimize(context, objective))
        latency.append((time.perf_counter() - start) * 1000)

    # Optimality gap versus an ultra-fine brute force over the same feasible interval.
    lo = np.array([r["bounds"]["lo"] for r in results])
    hi = np.array([r["bounds"]["hi"] for r in results])
    prices = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, cfg["optimizer"]["brute_force_points"])[None, :]
    demand = model.demand_grid(features.transform(sample), prices)
    col = lambda name: sample[name].to_numpy(float)[:, None]
    brute = objective_value(objective, prices, demand, col("remaining_inventory"), col("commission_rate"),
                            col("marginal_cost"), col("capacity")).max(axis=1)
    solved = np.array([r["optimal"]["objective_value"] for r in results])
    gap = (brute - solved) / np.maximum(np.abs(brute), 1.0) * 100

    batch_frame = frame.sample(min(ev["stage2_batch_contexts"], len(frame)), random_state=cfg["seed"] + 1).reset_index(drop=True)
    batch_features = features.transform(batch_frame)
    batch_latency = []
    for _ in range(3):
        start = time.perf_counter()
        batch = optimize_batch(lambda p: model.demand_grid(batch_features, p), batch_frame, cfg, objective)
        batch_latency.append((time.perf_counter() - start) * 1000)

    names = ["cost_floor", "brand_floor", "brand_ceiling", "parity", "step_cap", "competitor_band", "inventory"]
    guardrails = {n: float(np.mean([n in a for a in batch["active"]]) * 100) for n in names}
    guardrails["any_active"] = float(np.mean([bool(a) for a in batch["active"]]) * 100)
    guardrails["any_relaxed"] = float(np.mean([bool(r) for r in batch["relaxed"]]) * 100)
    for name in names[:-1]:
        guardrails[f"relaxed_{name}"] = float(np.mean([name in r for r in batch["relaxed"]]) * 100)

    change = ((batch["price"] - batch_frame["offered_adr"]) / batch_frame["offered_adr"]).to_numpy()
    max_step = cfg["optimizer"]["max_step_change"]
    dispersion = {
        "mean_abs_change_pct": float(np.abs(change).mean() * 100),
        "price_up_pct": float((change > 0.005).mean() * 100),
        "price_down_pct": float((change < -0.005).mean() * 100),
        "abs_change_percentiles_pct": {f"p{q}": float(np.percentile(np.abs(change), q) * 100) for q in (25, 50, 75, 95, 99)},
        "jumps_beyond_step_cap_pct": float((np.abs(change) > max_step + 1e-6).mean() * 100),
        "histogram": dict(zip(("counts", "edges"), (a.tolist() for a in np.histogram(change * 100, bins=30)))),
    }

    portfolio = PortfolioOptimizer(model, features, cfg)
    cases, portfolio_latency = [], []
    portfolio_rows = frame.sample(min(ev["stage2_portfolio_cases"], len(frame)), random_state=cfg["seed"] + 2)
    for i, row in enumerate(portfolio_rows.to_dict("records")):
        contexts = portfolio_case(row, features, cfg)
        completed = features.complete(pd.DataFrame(contexts))
        current = model.demand_grid(features.transform(completed), completed["offered_adr"].to_numpy()[:, None]).sum()
        load = (0.75, 0.95, 1.8)[i % 3]                      # tight, near and slack capacity
        start = time.perf_counter()
        result = portfolio.optimize(contexts, float(max(current * load, 1.0)), objective)
        portfolio_latency.append((time.perf_counter() - start) * 1000)
        cases.append({
            "load_factor": load, "binding": result["inventory_binding"], "feasible": result["feasible"],
            "converged": result["converged"], "solver": result["solver"], "shadow_price": result["shadow_price_per_room"],
            "inventory_excess": max(result["total_expected_demand"] - result["total_inventory"], 0.0),
        })
    cases_df = pd.DataFrame(cases)
    binding = cases_df[cases_df["binding"] & cases_df["feasible"]]
    slack = cases_df[~cases_df["binding"]]

    report = {
        "objective": objective,
        "single_context": {
            "n": len(results),
            "convergence_rate_pct": float(np.mean([r["converged"] for r in results]) * 100),
            "optimality_gap_pct": {"mean": float(gap.mean()), "p95": float(np.percentile(gap, 95)), "max": float(gap.max()),
                                   "within_0_5pct": float((gap <= 0.5).mean() * 100)},
            "latency_ms": _percentiles(latency),
        },
        "batch": {"n": len(batch_frame), "total_ms": float(np.median(batch_latency)),
                  "per_context_ms": float(np.median(batch_latency) / len(batch_frame))},
        "guardrail_activation_pct": guardrails,
        "price_change_audit": dispersion,
        "portfolio": {
            "cases": len(cases_df),
            "feasible_rate_pct": float(cases_df["feasible"].mean() * 100),
            "convergence_rate_pct_feasible": float(cases_df[cases_df["feasible"]]["converged"].mean() * 100) if cases_df["feasible"].any() else None,
            "binding_cases": int(len(binding)),
            "max_inventory_excess_feasible": float(cases_df[cases_df["feasible"]]["inventory_excess"].max()) if cases_df["feasible"].any() else None,
            "shadow_price": {
                "nonnegative_pct": float((cases_df.loc[cases_df["feasible"], "shadow_price"] >= 0).mean() * 100),
                "zero_when_slack_pct": float((slack["shadow_price"] == 0).mean() * 100) if len(slack) else None,
                "positive_when_binding_pct": float((binding["shadow_price"] > 0).mean() * 100) if len(binding) else None,
                "mean_when_binding": float(binding["shadow_price"].mean()) if len(binding) else None,
            },
            "latency_ms": _percentiles(portfolio_latency),
        },
    }
    save_json(report, out / "evaluations" / "stage2_eval_report.json")
    cases_df.to_csv(out / "evaluations" / "stage2_portfolio_cases.csv", index=False)
    return report
