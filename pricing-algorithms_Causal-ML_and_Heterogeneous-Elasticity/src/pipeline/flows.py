"""End-to-end worked flows (>= 2 examples each) with metrics at every stage.

Used by the Streamlit "End-to-End Flow" tab and by scripts/update_readme.py, so both always show the same numbers.

Flows
  1. Elasticity & demand-curve flow: guest session -> estimate (6 models vs truth) -> demand curve -> best price -> regret.
  2. Property pricing flow: inventory/competitor scenario -> constrained optimiser -> Historical vs Biased vs Causal.
  3. Promo targeting flow: session -> meta-learner + forest CATE -> break-even test -> TARGET / DON'T, checked vs truth.
  4. Serving flow: the same examples through the service layer (API logic) with latency.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.data.generator import TIERS, true_elasticity, true_tau
from src.optimization.price_optimizer import (build_cells, cell_scenario_frame, default_states, simulate_counterfactual)
from src.pipeline import service
from src.pipeline.model_store import ModelStore, frame_from_records
from src.utils.gpu_utils import load_config

CFG = load_config()
FLOW_MODELS = ["Biased XGBoost", "LinearDML", "CausalForestDML", "OrthoIV", "DeepIV"]

PRICING_EXAMPLES: list[dict[str, Any]] = [
    {"name": "A - Leisure early-booker via OTA", "session": {
        "room_tier": "Deluxe", "channel": "OTA", "lead_time_days": 60, "is_business": 0, "loyalty_tier": 0,
        "competitor_adr": 235, "occupancy_on_books": 0.55}},
    {"name": "B - Business last-minute via Corporate GDS", "session": {
        "room_tier": "Executive Suite", "channel": "Corporate GDS", "lead_time_days": 2, "is_business": 1, "loyalty_tier": 3,
        "competitor_adr": 365, "occupancy_on_books": 0.85}},
]

PROPERTY_SCENARIOS: list[dict[str, Any]] = [
    {"name": "A - Peak weekday, tight inventory", "inventory": {"Standard": 70, "Deluxe": 45, "Executive Suite": 15, "Presidential": 3},
     "comp_mult": 1.10, "demand_mult": 1.30, "ota": 0.16, "occ": 0.85},
    {"name": "B - Soft shoulder night, costly OTA mix", "inventory": dict(CFG["hotel"]["capacity"]),
     "comp_mult": 0.90, "demand_mult": 0.80, "ota": 0.20, "occ": 0.50},
]

PROMO_EXAMPLES: list[dict[str, Any]] = [
    {"name": "A - Leisure, OTA, 60-day window, soft occupancy", "session": {
        "room_tier": "Standard", "channel": "OTA", "lead_time_days": 60, "is_business": 0, "loyalty_tier": 0,
        "occupancy_on_books": 0.45}},
    {"name": "B - Business, GDS, 2-day window, loyal, high occupancy", "session": {
        "room_tier": "Executive Suite", "channel": "Corporate GDS", "lead_time_days": 2, "is_business": 1, "loyalty_tier": 3,
        "occupancy_on_books": 0.88}},
]


def _profit_curve(prices: np.ndarray, ref: float, eps: float, hk: float, comm: float) -> np.ndarray:
    return (prices * (1 - comm) - hk) * (prices / ref) ** eps


def elasticity_flow(store: ModelStore) -> list[dict[str, Any]]:
    """Per example: truth, 5 model estimates (+CI), demand curves, chosen prices and profit regret under the truth."""
    out = []
    for ex in PRICING_EXAMPLES:
        s = ex["session"]
        df = frame_from_records([s], store.cfg)
        truth = float(true_elasticity(df)[0])
        ref = float(df["price_ref"].iloc[0])
        hk = store.cfg["hotel"]["housekeeping_cost"][s["room_tier"]]
        comm = store.cfg["hotel"]["commission"][s["channel"]]
        grid = np.linspace(0.7 * ref, 1.4 * ref, 71)
        true_profit = _profit_curve(grid, ref, truth, hk, comm)
        best_true = float(grid[true_profit.argmax()])
        rows, curves = [], {"Truth": (truth_curve := (grid / ref) ** truth)}
        for m in FLOW_MODELS:
            p = store.elasticity(df, m)
            e, lo, hi = float(p["eps"].iloc[0]), float(p["lo"].iloc[0]), float(p["hi"].iloc[0])
            price = float(grid[_profit_curve(grid, ref, min(e, 5.0), hk, comm).argmax()]) if e < -1.0 else float(grid[-1])
            realised = float(_profit_curve(np.array([price]), ref, truth, hk, comm)[0])
            regret = 100 * (1 - realised / float(true_profit.max()))
            rows.append({"model": m, "eps": e, "lo": None if np.isnan(lo) else lo, "hi": None if np.isnan(hi) else hi,
                         "abs_error": abs(e - truth), "chosen_price": round(price, 2), "profit_regret_pct": regret,
                         "ci_covers_truth": None if np.isnan(lo) else bool(lo <= truth <= hi)})
            curves[m] = (grid / ref) ** e
        out.append({"name": ex["name"], "session": s, "true_eps": truth, "reference_price": ref, "best_price_true": best_true,
                    "models": rows, "grid": grid.tolist(), "curves": {k: np.asarray(v).tolist() for k, v in curves.items()}})
    return out


def property_flow(store: ModelStore) -> list[dict[str, Any]]:
    cfg = store.cfg
    out = []
    for sc in PROPERTY_SCENARIOS:
        comp = {t: cfg["hotel"]["base_adr"][t] * sc["comp_mult"] for t in TIERS}
        commission = {**cfg["hotel"]["commission"], "OTA": sc["ota"]}
        body = {"model": "OrthoIV", "remaining_inventory": {k: float(v) for k, v in sc["inventory"].items()},
                "competitor_rates": comp, "channel_commission": {"OTA": sc["ota"]}, "demand_multiplier": sc["demand_mult"],
                "occupancy_on_books": sc["occ"]}
        t0 = time.perf_counter()
        api = service.optimize_property(store, body)
        solve_ms = (time.perf_counter() - t0) * 1000
        states = default_states(cfg, comp, {k: float(v) for k, v in sc["inventory"].items()})
        scen = cell_scenario_frame(states, comp, sc["occ"], cfg)
        biased = store.elasticity(scen, "Biased XGBoost")["eps"].to_numpy()
        causal = np.clip(store.elasticity(scen, "OrthoIV")["eps"].to_numpy(), -6, 3)
        sim, _ = simulate_counterfactual(states, scen, {"Biased ML Pricing": biased, "Causal ML Pricing (OrthoIV)": causal}, cfg,
                                         demand_multiplier=sc["demand_mult"], commission=commission)
        out.append({"name": sc["name"], "scenario": sc, "solve_ms": solve_ms, "status": api["solver_status"],
                    "flags": api["flags"], "tiers": api["tiers"], "totals": api["totals"],
                    "policies": sim[["policy", "revpar", "adr", "occupancy", "net_margin", "net_profit", "revpar_lift_pct",
                                     "profit_lift_pct"] + [c for c in sim.columns if c.startswith("P_")]].to_dict("records")})
    return out


def promo_flow(store: ModelStore, discount_pct: float = 10.0) -> list[dict[str, Any]]:
    out = []
    h = store.cfg["hotel"]
    for ex in PROMO_EXAMPLES:
        s = ex["session"]
        res = service.promo_cate(store, {"discount_pct": discount_pct, "sessions": [s]})["predictions"][0]
        df = frame_from_records([s], store.cfg)
        tau_true = float(true_tau(df)[0])
        adr = float(np.exp(df["ln_price"].iloc[0]))
        hk, cm = h["housekeeping_cost"][s["room_tier"]], h["commission"][s["channel"]]
        d_adr = adr * (1 - discount_pct / 100)
        margin_now, margin_disc = adr - (hk + cm * adr), d_adr - (hk + cm * d_adr)
        true_gain = margin_disc * np.exp(tau_true) - margin_now
        correct = (true_gain > 0) == res["recommend_discount"]
        out.append({"name": ex["name"], "session": s, "adr": adr, "tau_true": tau_true, "tau_xlearner": res["cate_log_demand_xlearner"],
                    "tau_forest": res["cate_log_demand_forest"], "forest_ci95": res["forest_ci95"], "breakeven": res["breakeven_cate"],
                    "decision": res["decision"], "confident": res["confident"], "true_margin_gain_per_booking": float(true_gain),
                    "truth_says_target": bool(true_gain > 0), "decision_correct": bool(correct)})
    return out


def serving_flow(store: ModelStore) -> list[dict[str, Any]]:
    """Latency of the API business logic for each example (what POST /api/v1/* executes)."""
    rows = []
    for ex in PRICING_EXAMPLES:
        t = time.perf_counter()
        r = service.predict_elasticity(store, {"model": "OrthoIV", "sessions": [ex["session"]], "n_grid": 13})
        rows.append({"example": ex["name"], "endpoint": "POST /api/v1/elasticity/predict", "ms": (time.perf_counter() - t) * 1000,
                     "elasticity": r["predictions"][0]["elasticity"]})
    for sc in PROPERTY_SCENARIOS:
        t = time.perf_counter()
        service.optimize_property(store, {"remaining_inventory": {k: float(v) for k, v in sc["inventory"].items()},
                                          "demand_multiplier": sc["demand_mult"]})
        rows.append({"example": sc["name"], "endpoint": "POST /api/v1/pricing/optimize", "ms": (time.perf_counter() - t) * 1000,
                     "elasticity": None})
    for ex in PROMO_EXAMPLES:
        t = time.perf_counter()
        service.promo_cate(store, {"sessions": [ex["session"]]})
        rows.append({"example": ex["name"], "endpoint": "POST /api/v1/promo/cate", "ms": (time.perf_counter() - t) * 1000,
                     "elasticity": None})
    return rows


def overall_metrics(M: dict[str, Any], pricing: list[dict], prop: list[dict], promo: list[dict]) -> dict[str, Any]:
    el = {r["model"]: r for r in M["elasticity"]}
    sim = {r["policy"]: r for r in M["pricing_simulation"]}
    causal = next(v for k, v in sim.items() if k.startswith("Causal ML Pricing (OrthoIV"))
    biased = next(v for k, v in sim.items() if k.startswith("Biased"))
    refs = M["refutations"]
    passed = sum(all(r[k]["passed"] for k in ("placebo", "random_common_cause", "subset")) for r in refs)
    xl = next(r for r in M["promo_cate"] if r["model"] == "X-Learner")
    return {
        "rmse_biased": el["Biased XGBoost"]["rmse"], "rmse_orthoiv": el["OrthoIV"]["rmse"], "rmse_deepiv": el["DeepIV"]["rmse"],
        "rmse_reduction_pct": 100 * (1 - el["OrthoIV"]["rmse"] / el["Biased XGBoost"]["rmse"]),
        "bias_biased_pct": el["Biased XGBoost"]["bias_pct"], "bias_orthoiv_pct": el["OrthoIV"]["bias_pct"],
        "ci_coverage_orthoiv": el["OrthoIV"]["ci_coverage_95"], "refutations_passed": f"{passed}/{len(refs)} models",
        "revpar_lift_causal_pct": causal["revpar_lift_pct"], "revpar_lift_biased_pct": biased["revpar_lift_pct"],
        "profit_lift_causal_pct": causal["profit_lift_pct"], "xlearner_rmse": xl["rmse"],
        "mean_example_abs_error_orthoiv": float(np.mean([next(m for m in e["models"] if m["model"] == "OrthoIV")["abs_error"] for e in pricing])),
        "mean_example_abs_error_biased": float(np.mean([next(m for m in e["models"] if m["model"] == "Biased XGBoost")["abs_error"] for e in pricing])),
        "mean_example_regret_causal_pct": float(np.mean([next(m for m in e["models"] if m["model"] == "OrthoIV")["profit_regret_pct"] for e in pricing])),
        "mean_example_regret_biased_pct": float(np.mean([next(m for m in e["models"] if m["model"] == "Biased XGBoost")["profit_regret_pct"] for e in pricing])),
        "property_profit_lift_pct": [next(p for p in s["policies"] if "OrthoIV" in p["policy"])["profit_lift_pct"] for s in prop],
        "promo_decisions_correct": f"{sum(p['decision_correct'] for p in promo)}/{len(promo)}",
        "gpu": M["hardware"]["device_name"], "total_train_seconds": float(sum(M["timings_s"].values())),
    }


def compute_all(store: ModelStore, M: dict[str, Any]) -> dict[str, Any]:
    pricing, prop, promo = elasticity_flow(store), property_flow(store), promo_flow(store)
    return {"pricing": pricing, "property": prop, "promo": promo, "serving": serving_flow(store),
            "overall": overall_metrics(M, pricing, prop, promo)}
