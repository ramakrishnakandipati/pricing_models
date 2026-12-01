"""Business-logic layer shared by the Flask API and the Streamlit UI (validation + inference + optimisation)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.generator import CHANNELS, TIERS
from src.optimization.price_optimizer import (build_cells, cell_scenario_frame, default_states, evaluate_prices,
                                              optimize_prices)
from src.pipeline.model_store import DEFAULT_MODEL, ELASTICITY_MODELS, ModelStore, frame_from_records
from src.utils.gpu_utils import load_config


class ValidationError(ValueError):
    def __init__(self, details: list[str]) -> None:
        super().__init__("; ".join(details))
        self.details = details


def _num(d: dict[str, Any], key: str, lo: float, hi: float, errs: list[str], required: bool = True, where: str = "") -> None:
    if key not in d or d[key] is None:
        if required:
            errs.append(f"{where}{key}: required")
        return
    try:
        v = float(d[key])
    except (TypeError, ValueError):
        errs.append(f"{where}{key}: must be numeric")
        return
    if not (lo <= v <= hi) or v != v:
        errs.append(f"{where}{key}: must be within [{lo}, {hi}]")


def validate_session(r: Any, idx: int = 0) -> list[str]:
    w = f"sessions[{idx}]."
    if not isinstance(r, dict):
        return [f"sessions[{idx}]: must be an object"]
    errs: list[str] = []
    if r.get("room_tier") not in TIERS:
        errs.append(f"{w}room_tier: must be one of {TIERS}")
    if r.get("channel") not in CHANNELS:
        errs.append(f"{w}channel: must be one of {CHANNELS}")
    if r.get("is_business") not in (0, 1, True, False):
        errs.append(f"{w}is_business: must be 0/1")
    _num(r, "lead_time_days", 0, 365, errs, True, w)
    _num(r, "loyalty_tier", 0, 3, errs, False, w)
    _num(r, "competitor_adr", 20, 10000, errs, False, w)
    _num(r, "occupancy_on_books", 0, 1, errs, False, w)
    _num(r, "length_of_stay", 1, 60, errs, False, w)
    _num(r, "current_price", 20, 10000, errs, False, w)
    _num(r, "seasonality_index", 0.3, 2.0, errs, False, w)
    _num(r, "day_of_week", 0, 6, errs, False, w)
    return errs


def parse_sessions(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, dict):
        raise ValidationError(["body must be a JSON object"])
    sessions = body.get("sessions", [body] if "room_tier" in body else None)
    if sessions is None:
        raise ValidationError(["provide 'sessions' (list) or a single session object"])
    if not isinstance(sessions, list) or not sessions:
        raise ValidationError(["sessions: must be a non-empty list"])
    if len(sessions) > 5000:
        raise ValidationError(["sessions: at most 5000 per request"])
    errs: list[str] = []
    for i, s in enumerate(sessions):
        errs += validate_session(s, i)
    if errs:
        raise ValidationError(errs)
    return sessions


def _model_name(body: dict[str, Any]) -> str:
    m = body.get("model", DEFAULT_MODEL)
    if m not in ELASTICITY_MODELS:
        raise ValidationError([f"model: must be one of {ELASTICITY_MODELS}"])
    return m


# ----------------------------------------------------------------------------------------------
def predict_elasticity(store: ModelStore, body: dict[str, Any]) -> dict[str, Any]:
    sessions = parse_sessions(body)
    model = _model_name(body)
    n_grid = int(body.get("n_grid", 13))
    if not 3 <= n_grid <= 101:
        raise ValidationError(["n_grid: must be within [3, 101]"])
    lo_f, hi_f = body.get("price_range", [0.7, 1.4])
    df = frame_from_records(sessions, store.cfg)
    pred = store.elasticity(df, model)
    out = []
    for i, s in enumerate(sessions):
        ref = float(df["price_ref"].iloc[i])
        cur = s.get("current_price")
        center = float(cur) if cur is not None else ref
        prices = np.linspace(center * lo_f, center * hi_f, n_grid)
        e, lo, hi = float(pred["eps"].iloc[i]), float(pred["lo"].iloc[i]), float(pred["hi"].iloc[i])
        curve = []
        for p in prices:
            r = (p / center)
            curve.append({"price": round(float(p), 2), "relative_demand": float(r ** e),
                          "relative_demand_lo": None if np.isnan(lo) else float(r ** (hi if p >= center else lo)),
                          "relative_demand_hi": None if np.isnan(hi) else float(r ** (lo if p >= center else hi)),
                          "relative_revenue": float(p / center * r ** e)})
        revs = [c["relative_revenue"] for c in curve]
        out.append({"elasticity": e, "ci95": [None if np.isnan(lo) else lo, None if np.isnan(hi) else hi],
                    "reference_price": round(center, 2), "inelastic": bool(e >= -1.0),
                    "revenue_maximising_price_on_grid": curve[int(np.argmax(revs))]["price"],
                    "demand_curve": curve})
    return {"model": model, "n": len(out), "predictions": out}


def optimize_property(store: ModelStore, body: dict[str, Any]) -> dict[str, Any]:
    cfg = store.cfg
    if not isinstance(body, dict):
        raise ValidationError(["body must be a JSON object"])
    errs: list[str] = []

    def tier_map(key: str, lo: float, hi: float) -> dict[str, float] | None:
        v = body.get(key)
        if v is None:
            return None
        if not isinstance(v, dict) or set(v) - set(TIERS):
            errs.append(f"{key}: must be an object keyed by {TIERS}")
            return None
        for k, x in v.items():
            _num({k: x}, k, lo, hi, errs, True, f"{key}.")
        return {k: float(x) for k, x in v.items()}

    inv = tier_map("remaining_inventory", 0, 5000)
    comp = tier_map("competitor_rates", 20, 10000)
    cur = tier_map("current_rates", 20, 10000)
    hk = tier_map("housekeeping_cost", 0, 1000)
    comm = body.get("channel_commission")
    if comm is not None:
        if not isinstance(comm, dict) or set(comm) - set(CHANNELS):
            errs.append(f"channel_commission: must be an object keyed by {CHANNELS}")
        else:
            for k, x in comm.items():
                _num({k: x}, k, 0, 0.6, errs, True, "channel_commission.")
    _num(body, "demand_multiplier", 0.1, 5, errs, False)
    _num(body, "occupancy_on_books", 0, 1, errs, False)
    if errs:
        raise ValidationError(errs)
    model = _model_name(body)

    states = default_states(cfg, comp, inv, cur)
    if hk:
        for s in states:
            s.hk_cost = float(hk.get(s.name, s.hk_cost))
    commission = {**cfg["hotel"]["commission"], **{k: float(v) for k, v in (comm or {}).items()}}
    scen = cell_scenario_frame(states, comp, float(body.get("occupancy_on_books", 0.7)), cfg)
    eps = np.clip(store.elasticity(scen, model)["eps"].to_numpy(), cfg["optimizer"]["eps_clip_min"], 3.0)
    cells = build_cells(states, scen, eps, cfg, float(body.get("demand_multiplier", 1.0)), commission)
    res = optimize_prices(states, cells, cfg["optimizer"]["tier_gap"])
    cur_prices = {s.name: s.p0 for s in states}
    cur_m = evaluate_prices(states, cells, cur_prices)
    opt_m = res.metrics
    tiers_out = []
    for s in states:
        t_opt, t_cur = opt_m["per_tier"][s.name], cur_m["per_tier"][s.name]
        tiers_out.append({"room_tier": s.name, "optimal_adr": round(res.prices[s.name], 2), "current_adr": s.p0,
                          "price_bounds": [round(s.p_min, 2), round(s.p_max, 2)], "remaining_inventory": s.capacity,
                          "expected_rooms_sold": round(t_opt["sold"], 2), "expected_occupancy": round(t_opt["occupancy"], 4),
                          "expected_revenue": round(t_opt["revenue"], 2), "expected_net_profit": round(t_opt["profit"], 2),
                          "current_occupancy": round(t_cur["occupancy"], 4), "current_net_profit": round(t_cur["profit"], 2)})
    lift = lambda a, b: float(100 * (a / b - 1)) if b else None  # noqa: E731
    return {"model": model, "solver_status": res.status, "flags": res.flags,
            "tiers": tiers_out,
            "totals": {"optimal": {k: opt_m[k] for k in ("revenue", "net_profit", "revpar", "adr", "occupancy", "net_margin")},
                       "current": {k: cur_m[k] for k in ("revenue", "net_profit", "revpar", "adr", "occupancy", "net_margin")},
                       "revpar_lift_pct": lift(opt_m["revpar"], cur_m["revpar"]),
                       "net_profit_lift_pct": lift(opt_m["net_profit"], cur_m["net_profit"])},
            "cell_elasticities": [{"room_tier": c.tier, "channel": c.channel, "segment": c.segment,
                                   "elasticity": round(c.eps, 4)} for c in cells]}


def promo_cate(store: ModelStore, body: dict[str, Any]) -> dict[str, Any]:
    sessions = parse_sessions(body)
    errs: list[str] = []
    _num(body, "discount_pct", 0.5, 60, errs, False)
    _num(body, "baseline_booking_prob", 0.001, 0.98, errs, False)
    if errs:
        raise ValidationError(errs)
    d = float(body.get("discount_pct", 10.0)) / 100.0
    df = frame_from_records(sessions, store.cfg)
    df["_adr"] = np.exp(df["ln_price"])
    xl = store.get("X-Learner").predict(df)
    pf = store.get("PromoCausalForest").predict(df)
    h = store.cfg["hotel"]
    out = []
    for i, s in enumerate(sessions):
        adr = float(df["_adr"].iloc[i])
        hk = h["housekeeping_cost"][s["room_tier"]]
        cm = h["commission"][s["channel"]]
        mc = lambda p: hk + cm * p  # noqa: E731
        base_margin = adr - mc(adr)
        disc_adr = adr * (1 - d)

        def margin_gain(tau: float) -> float:
            """Expected net-margin change per session (relative demand multiplier exp(tau))."""
            return (disc_adr - mc(disc_adr)) * float(np.exp(tau)) - base_margin

        tau_f, lo, hi = float(pf["tau"].iloc[i]), float(pf["lo"].iloc[i]), float(pf["hi"].iloc[i])
        tau_x = float(xl[i])
        breakeven = float(np.log(base_margin / (disc_adr - mc(disc_adr))))
        votes = [tau_f > breakeven, tau_x > breakeven]
        out.append({"cate_log_demand_xlearner": tau_x, "cate_log_demand_forest": tau_f, "forest_ci95": [lo, hi],
                    "breakeven_cate": breakeven, "expected_margin_gain_per_100_sessions_forest":
                        round(100 * float(body.get("baseline_booking_prob", 0.13)) * margin_gain(tau_f), 2),
                    "recommend_discount": bool(all(votes)), "confident": bool(lo > breakeven),
                    "decision": "TARGET" if all(votes) else ("REVIEW" if any(votes) else "DO NOT TARGET")})
    return {"discount_pct": d * 100, "n": len(out), "predictions": out}
