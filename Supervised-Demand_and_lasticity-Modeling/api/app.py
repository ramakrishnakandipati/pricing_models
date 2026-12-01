"""Production Flask REST API for the two-stage pricing system.

Run:  python api/app.py          (serves http://localhost:5000)
"""
from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.model_registry import STAGE2_MODELS, load_all, load_metadata  # noqa: E402
from src.optimization.price_optimizer import grid_search, optimize_portfolio  # noqa: E402
from src.utils.device import gpu_info, load_config, setup_logging  # noqa: E402
from src.utils.features import CATS  # noqa: E402
from src.utils.metrics import to_jsonable  # noqa: E402
from src.utils.pricing import build_context, commission_for, default_bounds  # noqa: E402

API_PREFIX = "/api/v1"
START_TIME = time.time()


class ValidationError(Exception):
    def __init__(self, errors):
        super().__init__("validation failed")
        self.errors = errors if isinstance(errors, list) else [errors]


# ------------------------------------------------------------------ validation
CONTEXT_RULES = {
    "room_type": ("choice", CATS["room_type"]),
    "booking_channel": ("choice", CATS["booking_channel"]),
    "segment": ("choice", CATS["segment"]),
    "lead_time_days": ("int", 0, 180),
    "length_of_stay": ("int", 1, 14),
    "day_of_week": ("int", 0, 6),
    "is_weekend": ("int", 0, 1),
    "is_local_event": ("int", 0, 1),
    "occupancy_pct": ("float", 0.10, 0.98),
    "rooms_available": ("int", 0, 1000),
    "booking_pace_7d": ("float", 0, 1000),
    "comp_median_adr": ("float", 1.0, 5000.0),
    "loyalty_tier": ("int", 0, 3),
    "rack_rate": ("float", 1.0, 10000.0),
}


def _num(name, v, kind, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValidationError(f"'{name}' must be a number")
    if not np.isfinite(v):
        raise ValidationError(f"'{name}' must be finite")
    if kind == "int":
        if float(v) != int(v):
            raise ValidationError(f"'{name}' must be an integer")
        v = int(v)
    else:
        v = float(v)
    if lo is not None and (v < lo or v > hi):
        raise ValidationError(f"'{name}' must be between {lo} and {hi} (got {v})")
    return v


def parse_context(payload: dict) -> dict:
    ctx, errors = {}, []
    src = payload.get("context", payload)
    for name, rule in CONTEXT_RULES.items():
        if name not in src or src[name] is None:
            continue
        try:
            if rule[0] == "choice":
                if src[name] not in rule[1]:
                    raise ValidationError(f"'{name}' must be one of {rule[1]} (got {src[name]!r})")
                ctx[name] = src[name]
            else:
                ctx[name] = _num(name, src[name], *rule)
        except ValidationError as e:
            errors.extend(e.errors)
    if errors:
        raise ValidationError(errors)
    return ctx


def get_model(app, payload, default="pytorch_nn", allowed=None):
    name = payload.get("model", default)
    models = app.config["MODELS"]
    allowed = allowed or list(models)
    if name not in allowed or name not in models:
        raise ValidationError(f"'model' must be one of {[m for m in allowed if m in models]} (got {name!r})")
    return name, models[name]


def opt_number(payload, key, default, lo, hi):
    v = payload.get(key)
    return default if v is None else _num(key, v, "float", lo, hi)


# ------------------------------------------------------------------ app factory
def create_app(models: dict | None = None, cfg: dict | None = None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    cfg = cfg or load_config()
    log = setup_logging("api", ROOT / cfg["paths"]["logs_dir"] / "api.log")
    app.config["CFG"] = cfg
    app.config["MODELS"] = models if models is not None else load_all()
    app.config["META"] = load_metadata()
    app.json.sort_keys = False

    def reply(body: dict, status=200, t0=None):
        if t0 is not None:
            body["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return jsonify(to_jsonable(body)), status

    # ---- errors
    @app.errorhandler(ValidationError)
    def _val(e):
        return reply({"status": "error", "error": "validation_error", "details": e.errors}, 400)

    @app.errorhandler(404)
    def _404(e):
        return reply({"status": "error", "error": "not_found", "details": [str(e)]}, 404)

    @app.errorhandler(405)
    def _405(e):
        return reply({"status": "error", "error": "method_not_allowed", "details": [str(e)]}, 405)

    @app.errorhandler(Exception)
    def _500(e):
        log.error("Unhandled: %s\n%s", e, traceback.format_exc())
        return reply({"status": "error", "error": "internal_error", "details": [str(e)]}, 500)

    def json_body():
        data = request.get_json(silent=True)
        if data is None or not isinstance(data, dict):
            raise ValidationError("request body must be a JSON object")
        return data

    # ---- endpoints
    @app.get(f"{API_PREFIX}/health")
    def health():
        info = gpu_info()
        meta = app.config["META"]
        return reply({"status": "ok", "device": info["device"], "gpu_name": info["gpu_name"], "gpu": info,
                      "models_loaded": {k: (meta.get("versions", {}).get(k, "1.0.0")) for k in app.config["MODELS"]},
                      "trained_at": meta.get("trained_at"), "uptime_s": round(time.time() - START_TIME, 1)})

    @app.get(f"{API_PREFIX}/models")
    def list_models():
        meta = app.config["META"]
        out = []
        for k, m in app.config["MODELS"].items():
            out.append({"key": k, "name": m.display_name, "monotonic_constrained": m.constrained,
                        "stage2_enabled": k in STAGE2_MODELS, "version": meta.get("versions", {}).get(k, "1.0.0"),
                        "validation_metrics": meta.get("metrics", {}).get(k, {})})
        return reply({"status": "ok", "models": out,
                      "feature_schema": {"categorical": CATS, "context_rules": {k: list(v[1:]) if v[0] != "choice" else v[1]
                                                                                 for k, v in CONTEXT_RULES.items()},
                                         "price_features": ["quoted_adr", "price_ratio_vs_comp", "discount_from_rack"]}})

    @app.post(f"{API_PREFIX}/predict_demand")
    def predict_demand():
        t0 = time.perf_counter()
        body = json_body()
        name, model = get_model(app, body)
        ctx = build_context(parse_context(body), cfg)
        raw = body.get("prices", body.get("price"))
        if raw is None:
            raise ValidationError("provide 'price' (number) or 'prices' (array of numbers)")
        prices = raw if isinstance(raw, list) else [raw]
        if not 1 <= len(prices) <= 5000:
            raise ValidationError("'prices' must contain between 1 and 5000 values")
        P = np.array([_num("prices[]", p, "float", 1.0, 20000.0) for p in prices])
        D = model.predict_grid(ctx, P)[0]
        rep = ctx.iloc[np.zeros(len(P), dtype=int)].reset_index(drop=True)
        eps = model.elasticity_df(rep, P)
        L = float(ctx["length_of_stay"].iloc[0])
        single = not isinstance(raw, list)
        return reply({"status": "ok", "model": name,
                      "prices": P[0] if single else P, "demand": D[0] if single else D,
                      "elasticity": eps[0] if single else eps,
                      "expected_room_nights": D[0] * L if single else D * L,
                      "context": ctx.iloc[0].to_dict()}, t0=t0)

    @app.post(f"{API_PREFIX}/optimize_price")
    def optimize_price():
        t0 = time.perf_counter()
        body = json_body()
        name, model = get_model(app, body, allowed=[m for m in STAGE2_MODELS if m in app.config["MODELS"]])
        ctx = build_context(parse_context(body), cfg)
        channel = ctx["booking_channel"].iloc[0]
        tau = opt_number(body, "commission", commission_for(channel, cfg), 0.0, 0.999)
        cv = opt_number(body, "variable_cost", cfg["optimization"]["variable_cost"], 0.0, 5000.0)
        lo_d, hi_d = default_bounds(ctx, cfg)
        pmin = opt_number(body, "price_min", float(lo_d[0]), 1.0, 20000.0)
        pmax = opt_number(body, "price_max", float(hi_d[0]), 1.0, 20000.0)
        step = opt_number(body, "price_step", cfg["optimization"]["price_step"], 0.1, 100.0)
        if pmax < pmin:
            raise ValidationError("'price_max' must be >= 'price_min'")
        if (pmax - pmin) / step > 20000:
            raise ValidationError("price range / step yields too many candidates (max 20000)")
        hist = body.get("historical_price")
        hist = None if hist is None else _num("historical_price", hist, "float", 1.0, 20000.0)
        r = grid_search(model, ctx, tau, cv, pmin, pmax, step, hist)
        r.update({"status": "ok", "model": name, "commission": tau, "variable_cost": cv,
                  "guardrails": {"price_min": pmin, "price_max": pmax}})
        return reply(r, t0=t0)

    @app.post(f"{API_PREFIX}/optimize_portfolio")
    def optimize_portfolio_ep():
        t0 = time.perf_counter()
        body = json_body()
        name, model = get_model(app, body, allowed=[m for m in STAGE2_MODELS if m in app.config["MODELS"]])
        used, note = name, None
        if name in ("xgboost", "lightgbm"):  # piecewise-constant demand has no usable gradient for SLSQP
            used = "pytorch_nn" if "pytorch_nn" in app.config["MODELS"] else "glm"
            model = app.config["MODELS"][used]
            note = f"'{name}' is piecewise-constant; SLSQP ran on the smooth monotonic surrogate '{used}'."
        ctx = parse_context(body)
        for k in ("room_type", "booking_channel", "rooms_available", "comp_median_adr", "rack_rate"):
            ctx.pop(k, None)  # set per cell
        pf = cfg["optimization"]["portfolio"]
        cap = opt_number(body, "capacity", pf["default_capacity"], 1.0, 5000.0)
        cv = opt_number(body, "variable_cost", cfg["optimization"]["variable_cost"], 0.0, 5000.0)
        dm = opt_number(body, "demand_multiplier", 1.0, 0.05, 20.0)
        mn = opt_number(body, "min_ratio", cfg["optimization"]["guardrail_min_ratio"], 0.2, 5.0)
        mx = opt_number(body, "max_ratio", pf.get("max_ratio", cfg["optimization"]["guardrail_max_ratio"]), 0.3, 6.0)
        if mx <= mn:
            raise ValidationError("'max_ratio' must be > 'min_ratio'")
        qv = body.get("quote_volume")
        if qv is not None:
            try:
                qv = {r: {c: float(qv[r][c]) for c in pf["channels"]} for r in pf["rooms"]}
            except (KeyError, TypeError, ValueError):
                raise ValidationError("'quote_volume' must map each room type to {Direct, OTA} numbers")
        r = optimize_portfolio(model, ctx, cfg, cap, cv, qv, min_ratio=mn, max_ratio=mx, demand_multiplier=dm,
                               compute_shadow=bool(body.get("compute_shadow", True)))
        r.update({"status": "ok", "model_requested": name, "model_used": used, "note": note})
        return reply(r, t0=t0)

    @app.post(f"{API_PREFIX}/elasticity_grid")
    def elasticity_grid():
        """Extra helper for the UI heatmaps: elasticity over lead-time x occupancy at p = ratio * comp ADR."""
        t0 = time.perf_counter()
        body = json_body()
        name, model = get_model(app, body)
        base = parse_context(body)
        leads = [_num("lead_times[]", v, "int", 0, 180) for v in body.get("lead_times", list(range(0, 121, 10)))]
        occs = [_num("occupancies[]", v, "float", 0.10, 0.98) for v in body.get("occupancies", [0.3, 0.5, 0.7, 0.9])]
        ratio = opt_number(body, "price_ratio", 1.0, 0.3, 3.0)
        if len(leads) * len(occs) > 5000:
            raise ValidationError("grid too large (max 5000 cells)")
        rows = [build_context({**base, "lead_time_days": l, "occupancy_pct": o}, cfg) for o in occs for l in leads]
        ctx = pd.concat(rows, ignore_index=True)
        price = ctx["comp_median_adr"].to_numpy() * ratio
        eps = model.elasticity_df(ctx, price).reshape(len(occs), len(leads))
        D = model.predict_df(ctx.assign(quoted_adr=price)).reshape(len(occs), len(leads))
        return reply({"status": "ok", "model": name, "lead_times": leads, "occupancies": occs,
                      "elasticity": eps, "demand": D}, t0=t0)

    return app


def main():
    cfg = load_config()
    app = create_app(cfg=cfg)
    app.run(host=cfg["api"]["host"], port=int(os.environ.get("PRICING_API_PORT", cfg["api"]["port"])), debug=False, threaded=True)


if __name__ == "__main__":
    main()
