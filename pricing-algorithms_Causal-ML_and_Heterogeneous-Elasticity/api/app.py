"""Flask REST API: causal elasticity inference, counterfactual demand curves, constrained pricing, promo CATE.

    python api/app.py          # http://127.0.0.1:5055  (Swagger UI at /apidocs)
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from flasgger import Swagger  # noqa: E402
from flask import Flask, g, jsonify, request  # noqa: E402
from flask_cors import CORS  # noqa: E402

from src.pipeline import service  # noqa: E402
from src.pipeline.model_store import ModelStore  # noqa: E402
from src.utils.gpu_utils import gpu_info, load_config  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("api", "api.jsonl")
TELEMETRY = ROOT / "output" / "logs" / "api_telemetry.jsonl"
START = time.time()
LAT: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
COUNT: dict[str, int] = defaultdict(int)


def create_app() -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    CORS(app)
    Swagger(app, template={"info": {"title": "Hospitality Causal Pricing API", "version": "1.0.0",
                                    "description": "Heterogeneous price elasticity, demand curves and constrained pricing."}})
    store = ModelStore()
    app.config["STORE"] = store

    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()

    @app.after_request
    def _telemetry(resp):  # type: ignore[no-untyped-def]
        ms = (time.perf_counter() - g.get("t0", time.perf_counter())) * 1000
        key = f"{request.method} {request.path}"
        LAT[key].append(ms)
        COUNT[key] += 1
        resp.headers["X-Latency-ms"] = f"{ms:.1f}"
        try:
            TELEMETRY.parent.mkdir(parents=True, exist_ok=True)
            with open(TELEMETRY, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": request.method,
                                     "path": request.path, "status": resp.status_code, "latency_ms": round(ms, 2)}) + "\n")
        except OSError:
            pass
        return resp

    @app.errorhandler(service.ValidationError)
    def _bad(e: service.ValidationError):  # type: ignore[no-untyped-def]
        return jsonify({"error": "validation_error", "details": e.details}), 400

    @app.errorhandler(FileNotFoundError)
    def _missing(e: FileNotFoundError):  # type: ignore[no-untyped-def]
        return jsonify({"error": "model_unavailable", "details": [str(e)]}), 503

    @app.errorhandler(404)
    def _nf(e):  # type: ignore[no-untyped-def]
        return jsonify({"error": "not_found", "path": request.path}), 404

    @app.errorhandler(Exception)
    def _err(e: Exception):  # type: ignore[no-untyped-def]
        log.exception("unhandled")
        return jsonify({"error": "internal_error", "details": [f"{type(e).__name__}: {e}"]}), 500

    def body() -> Any:
        data = request.get_json(silent=True)
        if data is None:
            raise service.ValidationError(["request body must be valid JSON (Content-Type: application/json)"])
        return data

    @app.get("/health")
    def health():  # type: ignore[no-untyped-def]
        """System health, GPU status, loaded models and latency telemetry.
        ---
        tags: [system]
        responses:
          200: {description: Service status}
        """
        tele = {k: {"count": COUNT[k], "p50_ms": round(float(np.percentile(v, 50)), 2),
                    "p95_ms": round(float(np.percentile(v, 95)), 2), "mean_ms": round(float(np.mean(v)), 2)}
                for k, v in LAT.items() if v}
        return jsonify({"status": "ok", "uptime_s": round(time.time() - START, 1), "gpu": gpu_info(),
                        "models_available": store.available(), "model_versions": store.versions(),
                        "models_loaded": sorted(store._models), "telemetry": tele})

    @app.get("/api/v1/models/metrics")
    def metrics():  # type: ignore[no-untyped-def]
        """Causal vs supervised benchmark metrics.
        ---
        tags: [models]
        responses:
          200: {description: Elasticity MAE/RMSE, bias, refutation p-values, simulated RevPAR lift}
          503: {description: Models not trained yet}
        """
        m = store.metrics()
        sim = m["pricing_simulation"]
        return jsonify({"elasticity": m["elasticity"], "promo_cate": m["promo_cate"],
                        "refutations": [{"model": r["model"], "placebo_p_value": r["placebo"]["p_value"],
                                         "placebo_mean_eps": r["placebo"]["placebo_mean_eps"],
                                         "random_common_cause_p_value": r["random_common_cause"]["p_value"],
                                         "subset_p_value": r["subset"]["p_value"],
                                         "all_passed": all(r[k]["passed"] for k in ("placebo", "random_common_cause", "subset"))}
                                        for r in m["refutations"]],
                        "pricing_simulation": [{k: p[k] for k in ("policy", "revpar", "net_profit", "net_margin",
                                                                  "revpar_lift_pct", "profit_lift_pct")} for p in sim],
                        "erupt": m["erupt"], "diagnostics": m["diagnostics"]})

    @app.post("/api/v1/elasticity/predict")
    def predict():  # type: ignore[no-untyped-def]
        """Heterogeneous elasticity with 95% CI and a counterfactual demand curve per session.
        ---
        tags: [elasticity]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                model: {type: string, example: OrthoIV}
                n_grid: {type: integer, example: 13}
                sessions:
                  type: array
                  items:
                    type: object
                    properties:
                      room_tier: {type: string, example: Deluxe}
                      channel: {type: string, example: OTA}
                      lead_time_days: {type: number, example: 45}
                      is_business: {type: integer, example: 0}
                      loyalty_tier: {type: integer, example: 1}
                      competitor_adr: {type: number, example: 230}
                      occupancy_on_books: {type: number, example: 0.72}
        responses:
          200: {description: Elasticity, CI and demand curve}
          400: {description: Validation error}
        """
        return jsonify(service.predict_elasticity(store, body()))

    @app.post("/api/v1/pricing/optimize")
    def optimize():  # type: ignore[no-untyped-def]
        """Constrained optimal ADR per tier (capacity, fences, tier ordering, channel costs).
        ---
        tags: [pricing]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                remaining_inventory: {type: object, example: {Standard: 60, Deluxe: 40, Executive Suite: 15, Presidential: 3}}
                competitor_rates: {type: object, example: {Standard: 170, Deluxe: 235, Executive Suite: 360, Presidential: 820}}
                channel_commission: {type: object, example: {OTA: 0.16, Direct Web: 0.025}}
        responses:
          200: {description: Optimal rates, occupancy, RevPAR and profit lift}
          400: {description: Validation error}
        """
        return jsonify(service.optimize_property(store, body()))

    @app.post("/api/v1/promo/cate")
    def promo():  # type: ignore[no-untyped-def]
        """Discrete promotional-discount CATE (X-Learner + Causal Forest) with a target / don't-target decision.
        ---
        tags: [promo]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                discount_pct: {type: number, example: 10}
                sessions: {type: array, items: {type: object}}
        responses:
          200: {description: CATE and targeting recommendation}
          400: {description: Validation error}
        """
        return jsonify(service.promo_cate(store, body()))

    return app


app = create_app()

if __name__ == "__main__":
    cfg = load_config()
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], debug=False, threaded=True)
