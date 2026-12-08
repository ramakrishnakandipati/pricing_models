"""Flask REST API serving demand, elasticity, optimization and evaluation reports."""
from __future__ import annotations

import json
import logging
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from flask import Flask, g, jsonify, request  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from api import schemas  # noqa: E402
from src import load_config, output_dir  # noqa: E402
from src.elasticity.simulator import arc_elasticity, demand_curve, point_elasticity  # noqa: E402
from src.models.trainer import load_champion  # noqa: E402
from src.optimizer.portfolio_optimizer import PortfolioOptimizer  # noqa: E402
from src.optimizer.price_optimizer import PriceOptimizer  # noqa: E402
from src.utils.device import get_device_info, log_event, setup_logging  # noqa: E402
from src.utils.metrics import to_native  # noqa: E402

REPORTS = {
    "stage1": "stage1_eval_report.json", "elasticity": "elasticity_eval_report.json",
    "stage2": "stage2_eval_report.json", "e2e": "e2e_eval_report.json", "run": "run_summary.json",
}


class PricingService:
    def __init__(self, cfg: dict, out: Path):
        self.cfg, self.out = cfg, out
        self.name, self.model, self.features = load_champion(out / "models")
        dml_path = out / "models" / "dml_elasticity.joblib"
        self.dml = joblib.load(dml_path) if dml_path.exists() else None
        self.single = PriceOptimizer(self.model, self.features, cfg)
        self.portfolio = PortfolioOptimizer(self.model, self.features, cfg)

    def predict_demand(self, context: dict, prices: list[float] | None) -> dict:
        frame = pd.DataFrame([context])
        completed = self.features.complete(frame)
        prices = prices or [float(completed["offered_adr"].iloc[0])]
        demand = demand_curve(self.model, self.features, frame, np.array(prices))
        low, high = self.features.price_support
        comp = context["competitor_adr"]
        return {
            "model": self.name,
            "predictions": [
                {"price": p, "expected_demand": float(d), "within_price_support": bool(low <= p / comp <= high)}
                for p, d in zip(prices, demand)
            ],
        }

    def elasticity(self, context: dict, price: float | None) -> dict:
        frame = pd.DataFrame([context])
        completed = self.features.complete(frame)
        price = price or float(completed["offered_adr"].iloc[0])
        ev = self.cfg["evaluation"]
        point = point_elasticity(self.model, self.features, frame, np.array([price]), ev["elasticity_window"])[0]
        return {
            "model": self.name, "price": price,
            "point_elasticity": float(point),
            "causal_dml_elasticity": float(self.dml.predict(completed)[0]) if self.dml else None,
            "arc": arc_elasticity(self.model, self.features, frame, price, ev["arc_perturbations"]),
        }

    def reports(self) -> dict:
        found = {}
        for key, filename in REPORTS.items():
            path = self.out / "evaluations" / filename
            found[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return found


def create_app(cfg: dict | None = None, out: Path | None = None) -> Flask:
    cfg = cfg or load_config()
    out = Path(out) if out else output_dir(cfg)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
    app.json.sort_keys = False
    latencies: dict[str, deque] = {}
    logger = logging.getLogger("pricing")

    try:
        service, load_error = PricingService(cfg, out), None
    except FileNotFoundError as exc:
        service, load_error = None, f"Model artifacts missing ({exc.filename}). Run: python run_pipeline.py"

    def ready() -> PricingService:
        if service is None:
            raise schemas.ApiError(load_error, 503, "not_ready")
        return service

    def body() -> dict:
        return schemas.require_object(request.get_json(silent=True))

    def reply(payload: dict, status: int = 200):
        return jsonify(to_native(payload)), status

    @app.before_request
    def _start():
        g.start = time.perf_counter()

    @app.after_request
    def _finish(response):
        elapsed = (time.perf_counter() - g.get("start", time.perf_counter())) * 1000
        rule = request.url_rule.rule if request.url_rule else "unmatched"
        latencies.setdefault(rule, deque(maxlen=500)).append(elapsed)
        response.headers["X-Response-Time-ms"] = f"{elapsed:.2f}"
        log_event("request", path=rule, method=request.method, status=response.status_code, ms=round(elapsed, 2))
        return response

    @app.errorhandler(schemas.ApiError)
    def _api_error(exc):
        return jsonify(exc.to_dict()), exc.status

    @app.errorhandler(HTTPException)
    def _http_error(exc):
        return jsonify(schemas.ApiError(exc.description, exc.code, exc.name.lower().replace(" ", "_")).to_dict()), exc.code

    @app.errorhandler(Exception)
    def _unexpected(exc):
        logger.exception("unhandled error")
        return jsonify(schemas.ApiError("Internal server error", 500, "internal_error").to_dict()), 500

    @app.get("/health")
    def health():
        payload = {"status": "ok" if service else "not_ready", "model": service.name if service else None,
                   "device": get_device_info(cfg).to_dict(), "detail": load_error}
        return reply(payload, 200 if service else 503)

    @app.post("/api/v1/predict-demand")
    def predict_demand():
        data = body()
        context = schemas.parse_context(data.get("context"), cfg)
        prices = schemas.parse_prices(data, cfg["api"]["max_prices"])
        return reply(ready().predict_demand(context, prices))

    @app.post("/api/v1/elasticity")
    def elasticity():
        data = body()
        context = schemas.parse_context(data.get("context"), cfg)
        price = data.get("price")
        if price is not None:
            try:
                price = schemas.number(price, "price", 1, 20_000)
            except ValueError as exc:
                raise schemas.ApiError(str(exc)) from exc
        return reply(ready().elasticity(context, price))

    @app.post("/api/v1/optimize-price")
    def optimize_price():
        data = body()
        context = schemas.parse_context(data.get("context"), cfg)
        curve = data.get("curve_points", 0)
        if isinstance(curve, bool) or not isinstance(curve, int) or not 0 <= curve <= cfg["api"]["max_prices"]:
            raise schemas.ApiError(f"curve_points must be an integer between 0 and {cfg['api']['max_prices']}")
        result = ready().single.optimize(context, schemas.parse_objective(data, cfg), schemas.parse_guardrails(data), curve)
        return reply({"model": service.name, **result})

    @app.post("/api/v1/optimize-portfolio")
    def optimize_portfolio():
        data = body()
        contexts, inventory = schemas.parse_portfolio(data, cfg)
        result = ready().portfolio.optimize(contexts, inventory, schemas.parse_objective(data, cfg), schemas.parse_guardrails(data))
        return reply({"model": service.name, **result})

    @app.get("/api/v1/metrics")
    def metrics():
        live = {
            path: {"count": len(v), "p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95))}
            for path, v in latencies.items() if v
        }
        return reply({"reports": ready().reports(), "api_latency": live, "latency_sla_ms": cfg["api"]["latency_sla_ms"]})

    return app


def main() -> None:
    cfg = load_config()
    setup_logging(output_dir(cfg) / "logs" / "api.log")
    app = create_app(cfg)
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], debug=False, threaded=True)


if __name__ == "__main__":
    main()
