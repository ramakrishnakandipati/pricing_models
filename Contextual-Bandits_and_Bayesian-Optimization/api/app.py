"""Production Flask REST API for the GPU online-exploration pricing engine.

    python api/app.py                       # dev server on :5055
    waitress-serve --listen=0.0.0.0:5055 --call api.app:create_app      (Windows)
    gunicorn -w 1 --threads 8 -b 0.0.0.0:5055 "api.app:create_app()"    (Linux; ONE worker - state is in-process)

Docs: /docs (Swagger UI) and /openapi.json (generated from the pydantic schemas, so spec and validation never drift).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flasgger import Swagger  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402
from flask_cors import CORS  # noqa: E402
from pydantic import BaseModel, Field, ValidationError, model_validator  # noqa: E402

from models.engine import ALGORITHMS, PricingEngine  # noqa: E402
from models.features import CHANNELS, LOYALTY, ROOM_TYPES  # noqa: E402

Algo = Literal["linucb", "thompson", "neural_ts"]
Room = Literal["Standard", "Deluxe", "Suite", "Ancillary_Bundle"]


# ----------------------------------------------------------------------------- schemas
class SessionContext(BaseModel):
    lead_time_days: int = Field(30, ge=0, le=90)
    day_of_week: int = Field(4, ge=0, le=6)
    length_of_stay: int = Field(2, ge=1, le=7)
    remaining_inventory_pct: float = Field(0.5, ge=0.05, le=1.0)
    booking_channel: Literal["Direct_Web", "Mobile_App", "OTA", "Corporate"] = "Direct_Web"
    loyalty_tier: Literal["None", "Silver", "Gold", "Platinum"] = "None"
    competitor_rate_index: float = Field(1.0, gt=0.5, lt=2.0)
    seasonality_index: float = Field(1.0, gt=0.3, lt=2.5)
    room_type: Room = "Standard"


class Guardrails(BaseModel):
    floor: Optional[float] = Field(None, gt=0)
    ceiling: Optional[float] = Field(None, gt=0)

    @model_validator(mode="after")
    def _order(self):
        if self.floor is not None and self.ceiling is not None and self.floor >= self.ceiling:
            raise ValueError("floor must be below ceiling")
        return self


class RecommendRequest(BaseModel):
    context: SessionContext
    algorithm: Algo = "linucb"
    guardrails: Optional[Guardrails] = None


class FeedbackRequest(BaseModel):
    decision_id: str
    booked: bool
    cancelled: bool = False
    realized_revenue: Optional[float] = Field(None, ge=0)
    final: bool = Field(True, description="false = outcome still pending (cancellation window open); resend later with final=true")


class Observation(BaseModel):
    price: float = Field(gt=0)
    reward: float
    std_error: Optional[float] = Field(None, gt=0, description="standard error of the reward estimate (heteroskedastic noise)")


class OptimizeRequest(BaseModel):
    room_type: Room = "Standard"
    observations: list[Observation] = Field(default_factory=list)
    acquisition: Literal["EI", "UCB", "qEI"] = "EI"
    beta: Optional[float] = Field(None, gt=0, le=10)
    q: Optional[int] = Field(None, ge=1, le=8)
    price_min: Optional[float] = Field(None, gt=0)
    price_max: Optional[float] = Field(None, gt=0)

    @model_validator(mode="after")
    def _bounds(self):
        if self.price_min is not None and self.price_max is not None and self.price_min >= self.price_max:
            raise ValueError("price_min must be below price_max")
        return self


def _openapi(models: dict[str, type[BaseModel]]) -> dict:
    schemas: dict = {}
    for name, m in models.items():
        sch = m.model_json_schema(ref_template="#/components/schemas/{model}")
        for dn, dv in sch.pop("$defs", {}).items():
            schemas[dn] = dv
        schemas[name] = sch
    ref = lambda n: {"$ref": f"#/components/schemas/{n}"}  # noqa: E731
    body = lambda n: {"required": True, "content": {"application/json": {"schema": ref(n)}}}  # noqa: E731
    ok = lambda d: {"200": {"description": d, "content": {"application/json": {"schema": {"type": "object"}}}},  # noqa: E731
                    "400": {"description": "Validation error"}}
    return {"openapi": "3.0.3",
            "info": {"title": "Hospitality Online Pricing Engine", "version": "1.0.0",
                     "description": "GPU contextual bandits (LinUCB, Thompson, Neural-Linear TS) and Gaussian-process Bayesian optimisation for safe online price exploration."},
            "paths": {
                "/api/v1/health": {"get": {"summary": "Service status, GPU telemetry and model versions", "responses": ok("OK")}},
                "/api/v1/price/bandit/recommend": {"post": {"summary": "Recommend a price tier for a booking session",
                                                            "requestBody": body("RecommendRequest"), "responses": ok("Recommendation")}},
                "/api/v1/price/bandit/feedback": {"post": {"summary": "Ingest realised outcome and update the bandit posterior online",
                                                           "requestBody": body("FeedbackRequest"),
                                                           "responses": {**ok("Updated"), "404": {"description": "Unknown decision_id"}}}},
                "/api/v1/price/bayesian/optimize": {"post": {"summary": "Fit the GPU Gaussian process and propose the next test price(s)",
                                                             "requestBody": body("OptimizeRequest"), "responses": ok("Proposal + posterior curve")}},
                "/api/v1/metrics/summary": {"get": {"summary": "Live revenue, regret vs oracle, explore/exploit ratio, IPS/DR", "responses": ok("Metrics")}}},
            "components": {"schemas": schemas}}


# ----------------------------------------------------------------------------- app factory
def create_app(engine: PricingEngine | None = None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    eng = engine or PricingEngine(persist=os.environ.get("PRICING_PERSIST", "1") == "1")
    app.config["ENGINE"] = eng
    spec = _openapi({"RecommendRequest": RecommendRequest, "FeedbackRequest": FeedbackRequest,
                     "OptimizeRequest": OptimizeRequest})
    Swagger(app, template=spec, config={
        "headers": [], "specs": [{"endpoint": "openapi", "route": "/openapi.json", "rule_filter": lambda r: False,
                                  "model_filter": lambda t: True}],
        "static_url_path": "/flasgger_static", "swagger_ui": True, "specs_route": "/docs", "openapi": "3.0.3"})

    def parse(model):
        try:
            return model.model_validate(request.get_json(force=True, silent=False))
        except ValidationError as exc:
            return jsonify({"error": "validation_error", "details": exc.errors(include_url=False, include_context=False)}), 400
        except Exception:
            return jsonify({"error": "invalid_json", "details": "body must be a JSON object"}), 400

    @app.errorhandler(404)
    def _nf(_e):
        return jsonify({"error": "not_found"}), 404

    @app.errorhandler(500)
    def _err(e):
        return jsonify({"error": "internal_error", "details": str(e)}), 500

    @app.get("/api/v1/health")
    def health():
        return jsonify(eng.health())

    @app.post("/api/v1/price/bandit/recommend")
    def recommend():
        req = parse(RecommendRequest)
        if isinstance(req, tuple):
            return req
        g = req.guardrails.model_dump(exclude_none=True) if req.guardrails else None
        try:
            return jsonify(eng.recommend(req.context.model_dump(), req.algorithm, g))
        except ValueError as exc:
            return jsonify({"error": "bad_request", "details": str(exc)}), 400

    @app.post("/api/v1/price/bandit/feedback")
    def feedback():
        req = parse(FeedbackRequest)
        if isinstance(req, tuple):
            return req
        try:
            return jsonify(eng.feedback(req.decision_id, req.booked, req.cancelled, req.realized_revenue, req.final))
        except KeyError:
            return jsonify({"error": "unknown_decision_id", "decision_id": req.decision_id}), 404
        except ValueError as exc:
            return jsonify({"error": "bad_request", "details": str(exc)}), 400

    @app.post("/api/v1/price/bayesian/optimize")
    def optimize():
        req = parse(OptimizeRequest)
        if isinstance(req, tuple):
            return req
        try:
            return jsonify(eng.bayes_optimize(req.room_type, [o.model_dump() for o in req.observations], req.acquisition,
                                              req.beta, req.q, req.price_min, req.price_max))
        except ValueError as exc:
            return jsonify({"error": "bad_request", "details": str(exc)}), 400

    @app.get("/api/v1/metrics/summary")
    def metrics():
        return jsonify(eng.metrics_summary())

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PRICING_API_PORT", "5055"))
    create_app().run(host="127.0.0.1", port=port, threaded=True)
