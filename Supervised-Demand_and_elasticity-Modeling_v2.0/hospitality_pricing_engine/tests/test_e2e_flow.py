"""End-to-end integration and Flask API verification.

Uses the artifacts of the last `python run_pipeline.py`. If there are none, a quick pipeline is built in a temp folder.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.app import create_app  # noqa: E402
from src import load_config, output_dir  # noqa: E402
from src.data.generator import generate_dataset, true_demand_oracle, true_elasticity_oracle  # noqa: E402
from src.data.pipeline import chronological_split  # noqa: E402
from src.optimizer.price_optimizer import compute_bounds  # noqa: E402

CFG = load_config()
CONTEXT = {
    "property_id": "P001", "room_type": "Deluxe", "channel": "OTA", "stay_date": "2025-11-14", "lead_time": 21,
    "event_intensity": 0.0, "competitor_adr": 255.0, "current_price": 260.0, "remaining_inventory": 20,
}


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    out = output_dir(CFG)
    if not (out / "models" / "champion.json").exists():
        import os

        import run_pipeline

        out = tmp_path_factory.mktemp("outputs")
        os.environ["PRICING_OUTPUT_DIR"] = str(out)
        assert run_pipeline.main(["--quick"]) == 0
    return out


@pytest.fixture(scope="session")
def client(artifacts):
    app = create_app(CFG, artifacts)
    app.config["TESTING"] = True
    return app.test_client()


def post(client, path, payload):
    response = client.post(path, json=payload)
    return response.status_code, response.get_json()


# ---------------------------------------------------------------- data and oracle
def test_oracle_elasticity_matches_numeric_derivative():
    frame = pd.DataFrame([CONTEXT])
    price, h = 250.0, 1e-3
    numeric = (true_demand_oracle(price + h, frame, CFG) - true_demand_oracle(price - h, frame, CFG)) / (2 * h)
    numeric = numeric * price / true_demand_oracle(price, frame, CFG)
    assert np.allclose(numeric, true_elasticity_oracle(price, frame, CFG), rtol=1e-4)


def test_chronological_split_has_no_date_overlap():
    cfg = load_config(quick=True)
    data = generate_dataset(cfg)
    train, val, test = chronological_split(data, cfg)
    assert train["stay_date"].max() < val["stay_date"].min()
    assert val["stay_date"].max() < test["stay_date"].min()


def test_guardrail_priority_relaxes_step_cap_below_cost():
    bounds = compute_bounds({**CONTEXT, "current_price": 50.0, "marginal_cost": 150.0, "commission_rate": 0.18}, CFG)
    assert bounds["lo"] >= 150.0 / 0.82
    assert "step_cap" in bounds["relaxed"]


# ---------------------------------------------------------------- API roundtrip
def test_full_json_roundtrip(client):
    health = client.get("/health")
    assert health.status_code == 200 and health.get_json()["status"] == "ok"

    status, demand = post(client, "/api/v1/predict-demand", {"context": CONTEXT, "prices": [200, 240, 280, 320]})
    assert status == 200
    values = [p["expected_demand"] for p in demand["predictions"]]
    assert all(v >= 0 for v in values)
    assert all(a >= b - 1e-7 for a, b in zip(values, values[1:])), "demand must not rise with price"

    status, elasticity = post(client, "/api/v1/elasticity", {"context": CONTEXT})
    assert status == 200 and elasticity["point_elasticity"] <= 0
    assert len(elasticity["arc"]) == len(CFG["evaluation"]["arc_perturbations"])

    status, optimum = post(client, "/api/v1/optimize-price", {"context": CONTEXT, "curve_points": 50})
    assert status == 200
    price, bounds = optimum["optimal"]["price"], optimum["bounds"]
    assert bounds["lo"] - 0.01 <= price <= bounds["hi"] + 0.01
    assert abs(price - CONTEXT["current_price"]) <= CONTEXT["current_price"] * CFG["optimizer"]["max_step_change"] + 0.01
    assert len(optimum["curve"]["price"]) == 50

    contexts = [{**CONTEXT, "channel": c, "current_price": 250.0} for c in CFG["channels"]]
    status, portfolio = post(client, "/api/v1/optimize-portfolio", {"contexts": contexts, "total_inventory": 500})
    assert status == 200 and portfolio["feasible"] and portfolio["shadow_price_per_room"] == 0
    prices = {a["channel"]: a["optimal_price"] for a in portfolio["allocations"]}
    assert prices["OTA"] >= prices["Direct"] - 0.01 and prices["Direct"] >= prices["Corporate"] - 0.01

    metrics = client.get("/api/v1/metrics").get_json()
    for name in ("stage1", "elasticity", "stage2", "e2e"):
        assert metrics["reports"][name] is not None
    assert "/api/v1/optimize-price" in metrics["api_latency"]


def test_binding_inventory_has_positive_shadow_price(client):
    contexts = [{**CONTEXT, "channel": c} for c in CFG["channels"]]
    _, slack = post(client, "/api/v1/optimize-portfolio", {"contexts": contexts, "total_inventory": 1000})
    tight_inventory = slack["total_expected_demand"] * 0.9
    status, tight = post(client, "/api/v1/optimize-portfolio", {"contexts": contexts, "total_inventory": tight_inventory})
    assert status == 200 and tight["inventory_binding"] and tight["feasible"]
    assert tight["total_expected_demand"] <= tight_inventory + 0.01
    assert tight["shadow_price_per_room"] > 0


def test_infeasible_portfolio_has_no_shadow_price(client):
    status, body = post(client, "/api/v1/optimize-portfolio", {"contexts": [CONTEXT], "total_inventory": 1})
    assert status == 200 and not body["feasible"] and body["shadow_price_per_room"] is None
    assert body["totals"]["expected_rooms_sold"] <= 1 + 1e-6


def test_sell_out_is_reported_as_inventory_active(client):
    status, body = post(client, "/api/v1/optimize-price", {"context": {**CONTEXT, "remaining_inventory": 3}})
    assert status == 200 and "inventory" in body["active_guardrails"]


def test_commission_does_not_change_demand(client):
    _, low = post(client, "/api/v1/predict-demand", {"context": {**CONTEXT, "commission_rate": 0.0}})
    _, high = post(client, "/api/v1/predict-demand", {"context": {**CONTEXT, "commission_rate": 0.3}})
    assert low["predictions"][0]["expected_demand"] == high["predictions"][0]["expected_demand"]


def test_zero_inventory_is_handled(client):
    status, body = post(client, "/api/v1/optimize-price", {"context": {**CONTEXT, "remaining_inventory": 0}})
    assert status == 200 and body["optimal"]["expected_rooms_sold"] == 0


@pytest.mark.parametrize("path, payload", [
    ("/api/v1/predict-demand", {}),
    ("/api/v1/predict-demand", {"context": {**CONTEXT, "channel": "Fax"}}),
    ("/api/v1/predict-demand", {"context": CONTEXT, "prices": []}),
    ("/api/v1/elasticity", {"context": CONTEXT, "price": -5}),
    ("/api/v1/optimize-price", {"context": {**CONTEXT, "competitor_adr": True}}),
    ("/api/v1/optimize-price", {"context": {**CONTEXT, "stay_date": "14/11/2025"}}),
    ("/api/v1/optimize-price", {"context": CONTEXT, "objective": "occupancy"}),
    ("/api/v1/optimize-price", {"context": CONTEXT, "guardrails": {"comp_band": [1.2, 0.8]}}),
    ("/api/v1/optimize-price", {"context": CONTEXT, "curve_points": 10_000}),
    ("/api/v1/optimize-portfolio", {"contexts": [CONTEXT, CONTEXT], "total_inventory": 10}),
    ("/api/v1/optimize-portfolio", {"contexts": [CONTEXT], "total_inventory": 0}),
])
def test_invalid_requests_return_structured_400(client, path, payload):
    status, body = post(client, path, payload)
    assert status == 400, body
    assert body["error"]["code"] == "validation_error" and body["error"]["message"]


def test_malformed_json_and_unknown_route(client):
    response = client.post("/api/v1/optimize-price", data="{not json", content_type="application/json")
    assert response.status_code == 400
    assert client.get("/nope").status_code == 404


def test_missing_artifacts_report_not_ready(tmp_path):
    empty = create_app(CFG, tmp_path).test_client()
    assert empty.get("/health").status_code == 503
    assert empty.post("/api/v1/predict-demand", json={"context": CONTEXT}).status_code == 503


def test_latency_sla(client):
    contexts = [{**CONTEXT, "room_type": r, "channel": c} for r in CFG["room_types"] for c in CFG["channels"]]
    calls = {
        "/api/v1/predict-demand": {"context": CONTEXT},
        "/api/v1/elasticity": {"context": CONTEXT},
        "/api/v1/optimize-price": {"context": CONTEXT},
        "/api/v1/optimize-portfolio": {"contexts": contexts, "total_inventory": 90},
    }
    for path, payload in calls.items():
        post(client, path, payload)                      # warm-up
        times = []
        for _ in range(10):
            start = time.perf_counter()
            status, _ = post(client, path, payload)
            times.append((time.perf_counter() - start) * 1000)
            assert status == 200
        assert np.percentile(times, 95) < CFG["api"]["latency_sla_ms"], f"{path} p95 {np.percentile(times, 95):.0f} ms"


# ---------------------------------------------------------------- evaluation gates
def test_evaluation_reports_meet_release_gates(artifacts):
    read = lambda n: json.loads((artifacts / "evaluations" / f"{n}_eval_report.json").read_text(encoding="utf-8"))
    stage1, elasticity, stage2, e2e = map(read, ("stage1", "elasticity", "stage2", "e2e"))
    champion = stage1["models"][stage1["champion"]]
    assert champion["monotonicity_test"]["violation_rate_pct"] == 0.0
    assert abs(elasticity["methods"]["causal_dml"]["bias"]) < abs(elasticity["methods"]["naive_ols_segment"]["bias"])
    assert stage2["single_context"]["optimality_gap_pct"]["p95"] < 0.5
    assert stage2["price_change_audit"]["jumps_beyond_step_cap_pct"] == 0.0
    assert e2e["flow_check"]["passed"]
    for view in e2e["parity"].values():
        # The only permitted breaches are the triples where guardrail bounds made parity impossible.
        assert view["parity_violation_pct"]["with_parity"] <= view["triples_with_relaxed_parity_pct"] + 1e-9
    assert e2e["policies"]["profit"]["lift_vs_historical"]["contribution_profit_lift_pct"] > 0


def test_worked_flows_have_two_examples_each_and_respect_guardrails(artifacts):
    from api.app import PricingService
    from src.evaluation.flows import STAGES, run_flows

    report = run_flows(PricingService(CFG, artifacts), CFG, artifacts)
    assert len(report["flows"]) >= 3
    for flow in report["flows"]:
        assert len(flow["examples"]) >= 2
        for example in flow["examples"]:
            assert list(example["stages"]) == STAGES
            if flow["kind"] == "single":
                bounds = example["stages"][STAGES[3]]
                price = example["stages"][STAGES[4]]["Recommended price ($)"]
                assert bounds["Price floor ($)"] - 0.01 <= price <= bounds["Price ceiling ($)"] + 0.01
            else:
                assert example["stages"][STAGES[3]]["Parity violations in result"] == 0
