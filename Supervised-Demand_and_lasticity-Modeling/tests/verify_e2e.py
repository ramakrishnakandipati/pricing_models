"""Automated end-to-end verification: artifacts, Flask API (live subprocess) and Streamlit UI (AppTest).

Usage: python tests/verify_e2e.py
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    return cond


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_artifacts():
    for rel in ["outputs/models/encoder.pkl", "outputs/models/glm.pkl", "outputs/models/xgboost.json",
                "outputs/models/lightgbm.txt", "outputs/models/pytorch_nn.pt", "outputs/models/metadata.json",
                "outputs/logs/training_metrics.json", "outputs/plots/01_price_response_curves.png",
                "outputs/plots/02_expected_profit_curves.png", "outputs/plots/03_pytorch_training_loss.png",
                "outputs/plots/04_calibration_and_roc.png", "outputs/plots/05_elasticity_heatmap.png"]:
        check(f"artifact exists: {rel}", (ROOT / rel).exists())


def test_metrics():
    m = json.loads((ROOT / "outputs/logs/training_metrics.json").read_text())["metrics"]
    for k in ("glm", "xgboost", "lightgbm", "pytorch_nn"):
        check(f"{k}: 0% monotonicity violations", m[k]["monotonicity_violation_rate_pct"] == 0.0,
              str(m[k]["monotonicity_violation_rate_pct"]))
        check(f"{k}: AUC > 0.6", m[k]["roc_auc"] > 0.6)
    check("unconstrained baseline violates monotonicity", m["xgboost_unconstrained"]["monotonicity_violation_rate_pct"] > 1.0)
    check("NN beats historical pricing (lift > 0)", m["pytorch_nn"]["counterfactual_revenue_lift_pct"] > 0)


def test_api(base):
    def g(path):
        return requests.get(base + path, timeout=30)

    def p(path, body):
        return requests.post(base + path, json=body, timeout=120)

    r = g("/api/v1/health").json()
    check("health ok + device", r["status"] == "ok" and r["device"] in ("cuda", "cpu"), str(r)[:120])
    check("health lists models", {"glm", "xgboost", "lightgbm", "pytorch_nn"} <= set(r["models_loaded"]))
    ms = g("/api/v1/models").json()
    check("models endpoint has metrics", all(m["validation_metrics"] for m in ms["models"]))

    prices = [float(x) for x in np.arange(80, 480, 10.0)]
    for model in ("glm", "xgboost", "lightgbm", "pytorch_nn"):
        j = p("/api/v1/predict_demand", {"model": model, "room_type": "Deluxe", "segment": "Leisure", "prices": prices}).json()
        d = np.array(j["demand"])
        check(f"predict_demand[{model}] monotone non-increasing", np.all(np.diff(d) <= 1e-9) and np.all(d > 0) and "inference_ms" in j)
        check(f"predict_demand[{model}] elasticity <= 0", np.all(np.array(j["elasticity"]) <= 1e-9))
    j = p("/api/v1/predict_demand", {"model": "glm", "price": 200}).json()
    check("predict_demand scalar", isinstance(j["demand"], float))

    for model in ("glm", "xgboost", "lightgbm", "pytorch_nn"):
        j = p("/api/v1/optimize_price", {"model": model, "segment": "Corporate", "booking_channel": "OTA",
                                         "occupancy_pct": 0.85, "commission": 0.15, "variable_cost": 35,
                                         "price_min": 100, "price_max": 400}).json()
        ok = 100 <= j["optimal_price"] <= 400 and j["expected_net_profit"] >= j["baseline_profit"] - 1e-9
        check(f"optimize_price[{model}] within guardrails & >= baseline", ok,
              str({k: j.get(k) for k in ("optimal_price", "expected_net_profit", "baseline_profit")}))
        check(f"optimize_price[{model}] returns curves",
              len(j["price_grid"]) == len(j["demand_curve"]) == len(j["profit_curve"]) == 301)

    big = p("/api/v1/optimize_portfolio", {"model": "pytorch_nn", "capacity": 200, "occupancy_pct": 0.8}).json()
    tight = p("/api/v1/optimize_portfolio", {"model": "pytorch_nn", "capacity": 40, "occupancy_pct": 0.8}).json()
    check("portfolio: capacity respected", tight["total_expected_bookings"] <= 40 + 0.05, str(tight["total_expected_bookings"]))
    check("portfolio: parity & tier constraints", tight["constraints"]["parity_ok"] and tight["constraints"]["tier_ok"])
    cells = {(c["room_type"], c["booking_channel"]): c["optimal_price"] for c in tight["cells"]}
    check("portfolio: Direct <= OTA", all(cells[(r_, "Direct")] <= cells[(r_, "OTA")] + 1e-6 for r_ in ("Standard", "Deluxe", "Suite")))
    check("portfolio: Suite >= 1.25 Deluxe >= 1.25^2 Standard",
          all(cells[("Suite", c)] >= 1.25 * cells[("Deluxe", c)] - 0.02 and cells[("Deluxe", c)] >= 1.25 * cells[("Standard", c)] - 0.02
              for c in ("Direct", "OTA")))

    def avg(r_):
        return np.mean([c["optimal_price"] for c in r_["cells"]])
    check("portfolio: scarcity raises prices (shadow pricing)", avg(tight) > avg(big) and tight["shadow_price_per_room"] > 0)
    gb = p("/api/v1/optimize_portfolio", {"model": "xgboost", "capacity": 60}).json()
    check("portfolio: GBDT request uses smooth surrogate", gb["model_used"] in ("pytorch_nn", "glm") and gb["solver_success"])

    for path, body, label in (("/api/v1/predict_demand", {"room_type": "Villa", "price": 100}, "bad enum"),
                              ("/api/v1/predict_demand", {"model": "glm"}, "missing price"),
                              ("/api/v1/optimize_price", {"model": "glm", "occupancy_pct": 5}, "range"),
                              ("/api/v1/optimize_price", {"model": "nope"}, "bad model"),
                              ("/api/v1/optimize_price", {"price_min": 300, "price_max": 100}, "min>max"),
                              ("/api/v1/optimize_portfolio", {"capacity": -3}, "bad capacity")):
        r = p(path, body)
        check(f"validation 400: {label}", r.status_code == 400 and r.json()["status"] == "error")
    check("404 JSON", g("/api/v1/nothing").status_code == 404)
    r = requests.post(base + "/api/v1/optimize_price", data="not json", timeout=10)
    check("malformed body -> 400", r.status_code == 400)


def test_ui(api_url, label):
    from streamlit.testing.v1 import AppTest
    os.environ["PRICING_API_URL"] = api_url
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=240)
    at.run()
    check(f"UI[{label}] runs without exceptions", not at.exception, str([e.value for e in at.exception])[:300])
    check(f"UI[{label}] renders 6 tabs", len(at.tabs) == 6, str(len(at.tabs)))
    vals = [m.value for m in at.metric]
    check(f"UI[{label}] KPI cards rendered", any(str(v).startswith("$") for v in vals) and len(vals) >= 4, str(vals[:6]))
    check(f"UI[{label}] end-to-end flow tab renders all flows", len(at.radio(key="flow_choice").options) == 3 and len(at.dataframe) >= 5)
    for opt in at.radio(key="flow_choice").options[1:]:
        at.radio(key="flow_choice").set_value(opt).run()
        check(f"UI[{label}] flow '{opt[:1]}' renders", not at.exception, str([e.value for e in at.exception])[:300])
    at.selectbox(key="t1_room").select("Suite").run()
    at.selectbox(key="t1_model").select("glm").run()
    check(f"UI[{label}] reacts to controls", not at.exception, str([e.value for e in at.exception])[:300])


def main():
    t0 = time.time()
    test_artifacts()
    if not all(ok for _, ok, _ in RESULTS):
        print("\nArtifacts missing - run `python src/pipeline/train_and_evaluate.py` first.")
        sys.exit(1)
    test_metrics()
    port = free_port()
    env = {**os.environ, "PRICING_API_PORT": str(port), "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, str(ROOT / "api" / "app.py")], env=env, cwd=str(ROOT),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        started = False
        for _ in range(90):
            try:
                if requests.get(base + "/api/v1/health", timeout=1).status_code == 200:
                    started = True
                    break
            except requests.RequestException:
                time.sleep(1)
        check("API started", started, "timeout")
        if started:
            test_api(base)
            test_ui(base, "connected to API")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    test_ui("http://127.0.0.1:9", "local fallback")
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed in {time.time() - t0:.0f}s")
    if failed:
        print("FAILED:")
        for n in failed:
            print("  -", n)
        sys.exit(1)


if __name__ == "__main__":
    main()
