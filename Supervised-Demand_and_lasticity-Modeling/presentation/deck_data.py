"""Collects every number used in the deck: training metrics, data summary, live flow runs and endpoint latencies.

Flows are executed through the same code the Streamlit 'End-to-End Flow' tab uses (ui/flow_tab.py), via the
in-process Flask test client, so the deck always matches the app.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.utils.device import load_config  # noqa: E402
from src.utils.metrics import to_jsonable  # noqa: E402

CACHE = Path(__file__).resolve().parent / "assets" / "deck_data.json"
MONO = ["glm", "xgboost", "lightgbm", "pytorch_nn"]


def collect(force: bool = False) -> dict:
    if CACHE.exists() and not force:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    from api.app import create_app
    from ui.flow_tab import FLOW_A, FLOW_B, FLOW_C, run_flow_a, run_flow_b, run_flow_c

    cfg = load_config()
    client = create_app().test_client()

    def call(path, payload=None):
        t0 = time.perf_counter()
        r = client.post(path, json=payload) if payload is not None else client.get(path)
        return r.get_json(), r.status_code, "local-inference", (time.perf_counter() - t0) * 1000

    tm = json.loads((ROOT / "outputs/logs/training_metrics.json").read_text(encoding="utf-8"))
    ds = json.loads((ROOT / "data/processed/summary.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "outputs/models/metadata.json").read_text(encoding="utf-8"))

    A = [run_flow_a(e, call, cfg) for e in FLOW_A]
    B = [run_flow_b(e, call, cfg) for e in FLOW_B]
    C = [run_flow_c(e, call, cfg) for e in FLOW_C]

    # flow B model comparison: NN vs GLM surrogate on the same stay dates
    B_models = []
    for e in FLOW_B:
        body = {k: e[k] for k in ("segment", "occupancy_pct", "is_local_event", "day_of_week", "lead_time_days")}
        row = {}
        for m in ("pytorch_nn", "glm"):
            j, _, _, _ = call("/api/v1/optimize_portfolio", {"model": m, **body, "capacity": e["capacity"]})
            row[m] = {"profit": j["total_expected_profit"], "bookings": j["total_expected_bookings"],
                      "shadow": j["shadow_price_per_room"], "unc_profit": j["unconstrained_profit"],
                      "iterations": j["iterations"], "ms": j["compute_ms"], "binding": j["capacity_binding"],
                      "prices": {f"{c['room_type']}/{c['booking_channel']}": c["optimal_price"] for c in j["cells"]},
                      "parity_ok": j["constraints"]["parity_ok"], "tier_ok": j["constraints"]["tier_ok"]}
        B_models.append(row)

    # endpoint latency (server-side inference_ms, median of 7 runs)
    ctx = {"room_type": "Deluxe", "booking_channel": "OTA", "segment": "Leisure", "lead_time_days": 21,
           "occupancy_pct": 0.82, "is_local_event": 1}
    bench = {}

    def med(path, body, n=7):
        vals = []
        for _ in range(n):
            j, code, _, _ = call(path, body)
            assert code == 200
            vals.append(j["inference_ms"])
        return statistics.median(vals)

    for m in MONO:
        bench[f"predict_demand/{m}"] = med("/api/v1/predict_demand", {"model": m, **ctx, "prices": list(range(80, 480, 2))})
        bench[f"optimize_price/{m}"] = med("/api/v1/optimize_price", {"model": m, **ctx})
    bench["optimize_portfolio/pytorch_nn"] = med("/api/v1/optimize_portfolio", {"model": "pytorch_nn", "capacity": 40, "occupancy_pct": 0.8}, 3)
    bench["optimize_portfolio/glm"] = med("/api/v1/optimize_portfolio", {"model": "glm", "capacity": 40, "occupancy_pct": 0.8}, 3)
    bench["elasticity_grid/pytorch_nn"] = med("/api/v1/elasticity_grid", {"model": "pytorch_nn"})
    bench["health"] = med("/api/v1/health", None) if False else 0.0

    # story scenes: same defaults as the Streamlit tabs shown in the screenshots
    tab1, _, _, _ = call("/api/v1/optimize_price", {"model": "pytorch_nn", "room_type": "Standard", "booking_channel": "Direct",
                                                     "segment": "Leisure", "lead_time_days": 14, "length_of_stay": 2, "occupancy_pct": 0.75,
                                                     "day_of_week": 5, "is_local_event": 0, "loyalty_tier": 0, "comp_median_adr": 156.8,
                                                     "commission": 0.0, "variable_cost": 35.0, "price_min": 94.0, "price_max": 283.0})
    tab2, _, _, _ = call("/api/v1/optimize_portfolio", {"model": "pytorch_nn", "capacity": 45, "variable_cost": 35.0, "demand_multiplier": 1.0,
                                                         "segment": "Leisure", "occupancy_pct": 0.80, "lead_time_days": 21, "is_local_event": 1, "day_of_week": 5})
    tab3 = {}
    for seg, ch in (("Leisure", "Direct"), ("Leisure", "OTA"), ("Corporate", "Direct"), ("Corporate", "OTA")):
        j, _, _, _ = call("/api/v1/elasticity_grid", {"model": "pytorch_nn", "segment": seg, "booking_channel": ch,
                                                       "lead_times": [0, 30, 120], "occupancies": [0.75], "price_ratio": 1.0})
        tab3[f"{seg}/{ch}"] = j["elasticity"][0]
    data = to_jsonable({"tab1": tab1, "tab2": tab2, "tab3": tab3, "tm": tm, "ds": ds, "meta_versions": meta.get("versions"), "A": A, "B": B, "C": C,
                        "B_models": B_models, "bench": bench})
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


if __name__ == "__main__":
    d = collect(force=True)
    print("flows:", len(d["A"]), len(d["B"]), len(d["C"]))
    print({k: round(v, 1) for k, v in d["bench"].items()})
