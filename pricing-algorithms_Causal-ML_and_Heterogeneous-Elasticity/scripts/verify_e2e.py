"""Automated end-to-end verification: artifacts, metric sanity, live API contract and (optionally) Playwright captures.

    python scripts/verify_e2e.py                # starts servers if needed, captures screenshots, checks everything
    python scripts/verify_e2e.py --no-capture   # reuse existing screenshots (used by run_all.py)
Exit code is non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _servers import API_URL, running_servers  # noqa: E402

RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> None:
    RESULTS.append((bool(ok), msg))
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def verify_artifacts() -> dict:
    print("Artifacts")
    for rel in ("output/metrics/metrics.json", "output/metrics/elasticity_scorecard.csv", "output/metrics/pricing_simulation.csv",
                "output/models/OrthoIV.joblib", "output/models/DeepIV.pt", "output/models/CausalForestDML.joblib",
                "output/models/PromoCausalForest.joblib", "output/models/X-Learner.joblib"):
        check((ROOT / rel).exists(), f"exists: {rel}")
    plots = list((ROOT / "output" / "plots").glob("*.png"))
    check(len(plots) >= 6, f"{len(plots)} diagnostic plots written")
    return json.loads((ROOT / "output" / "metrics" / "metrics.json").read_text(encoding="utf-8"))


def verify_metrics(m: dict) -> None:
    print("Metric sanity (causal methods must beat the biased baseline)")
    el = {r["model"]: r for r in m["elasticity"]}
    check(el["Biased XGBoost"]["bias"] > 0.3, f"biased XGBoost is biased upward (bias {el['Biased XGBoost']['bias']:+.2f})")
    check(el["OrthoIV"]["rmse"] < 0.25 * el["Biased XGBoost"]["rmse"], f"OrthoIV RMSE {el['OrthoIV']['rmse']:.3f} << biased {el['Biased XGBoost']['rmse']:.3f}")
    check(el["DeepIV"]["rmse"] < 0.5 * el["Biased XGBoost"]["rmse"], f"DeepIV RMSE {el['DeepIV']['rmse']:.3f} < half of biased")
    check(abs(el["OrthoIV"]["bias_pct"]) < 5, f"OrthoIV bias {el['OrthoIV']['bias_pct']:+.1f}%")
    check((el["OrthoIV"]["ci_coverage_95"] or 0) > 0.85, f"OrthoIV 95% CI coverage {el['OrthoIV']['ci_coverage_95']}")
    for r in m["refutations"]:
        check(r["placebo"]["passed"], f"{r['model']} placebo treatment passes (mean eps {r['placebo']['placebo_mean_eps']:+.3f})")
        check(r["random_common_cause"]["passed"] and r["subset"]["passed"], f"{r['model']} random-common-cause + subset stable")
    sim = {r["policy"]: r for r in m["pricing_simulation"]}
    causal = next(v for k, v in sim.items() if k.startswith("Causal ML Pricing (OrthoIV"))
    biased = next(v for k, v in sim.items() if k.startswith("Biased"))
    check(causal["revpar"] > sim["Historical RMS"]["revpar"], f"causal pricing RevPAR lift {causal['revpar_lift_pct']:+.2f}% vs historical")
    check(causal["revpar"] > biased["revpar"], f"causal RevPAR ${causal['revpar']:.1f} > biased ${biased['revpar']:.1f}")
    check(biased["revpar"] < sim["Historical RMS"]["revpar"], f"biased pricing destroys RevPAR ({biased['revpar_lift_pct']:+.2f}%)")


SESSION = {"room_tier": "Deluxe", "channel": "OTA", "lead_time_days": 45, "is_business": 0, "loyalty_tier": 1,
           "competitor_adr": 230, "occupancy_on_books": 0.72}


def verify_api() -> None:
    print("Flask API contract")
    r = requests.get(f"{API_URL}/health", timeout=30)
    check(r.status_code == 200 and r.json()["status"] == "ok", "GET /health -> 200 ok")
    check("gpu" in r.json() and "models_available" in r.json(), "/health reports GPU + model inventory")
    r = requests.get(f"{API_URL}/api/v1/models/metrics", timeout=30)
    check(r.status_code == 200 and len(r.json()["elasticity"]) >= 7, "GET /api/v1/models/metrics -> benchmark table")
    r = requests.post(f"{API_URL}/api/v1/elasticity/predict", json={"model": "OrthoIV", "sessions": [SESSION], "n_grid": 9}, timeout=60)
    j = r.json()
    p = j["predictions"][0] if r.status_code == 200 else {}
    check(r.status_code == 200 and p["ci95"][0] < p["elasticity"] < p["ci95"][1], f"POST elasticity/predict -> eps {p.get('elasticity', float('nan')):.3f} inside its CI")
    check(len(p.get("demand_curve", [])) == 9 and p["demand_curve"][0]["relative_demand"] > p["demand_curve"][-1]["relative_demand"], "demand curve is downward sloping")
    r = requests.post(f"{API_URL}/api/v1/elasticity/predict", json={"sessions": [{**SESSION, "room_tier": "Penthouse"}]}, timeout=30)
    check(r.status_code == 400, "invalid room_tier -> 400")
    r = requests.post(f"{API_URL}/api/v1/elasticity/predict", data="not json", timeout=30)
    check(r.status_code == 400, "non-JSON body -> 400")
    body = {"remaining_inventory": {"Standard": 70, "Deluxe": 45, "Executive Suite": 18, "Presidential": 3},
            "competitor_rates": {"Standard": 175, "Deluxe": 240, "Executive Suite": 370, "Presidential": 840}}
    r = requests.post(f"{API_URL}/api/v1/pricing/optimize", json=body, timeout=60)
    j = r.json() if r.status_code == 200 else {}
    prices = [t["optimal_adr"] for t in j.get("tiers", [])]
    check(r.status_code == 200 and prices == sorted(prices), f"POST pricing/optimize -> monotone tier prices {prices}")
    check(all(t["expected_rooms_sold"] <= t["remaining_inventory"] + 1e-6 for t in j.get("tiers", [])), "optimiser respects remaining inventory")
    r = requests.post(f"{API_URL}/api/v1/promo/cate", json={"discount_pct": 10, "sessions": [{**SESSION, "loyalty_tier": 0}]}, timeout=60)
    check(r.status_code == 200 and r.json()["predictions"][0]["decision"] in ("TARGET", "REVIEW", "DO NOT TARGET"), "POST promo/cate -> decision")


def verify_screenshots() -> None:
    print("Screenshots")
    shots = list((ROOT / "output" / "screenshots").glob("*.png"))
    check(any(p.name.startswith("streamlit_") for p in shots), f"{sum(p.name.startswith('streamlit_') for p in shots)} Streamlit screenshots")
    check(sum(p.name.startswith("api_") for p in shots) >= 5, f"{sum(p.name.startswith('api_') for p in shots)} API screenshots")
    check(all(p.stat().st_size > 15_000 for p in shots), "no blank/tiny screenshots (>15 KB each)")
    for i in range(1, 7):
        check(any(p.name.startswith(f"streamlit_{i}_") for p in shots), f"Streamlit tab {i} captured")
    check(sum(p.name.startswith("streamlit_1_end_to_end_flow") for p in shots) >= 4, "end-to-end flow tab captured in >= 4 scroll steps")
    readme = (ROOT / "README.md")
    check(readme.exists() and "```mermaid" in readme.read_text(encoding="utf-8") and "output/screenshots" in readme.read_text(encoding="utf-8"),
          "README.md contains Mermaid diagrams + embedded screenshots")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-capture", action="store_true")
    a = ap.parse_args()
    m = verify_artifacts()
    verify_metrics(m)
    with running_servers():
        verify_api()
        if not a.no_capture:
            import capture_screenshots
            capture_screenshots.main()
            import update_readme
            update_readme.main()
    verify_screenshots()
    failed = [msg for ok, msg in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("FAILED:\n  - " + "\n  - ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
