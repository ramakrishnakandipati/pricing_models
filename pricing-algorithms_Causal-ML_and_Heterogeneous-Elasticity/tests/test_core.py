"""Unit tests: DGP properties, GPU fallback, optimiser constraints/edge cases, API contract (Flask test client)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.generator import generate_dataset, split_observational_experiment, true_elasticity  # noqa: E402
from src.optimization.price_optimizer import Cell, TierState, evaluate_prices, optimize_prices  # noqa: E402
from src.utils import gpu_utils  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return generate_dataset(30000)


def test_seed_determinism():
    a, b = generate_dataset(2000), generate_dataset(2000)
    assert np.allclose(a["ln_price"], b["ln_price"]) and (a["booked"] == b["booked"]).all()


def test_positive_price_endogeneity(df):
    obs, _ = split_observational_experiment(df)
    assert np.cov(obs["ln_price"], obs["_latent_demand_shock_u"])[0, 1] > 0.03


def test_promo_rate_and_experiment_share(df):
    assert abs(df["promo_treated"].mean() - 0.12) < 0.01
    assert abs(df["is_experiment"].mean() - 0.20) < 0.02


def test_elasticity_formula_spot_values(df):
    biz = df[(df["is_business"] == 1) & (df["lead_time_days"] < 3)]["true_elasticity"].mean()
    leis = df[(df["is_business"] == 0) & (df["lead_time_days"] > 45)]["true_elasticity"].mean()
    assert -0.7 < biz < -0.3 and -2.4 < leis < -1.3
    row = df.iloc[[0]]
    exp = (-1.40 + 0.65 * row["is_business"].iloc[0] + 0.45 * np.exp(-row["lead_time_days"].iloc[0] / 15)
           - 0.35 * row["channel_ota"].iloc[0] - 0.15 * row["loyalty_tier"].iloc[0])
    assert np.isclose(true_elasticity(row)[0], exp)


def test_latent_shock_not_a_feature():
    from src.data.generator import FEATURE_COLS
    assert not any("latent" in c for c in FEATURE_COLS)


def test_cpu_fallback(monkeypatch):
    monkeypatch.setattr(gpu_utils, "cuda_available", lambda: False)
    cfg = gpu_utils.load_config()
    assert gpu_utils.xgb_params(cfg)["device"] == "cpu"
    assert gpu_utils.catboost_params(cfg)["task_type"] == "CPU"
    assert gpu_utils.get_device().type == "cpu"


def _states():
    return [TierState("Standard", 160, 100, 220, 100, 22), TierState("Deluxe", 220, 140, 300, 60, 26),
            TierState("Executive Suite", 340, 220, 460, 20, 34), TierState("Presidential", 780, 500, 1050, 4, 55)]


def _cells(eps):
    out = []
    for t, d0 in zip(("Standard", "Deluxe", "Executive Suite", "Presidential"), (90, 55, 18, 3)):
        out += [Cell(t, "Direct Web", "Leisure", d0 * 0.5, eps, 0.025), Cell(t, "OTA", "Leisure", d0 * 0.5, eps, 0.16)]
    return out


def test_optimizer_constraints():
    st = _states()
    res = optimize_prices(st, _cells(-1.6), gap=15)
    p = [res.prices[s.name] for s in st]
    assert all(s.p_min - 1e-6 <= x <= s.p_max + 1e-6 for s, x in zip(st, p))
    assert all(p[i + 1] >= p[i] + 15 - 1e-6 for i in range(3))
    m = evaluate_prices(st, _cells(-1.6), res.prices)
    for s in st:
        assert m["per_tier"][s.name]["sold"] <= s.capacity + 1e-6


def test_inelastic_demand_goes_to_price_ceiling():
    st = _states()
    res = optimize_prices(st, _cells(-0.6), gap=15)
    assert all(res.prices[s.name] >= s.p_max * 0.999 for s in st)
    assert len(res.flags["inelastic_cells"]) == 8


def test_positive_elasticity_is_bounded():
    st = _states()
    res = optimize_prices(st, _cells(0.4), gap=15)
    assert all(res.prices[s.name] <= s.p_max + 1e-6 for s in st)


def test_capacity_binds_when_rooms_scarce():
    st = _states()
    st[0].capacity = 60
    res = optimize_prices(st, _cells(-1.6), gap=15)
    assert evaluate_prices(st, _cells(-1.6), res.prices)["per_tier"]["Standard"]["demand"] <= 60 + 1e-4


def test_capacity_infeasible_prices_at_ceiling_and_flags():
    st = _states()
    st[0].capacity = 20          # demand at the price ceiling is still ~54 rooms
    res = optimize_prices(st, _cells(-1.6), gap=15)
    assert res.prices["Standard"] >= st[0].p_max * 0.999
    assert "Standard" in res.flags["capacity_short_tiers"]


# ---- API (requires trained artifacts) ----------------------------------------------------------
needs_models = pytest.mark.skipif(not (ROOT / "output" / "models" / "OrthoIV.joblib").exists(), reason="train first")


@pytest.fixture(scope="module")
def client():
    from api.app import create_app
    app = create_app()
    app.testing = True
    return app.test_client()


@needs_models
def test_api_health_and_validation(client):
    assert client.get("/health").status_code == 200
    r = client.post("/api/v1/elasticity/predict", json={"sessions": [{"room_tier": "X"}]})
    assert r.status_code == 400 and r.get_json()["error"] == "validation_error"
    assert client.post("/api/v1/pricing/optimize", json={"remaining_inventory": {"Nope": 3}}).status_code == 400


@needs_models
def test_api_predict_and_optimize(client):
    s = {"room_tier": "Standard", "channel": "OTA", "lead_time_days": 60, "is_business": 0, "loyalty_tier": 0}
    j = client.post("/api/v1/elasticity/predict", json={"sessions": [s, {**s, "is_business": 1, "lead_time_days": 1}]}).get_json()
    assert j["predictions"][0]["elasticity"] < j["predictions"][1]["elasticity"]  # leisure/early is more elastic
    o = client.post("/api/v1/pricing/optimize", json={}).get_json()
    assert len(o["tiers"]) == 4
