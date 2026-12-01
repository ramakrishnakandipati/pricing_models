import pytest
from api.app import create_app
from models.engine import PricingEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    eng = PricingEngine(checkpoint_dir=tmp_path_factory.mktemp("ckpt"), warm_rows=3000, checkpoint_every=5)
    return create_app(eng).test_client()


CTX = {"lead_time_days": 5, "day_of_week": 2, "length_of_stay": 2, "remaining_inventory_pct": 0.3,
       "booking_channel": "Corporate", "loyalty_tier": "Gold", "competitor_rate_index": 1.0,
       "seasonality_index": 1.1, "room_type": "Standard"}


def test_health(client):
    j = client.get("/api/v1/health").get_json()
    assert j["status"] == "ok" and "gpu" in j and "device_name" in j["gpu"]


def test_docs_and_openapi(client):
    assert client.get("/openapi.json").status_code == 200
    spec = client.get("/openapi.json").get_json()
    assert "/api/v1/price/bandit/recommend" in spec["paths"]
    assert client.get("/docs/").status_code in (200, 301, 308) or client.get("/docs").status_code == 200


@pytest.mark.parametrize("algo", ["linucb", "thompson", "neural_ts"])
def test_recommend_feedback_roundtrip(client, algo):
    r = client.post("/api/v1/price/bandit/recommend", json={"context": CTX, "algorithm": algo})
    assert r.status_code == 200
    j = r.get_json()
    assert 150 <= j["price"] <= 250 and 0 < j["propensity"] <= 1 and len(j["arms"]) == 8
    f = client.post("/api/v1/price/bandit/feedback", json={"decision_id": j["decision_id"], "booked": True, "cancelled": False})
    assert f.status_code == 200 and f.get_json()["updated"] is True


def test_guardrail_enforced(client):
    j = client.post("/api/v1/price/bandit/recommend",
                    json={"context": CTX, "algorithm": "linucb", "guardrails": {"floor": 180, "ceiling": 190}}).get_json()
    assert 180 <= j["price"] <= 190


def test_delayed_cancellation_correction(client):
    j = client.post("/api/v1/price/bandit/recommend", json={"context": CTX, "algorithm": "thompson"}).get_json()
    a = client.post("/api/v1/price/bandit/feedback", json={"decision_id": j["decision_id"], "booked": True, "final": False}).get_json()
    b = client.post("/api/v1/price/bandit/feedback", json={"decision_id": j["decision_id"], "booked": True, "cancelled": True}).get_json()
    assert a["status"] == "pending" and b["status"] == "corrected" and b["reward"] < a["reward"]


def test_validation_and_404(client):
    bad = dict(CTX, lead_time_days=500)
    assert client.post("/api/v1/price/bandit/recommend", json={"context": bad}).status_code == 400
    assert client.post("/api/v1/price/bandit/recommend", json={"context": CTX, "algorithm": "nope"}).status_code == 400
    assert client.post("/api/v1/price/bandit/feedback", json={"decision_id": "zzz", "booked": True}).status_code == 404


@pytest.mark.parametrize("acq", ["EI", "UCB", "qEI"])
def test_bayes_optimize(client, acq):
    obs = [{"price": p, "reward": -0.01 * (p - 200) ** 2 + 50} for p in (150, 185, 190, 230, 245)]
    j = client.post("/api/v1/price/bayesian/optimize", json={"room_type": "Standard", "observations": obs, "acquisition": acq}).get_json()
    assert j["next_prices"] and all(150 <= p <= 250 for p in j["next_prices"])
    assert len(j["curve"]["mu"]) == len(j["curve"]["sigma"])


def test_metrics(client):
    j = client.get("/api/v1/metrics/summary").get_json()
    assert j["decisions"] > 0 and 0 <= j["exploration_ratio"] <= 1
