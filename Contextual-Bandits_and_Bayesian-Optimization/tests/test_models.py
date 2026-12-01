import numpy as np
import pandas as pd
import pytest
import torch

from data.synthetic_generator import HospitalityOracle, generate_history, generate_online_stream
from models.bayesian_opt import GPPriceOptimizer
from models.contextual_bandits import GPULinUCB, GPUContextualTS, GPUNeuralLinearTS, make_policy
from models.evaluator import ope_estimates
from models.features import encode, feature_dim, load_config
from models.gpu_utils import get_device, spd_inverse
from models.reward_engine import net_margin

CFG = load_config()
STREAM = generate_online_stream(300, seed=1)


def test_device_fallback_cpu(monkeypatch):
    monkeypatch.setenv("PRICING_DEVICE", "cpu")
    assert get_device(refresh=True).type == "cpu"
    monkeypatch.delenv("PRICING_DEVICE")
    get_device(refresh=True)


def test_reward_formula():
    r = net_margin(200.0, 1, 0.1, 1.0, "Standard")        # inventory plentiful -> no displacement
    assert r == pytest.approx(200 * 0.9 - 35)
    assert net_margin(200.0, 0, 0.1, 0.5, "Standard") == 0.0


def test_linucb_matches_closed_form_ridge():
    pol = GPULinUCB(seed=0)
    rng = np.random.default_rng(0)
    df = STREAM.iloc[:40]
    arms = rng.integers(0, 8, 40)
    r = rng.normal(size=40)
    for i in range(40):                                    # rank-1 Sherman-Morrison path
        pol.update(df.iloc[[i]], [arms[i]], [r[i]])
    X = encode(df).astype(np.float64)
    lam = CFG["bandit"]["ridge_lambda"]
    for a in range(8):
        m = arms == a
        theta = np.linalg.solve(lam * np.eye(feature_dim()) + X[m].T @ X[m], X[m].T @ r[m]) if m.any() else np.zeros(feature_dim())
        np.testing.assert_allclose(pol.theta[a].cpu().numpy(), theta, atol=2e-4)
        A_inv = np.linalg.inv(lam * np.eye(feature_dim()) + X[m].T @ X[m])
        np.testing.assert_allclose(pol.A_inv[a].cpu().numpy(), A_inv, atol=2e-4)


def test_batch_update_equals_sequential():
    a, b = GPULinUCB(seed=0), GPULinUCB(seed=0)
    df = STREAM.iloc[:30]
    arms, r = np.zeros(30, int), np.linspace(0, 1, 30)
    a.update(df, arms, r)
    for i in range(30):
        b.update(df.iloc[[i]], arms[[i]], r[[i]])
    np.testing.assert_allclose(a.A_inv[0].cpu().numpy(), b.A_inv[0].cpu().numpy(), atol=2e-4)


def test_spd_inverse():
    M = torch.randn(3, 6, 6, dtype=torch.float64)
    A = M @ M.transpose(1, 2) + torch.eye(6, dtype=torch.float64)
    torch.testing.assert_close(spd_inverse(A), torch.linalg.inv(A))


@pytest.mark.parametrize("cls", [GPULinUCB, GPUContextualTS, GPUNeuralLinearTS])
def test_propensities_and_guardrails(cls):
    pol = cls(seed=1)
    pol.set_guardrails("Standard", 170.0, 200.0)
    d = pol.select(STREAM)
    assert np.allclose(d.probs.sum(1), 1.0, atol=1e-4)
    assert (d.propensity > 0).all() and (d.propensity <= 1).all()
    std = (STREAM["room_type"] == "Standard").to_numpy()
    assert ((d.price[std] >= 170 - 1e-6) & (d.price[std] <= 200 + 1e-6)).all()
    lo = np.array([pol.guardrails[r][0] for r in STREAM["room_type"]])
    hi = np.array([pol.guardrails[r][1] for r in STREAM["room_type"]])
    assert ((d.price >= lo - 1e-6) & (d.price <= hi + 1e-6)).all()


def test_epsilon_cap_enforced():
    pol = GPULinUCB(seed=0)
    pol.set_epsilon(0.9)
    assert pol.epsilon == pytest.approx(CFG["bandit"]["epsilon_max"])


def test_ts_samples_follow_posterior():
    pol = GPUContextualTS(v=1.0, seed=0)
    pol.update(STREAM.iloc[:200], np.zeros(200, int), np.random.default_rng(0).normal(size=200))
    L = torch.linalg.cholesky(pol.A_inv[0])
    z = torch.randn(20000, feature_dim(), dtype=pol.dtype, device=pol.device)
    cov = torch.cov((z @ L.T).T)
    torch.testing.assert_close(cov, pol.A_inv[0], atol=2.5e-2, rtol=0.1)


def test_neural_retrain_runs():
    pol = GPUNeuralLinearTS(seed=0)
    for i in range(0, 300, 50):
        df = STREAM.iloc[i:i + 50]
        pol.update(df, np.random.default_rng(i).integers(0, 8, 50), np.random.default_rng(i).normal(size=50), booked=np.ones(50))
    pol.retrain()
    assert pol.trained and torch.isfinite(pol.A_inv).all()


def test_checkpoint_roundtrip():
    p = GPULinUCB(seed=0)
    p.update(STREAM.iloc[:20], np.arange(20) % 8, np.ones(20))
    q = GPULinUCB(seed=0)
    q.load_state_dict(p.state_dict())
    torch.testing.assert_close(p.theta, q.theta)


def test_ips_unbiased_on_known_policy():
    rng = np.random.default_rng(0)
    n, K = 40000, 3
    arms = rng.integers(0, K, n)
    true_r = np.array([1.0, 2.0, 0.5])
    r = true_r[arms] + rng.normal(0, 1, n)
    target = np.tile([0.0, 1.0, 0.0], (n, 1))
    est = ope_estimates(arms, r, np.full(n, 1 / K), target, np.zeros((n, K)))
    assert est["ips"] == pytest.approx(2.0, abs=0.08) and est["dr"] == pytest.approx(2.0, abs=0.08)


def test_oracle_heterogeneity_and_cancellation():
    o = HospitalityOracle()
    base = pd.DataFrame([{"lead_time_days": 3, "day_of_week": 2, "length_of_stay": 2, "remaining_inventory_pct": .5, "booking_channel": "Corporate",
                          "loyalty_tier": "None", "competitor_rate_index": 1.0, "seasonality_index": 1.0, "room_type": "Standard"}])
    ota = base.assign(lead_time_days=80, booking_channel="OTA")
    drop = lambda df: o.book_prob(df, [187.0]) - o.book_prob(df, [187.0 * 1.15])  # noqa: E731
    assert drop(ota)[0] > drop(base)[0]                                     # OTA long-lead is more price elastic
    assert o.cancel_prob(ota, [187.0])[0] > o.cancel_prob(base, [187.0])[0]


def test_historical_prices_narrow():
    h = generate_history(3000, 1)
    s = h[h.room_type == "Standard"].price
    assert s.min() >= 180 and s.max() <= 195


def test_gp_fits_smooth_function_and_suggests_in_bounds():
    x = np.linspace(100, 200, 8)
    y = -(x - 150) ** 2 / 100
    opt = GPPriceOptimizer(100, 200).fit(x, y)
    c = opt.posterior_curve(n=50)
    assert abs(c["argmax_mu"] - 150) < 15
    for acq in ("EI", "UCB", "qEI"):
        p = opt.suggest(acq, q=3)["prices"]
        assert ((p >= 100) & (p <= 200)).all()
    assert (c["upper"] >= c["lower"]).all()
