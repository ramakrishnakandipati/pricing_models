"""Worked end-to-end flows (>= 2 examples each) with metrics at every stage; consumed by the Streamlit flow tab.

Flows
  A  Bandit session pricing : offline baseline vs LinUCB before / after online learning (2 guest sessions)
  B  Bayesian optimisation  : naive in-band fit vs GP, before / after exploration (2 room types)
  C  Feedback loop          : booked / not booked / booked-then-cancelled through the live engine (3 events)
  D  Off-policy evaluation  : IPS vs DR vs truth, from the pipeline artifacts
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from data.synthetic_generator import HospitalityOracle, generate_history, generate_online_stream, sample_contexts
from .bayesian_opt import simulate_bo
from .contextual_bandits import make_policy, warm_start
from .engine import PricingEngine
from .evaluator import run_online_simulation, summarize_log
from .features import OUT, base_rates, encode, load_config, tiers

EXAMPLES = {
    "Corporate, short lead, scarce inventory": {
        "lead_time_days": 3, "day_of_week": 1, "length_of_stay": 2, "remaining_inventory_pct": 0.15,
        "booking_channel": "Corporate", "loyalty_tier": "Gold", "competitor_rate_index": 1.05,
        "seasonality_index": 1.15, "room_type": "Standard"},
    "OTA leisure, long lead, plentiful inventory": {
        "lead_time_days": 75, "day_of_week": 5, "length_of_stay": 3, "remaining_inventory_pct": 0.85,
        "booking_channel": "OTA", "loyalty_tier": "None", "competitor_rate_index": 0.95,
        "seasonality_index": 0.9, "room_type": "Standard"},
}


def _offline_ridge(hist: pd.DataFrame, cfg: dict):
    def design(df, price):
        u = np.log(np.asarray(price, float) / base_rates(df, cfg))[:, None]
        X = encode(df)
        return np.hstack([X, u * 10, (u * 10) * X[:, :8]])
    from .reward_engine import reward_scale
    m = Ridge(alpha=1.0).fit(design(hist, hist["price"].to_numpy()), hist["net_margin"].to_numpy() / reward_scale(hist["room_type"], cfg))
    return m, design


def flow_bandit(cfg, oracle, hist, n_online: int = 10000) -> dict:
    mult, labels = tiers(cfg)
    ridge, design = _offline_ridge(hist, cfg)
    pol = make_policy("linucb", cfg=cfg, seed=cfg["seed"])
    pol.set_epsilon(0.0)                                   # deterministic demo decisions
    warm_start(pol, hist, cfg)
    ex_df = pd.DataFrame(list(EXAMPLES.values()))
    before = pol.select(ex_df)
    stream = generate_online_stream(n_online, 31)
    log = run_online_simulation(pol, oracle, stream, seed=31)
    pol.set_epsilon(0.0)
    after = pol.select(ex_df)
    truth = oracle.margins_over_tiers(ex_df)
    base = base_rates(ex_df, cfg)
    from .reward_engine import reward_scale
    off = np.stack([ridge.predict(design(ex_df, base * (1 + mult[k]))) * reward_scale(ex_df["room_type"], cfg) for k in range(len(mult))], axis=1)
    static = int(np.argmin(np.abs(mult)))
    out = []
    for i, name in enumerate(EXAMPLES):
        t = truth[i]
        picks = {"Static rack rate": static, "Offline ridge (greedy)": int(off[i].argmax()),
                 "LinUCB - warm start only": int(before.arm[i]), f"LinUCB - after {n_online:,} sessions": int(after.arm[i])}
        out.append({"name": name, "ctx": EXAMPLES[name], "truth": t.tolist(), "offline": off[i].tolist(),
                    "before": before.mean[i].tolist(), "after": after.mean[i].tolist(),
                    "after_unc": after.std[i].tolist(), "best_arm": int(t.argmax()),
                    "picks": {k: {"arm": v, "label": labels[v], "price": float(base[i] * (1 + mult[v])), "margin": float(t[v]),
                                  "regret": float(t.max() - t[v])} for k, v in picks.items()},
                    "conversion_after": float(oracle.book_prob(ex_df.iloc[[i]], [after.price[i]])[0])})
    s = summarize_log(log)
    s["static_regret_same_stream"] = float(np.mean(oracle.margins_over_tiers(stream).max(1) - oracle.margins_over_tiers(stream)[:, static]))
    return {"examples": out, "labels": labels, "online_summary": s, "n_online": n_online,
            "regret_curve": pd.Series(log["regret"]).rolling(300, min_periods=30).mean().iloc[::20].round(3).tolist()}


def flow_bo(cfg, oracle, rooms=("Standard", "Suite"), n_iter: int = 10) -> dict:
    ctx = sample_contexts(8000, np.random.default_rng(5))
    res = []
    for room in rooms:
        g = cfg["rooms"][room]
        lo, hi = g["floor"], g["ceiling"]
        r0 = simulate_bo(oracle, ctx, room, lo, hi, acq="UCB", n_iter=0, beta=2.0, seed=cfg["seed"], cfg=cfg)
        r1 = simulate_bo(oracle, ctx, room, lo, hi, acq="UCB", n_iter=n_iter, beta=2.0, seed=cfg["seed"], cfg=cfg)
        c0, c1 = r0["optimizer"].posterior_curve(n=160, acq="UCB", beta=2.0), r1["optimizer"].posterior_curve(n=160, acq="UCB", beta=2.0)
        true = oracle.segment_curve(r1["contexts"], c1["grid"])
        band = np.array(g["hist_band"], float)
        slope = np.polyfit(r0["prices"], r0["rewards"], 1)[0]
        naive_p = hi if slope > 0 else lo                   # naive in-band linear fit extrapolates to a boundary
        at = lambda p: float(np.interp(p, c1["grid"], true))  # noqa: E731
        res.append({
            "room": room, "band": band.tolist(), "bounds": [lo, hi], "grid": c1["grid"].tolist(), "true": true.tolist(),
            "seed_prices": r0["prices"].tolist(), "seed_rewards": r0["rewards"].tolist(),
            "new_prices": r1["prices"][4:].tolist(), "new_rewards": r1["rewards"][4:].tolist(),
            "before": {k: c0[k].tolist() for k in ("mu", "lower", "upper")}, "after": {k: c1[k].tolist() for k in ("mu", "lower", "upper")},
            "metrics": {"true_optimum": float(c1["grid"][true.argmax()]), "gp_argmax_before": c0["argmax_mu"], "gp_argmax_after": c1["argmax_mu"],
                        "naive_linear_pick": float(naive_p), "naive_slope": float(slope),
                        "regret_naive": float(true.max() - at(naive_p)), "regret_gp_before": float(true.max() - at(c0["argmax_mu"])),
                        "regret_gp_after": float(true.max() - at(c1["argmax_mu"])),
                        "coverage_before": float(np.mean((true >= c0["lower"]) & (true <= c0["upper"]))),
                        "coverage_after": float(np.mean((true >= c1["lower"]) & (true <= c1["upper"]))),
                        "mean_sigma_in_band": float(np.mean(c1["sigma"][(c1["grid"] >= band[0]) & (c1["grid"] <= band[1])])),
                        "mean_sigma_outside": float(np.mean(c1["sigma"][(c1["grid"] < band[0]) | (c1["grid"] > band[1])])),
                        "n_obs": int(len(r1["prices"])), "max_true_margin": float(true.max())}})
    return {"rooms": res, "n_iter": n_iter}


def flow_feedback(cfg) -> dict:
    eng = PricingEngine(cfg, checkpoint_dir=Path(tempfile.mkdtemp()), warm_rows=3000, persist=False)
    ctx = list(EXAMPLES.values())[0]
    cases = [("Booked, stayed", dict(booked=True, cancelled=False)),
             ("Not booked (shopper left)", dict(booked=False, cancelled=False)),
             ("Booked, later cancelled (delayed)", dict(booked=True, cancelled=True, delayed=True))]
    pol = eng.get_policy("linucb")
    rows = []
    for name, spec in cases:
        rec = eng.recommend(ctx, "linucb")
        th0 = pol.theta[rec["tier_index"]].clone()
        stages = []
        if spec.get("delayed"):
            f1 = eng.feedback(rec["decision_id"], True, False, None, final=False)
            stages.append({"step": "pending (c_hat applied)", "status": f1["status"], "reward": f1["reward"]})
            f2 = eng.feedback(rec["decision_id"], True, True, None, final=True)
            stages.append({"step": "cancellation arrives", "status": f2["status"], "reward": f2["reward"]})
        else:
            f = eng.feedback(rec["decision_id"], spec["booked"], spec["cancelled"])
            stages.append({"step": "outcome", "status": f["status"], "reward": f["reward"]})
        th1 = pol.theta[rec["tier_index"]]
        rows.append({"case": name, "price": rec["price"], "tier": rec["tier_label"], "propensity": rec["propensity"],
                     "expected_margin": rec["expected_net_margin"], "stages": stages,
                     "theta_shift": float((th1 - th0).norm()), "final_reward": stages[-1]["reward"],
                     "updates": pol.n_updates})
    m = eng.metrics_summary()
    return {"events": rows, "service_metrics": {k: m[k] for k in ("decisions", "feedback_events", "bookings", "cancellations", "exploration_ratio",
                                                                  "cumulative_net_margin", "cumulative_regret", "conversion_rate")}}


def compute_all() -> dict:
    cfg = load_config()
    oracle = HospitalityOracle(cfg)
    hist = generate_history(8000, cfg["seed"], cfg)
    mp = OUT / "metrics" / "metrics.json"
    pipe = json.loads(mp.read_text()) if mp.exists() else None
    A, B, C = flow_bandit(cfg, oracle, hist), flow_bo(cfg, oracle), flow_feedback(cfg)
    ov = {
        "mean_example_regret_static": float(np.mean([e["picks"]["Static rack rate"]["regret"] for e in A["examples"]])),
        "mean_example_regret_offline": float(np.mean([e["picks"]["Offline ridge (greedy)"]["regret"] for e in A["examples"]])),
        "mean_example_regret_linucb": float(np.mean([e["picks"][f"LinUCB - after {A['n_online']:,} sessions"]["regret"] for e in A["examples"]])),
        "bo_mean_regret_naive": float(np.mean([r["metrics"]["regret_naive"] for r in B["rooms"]])),
        "bo_mean_regret_gp": float(np.mean([r["metrics"]["regret_gp_after"] for r in B["rooms"]])),
        "online_avg_regret": A["online_summary"]["avg_regret"], "online_static_regret": A["online_summary"]["static_regret_same_stream"],
        "online_best_arm_hit_last_third": A["online_summary"]["best_arm_hit_rate_last_third"],
        "feedback_reward_total": float(sum(e["final_reward"] for e in C["events"])),
    }
    return {"A": A, "B": B, "C": C, "overall": ov, "pipeline": pipe}
