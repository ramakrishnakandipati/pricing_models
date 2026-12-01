"""Online simulation harness, regret / convergence metrics, and off-policy evaluation (IPS, SNIPS, DR)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from .contextual_bandits import BasePolicy
from .features import ROOM_TYPES, base_rates, encode, load_config, tiers
from .reward_engine import CancelRiskModel, net_margin, reward_scale


# ----------------------------------------------------------------------------- online loop
def run_online_simulation(policy: BasePolicy, oracle, stream: pd.DataFrame, batch: int = 16, seed: int = 3,
                          learn: bool = True, cancel_model: CancelRiskModel | None = None) -> pd.DataFrame:
    """Sessions arrive in mini-batches (concurrent shoppers); posterior updates after each batch.
    Reward at update time uses the agent's own c_hat (no oracle peeking); cancellations then train c_hat."""
    cfg = policy.cfg
    rng = np.random.default_rng(seed)
    cm = cancel_model or CancelRiskModel()
    rows = []
    for i in range(0, len(stream), batch):
        df = stream.iloc[i:i + batch]
        d = policy.select(df)
        booked, cancelled = oracle.sample_outcome(df, d.price, rng)
        chat = cm.predict(df, d.price)
        r_usd = net_margin(d.price, booked, chat, df["remaining_inventory_pct"], df["room_type"], cfg)
        if learn:
            policy.update(df, d.arm, r_usd / reward_scale(df["room_type"], cfg), booked=booked)
        bk = booked == 1
        if bk.any():
            cm.update(df[bk], d.price[bk], cancelled[bk])
        margins = oracle.margins_over_tiers(df)
        k = np.arange(len(df))
        rows.append(pd.DataFrame({
            "t": np.arange(i, i + len(df)), "arm": d.arm, "price": d.price, "propensity": d.propensity,
            "explored": d.explored, "booked": booked, "cancelled": cancelled, "reward_usd": r_usd,
            "realised_usd": net_margin(d.price, booked, cancelled, df["remaining_inventory_pct"], df["room_type"], cfg),
            "oracle_best_arm": margins.argmax(1), "oracle_best": margins.max(1), "chosen_expected": margins[k, d.arm],
            "regret": margins.max(1) - margins[k, d.arm], "room_type": df["room_type"].to_numpy()}))
    log = pd.concat(rows, ignore_index=True)
    log["cum_reward"] = log["chosen_expected"].cumsum()
    log["cum_regret"] = log["regret"].cumsum()
    log["explore_rate"] = log["explored"].expanding().mean()
    return log


# ----------------------------------------------------------------------------- summary metrics
def summarize_log(log: pd.DataFrame) -> dict:
    n = len(log)
    third = max(n // 3, 1)
    share = np.bincount(log["arm"], minlength=8) / n
    ent = float(-(share[share > 0] * np.log(share[share > 0])).sum() / np.log(len(share)))
    return {
        "n": n, "cumulative_expected_margin": float(log["chosen_expected"].sum()),
        "cumulative_realised_margin": float(log["realised_usd"].sum()),
        "cumulative_regret": float(log["regret"].sum()), "avg_regret": float(log["regret"].mean()),
        "avg_regret_first_third": float(log["regret"].iloc[:third].mean()),
        "avg_regret_last_third": float(log["regret"].iloc[-third:].mean()),
        "best_arm_hit_rate_last_third": float((log["arm"] == log["oracle_best_arm"]).iloc[-third:].mean()),
        "explore_rate": float(log["explored"].mean()), "explore_rate_last_third": float(log["explored"].iloc[-third:].mean()),
        "conversion": float(log["booked"].mean()), "arm_share_entropy": ent,
        "mean_price": float(log["price"].mean()), "min_price": float(log["price"].min()), "max_price": float(log["price"].max()),
    }


# ----------------------------------------------------------------------------- off-policy evaluation
def _features_with_arm_models(X: np.ndarray, a: np.ndarray, r: np.ndarray, K: int, alpha: float = 5.0):
    models = []
    for k in range(K):
        m = a == k
        models.append(Ridge(alpha=alpha).fit(X[m], r[m]) if m.sum() >= 5 else None)
    return models


def fit_reward_model(df: pd.DataFrame, arms: np.ndarray, reward_norm: np.ndarray, K: int, folds: int = 2, seed: int = 0):
    """Cross-fitted per-arm ridge q_hat(x,a): returns (n,K) out-of-fold predictions (avoids DR overfit bias)."""
    X = encode(df)
    idx = np.random.default_rng(seed).permutation(len(df))
    parts = np.array_split(idx, folds)
    q = np.zeros((len(df), K))
    for f in range(folds):
        te, tr = parts[f], np.concatenate([parts[g] for g in range(folds) if g != f])
        ms = _features_with_arm_models(X[tr], arms[tr], reward_norm[tr], K)
        fallback = reward_norm[tr].mean()
        for k, m in enumerate(ms):
            q[te, k] = m.predict(X[te]) if m is not None else fallback
    return q


def ope_estimates(arms, reward, logged_prop, target_probs, q_hat, clip: float = 20.0) -> dict:
    """IPS / SNIPS / DM / DR value estimates of a target policy from logged (a, r, pi_log) data."""
    n = len(arms)
    idx = np.arange(n)
    w = np.minimum(target_probs[idx, arms] / np.maximum(logged_prop, 1e-6), clip)
    ips = float(np.mean(w * reward))
    snips = float(np.sum(w * reward) / max(np.sum(w), 1e-9))
    dm_terms = (target_probs * q_hat).sum(1)
    dr_terms = dm_terms + w * (reward - q_hat[idx, arms])
    ess = float(np.sum(w) ** 2 / max(np.sum(w ** 2), 1e-9))
    return {"ips": ips, "snips": snips, "dm": float(dm_terms.mean()), "dr": float(dr_terms.mean()),
            "dr_se": float(dr_terms.std(ddof=1) / np.sqrt(n)), "ips_se": float((w * reward).std(ddof=1) / np.sqrt(n)),
            "ess": ess}


def true_policy_value(oracle, df: pd.DataFrame, target_probs: np.ndarray) -> float:
    """Ground-truth E[R] of a stochastic tier policy under the hidden oracle (per session, $)."""
    return float((target_probs * oracle.margins_over_tiers(df)).sum(1).mean())


def evaluate_policies_offline(oracle, logging_policy, target_policies: dict[str, BasePolicy], contexts: pd.DataFrame,
                              seed: int = 21, clip: float = 20.0) -> dict:
    """Log with `logging_policy` (propensities recorded), then estimate every target policy offline."""
    cfg = logging_policy.cfg
    rng = np.random.default_rng(seed)
    d = logging_policy.select(contexts)
    booked, cancelled = oracle.sample_outcome(contexts, d.price, rng)
    r = net_margin(d.price, booked, cancelled, contexts["remaining_inventory_pct"], contexts["room_type"], cfg)
    scale = reward_scale(contexts["room_type"], cfg)
    q = fit_reward_model(contexts, d.arm, r / scale, len(logging_policy.mult)) * scale[:, None]
    out = {}
    for name, pol in target_policies.items():
        probs = pol.select(contexts).probs
        est = ope_estimates(d.arm, r, d.propensity, probs, q, clip)
        est["true_value"] = true_policy_value(oracle, contexts, probs)
        out[name] = est
    return out


# ----------------------------------------------------------------------------- offline baseline
def offline_baseline(hist: pd.DataFrame, oracle, test_ctx: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Ridge / MLP margin model trained on narrow-band logs; shows failure outside the logged price band."""
    cfg = cfg or load_config()
    mult, _ = tiers(cfg)

    def design(df, price):
        u = np.log(np.asarray(price, float) / base_rates(df, cfg))[:, None]
        return np.hstack([encode(df), u * 10, (u * 10) * encode(df)[:, :8]])

    X = design(hist, hist["price"].to_numpy())
    y = hist["net_margin"].to_numpy() / reward_scale(hist["room_type"], cfg)
    models = {"ridge": Ridge(alpha=1.0).fit(X, y),
              "mlp": MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=250, early_stopping=True, random_state=0).fit(X, y)}
    base = base_rates(test_ctx, cfg)
    scale = reward_scale(test_ctx["room_type"], cfg)
    truth = oracle.margins_over_tiers(test_ctx, clip=False)
    res = {"per_tier_rmse": {}, "policy": {}}
    pred_all = {}
    for name, m in models.items():
        P = np.stack([m.predict(design(test_ctx, base * (1 + mult[k]))) * scale for k in range(len(mult))], axis=1)
        pred_all[name] = P
        res["per_tier_rmse"][name] = [float(np.sqrt(np.mean((P[:, k] - truth[:, k]) ** 2))) for k in range(len(mult))]
        arm = P.argmax(1)
        res["policy"][name] = {"avg_regret": float((truth.max(1) - truth[np.arange(len(truth)), arm]).mean()),
                               "extreme_tier_share": float(np.isin(arm, [0, len(mult) - 1]).mean())}
    lo = np.array([cfg["rooms"][r]["hist_band"][0] for r in ROOM_TYPES])
    hi = np.array([cfg["rooms"][r]["hist_band"][1] for r in ROOM_TYPES])
    res["in_band_tiers"] = [int(k) for k in range(len(mult))
                            if all(lo[i] <= cfg["rooms"][r]["base_rate"] * (1 + mult[k]) <= hi[i]
                                   for i, r in enumerate(ROOM_TYPES))]
    res["static_regret"] = float((truth.max(1) - truth[:, int(np.argmin(np.abs(mult)))]).mean())
    res["truth_by_tier"] = truth.mean(0).tolist()
    res["pred_by_tier"] = {k: v.mean(0).tolist() for k, v in pred_all.items()}
    return res
