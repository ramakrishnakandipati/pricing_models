"""Statistical, economic and off-policy evaluation metrics shared by all stages."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import poisson


def to_native(obj):
    """Make nested numpy values JSON serialisable; NaN/inf become None."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def save_json(data: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_native(data), indent=2, default=str), encoding="utf-8")


def weighted_quantile_loss(y: np.ndarray, mu: np.ndarray, quantiles) -> float:
    """Pinball loss of Poisson predictive quantiles around the mean forecast, scaled by total demand."""
    mu = np.clip(mu, 1e-9, None)
    losses = []
    for q in quantiles:
        diff = y - poisson.ppf(q, mu)
        losses.append(2.0 * np.sum(np.maximum(q * diff, (q - 1) * diff)) / max(np.sum(y), 1e-9))
    return float(np.mean(losses))


def regression_metrics(y: np.ndarray, pred: np.ndarray, quantiles=(0.1, 0.5, 0.9)) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    nonzero = y > 0
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "mape_nonzero_pct": float(np.mean(np.abs(err[nonzero]) / y[nonzero]) * 100) if nonzero.any() else float("nan"),
        "r2": float(1 - np.sum(err**2) / ss_tot) if ss_tot > 0 else float("nan"),
        "wql": weighted_quantile_loss(y, pred, quantiles),
        "bias": float(err.mean()),
    }


def calibration(y: np.ndarray, pred: np.ndarray, bins: int = 10) -> dict:
    slope, intercept = np.polyfit(pred, y, 1)
    order = np.argsort(pred, kind="stable")
    deciles = [
        {"decile": i + 1, "predicted": float(pred[idx].mean()), "realized": float(y[idx].mean()), "n": int(len(idx))}
        for i, idx in enumerate(np.array_split(order, bins))
    ]
    gap = sum(abs(d["predicted"] - d["realized"]) * d["n"] for d in deciles) / len(y)
    return {"slope": float(slope), "intercept": float(intercept), "expected_calibration_error": float(gap), "deciles": deciles}


def monotonicity_violations(demand_grid: np.ndarray, tolerance: float = 1e-7) -> dict:
    """demand_grid is (contexts, ascending prices). Counts every pair p2 > p1 with D(p2) > D(p1)."""
    n, k = demand_grid.shape
    i, j = np.triu_indices(k, 1)
    diff = demand_grid[:, j] - demand_grid[:, i]
    bad = diff > tolerance
    return {
        "contexts": n,
        "grid_points": k,
        "pairs_checked": int(bad.size),
        "violation_rate_pct": float(bad.mean() * 100),
        "contexts_with_violation_pct": float(bad.any(axis=1).mean() * 100),
        "max_violation_units": float(np.clip(diff, 0, None).max()),
    }


def elasticity_metrics(estimate: np.ndarray, truth: np.ndarray) -> dict:
    estimate, truth = np.asarray(estimate, float), np.asarray(truth, float)
    err = estimate - truth
    corr = np.corrcoef(estimate, truth)[0, 1] if np.std(estimate) > 1e-12 and np.std(truth) > 1e-12 else float("nan")
    return {
        "mean_estimate": float(estimate.mean()),
        "mean_truth": float(truth.mean()),
        "bias": float(err.mean()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "sign_consistency_pct": float((estimate < 0).mean() * 100),
        "correlation": float(corr),
    }


def pct_lift(new: float, base: float) -> float:
    return float((new - base) / abs(base) * 100) if base else float("nan")


def kernel_ips_dr(
    reward: np.ndarray,
    logged_u: np.ndarray,
    target_u: np.ndarray,
    density_u: np.ndarray,
    model_reward_logged: np.ndarray,
    model_reward_target: np.ndarray,
    bandwidth: float,
    clip_quantile: float = 0.99,
) -> dict:
    """Self-normalised kernel IPS and doubly robust values for a deterministic continuous-price policy.

    u = price / competitor ADR; density_u is the logging policy's density of u at the logged value.
    """
    kernel = np.exp(-0.5 * ((logged_u - target_u) / bandwidth) ** 2) / (bandwidth * np.sqrt(2 * np.pi))
    weights = kernel / np.clip(density_u, 1e-6, None)
    positive = weights[weights > 1e-12]
    cap = np.quantile(positive, clip_quantile) if positive.size else 0.0
    weights = np.minimum(weights, cap)
    total = max(weights.sum(), 1e-12)
    return {
        "ips_value": float(np.sum(weights * reward) / total),
        "dr_value": float(model_reward_target.mean() + np.sum(weights * (reward - model_reward_logged)) / total),
        "direct_method_value": float(model_reward_target.mean()),
        "logged_value": float(reward.mean()),
        "effective_sample_size": float(total**2 / max(np.sum(weights**2), 1e-12)),
        "n": int(len(reward)),
        "bandwidth": float(bandwidth),
    }
