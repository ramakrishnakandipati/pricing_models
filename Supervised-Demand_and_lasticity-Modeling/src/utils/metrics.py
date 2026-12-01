"""Metrics: LogLoss, AUC, Brier, ECE, monotonicity audit, revenue lift, JSON helpers."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


def clip_prob(p):
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def safe_div(a, b, default=0.0):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    shape = np.broadcast(a, b).shape
    out = np.full(shape, default, dtype=np.float64)
    np.divide(a, b, out=out, where=np.abs(b) > 1e-12)
    return out


def logloss(y, p):
    return float(log_loss(y, clip_prob(p), labels=[0, 1]))


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def brier(y, p):
    return float(brier_score_loss(y, clip_prob(p)))


def calibration_curve(y, p, n_bins: int = 15):
    y, p = np.asarray(y, float), clip_prob(p)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf.append(p[m].mean())
            acc.append(y[m].mean())
            cnt.append(int(m.sum()))
    return np.array(conf), np.array(acc), np.array(cnt)


def ece(y, p, n_bins: int = 15):
    conf, acc, cnt = calibration_curve(y, p, n_bins)
    if cnt.sum() == 0:
        return float("nan")
    return float(np.sum(cnt * np.abs(conf - acc)) / cnt.sum())


def monotonicity_violation_rate(D: np.ndarray, tol: float = 1e-6) -> dict:
    """D: (n_rows, n_prices) demand on an ascending price grid.
    Returns % of adjacent price pairs where demand RISES, and % of rows with any rise."""
    diffs = np.diff(D, axis=1)
    viol = diffs > tol
    return {"pair_violation_pct": float(100.0 * viol.mean()),
            "row_violation_pct": float(100.0 * viol.any(axis=1).mean())}


def point_elasticity_logit(beta_p, p, D):
    """Closed-form logit elasticity: eps = beta_p * p * (1 - D)."""
    return beta_p * p * (1.0 - clip_prob(D))


def net_profit(price, demand, tau, cv):
    return (np.asarray(price) * (1.0 - np.asarray(tau)) - cv) * np.asarray(demand)


def revenue_lift_pct(profit_new, profit_base):
    base = float(np.sum(profit_base))
    if abs(base) < 1e-9:
        return 0.0
    return float(100.0 * (float(np.sum(profit_new)) - base) / abs(base))


def to_jsonable(o):
    """Recursively convert numpy / torch / pandas types to JSON-safe Python."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if hasattr(o, "detach"):  # torch tensor
        return to_jsonable(o.detach().cpu().numpy())
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if hasattr(o, "get") and hasattr(o, "dtype") and not isinstance(o, dict):  # cupy
        return to_jsonable(o.get())
    if isinstance(o, np.generic):
        return to_jsonable(o.item())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o
