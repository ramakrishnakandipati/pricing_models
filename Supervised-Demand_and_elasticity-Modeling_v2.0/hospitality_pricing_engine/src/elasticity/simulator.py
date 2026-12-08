"""Point and arc elasticity obtained by perturbing price through the fitted demand model."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clip_to_support(prices: np.ndarray, comp: np.ndarray, support: tuple[float, float]) -> np.ndarray:
    return np.clip(prices, support[0] * comp, support[1] * comp)


def point_elasticity(model, features, contexts: pd.DataFrame, prices: np.ndarray, window: float = 0.05) -> np.ndarray:
    """e = (dD/dp) * (p / D) by central difference over +/- window (tree curves are step functions)."""
    frame = features.complete(contexts)
    prices = np.asarray(prices, float)
    comp = frame["competitor_adr"].to_numpy(float)
    low = _clip_to_support(prices * (1 - window), comp, features.price_support)
    high = _clip_to_support(prices * (1 + window), comp, features.price_support)
    # Outside the observed support, fall back to the unclipped window instead of a zero-width one.
    degenerate = high - low < prices * window * 0.5
    low = np.where(degenerate, prices * (1 - window), low)
    high = np.where(degenerate, prices * (1 + window), high)
    mid = (low + high) / 2
    grid = model.demand_grid(features.transform(frame), np.column_stack([low, mid, high]))
    slope = (grid[:, 2] - grid[:, 0]) / (high - low)
    return slope * mid / np.clip(grid[:, 1], 1e-6, None)


def arc_elasticity(model, features, context: pd.DataFrame, price: float, perturbations) -> list[dict]:
    """Midpoint arc elasticity between `price` and each perturbed price (single context)."""
    frame = features.complete(context.iloc[[0]])
    comp = float(frame["competitor_adr"].iloc[0])
    requested = price * (1 + np.asarray(perturbations, float))
    clipped = _clip_to_support(requested, np.full_like(requested, comp), features.price_support)
    demand = model.demand_grid(features.transform(frame), np.concatenate([[price], clipped])[None, :])[0]
    out = []
    for change, new_price, new_demand, asked in zip(perturbations, clipped, demand[1:], requested):
        dp = (new_price - price) / ((new_price + price) / 2)
        dd = (new_demand - demand[0]) / max((new_demand + demand[0]) / 2, 1e-9)
        out.append({
            "perturbation": float(change), "price": float(new_price), "demand": float(new_demand),
            "arc_elasticity": float(dd / dp) if abs(dp) > 1e-9 else None,
            "clipped_to_support": bool(abs(asked - new_price) > 1e-6),
        })
    return out


def demand_curve(model, features, context: pd.DataFrame, prices: np.ndarray) -> np.ndarray:
    frame = features.complete(context.iloc[[0]])
    return model.demand_grid(features.transform(frame), np.asarray(prices, float)[None, :])[0]
