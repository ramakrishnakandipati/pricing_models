"""Ground-truth conversion model used by the simulator and for counterfactual evaluation.

True demand strictly decreases in price (segment-specific elasticity), but historical
prices were raised in high-demand periods (observed occupancy/event + an unobserved
`latent_shock`), which confounds naive models.
"""
from __future__ import annotations

import numpy as np

SEG_ALPHA = {"Leisure": 0.0, "Corporate": 0.5, "Group": -0.4}
CHAN_ALPHA = {"Direct": 0.2, "OTA": 0.0, "GDS": 0.1}
ROOM_ALPHA = {"Standard": 0.0, "Deluxe": -0.15, "Suite": -0.45}
SEG_BETA = {"Leisure": -1.7, "Corporate": -0.8, "Group": -1.2}
CHAN_BETA = {"Direct": 0.0, "OTA": -0.4, "GDS": -0.1}
CURVATURE = 3.0
BASE_ALPHA = -1.55


def _map(arr, table):
    return np.array([table[a] for a in arr], dtype=float)


def true_logit(df, price):
    """df: DataFrame with context columns (n rows). price: (n,) or (n, m) array."""
    price = np.asarray(price, dtype=float)
    comp = df["comp_median_adr"].to_numpy(float)
    seg = df["segment"].to_numpy()
    lead = df["lead_time_days"].to_numpy(float)
    occ = df["occupancy_pct"].to_numpy(float)
    event = df["is_local_event"].to_numpy(float)
    wk = df["is_weekend"].to_numpy(float)
    loy = df["loyalty_tier"].to_numpy(float)
    los = df["length_of_stay"].to_numpy(float)
    shock = df["latent_shock"].to_numpy(float) if "latent_shock" in df else np.zeros(len(df))

    lead_term = np.where(seg == "Leisure", -0.006 * lead,
                         np.where(seg == "Corporate", 0.4 * (lead <= 3), -0.003 * lead))
    alpha = (BASE_ALPHA + _map(seg, SEG_ALPHA) + _map(df["booking_channel"].to_numpy(), CHAN_ALPHA)
             + _map(df["room_type"].to_numpy(), ROOM_ALPHA) + lead_term + 1.8 * (occ - 0.6)
             + 0.6 * event + 0.15 * wk + 0.25 * loy - 0.03 * (los - 3) + 0.25 * shock)
    beta = (_map(seg, SEG_BETA) + _map(df["booking_channel"].to_numpy(), CHAN_BETA) + 0.2 * loy + 0.25 * event
            - 0.4 * ((seg == "Corporate") & (lead <= 3)) - 0.3 * ((seg == "Leisure") & (lead > 45)))
    beta = np.minimum(beta, -0.1)

    if price.ndim == 2:
        comp, alpha, beta = comp[:, None], alpha[:, None], beta[:, None]
    ratio = np.clip(price / np.maximum(comp, 1e-6), 0.3, 4.0)
    lnr = np.log(ratio)
    term = beta * lnr * (1.0 + CURVATURE * np.maximum(lnr, 0.0))  # decreasing in price
    return alpha + term


def true_prob(df, price):
    return 1.0 / (1.0 + np.exp(-true_logit(df, price)))
