"""GPU-vectorised structural hospitality data generator with known ground-truth elasticity.

DGP summary (all log-scale):
    lnP   = ln(price_ref(X)) + gamma_U*U + gamma_Z*Zc + eta                  (observational rows)
    lnP   = ln(price_ref(X)) + ln(m),  m ~ Uniform{0.85..1.15}                (randomised-experiment rows)
    y_log = g(X) + eps*(X)*(lnP - ln base_adr) + tau*(X)*T + delta_U*U + noise  (log-demand index)
    booked = Bernoulli(min(exp(y_log), 0.98))     # elasticity is a true log-log elasticity of booking probability
U is generated but stored in a column prefixed ``_latent_`` and is never part of ``FEATURE_COLS``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.utils.gpu_utils import get_device, load_config, set_seed, to_numpy
from src.utils.logger import get_logger

log = get_logger("data")
ROOT = Path(__file__).resolve().parents[2]

TIERS = ["Standard", "Deluxe", "Executive Suite", "Presidential"]
CHANNELS = ["Direct Web", "OTA", "Corporate GDS"]
PRICE_MULTS = np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])

FEATURE_COLS = ["lead_time_days", "length_of_stay", "day_of_week", "seasonality_index", "competitor_adr",
                "occupancy_on_books", "loyalty_tier", "is_business", "room_tier_code", "channel_ota",
                "channel_gds"]
INSTRUMENT_COLS = ["housekeeping_labor_surge_idx", "competitor_outage_rooms"]


# ----------------------------------------------------------------------------------------------
# Ground-truth structural functions (numpy; usable by tests, API demos and the UI)
# ----------------------------------------------------------------------------------------------
def true_elasticity(df: pd.DataFrame) -> np.ndarray:
    """eps*(X) = -1.40 + 0.65*Business + 0.45*exp(-lead/15) - 0.35*OTA - 0.15*loyalty."""
    return (-1.40 + 0.65 * df["is_business"].to_numpy() + 0.45 * np.exp(-df["lead_time_days"].to_numpy() / 15.0)
            - 0.35 * df["channel_ota"].to_numpy() - 0.15 * df["loyalty_tier"].to_numpy())


def true_tau(df: pd.DataFrame) -> np.ndarray:
    """Promo CATE on the log-demand index."""
    return (0.18 + 0.15 * (1 - df["is_business"].to_numpy())
            + 0.10 * np.clip(df["lead_time_days"].to_numpy() / 60.0, 0, 1)
            - 0.05 * df["loyalty_tier"].to_numpy() + 0.10 * df["channel_ota"].to_numpy())


def baseline_g(df: pd.DataFrame) -> np.ndarray:
    """Baseline log-demand g(X) at the tier base price (no promo, U = 0)."""
    s = (df["seasonality_index"].to_numpy() - 1.0) / 0.3
    occ = (df["occupancy_on_books"].to_numpy() - 0.6) / 0.2
    comp_rel = np.log(df["competitor_adr"].to_numpy() / df["base_adr"].to_numpy())
    weekday_biz = df["is_business"].to_numpy() * (df["day_of_week"].to_numpy() < 5)
    return (-2.20 + 0.55 * s + 0.40 * occ + 1.20 * comp_rel + 0.18 * df["loyalty_tier"].to_numpy()
            + 0.30 * weekday_biz - 0.28 * df["room_tier_code"].to_numpy()
            - 0.20 * np.log1p(df["length_of_stay"].to_numpy())
            + 0.10 * np.exp(-df["lead_time_days"].to_numpy() / 25.0))


def true_log_demand(df: pd.DataFrame, ln_price: np.ndarray, promo: np.ndarray | float = 0.0,
                    u: np.ndarray | float = 0.0, delta_u: float = 0.45) -> np.ndarray:
    """Noise-free structural log-demand index at an arbitrary price (counterfactual oracle)."""
    ln_ref = np.log(df["base_adr"].to_numpy())
    return baseline_g(df) + true_elasticity(df) * (ln_price - ln_ref) + true_tau(df) * promo + delta_u * u


def price_reference(df: pd.DataFrame) -> np.ndarray:
    """Price a shock-blind RMS would quote: exp(ln base + f_P(X))."""
    base = df["base_adr"].to_numpy()
    s = df["seasonality_index"].to_numpy() - 1.0
    occ = df["occupancy_on_books"].to_numpy() - 0.6
    weekend = (df["day_of_week"].to_numpy() >= 4).astype(float)
    f = (0.45 * s + 0.20 * occ + 0.08 * weekend + 0.35 * np.log(df["competitor_adr"].to_numpy() / base)
         + 0.05 * df["is_business"].to_numpy() + 0.06 * np.exp(-df["lead_time_days"].to_numpy() / 20.0)
         + 0.04 * np.sin(df["lead_time_days"].to_numpy() / 15.0))
    return base * np.exp(f)


# ----------------------------------------------------------------------------------------------
def _mn(probs: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return torch.multinomial(probs, 1, generator=gen).squeeze(1)


def generate_dataset(n: int | None = None, cfg: dict[str, Any] | None = None, seed: int | None = None,
                     device: torch.device | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    seed = cfg["seed"] if seed is None else seed
    n = n or cfg["data"]["n_sessions"]
    dev = device or get_device(cfg["gpu"]["prefer_cuda"])
    set_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    dgp = cfg["dgp"]
    hotel = cfg["hotel"]
    f32 = torch.float32

    def randn(*s: int) -> torch.Tensor:
        return torch.randn(*s, generator=gen, device=dev, dtype=f32)

    def rand(*s: int) -> torch.Tensor:
        return torch.rand(*s, generator=gen, device=dev, dtype=f32)

    def pois(rate: float | torch.Tensor) -> torch.Tensor:
        r = rate if isinstance(rate, torch.Tensor) else torch.full((n,), float(rate), device=dev)
        return torch.poisson(r, generator=gen)

    # ---- segments / categorical structure -----------------------------------------------------
    is_biz = (rand(n) < 0.34).long()
    p_channel = torch.tensor([[0.45, 0.50, 0.05], [0.35, 0.20, 0.45]], device=dev)[is_biz]
    channel = _mn(p_channel, gen)
    p_tier = torch.tensor([[0.50, 0.33, 0.14, 0.03], [0.22, 0.40, 0.30, 0.08]], device=dev)[is_biz]
    tier = _mn(p_tier, gen)
    p_loy = torch.tensor([[0.35, 0.30, 0.20, 0.15], [0.70, 0.20, 0.07, 0.03], [0.40, 0.30, 0.20, 0.10]],
                         device=dev)[channel]
    loyalty = _mn(p_loy, gen)

    # ---- observed confounders X ---------------------------------------------------------------
    lead = torch.where(is_biz == 1, torch.exp(1.6 + 1.1 * randn(n)), torch.exp(3.3 + 0.9 * randn(n)))
    lead = lead.round().clamp(0, 120)
    los = (1 + pois(torch.where(is_biz == 1, 1.0, 2.5))).clamp(1, 14)
    p_dow = torch.tensor([[0.12, 0.12, 0.12, 0.14, 0.18, 0.20, 0.12], [0.22, 0.22, 0.20, 0.17, 0.10, 0.04, 0.05]],
                         device=dev)[is_biz]
    dow = _mn(p_dow, gen)
    doy = rand(n) * 365
    season = (1 + 0.30 * torch.sin(2 * np.pi * (doy - 100) / 365) + 0.03 * randn(n)).clamp(0.65, 1.35)

    base_adr_t = torch.tensor([hotel["base_adr"][t] for t in TIERS], device=dev, dtype=f32)
    base_adr = base_adr_t[tier]
    comp_adr = base_adr * (1 + 0.45 * (season - 1)) * (1 + 0.05 * randn(n)).clamp(0.8, 1.25)
    occ = (0.50 + 0.75 * (season - 1) + 0.22 * torch.exp(-lead / 30) + 0.08 * randn(n)).clamp(0.15, 0.99)

    # ---- unobserved shock U and instruments Z -------------------------------------------------
    u = randn(n)
    z_labor = randn(n)
    z_outage = pois(8.0)
    z_comb = z_labor + 0.5 * (z_outage - 8.0) / np.sqrt(8.0)

    df = pd.DataFrame({
        "session_id": np.arange(n),
        "lead_time_days": to_numpy(lead).astype(float), "length_of_stay": to_numpy(los).astype(float),
        "day_of_week": to_numpy(dow).astype(int),
        "seasonality_index": to_numpy(season), "competitor_adr": to_numpy(comp_adr),
        "occupancy_on_books": to_numpy(occ), "loyalty_tier": to_numpy(loyalty).astype(int),
        "is_business": to_numpy(is_biz).astype(int), "room_tier_code": to_numpy(tier).astype(int),
        "channel_ota": to_numpy((channel == 1).long()).astype(int),
        "channel_gds": to_numpy((channel == 2).long()).astype(int),
        "base_adr": to_numpy(base_adr),
        "housekeeping_labor_surge_idx": to_numpy(z_labor), "competitor_outage_rooms": to_numpy(z_outage),
        "_latent_demand_shock_u": to_numpy(u),
    })
    chan_idx = to_numpy(channel).astype(int)
    df["room_tier"] = np.array(TIERS)[df["room_tier_code"].to_numpy()]
    df["channel"] = np.array(CHANNELS)[chan_idx]
    df["segment"] = np.where(df["is_business"] == 1, "Business", "Leisure")

    # ---- prices -------------------------------------------------------------------------------
    price_ref = price_reference(df)
    eta = to_numpy(dgp["eta_sd"] * randn(n))
    ln_obs = (np.log(price_ref) + dgp["gamma_u"] * df["_latent_demand_shock_u"].to_numpy()
              + dgp["gamma_z"] * to_numpy(z_comb) + eta)
    n_mult = len(PRICE_MULTS)
    mult_idx = np.minimum((to_numpy(rand(n)) * n_mult).astype(int), n_mult - 1)
    is_exp = to_numpy(rand(n)) < cfg["data"]["randomized_fraction"]
    mult = PRICE_MULTS[mult_idx]
    ln_price = np.where(is_exp, np.log(price_ref * mult), ln_obs)
    df["price_ref"] = price_ref
    df["is_experiment"] = is_exp
    df["price_mult_grid"] = np.where(is_exp, mult, np.nan)
    df["adr_price"] = np.exp(ln_price)
    df["ln_price"] = ln_price

    # ---- promo treatment ----------------------------------------------------------------------
    lin = (0.5 * (1 - df["is_business"].to_numpy()) + 0.4 * (df["lead_time_days"].to_numpy() > 30)
           - 0.45 * df["loyalty_tier"].to_numpy() + 0.3 * df["channel_ota"].to_numpy()
           + 0.6 * (df["occupancy_on_books"].to_numpy() < 0.5))
    lo, hi = -15.0, 15.0
    for _ in range(60):  # bisection so that mean propensity == promo_rate
        mid = 0.5 * (lo + hi)
        if (1 / (1 + np.exp(-(lin + mid)))).mean() > cfg["data"]["promo_rate"]:
            hi = mid
        else:
            lo = mid
    prop = 1 / (1 + np.exp(-(lin + 0.5 * (lo + hi))))
    df["true_propensity"] = prop
    df["promo_treated"] = (to_numpy(rand(n)) < prop).astype(int)

    # ---- outcomes -----------------------------------------------------------------------------
    df["true_elasticity"] = true_elasticity(df)
    df["true_tau"] = true_tau(df)
    noise = dgp["outcome_noise_sd"] * to_numpy(randn(n))
    y_log = true_log_demand(df, ln_price, df["promo_treated"].to_numpy(),
                            df["_latent_demand_shock_u"].to_numpy(), dgp["delta_u"]) + noise
    df["log_demand_index"] = y_log
    df["booking_prob"] = np.minimum(np.exp(y_log), 0.98)   # log-log demand: d ln p / d ln P = eps*(X)
    df["booked"] = (to_numpy(rand(n)) < df["booking_prob"].to_numpy()).astype(int)
    hk = np.array([hotel["housekeeping_cost"][t] for t in TIERS])[df["room_tier_code"].to_numpy()]
    comm = np.array([hotel["commission"][c] for c in CHANNELS])[chan_idx]
    df["marginal_cost"] = hk + comm * df["adr_price"].to_numpy()
    cov = np.cov(ln_price[~is_exp], df["_latent_demand_shock_u"].to_numpy()[~is_exp])[0, 1]
    log.info(f"generated {n:,} sessions on {dev}; cov(lnP,U | observational)={cov:.4f}; "
             f"promo rate={df['promo_treated'].mean():.3f}; experiment share={is_exp.mean():.3f}")
    return df


def split_observational_experiment(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[~df["is_experiment"]].reset_index(drop=True), df[df["is_experiment"]].reset_index(drop=True)


def save_dataset(df: pd.DataFrame, path: str | Path | None = None, cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    p = Path(path) if path else ROOT / cfg["data"]["output_path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    return p


def load_dataset(path: str | Path | None = None, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return pd.read_parquet(Path(path) if path else ROOT / cfg["data"]["output_path"])


if __name__ == "__main__":
    print(save_dataset(generate_dataset()))
