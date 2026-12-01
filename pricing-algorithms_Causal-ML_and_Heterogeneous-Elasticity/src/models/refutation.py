"""Causal validation: placebo treatment, random common cause, subset refutation and ERUPT policy evaluation."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

from src.data.generator import FEATURE_COLS, PRICE_MULTS, true_log_demand
from src.models.dml_models import CausalElasticityEstimator
from src.utils.gpu_utils import load_config
from src.utils.logger import get_logger

log = get_logger("refute")
Factory = Callable[[], CausalElasticityEstimator]


def _mean_eps(est: CausalElasticityEstimator, df: pd.DataFrame) -> float:
    return float(est.predict(df)["eps"].mean())


def _p_zero(vals: np.ndarray) -> float:
    """Two-sided t-test p-value of H0: mean(vals) == 0."""
    if len(vals) < 2 or np.std(vals, ddof=1) == 0:
        return float("nan")
    return float(stats.ttest_1samp(vals, 0.0).pvalue)


def placebo_treatment_test(factory: Factory, obs: pd.DataFrame, n: int = 5, seed: int = 42) -> dict[str, Any]:
    """Permute ln(price): the causal effect of a placebo price must be ~0 and statistically insignificant."""
    rng = np.random.default_rng(seed)
    ests = []
    for _ in range(n):
        d = obs.copy()
        d["ln_price"] = rng.permutation(d["ln_price"].to_numpy())
        ests.append(_mean_eps(factory().fit(d), d))
    ests = np.array(ests)
    p = _p_zero(ests)
    return {"test": "placebo_treatment", "placebo_mean_eps": float(ests.mean()), "placebo_sd": float(ests.std(ddof=1)),
            "p_value": p, "passed": bool(abs(ests.mean()) < 0.25 or (p == p and p > 0.05))}


def random_common_cause_test(factory: Factory, obs: pd.DataFrame, original: float, n: int = 5,
                             seed: int = 42) -> dict[str, Any]:
    """Add an irrelevant random covariate; the estimate must not move."""
    rng = np.random.default_rng(seed)
    diffs, vals = [], []
    for _ in range(n):
        d = obs.copy()
        d["_noise_cause"] = rng.normal(size=len(d))
        v = _fit_with_extra(factory(), d)
        vals.append(v)
        diffs.append(v - original)
    diffs = np.array(diffs)
    p = _p_zero(diffs)
    return {"test": "random_common_cause", "refuted_mean_eps": float(np.mean(vals)), "mean_shift": float(diffs.mean()),
            "p_value": p, "passed": bool(abs(diffs.mean()) < 0.1)}


def _fit_with_extra(est: CausalElasticityEstimator, d: pd.DataFrame) -> float:
    """Fit with the extra random column appended to the control set W (heterogeneity basis unchanged)."""
    import src.models.dml_models as dml
    import src.models.iv_models as iv
    orig = list(dml.FEATURE_COLS)
    try:
        for mod in (dml, iv):
            mod.FEATURE_COLS = orig + ["_noise_cause"]
        est.fit(d)
        eps = float(est.predict(d)["eps"].mean())
    finally:
        for mod in (dml, iv):
            mod.FEATURE_COLS = orig
    return eps


def subset_refutation_test(factory: Factory, obs: pd.DataFrame, original: float, n: int = 5, frac: float = 0.8,
                           seed: int = 42) -> dict[str, Any]:
    vals = []
    for i in range(n):
        d = obs.sample(frac=frac, random_state=seed + i).reset_index(drop=True)
        vals.append(_mean_eps(factory().fit(d), d))
    vals = np.array(vals)
    diffs = vals - original
    return {"test": "subset", "subset_mean_eps": float(vals.mean()), "subset_sd": float(vals.std(ddof=1)),
            "mean_shift": float(diffs.mean()), "p_value": _p_zero(diffs), "passed": bool(abs(diffs.mean()) < 0.1)}


def run_refutations(name: str, factory: Factory, obs: pd.DataFrame, cfg: dict[str, Any] | None = None
                    ) -> dict[str, Any]:
    cfg = cfg or load_config()
    rc = cfg["models"]["refutation"]
    original = _mean_eps(factory().fit(obs), obs)
    out = {"model": name, "original_mean_eps": original,
           "placebo": placebo_treatment_test(factory, obs, rc["n_placebo"], cfg["seed"]),
           "random_common_cause": random_common_cause_test(factory, obs, original, rc["n_placebo"], cfg["seed"]),
           "subset": subset_refutation_test(factory, obs, original, rc["n_subsets"], rc["subset_frac"], cfg["seed"])}
    log.info(f"refutation {name}: placebo={out['placebo']['placebo_mean_eps']:.3f} "
             f"rcc shift={out['random_common_cause']['mean_shift']:.3f} subset shift={out['subset']['mean_shift']:.3f}")
    return out


# ----------------------------------------------------------------------------------------------
# ERUPT: Expected Revenue Under Proposed Treatment on the randomised price experiment
# ----------------------------------------------------------------------------------------------
def policy_multiplier(eps_hat: np.ndarray, grid: np.ndarray = PRICE_MULTS) -> np.ndarray:
    """Revenue-maximising price multiplier on the experiment grid under constant elasticity: argmax m^(1+eps)."""
    score = np.power(grid[None, :], 1.0 + np.asarray(eps_hat)[:, None])
    return grid[score.argmax(1)]


def erupt(exp_df: pd.DataFrame, policy_mult: np.ndarray, grid: np.ndarray = PRICE_MULTS) -> float:
    """Inverse-propensity ERUPT of realised revenue (uniform randomisation, propensity 1/K)."""
    matched = np.isclose(exp_df["price_mult_grid"].to_numpy(), policy_mult)
    revenue = exp_df["booked"].to_numpy() * exp_df["adr_price"].to_numpy()
    return float((matched * revenue).mean() * len(grid))


def erupt_se(exp_df: pd.DataFrame, policy_mult: np.ndarray, grid: np.ndarray = PRICE_MULTS) -> float:
    matched = np.isclose(exp_df["price_mult_grid"].to_numpy(), policy_mult)
    z = matched * exp_df["booked"].to_numpy() * exp_df["adr_price"].to_numpy() * len(grid)
    return float(z.std(ddof=1) / np.sqrt(len(z)))


def oracle_expected_revenue(df: pd.DataFrame, new_price: np.ndarray, delta_u: float | None = None) -> np.ndarray:
    """Noise-free structural expected revenue per session at ``new_price`` (uses the latent shock)."""
    cfg_delta = delta_u if delta_u is not None else load_config()["dgp"]["delta_u"]
    y = true_log_demand(df, np.log(new_price), df["promo_treated"].to_numpy(), df["_latent_demand_shock_u"].to_numpy(),
                        cfg_delta)
    return new_price * np.minimum(np.exp(y), 0.98)


def evaluate_policies(exp_df: pd.DataFrame, eps_by_model: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    fixed = {"Historical RMS (m=1.00)": np.ones(len(exp_df)),
             "Oracle (true elasticity)": policy_multiplier(exp_df["true_elasticity"].to_numpy())}
    pols = {**fixed, **{k: policy_multiplier(v) for k, v in eps_by_model.items()}}
    base = erupt(exp_df, np.ones(len(exp_df)))
    for name, m in pols.items():
        e = erupt(exp_df, m)
        oracle = float(oracle_expected_revenue(exp_df, exp_df["price_ref"].to_numpy() * m).mean())
        rows.append({"policy": name, "erupt_revenue": e, "erupt_se": erupt_se(exp_df, m), "erupt_lift_pct": 100 * (e / base - 1),
                     "oracle_expected_revenue": oracle, "mean_multiplier": float(m.mean())})
    return pd.DataFrame(rows)
