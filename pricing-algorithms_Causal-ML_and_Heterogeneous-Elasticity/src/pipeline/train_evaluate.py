"""End-to-end training / evaluation pipeline.

    python -m src.pipeline.train_evaluate            # full 150k sessions
    python -m src.pipeline.train_evaluate --quick    # 20k sessions smoke run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.generator import FEATURE_COLS, generate_dataset, save_dataset, split_observational_experiment
from src.models.baseline_supervised import fit_baselines
from src.models.dml_models import (CausalElasticityEstimator, CausalForestDMLEstimator, LinearDMLEstimator,
                                   NonParamDMLEstimator, PromoCausalForest)
from src.models.iv_models import DeepIVEstimator, OrthoIVEstimator
from src.models.meta_learners import fit_meta_learners
from src.models.refutation import evaluate_policies, run_refutations
from src.optimization.price_optimizer import cell_scenario_frame, default_states, simulate_counterfactual
from src.utils.gpu_utils import cuda_available, gpu_info, load_config, make_regressor, set_seed
from src.utils.logger import get_logger, log_event

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
log = get_logger("train")


def _timed(label: str, fn, timings: dict[str, float]):
    t = time.perf_counter()
    out = fn()
    timings[label] = round(time.perf_counter() - t, 2)
    log_event(log, f"{label} done in {timings[label]}s", stage=label, seconds=timings[label])
    return out


def score_elasticity(name: str, pred: pd.DataFrame, df: pd.DataFrame) -> dict[str, Any]:
    truth = df["true_elasticity"].to_numpy()
    eps = pred["eps"].to_numpy()
    err = eps - truth
    has_ci = pred["lo"].notna().all()
    cover = float(((pred["lo"] <= truth) & (truth <= pred["hi"])).mean()) if has_ci else None
    return {"model": name, "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "mean_eps_hat": float(eps.mean()), "mean_eps_true": float(truth.mean()),
            "bias": float(err.mean()), "bias_pct": float(100 * err.mean() / abs(truth.mean())),
            "corr_with_truth": float(np.corrcoef(eps, truth)[0, 1]) if eps.std() > 0 else 0.0,
            "wrong_sign_pct": float(100 * (eps >= 0).mean()), "ci_coverage_95": cover,
            "mean_ci_width": float((pred["hi"] - pred["lo"]).mean()) if has_ci else None}


def benchmark_gpu_vs_cpu(obs: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Wall-clock comparison of the same workloads on CPU and CUDA."""
    from xgboost import XGBRegressor
    X = obs[FEATURE_COLS].to_numpy(np.float32)
    y = obs["log_demand_index"].to_numpy(np.float32)
    res: dict[str, Any] = {"n_rows": len(obs)}
    dev_list = ["cpu"] + (["cuda"] if cuda_available() else [])
    if cuda_available():  # warm-up: CUDA context / kernel initialisation is not part of steady-state cost
        XGBRegressor(**{**cfg["models"]["xgb"], "tree_method": "hist", "device": "cuda", "n_estimators": 5}).fit(X[:2000], y[:2000])
        torch.randn(256, 256, device="cuda") @ torch.randn(256, 256, device="cuda")
    for dev in dev_list:
        p = {**cfg["models"]["xgb"], "tree_method": "hist", "device": dev, "random_state": cfg["seed"]}
        p.update(n_estimators=400, max_depth=8)
        t = time.perf_counter()
        XGBRegressor(**p).fit(X, y)
        res[f"xgboost_400_trees_{dev}_s"] = round(time.perf_counter() - t, 2)
        a = torch.randn(4096, 4096, device=dev)
        t = time.perf_counter()
        for _ in range(10):
            a = a @ a / 4096.0
        if dev == "cuda":
            torch.cuda.synchronize()
        res[f"torch_matmul_4096x10_{dev}_s"] = round(time.perf_counter() - t, 3)
    import copy
    for dev in dev_list:  # DeepIV (2 epochs/stage, 1 net) on each device: the neural workload GPUs are made for
        c = copy.deepcopy(cfg)
        c["gpu"]["prefer_cuda"] = dev == "cuda"
        c["models"]["deepiv"].update(epochs_stage1=2, epochs_stage2=2, ensemble=1)
        t = time.perf_counter()
        DeepIVEstimator(c).fit(obs)
        res[f"deepiv_fit_{dev}_s"] = round(time.perf_counter() - t, 2)
    if cuda_available():
        res["deepiv_speedup_x"] = round(res["deepiv_fit_cpu_s"] / max(res["deepiv_fit_cuda_s"], 1e-6), 1)
        res["xgboost_speedup_x"] = round(res["xgboost_400_trees_cpu_s"] / max(res["xgboost_400_trees_cuda_s"], 1e-6), 2)
        res["matmul_speedup_x"] = round(res["torch_matmul_4096x10_cpu_s"] / max(res["torch_matmul_4096x10_cuda_s"], 1e-6), 1)
    return res


def run(quick: bool = False, skip_refutation: bool = False) -> dict[str, Any]:
    cfg = load_config()
    set_seed(cfg["seed"])
    for d in ("models", "metrics", "plots", "logs", "data"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    n = cfg["data"]["quick_n_sessions"] if quick else cfg["data"]["n_sessions"]
    hw = gpu_info()
    log_event(log, f"pipeline start n={n:,} quick={quick}", **hw)

    # 1. data -------------------------------------------------------------------------------------
    df = _timed("data_generation", lambda: generate_dataset(n, cfg), timings)
    save_dataset(df, cfg=cfg)
    obs, exp = split_observational_experiment(df)

    u = obs["_latent_demand_shock_u"].to_numpy()
    diag = {"n_sessions": int(len(df)), "n_observational": int(len(obs)), "n_experiment": int(len(exp)),
            "cov_lnP_U": float(np.cov(obs["ln_price"], u)[0, 1]), "corr_lnP_U": float(np.corrcoef(obs["ln_price"], u)[0, 1]),
            "raw_slope_obs": float(np.polyfit(np.log(obs["adr_price"] / obs["base_adr"]), obs["log_demand_index"], 1)[0]),
            "relative_slope_obs": float(np.polyfit(np.log(obs["adr_price"] / obs["price_ref"]), obs["log_demand_index"], 1)[0]),
            "corr_price_booked_obs": float(np.corrcoef(obs["adr_price"], obs["booked"])[0, 1]),
            "relative_slope_experiment": float(np.polyfit(np.log(exp["adr_price"] / exp["price_ref"]), exp["log_demand_index"], 1)[0]),
            "mean_true_elasticity": float(obs["true_elasticity"].mean()), "promo_rate": float(df["promo_treated"].mean())}

    # 2. models -----------------------------------------------------------------------------------
    preds: dict[str, pd.DataFrame] = {}
    baselines = _timed("baselines", lambda: fit_baselines(obs, cfg), timings)
    for name, m in baselines.items():
        preds[name] = m.predict(exp)
        joblib.dump(m, OUT / "models" / f"{name.replace(' ', '_')}.joblib")

    causal: dict[str, CausalElasticityEstimator] = {}
    for cls in (LinearDMLEstimator, NonParamDMLEstimator, CausalForestDMLEstimator, OrthoIVEstimator):
        m = _timed(cls.name, lambda cls=cls: cls(cfg).fit(obs), timings)
        causal[m.name] = m
        preds[m.name] = m.predict(exp)
        joblib.dump(m, OUT / "models" / f"{m.name}.joblib")
    iv_strength = causal["OrthoIV"].first_stage_f(obs)  # type: ignore[attr-defined]
    diag["instrument_strength"] = iv_strength

    deep = _timed("DeepIV", lambda: DeepIVEstimator(cfg).fit(obs), timings)
    preds["DeepIV"] = deep.predict(exp)
    deep.save(OUT / "models" / "DeepIV.pt")

    # 3. meta-learners / promo CATE -------------------------------------------------------------------
    metas = _timed("meta_learners", lambda: fit_meta_learners(obs, cfg), timings)
    promo_rows = []
    for name, ml in metas.items():
        tau = ml.predict(exp)
        err = tau - exp["true_tau"].to_numpy()
        promo_rows.append({"model": name, "rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
                           "corr": float(np.corrcoef(tau, exp["true_tau"])[0, 1]), "mean_tau_hat": float(tau.mean()),
                           "mean_tau_true": float(exp["true_tau"].mean())})
    joblib.dump(metas["X-Learner"], OUT / "models" / "X-Learner.joblib")
    promo_forest = _timed("promo_causal_forest", lambda: PromoCausalForest(cfg).fit(obs), timings)
    pf = promo_forest.predict(exp)
    err = pf["tau"].to_numpy() - exp["true_tau"].to_numpy()
    promo_rows.append({"model": "PromoCausalForest", "rmse": float(np.sqrt((err ** 2).mean())),
                       "mae": float(np.abs(err).mean()), "corr": float(np.corrcoef(pf["tau"], exp["true_tau"])[0, 1]),
                       "mean_tau_hat": float(pf["tau"].mean()), "mean_tau_true": float(exp["true_tau"].mean())})
    joblib.dump(promo_forest, OUT / "models" / "PromoCausalForest.joblib")

    # 4. elasticity scorecard ---------------------------------------------------------------------
    order = ["Biased XGBoost", "Biased LightGBM", "LinearDML", "NonParamDML", "CausalForestDML", "OrthoIV", "DeepIV"]
    scorecard = [score_elasticity(k, preds[k], exp) for k in order]
    pd.DataFrame(scorecard).to_csv(OUT / "metrics" / "elasticity_scorecard.csv", index=False)
    pd.DataFrame(promo_rows).to_csv(OUT / "metrics" / "promo_cate_scorecard.csv", index=False)
    holdout = exp[["lead_time_days", "is_business", "channel", "room_tier", "loyalty_tier", "true_elasticity",
                   "price_mult_grid", "adr_price", "booked"]].copy()
    for k in order:
        holdout[f"eps_{k}"] = preds[k]["eps"].to_numpy()
        holdout[f"lo_{k}"] = preds[k]["lo"].to_numpy()
        holdout[f"hi_{k}"] = preds[k]["hi"].to_numpy()
    holdout.to_parquet(OUT / "metrics" / "holdout_predictions.parquet", index=False)

    # 5. refutation -----------------------------------------------------------------------------------
    refutations: list[dict[str, Any]] = []
    if not skip_refutation:
        for name, factory in (("LinearDML", lambda: LinearDMLEstimator(cfg)), ("OrthoIV", lambda: OrthoIVEstimator(cfg))):
            refutations.append(_timed(f"refutation_{name}", lambda f=factory, nm=name: run_refutations(nm, f, obs, cfg), timings))

    # 6. ERUPT on the randomised price experiment ----------------------------------------------------------
    eps_models = {k: preds[k]["eps"].to_numpy() for k in order}
    erupt_df = evaluate_policies(exp, eps_models)
    erupt_df.to_csv(OUT / "metrics" / "erupt_policies.csv", index=False)

    # 7. constrained optimisation counterfactual ----------------------------------------------------------
    states = default_states(cfg)
    scen = cell_scenario_frame(states, cfg=cfg)
    pol_eps = {"Biased ML Pricing (XGBoost)": baselines["Biased XGBoost"].predict(scen)["eps"].to_numpy(),
               "Causal ML Pricing (OrthoIV)": causal["OrthoIV"].predict(scen)["eps"].to_numpy(),
               "DML Pricing - no IV (CausalForestDML)": causal["CausalForestDML"].predict(scen)["eps"].to_numpy(),
               "Causal ML Pricing (DeepIV)": deep.predict(scen)["eps"].to_numpy()}
    sim_df, sim_res = simulate_counterfactual(states, scen, pol_eps, cfg)
    sim_df.to_csv(OUT / "metrics" / "pricing_simulation.csv", index=False)

    # 8. GPU benchmark + persist --------------------------------------------------------------------------
    bench = _timed("gpu_benchmark", lambda: benchmark_gpu_vs_cpu(obs, cfg), timings)

    metrics = {"hardware": hw, "config_seed": cfg["seed"], "diagnostics": diag, "elasticity": scorecard,
               "promo_cate": promo_rows, "refutations": refutations, "erupt": erupt_df.to_dict("records"),
               "pricing_simulation": sim_df.to_dict("records"), "gpu_benchmark": bench, "timings_s": timings,
               "deepiv_history": deep.history, "quick": quick}
    (OUT / "metrics" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    log_event(log, "metrics written", path=str(OUT / "metrics" / "metrics.json"))

    from src.pipeline.plots import make_all_plots
    make_all_plots(df, obs, exp, holdout, metrics, order)
    log.info("pipeline complete")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-refutation", action="store_true")
    a = ap.parse_args()
    run(a.quick, a.skip_refutation)


if __name__ == "__main__":
    main()
