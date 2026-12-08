"""Elasticity evaluation against the structural ground truth."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.generator import true_elasticity_oracle
from src.data.pipeline import lead_bucket
from src.elasticity.causal_validator import DMLElasticity, naive_ols_elasticity
from src.elasticity.simulator import point_elasticity
from src.utils.metrics import elasticity_metrics, save_json


def evaluate_elasticity(model, features, train: pd.DataFrame, test: pd.DataFrame, cfg: dict, out: Path) -> dict:
    ev = cfg["evaluation"]
    prices = test["offered_adr"].to_numpy(float)
    truth = true_elasticity_oracle(prices, test, cfg)
    dml = DMLElasticity(cfg).fit(features, train)
    joblib.dump(dml, out / "models" / "dml_elasticity.joblib")

    buckets = lead_bucket(test["lead_time"])
    naive_map = naive_ols_elasticity(train.assign(lead_bucket=lead_bucket(train["lead_time"])), ["channel", "lead_bucket"])
    estimates = {
        "naive_ols_pooled": np.full(len(test), naive_ols_elasticity(train)),
        "naive_ols_segment": np.array([naive_map[(c, b)] for c, b in zip(test["channel"], buckets)]),
        "stage1_simulated": point_elasticity(model, features, test, prices, ev["elasticity_window"]),
        "causal_dml": dml.predict(test),
    }
    methods = {name: elasticity_metrics(values, truth) for name, values in estimates.items()}

    intervals = dml.segment_bootstrap(ev["bootstrap_samples"], cfg["seed"])
    segments = []
    for (channel, bucket), ci in intervals.items():
        mask = (test["channel"].to_numpy() == channel) & (buckets == bucket)
        if not mask.any():
            continue
        true_mean = float(truth[mask].mean())
        segments.append({
            "channel": channel, "lead_bucket": bucket, "n_test": int(mask.sum()), "n_train": ci["n"],
            "true": true_mean,
            "naive_ols": float(estimates["naive_ols_segment"][mask].mean()),
            "stage1_simulated": float(estimates["stage1_simulated"][mask].mean()),
            "causal_dml": float(estimates["causal_dml"][mask].mean()),
            "dml_segment_slope": ci["estimate"], "dml_ci_low": ci["ci_low"], "dml_ci_high": ci["ci_high"],
            "truth_inside_ci": bool(ci["ci_low"] <= true_mean <= ci["ci_high"]),
        })

    plausibility = {}
    for name, values in estimates.items():
        plausibility[name] = {
            "negative_pct": float((values < 0).mean() * 100),
            "in_range_minus6_to_0_pct": float(((values < 0) & (values > -6)).mean() * 100),
            "inelastic_pct": float((values > -1).mean() * 100),
            "p05": float(np.quantile(values, 0.05)), "p50": float(np.median(values)), "p95": float(np.quantile(values, 0.95)),
        }

    naive_bias = abs(methods["naive_ols_segment"]["bias"])
    report = {
        "methods": methods,
        "confounding_bias_reduction_pct": {
            name: float((1 - abs(methods[name]["bias"]) / naive_bias) * 100) if naive_bias > 0 else None
            for name in ("stage1_simulated", "causal_dml")
        },
        "bias_reduction_reference": "naive_ols_segment",
        "segments": segments,
        "plausibility": plausibility,
        "dml_average_elasticity": dml.average_elasticity_,
        "caveat": "DML controls only observed confounders; the synthetic logging policy also reacts to a hidden demand "
                  "shock. The segment bootstrap holds nuisance models fixed, so its intervals are narrower than the full uncertainty.",
    }
    save_json(report, out / "evaluations" / "elasticity_eval_report.json")
    pd.DataFrame(segments).to_csv(out / "evaluations" / "elasticity_segments.csv", index=False)
    return report
