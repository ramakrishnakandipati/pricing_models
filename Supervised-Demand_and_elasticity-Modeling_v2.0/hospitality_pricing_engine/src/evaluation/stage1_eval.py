"""Stage 1 evaluation: accuracy, slices, calibration, monotonicity audit and champion selection."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.generator import true_demand_oracle
from src.data.pipeline import lead_bucket
from src.models.trainer import CANDIDATES, register_champion
from src.utils.metrics import calibration, monotonicity_violations, regression_metrics, save_json


def audit_grid(df: pd.DataFrame, cfg: dict, n_contexts: int) -> tuple[pd.DataFrame, np.ndarray]:
    ev = cfg["evaluation"]
    sample = df.sample(min(n_contexts, len(df)), random_state=cfg["seed"]).reset_index(drop=True)
    ratios = np.linspace(*ev["monotonicity_ratio_range"], ev["monotonicity_grid_points"])
    return sample, sample["competitor_adr"].to_numpy()[:, None] * ratios[None, :]


def monotonicity_audit(model, features, df, cfg) -> dict:
    sample, prices = audit_grid(df, cfg, cfg["evaluation"]["monotonicity_contexts"])
    grid = model.demand_grid(features.transform(sample), prices)
    return monotonicity_violations(grid, cfg["evaluation"]["monotonicity_tolerance"])


def _slices(test: pd.DataFrame, pred: np.ndarray, quantiles) -> dict:
    occupancy = 1 - test["remaining_inventory"] / test["capacity"]
    groups = {
        "channel": test["channel"].to_numpy(),
        "room_type": test["room_type"].to_numpy(),
        "lead_time_bucket": lead_bucket(test["lead_time"]),
        "occupancy": np.where(occupancy >= occupancy.median(), "high", "low"),
    }
    y = test["demand"].to_numpy(float)
    return {
        dim: {str(v): regression_metrics(y[labels == v], pred[labels == v], quantiles) for v in np.unique(labels)}
        for dim, labels in groups.items()
    }


def evaluate_stage1(models: dict, features, val: pd.DataFrame, test: pd.DataFrame, cfg: dict, out: Path) -> dict:
    quantiles = cfg["evaluation"]["wql_quantiles"]
    X_val, X_test = features.transform(val), features.transform(test)
    y_val, y_test = val["demand"].to_numpy(float), test["demand"].to_numpy(float)
    truth = true_demand_oracle(test["offered_adr"].to_numpy(), test, cfg)

    results, rows = {}, []
    for name, model in models.items():
        pred = model.predict_features(X_test)
        val_metrics = regression_metrics(y_val, model.predict_features(X_val), quantiles)
        entry = {
            "monotone_constrained": model.monotone,
            "trained_on": getattr(model, "trained_on", "cpu"),
            "fit_seconds": getattr(model, "fit_seconds", None),
            "validation": val_metrics,
            "test": regression_metrics(y_test, pred, quantiles),
            "oracle_demand_rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
            "calibration": calibration(y_test, pred),
            "monotonicity_validation": monotonicity_audit(model, features, val, cfg),
            "monotonicity_test": monotonicity_audit(model, features, test, cfg),
            "slices": _slices(test, pred, quantiles),
        }
        results[name] = entry
        rows.append({
            "model": name, "constrained": model.monotone, "val_wql": val_metrics["wql"],
            **{f"test_{k}": entry["test"][k] for k in ("rmse", "mae", "mape_nonzero_pct", "r2", "wql")},
            "oracle_demand_rmse": entry["oracle_demand_rmse"],
            "calibration_slope": entry["calibration"]["slope"],
            "violation_rate_pct": entry["monotonicity_test"]["violation_rate_pct"],
        })

    eligible = [n for n in CANDIDATES if n in results and results[n]["monotonicity_validation"]["violation_rate_pct"] == 0.0]
    if not eligible:
        raise RuntimeError("No candidate model passed the monotonicity audit; refusing to register a champion.")
    champion = min(eligible, key=lambda n: results[n]["validation"]["wql"])
    rule = "lowest validation WQL among candidates with 0.0% validation monotonicity violations"
    report = {"champion": champion, "selection_rule": rule, "eligible": eligible, "models": results,
              "rows": {"validation": len(val), "test": len(test)}}
    register_champion(champion, out / "models", {"selection_rule": rule, "val_wql": results[champion]["validation"]["wql"]})
    save_json(report, out / "evaluations" / "stage1_eval_report.json")
    pd.DataFrame(rows).to_csv(out / "evaluations" / "stage1_model_comparison.csv", index=False)
    return report
