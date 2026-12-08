"""Collect every number the deck shows -> presentation/assets/deck_data.json.

Runs the three worked flows once per demand model (all five), and measures each model's elasticity error on the
test split. Everything else is read from outputs/evaluations/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from api.app import PricingService  # noqa: E402
from src import load_config, output_dir  # noqa: E402
from src.data.generator import generate_dataset, true_elasticity_oracle  # noqa: E402
from src.data.pipeline import chronological_split  # noqa: E402
from src.elasticity.simulator import point_elasticity  # noqa: E402
from src.evaluation.flows import run_flows  # noqa: E402
from src.models.trainer import load_model  # noqa: E402
from src.optimizer.portfolio_optimizer import PortfolioOptimizer  # noqa: E402
from src.optimizer.price_optimizer import PriceOptimizer  # noqa: E402

MODELS = ["loglog_glm", "xgboost", "lightgbm", "monotonic_nn", "xgboost_unconstrained"]


def main() -> None:
    cfg = load_config()
    out = output_dir(cfg)
    service = PricingService(cfg, out)
    _, _, test = chronological_split(generate_dataset(cfg), cfg)
    price = test["offered_adr"].to_numpy(float)
    truth = true_elasticity_oracle(price, test, cfg)

    data = {"champion": service.name, "flows_by_model": {}, "elasticity_by_model": {}}
    for name in MODELS:
        model = load_model(name, out / "models")
        service.name, service.model = name, model
        service.single = PriceOptimizer(model, service.features, cfg)
        service.portfolio = PortfolioOptimizer(model, service.features, cfg)
        data["flows_by_model"][name] = run_flows(service, cfg, out)
        estimate = point_elasticity(model, service.features, test, price, cfg["evaluation"]["elasticity_window"])
        data["elasticity_by_model"][name] = {"mae": float(np.mean(np.abs(estimate - truth))),
                                             "mean": float(estimate.mean()), "truth_mean": float(truth.mean()),
                                             "positive_pct": float(np.mean(estimate > 1e-9) * 100)}
    for key in ("stage1", "elasticity", "stage2", "e2e"):
        data[key] = json.loads((out / "evaluations" / f"{key}_eval_report.json").read_text(encoding="utf-8"))
    data["run"] = json.loads((out / "evaluations" / "run_summary.json").read_text(encoding="utf-8"))
    (ROOT / "presentation" / "assets" / "deck_data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
