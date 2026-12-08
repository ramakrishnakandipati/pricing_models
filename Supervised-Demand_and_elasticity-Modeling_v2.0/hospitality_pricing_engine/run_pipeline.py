"""data -> train -> Stage 1 eval -> elasticity -> Stage 2 -> end-to-end eval -> plots."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import load_config, output_dir  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--quick", action="store_true", help="small run for smoke testing")
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    if args.cpu:
        os.environ["PRICING_FORCE_CPU"] = "1"
    if args.output_dir:
        os.environ["PRICING_OUTPUT_DIR"] = str(Path(args.output_dir).resolve())

    from src.data.generator import generate_dataset
    from src.data.pipeline import FeatureBuilder, chronological_split
    from src.evaluation.e2e_eval import evaluate_e2e
    from src.evaluation.flows import write_flow_report
    from src.evaluation.elasticity_eval import evaluate_elasticity
    from src.evaluation.stage1_eval import evaluate_stage1
    from src.evaluation.stage2_eval import evaluate_stage2
    from src.models.trainer import train_all
    from src.utils.device import get_device_info, log_event, setup_logging
    from src.utils.metrics import save_json
    from src.visualization import plots

    cfg = load_config(args.config, quick=args.quick)
    out = output_dir(cfg)
    setup_logging(out / "logs" / "pipeline.log")
    started = time.perf_counter()
    device = get_device_info(cfg)
    log_event(f"device: {device.torch_device} {device.gpu_name or ''} {device.vram_gb or ''} ({device.reason})", **device.to_dict())

    data = generate_dataset(cfg)
    train_raw, _, _ = chronological_split(data, cfg)
    features = FeatureBuilder(cfg).fit(data, train_raw)
    data["trailing_demand"] = features.complete(data)["trailing_demand"].to_numpy()
    train, val, test = chronological_split(data, cfg)
    log_event(f"data: {len(data):,} rows (train {len(train):,} / val {len(val):,} / test {len(test):,}), mean demand {data['demand'].mean():.2f}")
    (out / "data").mkdir(exist_ok=True)
    test.to_csv(out / "data" / "test_sample.csv", index=False)

    models = train_all(features, train, val, cfg, out / "models")
    log_event("Stage 1 evaluation")
    stage1 = evaluate_stage1(models, features, val, test, cfg, out)
    champion = stage1["champion"]
    log_event(f"champion: {champion} (test WQL {stage1['models'][champion]['test']['wql']:.4f})")

    log_event("Elasticity evaluation")
    elasticity = evaluate_elasticity(models[champion], features, train, test, cfg, out)
    log_event("Stage 2 evaluation")
    stage2 = evaluate_stage2(models[champion], features, test, cfg, out)
    log_event("End-to-end evaluation")
    e2e = evaluate_e2e(champion, models, features, test, cfg, out)

    log_event("Plots")
    plot_dir = out / "plots"
    plots.plot_eda(data, plot_dir)
    plots.plot_loss_curves(models, plot_dir)
    plots.plot_calibration(stage1, plot_dir)
    plots.plot_monotonicity(models, features, test, cfg, plot_dir)
    plots.plot_shap(models, features, test, cfg, plot_dir)
    plots.plot_elasticity(elasticity, plot_dir)
    plots.plot_stage2(stage2, plot_dir)
    plots.plot_e2e(e2e, plot_dir)

    log_event("Worked end-to-end flows")
    write_flow_report(cfg, out)

    elapsed = time.perf_counter() - started
    save_json(
        {"quick": args.quick, "rows": len(data), "seconds": round(elapsed, 1), "champion": champion, "device": device.to_dict(),
         "model_devices": {n: getattr(m, "trained_on", "cpu") for n, m in models.items()}},
        out / "evaluations" / "run_summary.json",
    )
    lift = e2e["policies"]["profit"]["lift_vs_historical"]
    log_event(f"done in {elapsed:.0f}s | profit lift {lift['contribution_profit_lift_pct']:+.2f}% | "
              f"regret {e2e['policies']['profit']['regret']['pct_of_oracle']:.2f}% of oracle")
    return 0


if __name__ == "__main__":
    sys.exit(main())
