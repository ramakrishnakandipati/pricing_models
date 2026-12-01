"""End-to-end Stage 1 training, evaluation and plot generation.

Usage: python src/pipeline/train_and_evaluate.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from src.models.constrained_glm import ConstrainedGLM  # noqa: E402
from src.models.model_registry import save_all  # noqa: E402
from src.models.monotonic_gbdt import MonotonicLightGBM, MonotonicXGBoost, UnconstrainedXGBoost  # noqa: E402
from src.models.monotonic_nn import PyTorchMonotonicNN  # noqa: E402
from src.optimization.price_optimizer import optimize_batch  # noqa: E402
from src.utils import metrics as M  # noqa: E402
from src.utils.device import gpu_info, load_config, resolve, setup_logging  # noqa: E402
from src.utils.features import FeatureEncoder  # noqa: E402
from src.utils.pricing import build_context, commission_for, default_bounds  # noqa: E402
from src.utils.truth import true_prob  # noqa: E402

BG, FG, GRID = "#0f1419", "#e6edf3", "#2a3340"
COLORS = {"glm": "#58a6ff", "xgboost": "#f0883e", "lightgbm": "#56d364", "pytorch_nn": "#d2a8ff",
          "xgboost_unconstrained": "#ff7b72", "truth": "#ffffff"}
NAMES = {"glm": "Constrained GLM", "xgboost": "Monotonic XGBoost", "lightgbm": "Monotonic LightGBM",
         "pytorch_nn": "PyTorch Monotonic NN", "xgboost_unconstrained": "Unconstrained XGBoost (baseline)"}


def style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": GRID,
        "axes.labelcolor": FG, "text.color": FG, "xtick.color": FG, "ytick.color": FG, "grid.color": GRID,
        "axes.grid": True, "grid.alpha": 0.6, "legend.facecolor": "#161b22", "legend.edgecolor": GRID,
        "font.size": 11, "axes.titleweight": "bold", "figure.dpi": 100,
    })


# ------------------------------------------------------------------ evaluation
def evaluate_model(model, test, cfg, log):
    ev = cfg["evaluation"]
    y = test["booked"].to_numpy()
    p = model.predict_df(test)
    out = {"roc_auc": M.auc(y, p), "log_loss": M.logloss(y, p), "brier_score": M.brier(y, p),
           "ece": M.ece(y, p)}
    # monotonicity audit on a price grid spanning 0.6x-1.8x comp ADR
    ctx = test.sample(min(ev["monotonicity_rows"], len(test)), random_state=1).reset_index(drop=True)
    grid = np.linspace(0.6, 1.8, ev["monotonicity_grid_points"])
    D = model.predict_grid(ctx, ctx["comp_median_adr"].to_numpy()[:, None] * grid[None, :])
    mv = M.monotonicity_violation_rate(D)
    out["monotonicity_violation_rate_pct"] = mv["pair_violation_pct"]
    out["rows_with_any_violation_pct"] = mv["row_violation_pct"]
    out["mean_elasticity_at_comp"] = float(np.mean(
        model.elasticity_df(ctx, ctx["comp_median_adr"].to_numpy())))

    # counterfactual revenue lift vs historical pricing, scored with the TRUE demand curve
    sub = test.sample(min(ev["lift_rows"], len(test)), random_state=2).reset_index(drop=True)
    tau = np.array([commission_for(c, cfg) for c in sub["booking_channel"]])
    cv = cfg["optimization"]["variable_cost"]
    lo, hi = default_bounds(sub, cfg)
    p_star, _ = optimize_batch(model, sub, tau, cv, lo, hi, cfg["optimization"]["eval_grid_points"])
    true_new = M.net_profit(p_star, true_prob(sub, p_star), tau, cv)
    base_p = np.clip(sub["quoted_adr"].to_numpy(), lo, hi)
    true_base = M.net_profit(base_p, true_prob(sub, base_p), tau, cv)
    out["counterfactual_revenue_lift_pct"] = M.revenue_lift_pct(true_new, true_base)
    out["share_priced_at_ceiling_pct"] = float(100 * np.mean(p_star >= hi - 1e-6))
    out["share_priced_at_floor_pct"] = float(100 * np.mean(p_star <= lo + 1e-6))
    log.info("%-24s AUC %.4f | LL %.4f | ECE %.4f | mono-viol %6.2f%% | lift %+7.2f%%", model.display_name,
             out["roc_auc"], out["log_loss"], out["ece"], out["monotonicity_violation_rate_pct"],
             out["counterfactual_revenue_lift_pct"])
    return out, p


def oracle_reference(test, cfg):
    ev = cfg["evaluation"]
    sub = test.sample(min(ev["lift_rows"], len(test)), random_state=2).reset_index(drop=True)
    tau = np.array([commission_for(c, cfg) for c in sub["booking_channel"]])
    cv = cfg["optimization"]["variable_cost"]
    lo, hi = default_bounds(sub, cfg)
    K = cfg["optimization"]["eval_grid_points"]
    P = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, K)[None, :]
    profit = M.net_profit(P, true_prob(sub, P), tau[:, None], cv)
    k = profit.argmax(axis=1)
    base_p = np.clip(sub["quoted_adr"].to_numpy(), lo, hi)
    true_base = M.net_profit(base_p, true_prob(sub, base_p), tau, cv)
    return M.revenue_lift_pct(profit[np.arange(len(sub)), k], true_base)


# ------------------------------------------------------------------ plots
def ref_ctx(cfg, **kw):
    return build_context(kw, cfg)


def true_curve(ctx, prices):
    c = ctx.copy()
    c["latent_shock"] = 0.0
    return true_prob(c, np.broadcast_to(prices, (1, len(prices))))[0]


def plot_price_response(models, cfg, path):
    scenarios = [("Leisure | Standard | Direct | occ 60%", dict(segment="Leisure", room_type="Standard",
                  booking_channel="Direct", occupancy_pct=0.60, lead_time_days=30)),
                 ("Leisure | Deluxe | OTA | occ 90% + event", dict(segment="Leisure", room_type="Deluxe",
                  booking_channel="OTA", occupancy_pct=0.90, is_local_event=1, lead_time_days=20, day_of_week=5))]
    prices = np.arange(100, 501, 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=False)
    for ax, (title, kw) in zip(axes, scenarios):
        ctx = ref_ctx(cfg, **kw)
        for k, m in models.items():
            ax.plot(prices, m.predict_grid(ctx, prices)[0], color=COLORS[k], lw=2.4 if k == "xgboost_unconstrained" else 1.9,
                    ls="-", label=NAMES[k], alpha=0.95)
        ax.plot(prices, true_curve(ctx, prices), color=COLORS["truth"], lw=1.4, ls="--", label="True demand")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Quoted ADR ($)")
        ax.set_ylabel("Predicted conversion  D(p, x)")
    axes[0].legend(fontsize=8.5, loc="upper right")
    fig.suptitle("Price-response curves: monotonic models never rise with price; the unconstrained baseline does (see wiggles)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_profit_curves(models, cfg, path):
    cv = cfg["optimization"]["variable_cost"]
    scen = [("Leisure (lead 30d)", dict(segment="Leisure", lead_time_days=30)),
            ("Corporate (last-minute, lead 1d)", dict(segment="Corporate", lead_time_days=1))]
    base = dict(room_type="Standard", booking_channel="OTA", occupancy_pct=0.75, day_of_week=2)
    tau = commission_for("OTA", cfg)
    prices = np.arange(100, 501, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    for ax, (title, kw) in zip(axes, scen):
        ctx = ref_ctx(cfg, **base, **kw)
        lo, hi = (float(v[0]) for v in default_bounds(ctx, cfg))
        ax.axvspan(prices[0], lo, color="#ffffff", alpha=0.05)
        ax.axvspan(hi, prices[-1], color="#ffffff", alpha=0.08)
        ax.text(hi + 4, 0.02, "above guardrail ceiling", transform=ax.get_xaxis_transform(), fontsize=8, color="#8b949e")
        for k in ("glm", "xgboost", "lightgbm", "pytorch_nn"):
            D = models[k].predict_grid(ctx, prices)[0]
            prof = (prices * (1 - tau) - cv) * D
            ok = (prices >= lo) & (prices <= hi)          # business guardrails
            j = int(np.where(ok, prof, -np.inf).argmax())
            ax.plot(prices, prof, color=COLORS[k], lw=1.9, label=NAMES[k])
            ax.scatter([prices[j]], [prof[j]], color=COLORS[k], s=90, marker="*", zorder=5, edgecolor="white", lw=0.6)
        tp = (prices * (1 - tau) - cv) * true_curve(ctx, prices)
        ax.plot(prices, tp, color="white", ls="--", lw=1.2, label="True profit")
        ax.axvline(prices[int(np.where((prices >= lo) & (prices <= hi), tp, -np.inf).argmax())], color="white", alpha=0.35, ls=":")
        ax.set_title(f"{title}  (OTA, tau=15%)")
        ax.set_xlabel("Quoted ADR ($)")
        ax.set_ylabel("Expected net profit per quote ($)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Expected profit  (p(1-tau) - c_v) * D(p,x)  with optimal p* (stars) inside guardrails", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_training_loss(nn_model, path):
    h = nn_model.history
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ep = np.arange(1, len(h["train_loss"]) + 1)
    ax.plot(ep, h["train_loss"], color="#58a6ff", lw=2, label="Train BCE")
    ax.plot(ep, h["val_loss"], color="#f0883e", lw=2, label="Validation BCE")
    b = int(np.argmin(h["val_loss"]))
    ax.scatter([ep[b]], [h["val_loss"][b]], color="#56d364", s=80, zorder=5, label=f"Best epoch {ep[b]}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy")
    ax.set_title(f"MonotonicDemandNet training ({nn_model.meta.get('device')}, AMP={nn_model.meta.get('amp')})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_calibration_roc(models, preds, y, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.8))
    for k in models:
        fpr, tpr, _ = roc_curve(y, preds[k])
        a1.plot(fpr, tpr, color=COLORS[k], lw=1.8, label=f"{NAMES[k]} (AUC {M.auc(y, preds[k]):.3f})")
        conf, acc, _ = M.calibration_curve(y, preds[k], 12)
        a2.plot(conf, acc, marker="o", ms=4, color=COLORS[k], lw=1.6, label=f"{NAMES[k]} (ECE {M.ece(y, preds[k]):.3f})")
    a1.plot([0, 1], [0, 1], color="#8b949e", ls=":")
    a2.plot([0, 1], [0, 1], color="#8b949e", ls=":", label="Perfect")
    a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate"); a1.set_title("ROC (test set)")
    a2.set_xlabel("Mean predicted probability"); a2.set_ylabel("Observed booking rate")
    a2.set_title("Reliability diagram (test set)")
    a1.legend(fontsize=8); a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def elasticity_surface(model, cfg, leads, occs):
    rows = [build_context(dict(segment="Leisure", room_type="Standard", booking_channel="Direct",
                               lead_time_days=int(l), occupancy_pct=float(o)), cfg) for o in occs for l in leads]
    ctx = pd.concat(rows, ignore_index=True)
    e = model.elasticity_df(ctx, ctx["comp_median_adr"].to_numpy())
    return e.reshape(len(occs), len(leads))


def plot_elasticity_heatmap(models, cfg, path):
    leads = np.arange(0, 121, 6)
    occs = np.linspace(0.30, 0.95, 14)
    keys = ["glm", "pytorch_nn"]
    surfaces = [elasticity_surface(models[k], cfg, leads, occs) for k in keys]
    vmin = min(float(np.nanmin(s)) for s in surfaces)
    vmax = max(float(np.nanmax(s)) for s in surfaces)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    for ax, k, s in zip(axes, keys, surfaces):
        im = ax.imshow(s, origin="lower", aspect="auto", cmap="viridis_r", vmin=vmin, vmax=vmax,
                       extent=[leads[0], leads[-1], occs[0] * 100, occs[-1] * 100])
        ax.set_title(f"{NAMES[k]}" + (" (analytic)" if k == "glm" else " (finite diff)"))
        ax.set_xlabel("Lead time (days)")
        ax.grid(False)
    axes[0].set_ylabel("Occupancy (%)")
    fig.colorbar(im, ax=axes, label="Price elasticity of conversion  eps(p, x)  at p = comp ADR")
    fig.suptitle("Elasticity heatmap  (Leisure | Standard | Direct)", fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    cfg = load_config()
    log = setup_logging("pricing", resolve(cfg["paths"]["logs_dir"]) / "training.log")
    style()
    t_all = time.time()
    proc = resolve(cfg["paths"]["processed_dir"])
    if not (proc / "train.parquet").exists():
        raise SystemExit("Processed data not found. Run: python data/generate_synthetic_data.py")
    train, val, test = [pd.read_parquet(proc / f"{n}.parquet") for n in ("train", "val", "test")]
    log.info("Data: train=%d val=%d test=%d | device info: %s", len(train), len(val), len(test), gpu_info())

    enc = FeatureEncoder().fit(train)
    mc = cfg["models"]
    models = {
        "glm": ConstrainedGLM(**mc["glm"]),
        "xgboost": MonotonicXGBoost(mc["xgboost"]),
        "lightgbm": MonotonicLightGBM(mc["lightgbm"]),
        "pytorch_nn": PyTorchMonotonicNN(**mc["pytorch_nn"]),
        "xgboost_unconstrained": UnconstrainedXGBoost(mc["xgboost"]),
    }
    results, preds, timings = {}, {}, {}
    for k, m in models.items():
        t0 = time.time()
        m.fit(train, val, enc)
        timings[k] = time.time() - t0
        log.info("Trained %s in %.1fs  %s", m.display_name, timings[k], m.meta)
    log.info("Evaluating on held-out test period ...")
    for k, m in models.items():
        results[k], preds[k] = evaluate_model(m, test, cfg, log)
        results[k].update({"display_name": m.display_name, "constrained": m.constrained,
                           "train_seconds": timings[k], "meta": m.meta})
    y = test["booked"].to_numpy()
    oracle = {"roc_auc": M.auc(y, test["true_prob"]), "log_loss": M.logloss(y, test["true_prob"]),
              "oracle_price_lift_pct": oracle_reference(test, cfg)}
    log.info("Oracle (true demand): AUC %.4f | LL %.4f | max attainable lift %+.2f%%", oracle["roc_auc"],
             oracle["log_loss"], oracle["oracle_price_lift_pct"])

    out_models = resolve(cfg["paths"]["models_dir"])
    metadata = {"trained_at": pd.Timestamp.now().isoformat(), "device": gpu_info(),
                "versions": {k: "1.0.0" for k in models}, "metrics": results, "oracle": oracle,
                "feature_schema": {"context": enc.ctx_names, "price_features": ["quoted_adr", "price_ratio_vs_comp",
                                   "discount_from_rack"]}, "rows": {"train": len(train), "val": len(val), "test": len(test)}}
    save_all(models, enc, metadata, out_models)
    logs = resolve(cfg["paths"]["logs_dir"])
    (logs / "training_metrics.json").write_text(json.dumps(M.to_jsonable({"metrics": results, "oracle": oracle,
                                                "rows": metadata["rows"], "device": metadata["device"],
                                                "total_seconds": time.time() - t_all}), indent=2))

    plots = resolve(cfg["paths"]["plots_dir"])
    plots.mkdir(parents=True, exist_ok=True)
    plot_price_response(models, cfg, plots / "01_price_response_curves.png")
    plot_profit_curves(models, cfg, plots / "02_expected_profit_curves.png")
    plot_training_loss(models["pytorch_nn"], plots / "03_pytorch_training_loss.png")
    plot_calibration_roc(models, preds, y, plots / "04_calibration_and_roc.png")
    plot_elasticity_heatmap(models, cfg, plots / "05_elasticity_heatmap.png")
    log.info("Done in %.1fs. Models -> %s | plots -> %s | metrics -> %s", time.time() - t_all, out_models, plots,
             logs / "training_metrics.json")


if __name__ == "__main__":
    main()
