"""EDA, SHAP, loss, calibration, elasticity and end-to-end charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.generator import true_demand_oracle  # noqa: E402

COLORS = {"loglog_glm": "#8c8c8c", "xgboost": "#2a78d6", "lightgbm": "#1baa7a", "monotonic_nn": "#e0702c",
          "xgboost_unconstrained": "#c23b3b"}


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_eda(data: pd.DataFrame, plots: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(data["demand"], bins=50, color="#2a78d6")
    axes[0, 0].set(title="Demand per snapshot-segment", xlabel="booking requests")
    axes[0, 1].hist(data["offered_adr"] / data["competitor_adr"], bins=60, color="#1baa7a")
    axes[0, 1].set(title="Historical price / competitor ADR", xlabel="ratio")
    daily = data.groupby(["stay_date", "channel"])["demand"].mean().unstack().rolling(14).mean()
    daily.plot(ax=axes[1, 0], title="Mean demand by channel (14-day average)", xlabel="")
    curve = data.groupby(pd.qcut(data["offered_adr"] / data["competitor_adr"], 12), observed=True)["demand"].mean()
    axes[1, 1].plot([i.mid for i in curve.index], curve.values, marker="o", color="#e0702c")
    axes[1, 1].set(title="Raw (confounded) demand vs price ratio", xlabel="price / competitor", ylabel="mean demand")
    _save(fig, plots / "01_eda_overview.png")


def plot_loss_curves(models: dict, plots: Path) -> None:
    trained = {n: m for n, m in models.items() if getattr(m, "history", None) and n != "xgboost_unconstrained"}
    fig, axes = plt.subplots(1, len(trained), figsize=(5 * len(trained), 4), squeeze=False)
    for ax, (name, model) in zip(axes[0], trained.items()):
        ax.plot(model.history["train"], label="train")
        ax.plot(model.history["val"], label="validation")
        ax.set(title=f"{name}: Poisson {'NLL' if name == 'xgboost' else 'half-deviance'}", xlabel="epoch / boosting round")
        # Each library drops different constant terms, so levels are not comparable across panels.
        # Limits cover both curves while cutting off the steep first rounds of boosting.
        low = min(model.history["train"] + model.history["val"])
        high = max(float(np.quantile(model.history[k], 0.9)) for k in ("train", "val"))
        pad = 0.15 * max(high - low, 0.02)
        ax.set_ylim(low - pad, high + pad)
        ax.legend()
    _save(fig, plots / "02_training_loss_curves.png")


def plot_calibration(report: dict, plots: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    top = 0.0
    for name, entry in report["models"].items():
        if name == "xgboost_unconstrained":
            continue
        d = entry["calibration"]["deciles"]
        x, y = [r["predicted"] for r in d], [r["realized"] for r in d]
        top = max(top, max(x + y))
        ax.plot(x, y, marker="o", label=f"{name} (slope {entry['calibration']['slope']:.2f})", color=COLORS[name])
    ax.plot([0, top], [0, top], "k--", linewidth=1)
    ax.set(title="Decile reliability on test", xlabel="predicted room nights", ylabel="realized room nights")
    ax.legend()
    _save(fig, plots / "03_calibration_deciles.png")


def plot_monotonicity(models: dict, features, test: pd.DataFrame, cfg: dict, plots: Path) -> None:
    rows = features.complete(test.sample(3, random_state=cfg["seed"]).reset_index(drop=True))
    ratios = np.linspace(*cfg["evaluation"]["monotonicity_ratio_range"], 200)
    prices = rows["competitor_adr"].to_numpy()[:, None] * ratios[None, :]
    X = features.transform(rows)
    truth = true_demand_oracle(prices, rows, cfg)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, ax in enumerate(axes):
        for name, model in models.items():
            ax.plot(prices[i], model.demand_grid(X.iloc[[i]], prices[[i]])[0], label=name, color=COLORS[name], linewidth=1.4)
        ax.plot(prices[i], truth[i], "k--", label="ground truth")
        row = rows.iloc[i]
        ax.set(title=f"{row['property_id']} {row['room_type']} {row['channel']} L{row['lead_time']}", xlabel="price", ylabel="demand")
    axes[0].legend(fontsize=8)
    _save(fig, plots / "04_demand_curves_monotonicity.png")


def plot_shap(models: dict, features, test: pd.DataFrame, cfg: dict, plots: Path) -> None:
    sample = features.transform(test.sample(min(2000, len(test)), random_state=cfg["seed"]).reset_index(drop=True))
    for name in ("xgboost", "lightgbm"):
        values = models[name].shap_values(sample)[:, :-1]
        order = np.argsort(np.abs(values).mean(axis=0))[-12:]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        labels = [sample.columns[i] for i in order]
        axes[0].barh(labels, np.abs(values).mean(axis=0)[order], color=COLORS[name])
        axes[0].set(title=f"{name}: mean |SHAP| (log demand)")
        jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(sample))
        for position, i in enumerate(order):
            column = sample.iloc[:, i].to_numpy()
            span = np.ptp(column) or 1.0
            axes[1].scatter(values[:, i], position + jitter, c=(column - column.min()) / span, cmap="coolwarm", s=3)
        axes[1].set_yticks(range(len(order)), labels)
        axes[1].axvline(0, color="k", linewidth=0.8)
        axes[1].set(title="SHAP distribution (blue = low value, red = high)", xlabel="SHAP value")
        _save(fig, plots / f"05_shap_{name}.png")


def plot_elasticity(report: dict, plots: Path) -> None:
    segments = pd.DataFrame(report["segments"])
    labels = segments["channel"] + " " + segments["lead_bucket"]
    x = np.arange(len(segments))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, segments["true"], "k_", markersize=22, markeredgewidth=3, label="ground truth")
    ax.scatter(x - 0.18, segments["naive_ols"], color="#c23b3b", label="naive OLS")
    ax.scatter(x, segments["stage1_simulated"], color="#2a78d6", label="Stage 1 simulated")
    ax.scatter(x + 0.18, segments["causal_dml"], color="#1baa7a", label="causal DML")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set(title="Elasticity by channel x lead time", ylabel="elasticity")
    ax.legend()
    _save(fig, plots / "06_elasticity_comparison.png")

    order = ["0-7d", "8-30d", "31-90d", "91d+"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    low = min(segments["true"].min(), segments["causal_dml"].min())
    for ax, column, title in zip(axes, ["true", "causal_dml"], ["Ground truth", "Causal DML"]):
        table = segments.pivot(index="channel", columns="lead_bucket", values=column).reindex(columns=order)
        image = ax.imshow(table.values, cmap="viridis_r", vmin=low, vmax=0)
        ax.set_xticks(range(len(order)), order)
        ax.set_yticks(range(len(table)), table.index)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                ax.text(j, i, f"{table.values[i, j]:.2f}", ha="center", va="center", color="white")
        ax.set_title(f"{title} elasticity")
        fig.colorbar(image, ax=ax, shrink=0.8)
    _save(fig, plots / "07_elasticity_heatmap.png")


def plot_stage2(report: dict, plots: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    guard = {k: v for k, v in report["guardrail_activation_pct"].items() if not k.startswith(("relaxed", "any"))}
    axes[0].barh(list(guard), list(guard.values()), color="#2a78d6")
    axes[0].set(title="Guardrail active at optimum (% of contexts)")
    hist = report["price_change_audit"]["histogram"]
    edges = np.array(hist["edges"])
    axes[1].bar(edges[:-1], hist["counts"], width=np.diff(edges), align="edge", color="#e0702c")
    axes[1].set(title="Recommended price change vs historical (%)")
    _save(fig, plots / "08_stage2_guardrails.png")


def plot_e2e(report: dict, plots: Path) -> None:
    metrics = ["gross_revpar_lift_pct", "net_revpar_lift_pct", "contribution_profit_lift_pct"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(metrics))
    for i, (objective, policy) in enumerate(report["policies"].items()):
        axes[0].bar(x + (i - 1) * 0.27, [policy["lift_vs_historical"][m] for m in metrics], width=0.25, label=f"optimise {objective}")
    axes[0].set_xticks(x, ["Gross RevPAR", "Net RevPAR", "Profit"])
    axes[0].axhline(0, color="k", linewidth=0.8)
    axes[0].set(title="Oracle-simulated lift vs historical pricing (%)")
    axes[0].legend(loc="lower right")
    regret = report["regret_by_model"]
    axes[1].bar(list(regret), [v["profit_regret_pct"] for v in regret.values()], color=[COLORS[n] for n in regret])
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].set(title="Profit regret vs oracle policy (% of oracle profit)")
    _save(fig, plots / "09_e2e_lift_and_regret.png")
