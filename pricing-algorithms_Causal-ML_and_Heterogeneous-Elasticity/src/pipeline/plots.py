"""High-DPI static diagnostic charts written to output/plots/."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

PLOT_DIR = Path(__file__).resolve().parents[2] / "output" / "plots"
PAL = {"truth": "#1b1b1b", "biased": "#d1495b", "causal": "#2a9d8f", "alt": "#edae49", "blue": "#3d5a80", "grey": "#9aa0a6"}
DPI = 200


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def _save(fig: plt.Figure, name: str) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_DIR / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_endogeneity(obs: pd.DataFrame, exp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    panels = ((axes[0], obs, "base", "Raw PMS logs: ln(P / tier base ADR)", PAL["biased"]),
              (axes[1], obs, "ref", "Observational, X-adjusted price: ln(P / reference)", PAL["alt"]),
              (axes[2], exp, "ref", "Randomised experiment: ln(P / reference)", PAL["causal"]))
    for ax, d, kind, title, col in panels:
        rel = np.log(d["adr_price"] / (d["base_adr"] if kind == "base" else d["price_ref"]))
        bins = pd.qcut(rel, 20, duplicates="drop")
        gx = d.assign(rel=rel).groupby(bins, observed=True)["rel"].mean()
        gy = d.assign(rel=rel).groupby(bins, observed=True)["log_demand_index"].mean()
        ax.plot(gx, gy, "o-", color=col, lw=2)
        slope = np.polyfit(gx, gy, 1)[0]
        ax.set_title(f"{title}\nslope = {slope:+.2f}", fontsize=10)
        ax.set_xlabel("log relative price")
    axes[0].set_ylabel("mean log-demand index")
    fig.suptitle("Price endogeneity trap: confounded logs hide (or flip) the true downward-sloping demand",
                 y=1.04, fontweight="bold")
    _save(fig, "01_endogeneity_trap.png")


def plot_scatter(holdout: pd.DataFrame, order: list[str]) -> None:
    n = len(order)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.6 * rows), sharex=True, sharey=True)
    s = holdout.sample(min(4000, len(holdout)), random_state=42)
    for ax, k in zip(axes.ravel(), order):
        col = PAL["biased"] if k.startswith("Biased") else PAL["causal"]
        ax.scatter(s["true_elasticity"], s[f"eps_{k}"], s=5, alpha=0.35, color=col)
        ax.plot([-2.6, 0.5], [-2.6, 0.5], color=PAL["truth"], lw=1, ls="--")
        ax.set_title(k)
        ax.set_xlim(-2.6, 0.5)
        ax.set_ylim(-3.5, 3.0)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("true elasticity")
    for ax in axes[:, 0]:
        ax.set_ylabel("estimated elasticity")
    fig.suptitle("Estimated vs ground-truth heterogeneous elasticity (held-out experiment sessions)", y=1.0,
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, "02_elasticity_est_vs_true.png")


def plot_scorecard(scorecard: list[dict[str, Any]]) -> None:
    d = pd.DataFrame(scorecard)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = [PAL["biased"] if m.startswith("Biased") else PAL["causal"] for m in d["model"]]
    axes[0].barh(d["model"], d["rmse"], color=colors)
    axes[0].set_title("RMSE vs true elasticity (lower is better)")
    axes[0].invert_yaxis()
    axes[1].barh(d["model"], d["bias"], color=colors)
    axes[1].axvline(0, color=PAL["truth"], lw=1)
    axes[1].set_title("Mean bias (estimate - truth)")
    axes[1].invert_yaxis()
    fig.tight_layout()
    _save(fig, "03_model_scorecard.png")


def plot_by_lead(holdout: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    bins = [0, 3, 7, 14, 30, 45, 60, 90, 121]
    h = holdout.assign(lb=pd.cut(holdout["lead_time_days"], bins, right=False))
    for ax, (seg, flag) in zip(axes, (("Leisure", 0), ("Business", 1))):
        d = h[h["is_business"] == flag]
        xs = d.groupby("lb", observed=True)["lead_time_days"].mean()
        for col, lab, c, ls in (("true_elasticity", "Truth", PAL["truth"], "--"), ("eps_OrthoIV", "OrthoIV", PAL["causal"], "-"),
                                ("eps_CausalForestDML", "CausalForestDML", PAL["blue"], "-"),
                                ("eps_Biased XGBoost", "Biased XGBoost", PAL["biased"], "-")):
            ax.plot(xs, d.groupby("lb", observed=True)[col].mean(), ls, color=c, label=lab, lw=2)
        ax.axhline(-1, color=PAL["grey"], lw=0.8, ls=":")
        ax.set_title(f"{seg} travellers")
        ax.set_xlabel("lead time (days)")
    axes[0].set_ylabel("mean price elasticity")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    _save(fig, "04_elasticity_by_lead_time.png")


def plot_refutation(refs: list[dict[str, Any]]) -> None:
    if not refs:
        return
    rows = []
    for r in refs:
        rows += [(r["model"], "Original", r["original_mean_eps"], 0.0),
                 (r["model"], "Placebo treatment", r["placebo"]["placebo_mean_eps"], r["placebo"]["placebo_sd"]),
                 (r["model"], "Random common cause", r["random_common_cause"]["refuted_mean_eps"], 0.0),
                 (r["model"], "Subset (80%)", r["subset"]["subset_mean_eps"], r["subset"]["subset_sd"])]
    d = pd.DataFrame(rows, columns=["model", "test", "eps", "sd"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.barplot(d, x="test", y="eps", hue="model", ax=ax, palette=[PAL["blue"], PAL["causal"]])
    ax.axhline(0, color=PAL["truth"], lw=1)
    ax.set_xlabel("")
    ax.set_ylabel("mean estimated elasticity")
    ax.set_title("Refutation: placebo must collapse to ~0; others must match the original")
    fig.tight_layout()
    _save(fig, "05_refutation.png")


def plot_pricing(sim: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    cols = [PAL["grey"] if p.startswith("Historical") else PAL["biased"] if "Biased" in p
            else PAL["truth"] if "Oracle" in p else PAL["causal"] for p in sim["policy"]]
    for ax, (m, t) in zip(axes, (("revpar", "RevPAR"), ("net_profit", "Net profit / night"), ("net_margin", "Net margin"))):
        ax.barh(sim["policy"], sim[m], color=cols)
        ax.invert_yaxis()
        ax.set_title(t)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("Constrained pricing counterfactual (scored under ground-truth demand)", fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "06_pricing_counterfactual.png")


def plot_erupt(erupt_df: pd.DataFrame) -> None:
    d = erupt_df.sort_values("erupt_lift_pct")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = [PAL["biased"] if "Biased" in p else PAL["grey"] if "Historical" in p else PAL["truth"] if "Oracle" in p
            else PAL["causal"] for p in d["policy"]]
    ax.barh(d["policy"], d["erupt_lift_pct"], color=cols)
    ax.axvline(0, color=PAL["truth"], lw=1)
    ax.set_title("ERUPT revenue lift vs historical pricing (randomised experiment)")
    ax.set_xlabel("% lift")
    fig.tight_layout()
    _save(fig, "07_erupt_policy_lift.png")


def plot_deepiv(hist: dict[str, list[float]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(hist["stage1_nll"], color=PAL["blue"], lw=2)
    axes[0].set_title("DeepIV stage 1: MDN NLL")
    axes[1].plot(hist["stage2_mse"], color=PAL["causal"], lw=2)
    axes[1].set_title("DeepIV stage 2: structural MSE")
    for ax in axes:
        ax.set_xlabel("epoch")
    fig.tight_layout()
    _save(fig, "08_deepiv_training.png")


def make_all_plots(df: pd.DataFrame, obs: pd.DataFrame, exp: pd.DataFrame, holdout: pd.DataFrame,
                   metrics: dict[str, Any], order: list[str]) -> None:
    _style()
    plot_endogeneity(obs, exp)
    plot_scatter(holdout, order)
    plot_scorecard(metrics["elasticity"])
    plot_by_lead(holdout)
    plot_refutation(metrics["refutations"])
    plot_pricing(pd.DataFrame(metrics["pricing_simulation"]))
    plot_erupt(pd.DataFrame(metrics["erupt"]))
    plot_deepiv(metrics["deepiv_history"])
