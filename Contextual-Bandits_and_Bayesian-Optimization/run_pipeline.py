"""Master orchestrator: data -> offline baseline -> warm-start -> online bandits + BO -> OPE -> plots -> (API/UI check).

    python run_pipeline.py            # full run
    python run_pipeline.py --quick    # small/fast smoke run
    python run_pipeline.py --verify   # also run the Playwright end-to-end verification
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data.synthetic_generator import HospitalityOracle, generate_history, generate_online_stream, sample_contexts  # noqa: E402
from models.bayesian_opt import simulate_bo  # noqa: E402
from models.contextual_bandits import make_policy, warm_start  # noqa: E402
from models.evaluator import (evaluate_policies_offline, offline_baseline, run_online_simulation,  # noqa: E402
                              summarize_log)
from models.features import LOYALTY, CHANNELS, OUT, ROOM_TYPES, feature_names, load_config, tiers  # noqa: E402
from models.gpu_utils import device_info, get_device, set_seed  # noqa: E402

PLOTS, MODELS, METRICS, DATA = OUT / "plots", OUT / "models", OUT / "metrics", OUT / "data"
COLORS = {"linucb": "#2a6fdb", "thompson": "#e07b00", "neural_ts": "#1b9e77", "static": "#7a7a7a"}
NAMES = {"linucb": "LinUCB", "thompson": "Contextual TS", "neural_ts": "Neural-Linear TS", "static": "Static historical"}
ALGOS = ["linucb", "thompson", "neural_ts"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(fig, name: str) -> str:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f"outputs/plots/{name}"


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--seeds", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    sns.set_theme(style="whitegrid", context="notebook")
    for d in (PLOTS, MODELS, METRICS, DATA, OUT / "screenshots"):
        d.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    t0 = time.time()
    n_hist = 8000 if args.quick else cfg["simulation"]["n_history"]
    n_online = 3000 if args.quick else cfg["simulation"]["n_online"]
    n_seeds = args.seeds or (1 if args.quick else 3)
    bo_iter = 8 if args.quick else 14
    mult, labels = tiers(cfg)
    metrics: dict = {"device": device_info(), "config": {"n_hist": n_hist, "n_online": n_online, "seeds": n_seeds}}
    plots: dict = {}
    log(f"device: {metrics['device']['device_name']} ({get_device()})")

    # 1) data ----------------------------------------------------------------------------------
    oracle = HospitalityOracle(cfg)
    hist = generate_history(n_hist, cfg["seed"], cfg)
    stream = generate_online_stream(n_online, cfg["seed"] + 4)
    hist.to_csv(DATA / "historical_bookings.csv", index=False)
    metrics["history"] = {r: {"min_price": float(g.price.min()), "max_price": float(g.price.max()),
                              "conversion": float(g.booked.mean())} for r, g in hist.groupby("room_type")}
    log(f"history {len(hist)} rows, narrow price bands: " +
        ", ".join(f"{r} ${v['min_price']:.0f}-{v['max_price']:.0f}" for r, v in metrics['history'].items()))

    # 2) offline baseline ------------------------------------------------------------------------
    off = offline_baseline(hist, oracle, stream.iloc[:min(4000, len(stream))], cfg)
    metrics["offline_baseline"] = off
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(mult))
    for k, m in off["pred_by_tier"].items():
        ax[0].plot(x, m, marker="o", label=f"{k.upper()} prediction")
    ax[0].plot(x, off["truth_by_tier"], "k--", marker="s", label="True oracle margin")
    for i in off["in_band_tiers"]:
        ax[0].axvspan(i - .45, i + .45, color="#2a6fdb", alpha=.15, label="logged price band" if i == off["in_band_tiers"][0] else None)
    ax[0].set(xticks=x, xticklabels=labels, ylabel="Mean expected net margin per session ($)",
              title="Offline models extrapolate badly outside the logged band")
    ax[0].tick_params(axis="x", rotation=30)
    ax[0].legend()
    for k, v in off["per_tier_rmse"].items():
        ax[1].plot(x, v, marker="o", label=f"{k.upper()} RMSE")
    ax[1].set(xticks=x, xticklabels=labels, ylabel="RMSE vs oracle ($)", title="Prediction error by price tier")
    ax[1].tick_params(axis="x", rotation=30)
    ax[1].legend()
    plots["offline_extrapolation"] = save(fig, "offline_extrapolation.png")
    log(f"offline greedy regret/session: ridge {off['policy']['ridge']['avg_regret']:.2f}, mlp {off['policy']['mlp']['avg_regret']:.2f}, "
        f"static {off['static_regret']:.2f}")

    # 3+4) online bandits ------------------------------------------------------------------------
    logs: dict[str, list[pd.DataFrame]] = {k: [] for k in ALGOS + ["static"]}
    final_policies = {}
    for name in ALGOS + ["static"]:
        for s in range(n_seeds):
            pol = make_policy(name, cfg=cfg, seed=cfg["seed"] + s)
            warm_start(pol, hist, cfg)
            st = stream if s == 0 else generate_online_stream(n_online, cfg["seed"] + 4 + 100 * s)
            lg = run_online_simulation(pol, oracle, st, seed=cfg["seed"] + s)
            lg = lg.merge(st.reset_index(drop=True)[["booking_channel", "loyalty_tier", "remaining_inventory_pct"]],
                          left_on="t", right_index=True)
            logs[name].append(lg)
            if s == 0:
                final_policies[name] = pol
        summ = [summarize_log(l) for l in logs[name]]
        metrics.setdefault("online", {})[name] = {k: float(np.mean([m[k] for m in summ])) for k in summ[0]}
        o = metrics["online"][name]
        log(f"{NAMES[name]:<18} avg regret {o['avg_regret']:.2f} (last third {o['avg_regret_last_third']:.2f}) "
            f"explore {o['explore_rate']:.1%} margin ${o['cumulative_expected_margin']:,.0f}")
    for name, pol in final_policies.items():
        if name != "static":
            torch.save(pol.state_dict(), MODELS / f"{name}.pt")
    # compact log for the UI
    keep = ["t", "cum_regret", "cum_reward", "explore_rate", "regret", "chosen_expected", "arm"]
    pd.concat([l[l.t % 10 == 0][keep].assign(policy=n) for n, ls in logs.items() for l in ls[:1]]).to_csv(
        METRICS / "online_curves.csv", index=False)
    pd.concat([logs[n][0].assign(policy=n) for n in logs]).to_csv(METRICS / "online_log_seed0.csv", index=False)

    def band(name, col):
        arr = np.stack([l[col].to_numpy() for l in logs[name]])
        return arr.mean(0), arr.std(0)

    for col, ylab, fname, ttl in [("cum_regret", "Cumulative regret vs oracle ($)", "regret_curves.png", "Cumulative regret"),
                                  ("cum_reward", "Cumulative expected net margin ($)", "cumulative_margin.png", "Cumulative net margin")]:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        for n in ALGOS + ["static"]:
            m, s = band(n, col)
            ax.plot(m, color=COLORS[n], label=NAMES[n])
            ax.fill_between(np.arange(len(m)), m - s, m + s, color=COLORS[n], alpha=.15)
        ax.set(xlabel="Booking sessions", ylabel=ylab, title=f"{ttl} ({n_seeds} seed{'s' if n_seeds > 1 else ''}, mean +/- sd)")
        ax.legend()
        plots[Path(fname).stem] = save(fig, fname)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for n in ALGOS:
        m, _ = band(n, "explore_rate")
        ax.plot(pd.Series(logs[n][0]["explored"].astype(float)).rolling(300, min_periods=20).mean(), color=COLORS[n], label=NAMES[n])
    ax.set(xlabel="Booking sessions", ylabel="Exploration share (rolling 300)", title="Explore vs exploit over time")
    ax.legend()
    plots["explore_rate"] = save(fig, "explore_rate.png")

    # heatmaps: arm selection by segment ------------------------------------------------------------
    fig, axes = plt.subplots(3, 3, figsize=(17, 11))
    for j, n in enumerate(ALGOS):
        L = logs[n][0]
        L = L.iloc[len(L) // 2:]                                              # post-learning half
        L["scarcity"] = pd.cut(1 - L["remaining_inventory_pct"], [0, .25, .5, .75, 1.0], labels=["<25%", "25-50%", "50-75%", ">75%"])
        for i, (col, order) in enumerate([("loyalty_tier", LOYALTY), ("booking_channel", CHANNELS), ("scarcity", None)]):
            tab = L.groupby(col, observed=True)["arm"].apply(lambda s: s.value_counts(normalize=True)).unstack().reindex(columns=range(len(mult))).fillna(0)
            if order:
                tab = tab.reindex(order)
            sns.heatmap(tab, ax=axes[i, j], cmap="viridis", annot=True, fmt=".2f", cbar=False, xticklabels=labels, annot_kws={"size": 7})
            axes[i, j].set_title(f"{NAMES[n]} - arm share by {col}")
            axes[i, j].tick_params(axis="x", rotation=40)
    plots["arm_heatmaps"] = save(fig, "arm_heatmaps.png")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, n in zip(axes, ["linucb", "thompson"]):
        W = pd.DataFrame(final_policies[n].weights(), index=labels, columns=feature_names())
        sns.heatmap(W, cmap="RdBu_r", center=0, ax=ax, cbar_kws={"shrink": .7})
        ax.set_title(f"{NAMES[n]}: learned context weights per tier (normalised margin)")
    plots["context_weights"] = save(fig, "context_weights.png")

    # 5) off-policy evaluation ---------------------------------------------------------------------
    ope_ctx = generate_online_stream(8000 if not args.quick else 3000, seed=999)
    ope = evaluate_policies_offline(oracle, make_policy("uniform", cfg=cfg), final_policies, ope_ctx)
    metrics["ope"] = ope
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w = .2
    for i, (key, lab) in enumerate([("true_value", "True value"), ("ips", "IPS"), ("dr", "Doubly Robust")]):
        ax.bar(np.arange(len(ope)) + (i - 1) * w * 1.1, [v[key] for v in ope.values()], w, label=lab,
               yerr=None if key == "true_value" else [v[key + "_se"] if key + "_se" in v else 0 for v in ope.values()], capsize=3)
    ax.set_xticks(np.arange(len(ope)), [NAMES[k] for k in ope])
    ax.set(ylabel="Estimated policy value ($ / session)", title="Off-policy evaluation from a uniform-random log")
    lo = min(min(v[k] for k in ("true_value", "ips", "dr")) for v in ope.values())
    ax.set_ylim(lo * .9, None)
    ax.legend()
    plots["ope_comparison"] = save(fig, "ope_comparison.png")

    # 6) Bayesian optimisation -----------------------------------------------------------------------
    bo_ctx = sample_contexts(12000, np.random.default_rng(5))
    metrics["bayes_opt"] = {}
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    for ax, room in zip(axes.ravel(), ROOM_TYPES):
        g = cfg["rooms"][room]
        r = simulate_bo(oracle, bo_ctx, room, g["floor"], g["ceiling"], acq="UCB", n_iter=bo_iter, beta=2.0,
                        sessions_per_eval=5000, seed=cfg["seed"], cfg=cfg)
        opt = r["optimizer"]
        c = opt.posterior_curve(n=200, acq="UCB", beta=2.0)
        true = oracle.segment_curve(r["contexts"], c["grid"])
        nxt = opt.suggest("EI")["prices"][0]
        torch.save(opt.state_dict(), MODELS / f"gp_{room}.pt")
        metrics["bayes_opt"][room] = {"gp_argmax": c["argmax_mu"], "true_argmax": float(c["grid"][true.argmax()]),
                                      "next_price_EI": float(nxt), "coverage95": float(np.mean((true >= c["lower"]) & (true <= c["upper"]))),
                                      "n_obs": int(len(r["prices"])), "hist_band": g["hist_band"]}
        ax.axvspan(*g["hist_band"], color="#2a6fdb", alpha=.15, label="historical band")
        ax.fill_between(c["grid"], c["lower"], c["upper"], color="#e07b00", alpha=.25, label="95% credible band")
        ax.plot(c["grid"], c["mu"], color="#e07b00", label=r"GP posterior mean $\mu(p)$")
        ax.plot(c["grid"], true, "k--", label="true latent curve")
        ax.scatter(r["prices"], r["rewards"], s=14, c="k", alpha=.6, label="observations")
        ax.axvline(nxt, color="#1b9e77", ls=":", label=f"next EI price ${nxt:.0f}")
        ax.set(title=room, xlabel="Rate ($)", ylabel="Net margin / session ($)")
        ax.legend(fontsize=7)
        ax2.plot(np.maximum.accumulate(oracle.segment_curve(r["contexts"], r["prices"])) / true.max(), label=room)
    ax2.set(xlabel="Evaluations", ylabel="Best tested true margin / true optimum", title="BO convergence (UCB)")
    ax2.legend()
    plots["gp_posterior"] = save(fig, "gp_posterior.png")
    plots["bo_convergence"] = save(fig2, "bo_convergence.png")
    log("BO: " + ", ".join(f"{k} GP {v['gp_argmax']:.0f} vs true {v['true_argmax']:.0f}" for k, v in metrics["bayes_opt"].items()))

    metrics["plots"] = plots
    metrics["runtime_sec"] = time.time() - t0
    (METRICS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    log(f"done in {metrics['runtime_sec']:.0f}s -> {METRICS / 'metrics.json'}")
    if args.verify:
        from verification.verify_e2e import main as verify
        verify()
    return metrics


if __name__ == "__main__":
    main()
