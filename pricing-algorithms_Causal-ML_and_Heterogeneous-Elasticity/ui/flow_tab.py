"""'End-to-End Flow' tab: every stage of the system walked through with >= 2 live examples per flow and metrics per stage."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.pipeline import flows

C = {"truth": "#1b1b1b", "biased": "#d1495b", "causal": "#2a9d8f", "alt": "#edae49", "blue": "#3d5a80", "grey": "#9aa0a6"}
MODEL_COL = {"Truth": C["truth"], "Biased XGBoost": C["biased"], "LinearDML": C["alt"], "CausalForestDML": "#c98b1e",
             "OrthoIV": C["causal"], "DeepIV": C["blue"]}


def _plot(fig: go.Figure, key: str) -> None:
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.38))
    st.plotly_chart(fig, key=key, config={"displaylogo": False})


def _stage_banner(M: dict, ov: dict) -> None:
    dg = M["diagnostics"]
    stages = [
        ("1 Data", f"{dg['n_sessions']:,} sessions", f"{dg['n_experiment']:,} randomised"),
        ("2 Diagnose", f"Cov(lnP,U) {dg['cov_lnP_U']:+.3f}", f"IV F = {dg['instrument_strength']['partial_F']:,.0f}"),
        ("3 Estimate", f"RMSE {ov['rmse_biased']:.2f} -> {ov['rmse_orthoiv']:.3f}", f"-{ov['rmse_reduction_pct']:.0f}% error"),
        ("4 Refute", ov["refutations_passed"] + " pass", f"CI cover {100 * ov['ci_coverage_orthoiv']:.0f}%"),
        ("5 Optimise", f"RevPAR {ov['revpar_lift_causal_pct']:+.1f}%", f"biased {ov['revpar_lift_biased_pct']:+.1f}%"),
        ("6 Serve", "Flask API + UI", f"promo {ov['promo_decisions_correct']} correct"),
    ]
    boxes = "".join(
        f"<div style='flex:1;background:#f3f6f9;border-top:4px solid {C['causal']};border-radius:6px;padding:10px 12px'>"
        f"<div style='font-weight:700;color:#3d5a80'>{t}</div><div style='font-size:1.05rem;font-weight:600'>{a}</div>"
        f"<div style='color:#666;font-size:.85rem'>{b}</div></div>" for t, a, b in stages)
    st.markdown(f"<div style='display:flex;gap:10px;margin:6px 0 14px'>{boxes}</div>", unsafe_allow_html=True)


def render(store, M: dict) -> None:
    @st.cache_data(show_spinner="Running all example flows...")
    def run_flows(_mtime: float):
        return flows.compute_all(store, M)

    mtime = (Path(__file__).resolve().parents[1] / "output" / "metrics" / "metrics.json").stat().st_mtime
    F = run_flows(mtime)
    pricing, prop, promo, serving, ov = F["pricing"], F["property"], F["promo"], F["serving"], F["overall"]
    dg = M["diagnostics"]

    st.subheader("End-to-end flow: data -> diagnosis -> estimation -> refutation -> optimisation -> serving")
    st.caption("Every stage below is computed live from the trained artifacts. Each flow is traced through two worked examples, "
               "with the stage metric shown next to the ground truth the simulator knows.")
    _stage_banner(M, ov)

    # ---------------------------------------------------------------- overall metrics
    st.markdown("### Overall metrics")
    k = st.columns(6)
    k[0].metric("Elasticity RMSE (Biased -> OrthoIV)", f"{ov['rmse_biased']:.2f} -> {ov['rmse_orthoiv']:.3f}", f"-{ov['rmse_reduction_pct']:.0f}%", delta_color="inverse")
    k[1].metric("Bias % (Biased / OrthoIV)", f"{ov['bias_biased_pct']:+.0f}% / {ov['bias_orthoiv_pct']:+.1f}%")
    k[2].metric("OrthoIV 95% CI coverage", f"{100 * ov['ci_coverage_orthoiv']:.0f}%")
    k[3].metric("RevPAR lift (causal)", f"{ov['revpar_lift_causal_pct']:+.2f}%", f"biased {ov['revpar_lift_biased_pct']:+.2f}%")
    k[4].metric("Net profit lift (causal)", f"{ov['profit_lift_causal_pct']:+.2f}%")
    k[5].metric("Promo X-Learner RMSE", f"{ov['xlearner_rmse']:.3f}")
    k = st.columns(6)
    k[0].metric("Worked examples: |error| OrthoIV", f"{ov['mean_example_abs_error_orthoiv']:.3f}", f"biased {ov['mean_example_abs_error_biased']:.3f}", delta_color="off")
    k[1].metric("Worked examples: profit regret OrthoIV", f"{ov['mean_example_regret_causal_pct']:.1f}%", f"biased {ov['mean_example_regret_biased_pct']:.1f}%", delta_color="off")
    k[2].metric("Property scenarios profit lift", " / ".join(f"{x:+.1f}%" for x in ov["property_profit_lift_pct"]))
    k[3].metric("Promo decisions correct", ov["promo_decisions_correct"])
    k[4].metric("Refutations passed", ov["refutations_passed"])
    k[5].metric("GPU / total fit time", f"{ov['total_train_seconds']:.0f}s", ov["gpu"], delta_color="off")

    # ---------------------------------------------------------------- stage 1-2
    st.markdown("### Stage 1-2 - Data generation & endogeneity diagnostics")
    a, b = st.columns(2)
    with a:
        c = st.columns(3)
        c[0].metric("Observational / experiment", f"{dg['n_observational']:,} / {dg['n_experiment']:,}")
        c[1].metric("Promo treated", f"{100 * dg['promo_rate']:.1f}%")
        c[2].metric("corr(ln P, U)", f"{dg['corr_lnP_U']:+.3f}")
    with b:
        c = st.columns(3)
        c[0].metric("Raw slope", f"{dg['raw_slope_obs']:+.2f}", "trap: positive", delta_color="off")
        c[1].metric("Randomised slope", f"{dg['relative_slope_experiment']:+.2f}", f"truth {dg['mean_true_elasticity']:+.2f}", delta_color="off")
        c[2].metric("Instrument partial R2", f"{dg['instrument_strength']['partial_R2']:.2f}")

    # ---------------------------------------------------------------- flow 1
    st.markdown("### Flow 1 - Guest session -> causal elasticity -> demand curve -> best price")
    st.caption("Stage metrics per example: estimation error vs truth (stage 3), CI coverage (stage 4), and profit regret of the price each model "
               "would choose, evaluated under the true demand curve (stage 5).")
    tabs = st.columns(2)
    for col, ex in zip(tabs, pricing):
        with col:
            s = ex["session"]
            st.markdown(f"**Example {ex['name']}**")
            st.code(f"{s['room_tier']} | {s['channel']} | lead {s['lead_time_days']}d | "
                    f"{'Business' if s['is_business'] else 'Leisure'} | loyalty {s['loyalty_tier']} | occ {s['occupancy_on_books']:.0%}", language=None)
            m = st.columns(3)
            m[0].metric("True elasticity", f"{ex['true_eps']:.2f}")
            orth = next(r for r in ex["models"] if r["model"] == "OrthoIV")
            bia = next(r for r in ex["models"] if r["model"] == "Biased XGBoost")
            m[1].metric("OrthoIV estimate", f"{orth['eps']:.2f}", f"|err| {orth['abs_error']:.3f}", delta_color="off")
            m[2].metric("Biased estimate", f"{bia['eps']:.2f}", f"|err| {bia['abs_error']:.3f}", delta_color="off")
            f = go.Figure()
            for name, y in ex["curves"].items():
                f.add_trace(go.Scatter(x=ex["grid"], y=y, name=name, line=dict(color=MODEL_COL[name], width=4 if name == "Truth" else 2,
                                                                                  dash="dash" if name == "Truth" else "solid")))
            f.add_vline(x=ex["best_price_true"], line_dash="dot", line_color=C["truth"], annotation_text="true best price")
            f.update_layout(height=340, xaxis_title="price ($)", yaxis_title="relative demand vs reference price", title="Demand curves by model")
            _plot(f, f"flow1_curve_{ex['name'][0]}")
            t = pd.DataFrame(ex["models"])[["model", "eps", "lo", "hi", "abs_error", "chosen_price", "profit_regret_pct", "ci_covers_truth"]]
            t.columns = ["Model", "eps", "CI lo", "CI hi", "|err|", "Chosen price $", "Profit regret %", "CI covers"]
            st.dataframe(t.round(3), hide_index=True, width="stretch")
            if orth["eps"] > -1.0:
                st.info("Inelastic segment (eps > -1): revenue rises with price, so the optimum sits at the upper fence (+40%).")

    # ---------------------------------------------------------------- stage 4
    st.markdown("### Stage 4 - Validation of the estimators behind those examples")
    el = pd.DataFrame(M["elasticity"])
    a, b = st.columns([3, 2])
    with a:
        f = make_subplots(rows=1, cols=3, subplot_titles=("RMSE vs truth", "Bias", "95% CI coverage"))
        colr = [C["biased"] if m.startswith("Biased") else C["causal"] for m in el["model"]]
        for i, col in enumerate(("rmse", "bias", "ci_coverage_95"), 1):
            f.add_trace(go.Bar(x=el["model"], y=el[col], marker_color=colr, showlegend=False), row=1, col=i)
        f.update_layout(height=320)
        _plot(f, "flow_stage4_bars")
    with b:
        rows = []
        for r in M["refutations"]:
            for k, lab in (("placebo", "Placebo treatment"), ("random_common_cause", "Random common cause"), ("subset", "Subset 80%")):
                rows.append({"Model": r["model"], "Test": lab, "p-value": r[k]["p_value"], "Passed": "yes" if r[k]["passed"] else "NO"})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        er = pd.DataFrame(M["erupt"])[["policy", "erupt_lift_pct", "oracle_expected_revenue"]].round(2)
        er.columns = ["Policy", "ERUPT lift %", "Structural rev/session"]
        st.dataframe(er, hide_index=True, width="stretch")

    # ---------------------------------------------------------------- flow 2
    st.markdown("### Flow 2 - Property scenario -> constrained optimiser -> Historical vs Biased vs Causal pricing")
    st.caption("Constraints: remaining inventory, rate fences around competitor rates, monotone tier ordering, channel commissions. "
               "All policies are scored under ground-truth demand.")
    cols = st.columns(2)
    for col, sc in zip(cols, prop):
        with col:
            p = sc["scenario"]
            st.markdown(f"**Scenario {sc['name']}**")
            st.code(f"rooms left {list(p['inventory'].values())} | competitors x{p['comp_mult']:.2f} | demand x{p['demand_mult']:.2f} | "
                    f"OTA {p['ota']:.0%} | occ {p['occ']:.0%}", language=None)
            pol = pd.DataFrame(sc["policies"])
            cm = pol[pol["policy"].str.contains("OrthoIV")].iloc[0]
            bm = pol[pol["policy"].str.startswith("Biased")].iloc[0]
            m = st.columns(4)
            m[0].metric("Causal RevPAR lift", f"{cm['revpar_lift_pct']:+.1f}%")
            m[1].metric("Causal profit lift", f"{cm['profit_lift_pct']:+.1f}%")
            m[2].metric("Biased profit lift", f"{bm['profit_lift_pct']:+.1f}%")
            m[3].metric("Solve", f"{sc['solve_ms']:.0f} ms", sc["status"])
            f = make_subplots(rows=1, cols=2, subplot_titles=("RevPAR ($)", "Net profit / night ($)"))
            colors = [C["grey"] if "Historical" in x else C["biased"] if "Biased" in x else C["truth"] if "Oracle" in x else C["causal"] for x in pol["policy"]]
            for i, c in enumerate(("revpar", "net_profit"), 1):
                f.add_trace(go.Bar(x=pol["policy"].str.replace(" Pricing", "").str.replace(" (true elasticity)", ""), y=pol[c], marker_color=colors, showlegend=False), row=1, col=i)
            f.update_layout(height=300)
            _plot(f, f"flow2_bars_{sc['name'][0]}")
            rc = pd.DataFrame([{"Tier": t["room_tier"], "Current $": t["current_adr"], "Optimal $": t["optimal_adr"], "Occ": t["expected_occupancy"],
                                "Rooms sold": t["expected_rooms_sold"], "Net profit $": t["expected_net_profit"]} for t in sc["tiers"]])
            st.dataframe(rc.round(2), hide_index=True, width="stretch")
            if sc["flags"]["at_price_ceiling"]:
                st.warning("Price ceiling binding: " + ", ".join(sc["flags"]["at_price_ceiling"]) +
                           (" - capacity is scarce, so even biased elasticities pick high rates." if p["demand_mult"] > 1 else ""))

    # ---------------------------------------------------------------- flow 3
    st.markdown("### Flow 3 - Promo targeting: session -> CATE (X-Learner + Causal Forest) -> break-even test -> decision")
    st.caption("A 10% rate-fence discount is worth giving only if the demand uplift exceeds the margin it gives up (break-even CATE). "
               "Ground truth tells us whether each decision was right.")
    cols = st.columns(2)
    for col, ex in zip(cols, promo):
        with col:
            s = ex["session"]
            st.markdown(f"**Example {ex['name']}**")
            st.code(f"{s['room_tier']} | {s['channel']} | lead {s['lead_time_days']}d | loyalty {s['loyalty_tier']} | occ {s['occupancy_on_books']:.0%}", language=None)
            m = st.columns(4)
            m[0].metric("True CATE", f"{ex['tau_true']:.3f}")
            m[1].metric("X-Learner", f"{ex['tau_xlearner']:.3f}", f"|err| {abs(ex['tau_xlearner'] - ex['tau_true']):.3f}", delta_color="off")
            m[2].metric("Causal Forest", f"{ex['tau_forest']:.3f}", f"CI [{ex['forest_ci95'][0]:.2f}, {ex['forest_ci95'][1]:.2f}]", delta_color="off")
            m[3].metric("Break-even CATE", f"{ex['breakeven']:.3f}")
            (st.success if ex["decision"] == "TARGET" else st.info if ex["decision"] == "REVIEW" else st.error)(
                f"Decision: **{ex['decision']}** - "
                f"true margin change per booking {ex['true_margin_gain_per_booking']:+.2f} $ - "
                f"{'correct' if ex['decision_correct'] else 'WRONG'} vs ground truth" + ("" if ex["confident"] else " (CI crosses break-even)"))
    pc = pd.DataFrame(M["promo_cate"])
    f = go.Figure(go.Bar(x=pc["model"], y=pc["rmse"], marker_color=[C["causal"] if "Forest" not in m else C["blue"] for m in pc["model"]]))
    f.update_layout(height=260, title="Stage metric: CATE RMSE of each promo learner (held-out experiment sessions)", yaxis_title="RMSE")
    _plot(f, "flow3_rmse")

    # ---------------------------------------------------------------- flow 4
    st.markdown("### Flow 4 - Serving: the same examples through the API business logic")
    sv = pd.DataFrame(serving)
    sv["ms"] = sv["ms"].round(1)
    st.dataframe(sv[["endpoint", "example", "ms"]].rename(columns={"ms": "latency ms", "example": "Example"}), hide_index=True, width="stretch")
    st.caption("Latency measured in-process (what each Flask endpoint executes, first call includes lazy model loading). "
               "Use the Live API Playground tab to hit the real HTTP endpoints.")
