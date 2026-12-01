"""'End-to-End Flow' tab: every stage walked through with >= 2 live worked examples and metrics per stage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import flows

C = {"truth": "#1b1b1b", "offline": "#d1495b", "before": "#edae49", "after": "#2a6fdb", "gp": "#e07b00", "ok": "#1b9e77", "grey": "#9aa0a6"}


def _plot(fig: go.Figure, key: str, h: int = 360) -> None:
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.3))
    st.plotly_chart(fig, key=key, config={"displaylogo": False})


def _banner(P, ov, A, B, Cc) -> None:
    on = P["online"] if P else {}
    off = P["offline_baseline"]["policy"] if P else {}
    stages = [
        ("1 Data", f"{P['config']['n_hist']:,} logged sessions" if P else "history", "narrow price band only"),
        ("2 Offline baseline", f"ridge regret ${off['ridge']['avg_regret']:.2f}" if P else "-", f"static ${P['offline_baseline']['static_regret']:.2f}" if P else ""),
        ("3 Online bandits", f"LinUCB ${on['linucb']['avg_regret']:.2f}" if P else "-", f"static ${on['static']['avg_regret']:.2f}" if P else ""),
        ("4 Bayesian opt", f"regret ${ov['bo_mean_regret_gp']:.2f}", f"naive ${ov['bo_mean_regret_naive']:.2f}"),
        ("5 Feedback loop", f"{len(Cc['events'])} events", f"{Cc['service_metrics']['cancellations']} delayed correction"),
        ("6 OPE", "IPS vs DR" if P else "-", "uniform-log propensities"),
    ]
    boxes = "".join(
        f"<div style='flex:1;background:#f3f6f9;border-top:4px solid {C['ok']};border-radius:6px;padding:10px 12px'>"
        f"<div style='font-weight:700;color:#2a4d8f'>{t}</div><div style='font-size:1.05rem;font-weight:600'>{a}</div>"
        f"<div style='color:#666;font-size:.85rem'>{b}</div></div>" for t, a, b in stages)
    st.markdown(f"<div style='display:flex;gap:10px;margin:6px 0 14px'>{boxes}</div>", unsafe_allow_html=True)


def render() -> None:
    @st.cache_resource(show_spinner="Running all worked example flows (bandits, GP, feedback loop)...")
    def run_flows():
        return flows.compute_all()

    F = run_flows()
    A, B, Cc, ov, P = F["A"], F["B"], F["C"], F["overall"], F["pipeline"]
    labels = A["labels"]

    st.subheader("End-to-end flow: data → offline baseline → online bandits → Bayesian optimisation → feedback loop → off-policy evaluation")
    st.caption("Everything below is computed live. Each flow is traced through at least two worked examples; stage metrics sit next to the "
               "ground truth the simulator knows. Single examples are illustrative and noisy - the overall metrics are the headline.")
    _banner(P, ov, A, B, Cc)

    # ------------------------------------------------------------------ overall
    st.markdown("### Overall metrics")
    if P:
        on, bo = P["online"], P["bayes_opt"]
        k = st.columns(6)
        k[0].metric("Avg regret / session: LinUCB", f"${on['linucb']['avg_regret']:.2f}", f"static ${on['static']['avg_regret']:.2f}", delta_color="off")
        k[1].metric("Contextual TS", f"${on['thompson']['avg_regret']:.2f}")
        k[2].metric("Neural-Linear TS", f"${on['neural_ts']['avg_regret']:.2f}")
        k[3].metric("Last-third regret (LinUCB)", f"${on['linucb']['avg_regret_last_third']:.2f}", f"first-pass avg ${on['linucb']['avg_regret']:.2f}", delta_color="off")
        k[4].metric("Explore share (LinUCB)", f"{on['linucb']['explore_rate']:.1%}")
        k[5].metric("Pipeline runtime", f"{P['runtime_sec']:.0f}s", P["device"]["device_name"], delta_color="off")
        k = st.columns(6)
        off = P["offline_baseline"]["policy"]
        k[0].metric("Offline ridge regret", f"${off['ridge']['avg_regret']:.2f}", f"static ${P['offline_baseline']['static_regret']:.2f}", delta_color="off")
        k[1].metric("Offline MLP regret", f"${off['mlp']['avg_regret']:.2f}")
        k[2].metric("GP argmax error (mean)", f"${np.mean([abs(v['gp_argmax'] - v['true_argmax']) for v in bo.values()]):.1f}")
        k[3].metric("GP 95% band coverage", f"{np.mean([v['coverage95'] for v in bo.values()]):.0%}")
        k[4].metric("Demo BO regret (GP)", f"${ov['bo_mean_regret_gp']:.2f}", f"naive ${ov['bo_mean_regret_naive']:.2f}", delta_color="off")
        k[5].metric("Demo feedback reward total", f"${ov['feedback_reward_total']:.2f}")
    else:
        st.info("Run `python run_pipeline.py` to add pipeline-wide metrics.")

    # ------------------------------------------------------------------ stage 1-2
    st.markdown("### Stage 1-2 · Narrow-band history and the offline baseline")
    if P:
        a, b = st.columns(2)
        h = pd.DataFrame(P["history"]).T
        h["band"] = h.apply(lambda r: f"${r.min_price:.0f}-{r.max_price:.0f}", axis=1)
        a.dataframe(h[["band", "conversion"]].rename(columns={"band": "logged price band"}).round(3), use_container_width=True)
        a.caption("Logged prices never leave a ~$15-25 band, so a model fitted here has nothing to say about +/-20% rates.")
        ob = P["offline_baseline"]
        fig = go.Figure()
        x = list(range(len(labels)))
        fig.add_scatter(x=labels, y=ob["truth_by_tier"], name="True oracle margin", line=dict(color=C["truth"], dash="dash"))
        for key, col in (("ridge", C["offline"]), ("mlp", C["before"])):
            fig.add_scatter(x=labels, y=ob["pred_by_tier"][key], name=f"{key.upper()} prediction", line=dict(color=col))
        fig.update_layout(title="Offline models vs truth by price tier (mean margin/session)", yaxis_title="$")
        with b:
            _plot(fig, "flow_offline")
        st.caption(f"Stage metric - greedy pricing from the offline model has regret ${ob['policy']['ridge']['avg_regret']:.2f} (ridge) and "
                   f"${ob['policy']['mlp']['avg_regret']:.2f} (MLP) per session; keeping the rack rate costs ${ob['static_regret']:.2f}.")

    # ------------------------------------------------------------------ flow A
    st.markdown("### Flow A · Bandit session pricing (2 examples)")
    st.caption(f"One LinUCB policy is warm-started on the narrow history, then learns online for {A['n_online']:,} simulated sessions. "
               "We compare its decision for two guests before and after, against the offline model, the rack rate, and the oracle-best tier.")
    cols = st.columns(2)
    for i, (col, e) in enumerate(zip(cols, A["examples"])):
        with col:
            c = e["ctx"]
            st.markdown(f"**Example {i + 1}: {e['name']}**")
            st.caption(f"lead {c['lead_time_days']}d · {c['booking_channel']} · {c['loyalty_tier']} · inventory {c['remaining_inventory_pct']:.0%} · "
                       f"{c['room_type']} · season {c['seasonality_index']}")
            fig = go.Figure()
            fig.add_scatter(x=labels, y=e["truth"], name="True margin (oracle)", line=dict(color=C["truth"], dash="dash"), mode="lines+markers")
            fig.add_scatter(x=labels, y=e["offline"], name="Offline ridge", line=dict(color=C["offline"]))
            fig.add_scatter(x=labels, y=e["before"], name="LinUCB warm start", line=dict(color=C["before"]))
            fig.add_scatter(x=labels, y=e["after"], name="LinUCB after learning", line=dict(color=C["after"]),
                            error_y=dict(type="data", array=e["after_unc"], visible=True))
            fig.add_vline(x=e["best_arm"], line_dash="dot", line_color=C["ok"], annotation_text="oracle best")
            fig.update_layout(title="Expected net margin by tier ($)")
            _plot(fig, f"flow_a_{i}")
            tab = pd.DataFrame(e["picks"]).T.rename(columns={"label": "tier", "price": "rate $", "margin": "true margin $", "regret": "regret $"})
            st.dataframe(tab[["tier", "rate $", "true margin $", "regret $"]].astype({"rate $": float, "true margin $": float, "regret $": float}).round(2),
                         use_container_width=True)
            st.caption(f"Stage metrics: oracle-best tier = **{labels[e['best_arm']]}**; expected conversion at the final LinUCB rate = {e['conversion_after']:.0%}.")
    s = A["online_summary"]
    st.caption(f"Stage metric over the {A['n_online']:,}-session stream (single seed): LinUCB avg regret ${s['avg_regret']:.2f} vs static "
               f"${s['static_regret_same_stream']:.2f}; best-tier hit rate in the last third {s['best_arm_hit_rate_last_third']:.0%}; "
               f"explore share {s['explore_rate']:.1%}. Per-example regret can rise or fall - these two guests are just two points on that curve.")
    fig = go.Figure(go.Scatter(y=A["regret_curve"], x=np.arange(len(A["regret_curve"])) * 20, line=dict(color=C["after"])))
    fig.add_hline(y=s["static_regret_same_stream"], line_dash="dash", line_color=C["grey"], annotation_text="static rack rate")
    fig.update_layout(title="Rolling mean regret per session during online learning ($)", xaxis_title="session")
    _plot(fig, "flow_a_curve", 300)

    # ------------------------------------------------------------------ flow B
    st.markdown("### Flow B · Bayesian optimisation of continuous rates (2 examples)")
    st.caption("Start from 4 observations inside the historical band. A naive linear fit extrapolates to a rate boundary; the GP explores "
               f"with UCB for {B['n_iter']} more evaluations.")
    cols = st.columns(2)
    for i, (col, r) in enumerate(zip(cols, B["rooms"])):
        m = r["metrics"]
        with col:
            st.markdown(f"**Example {i + 1}: {r['room']}**")
            g = np.array(r["grid"])
            fig = go.Figure()
            fig.add_vrect(x0=r["band"][0], x1=r["band"][1], fillcolor="#2a6fdb", opacity=0.12, line_width=0)
            fig.add_scatter(x=np.r_[g, g[::-1]], y=np.r_[r["before"]["upper"], r["before"]["lower"][::-1]], fill="toself",
                            fillcolor="rgba(237,174,73,.25)", line=dict(width=0), name="95% band - before")
            fig.add_scatter(x=np.r_[g, g[::-1]], y=np.r_[r["after"]["upper"], r["after"]["lower"][::-1]], fill="toself",
                            fillcolor="rgba(42,111,219,.20)", line=dict(width=0), name="95% band - after")
            fig.add_scatter(x=g, y=r["after"]["mu"], name="GP mean after", line=dict(color=C["after"]))
            fig.add_scatter(x=g, y=r["true"], name="True curve", line=dict(color=C["truth"], dash="dash"))
            fig.add_scatter(x=r["seed_prices"], y=r["seed_rewards"], mode="markers", name="in-band seed data", marker=dict(color=C["offline"], size=9))
            fig.add_scatter(x=r["new_prices"], y=r["new_rewards"], mode="markers", name="BO-explored", marker=dict(color=C["ok"], symbol="diamond", size=8))
            fig.update_layout(title=f"{r['room']}: GP before vs after exploration", xaxis_title="Rate ($)", yaxis_title="Margin/session ($)")
            _plot(fig, f"flow_b_{i}", 400)
            mt = pd.DataFrame({
                "True optimum ($)": [m["true_optimum"]],
                "GP argmax before ($)": [m["gp_argmax_before"]], "GP argmax after ($)": [m["gp_argmax_after"]],
                "Naive linear pick ($)": [m["naive_linear_pick"]],
                "Regret naive ($)": [m["regret_naive"]], "Regret GP before ($)": [m["regret_gp_before"]], "Regret GP after ($)": [m["regret_gp_after"]],
                "95% coverage before": [m["coverage_before"]], "95% coverage after": [m["coverage_after"]],
                "sigma in band": [m["mean_sigma_in_band"]], "sigma outside band": [m["mean_sigma_outside"]]}).T.rename(columns={0: r["room"]})
            st.dataframe(mt.round(3), use_container_width=True)

    # ------------------------------------------------------------------ flow C
    st.markdown("### Flow C · Online feedback loop through the engine (3 events)")
    st.caption("Same guest context, three outcomes, pushed through the engine's recommend → feedback path. The delayed case first applies the "
               "expected-cancellation reward, then corrects the posterior when the cancellation arrives.")
    rows = []
    for e in Cc["events"]:
        rows.append({"case": e["case"], "rate $": e["price"], "tier": e["tier"], "propensity": round(e["propensity"], 3),
                     "expected margin $": round(e["expected_margin"], 2),
                     "feedback steps": " → ".join(f"{s_['step']}: ${s_['reward']:.2f}" for s_ in e["stages"]),
                     "final reward $": round(e["final_reward"], 2), "‖Δθ‖ of chosen arm": round(e["theta_shift"], 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    fig = go.Figure(go.Bar(x=[e["case"] for e in Cc["events"]], y=[e["final_reward"] for e in Cc["events"]],
                           marker_color=[C["ok"] if e["final_reward"] >= 0 else C["offline"] for e in Cc["events"]]))
    fig.update_layout(title="Realised net margin per event ($)")
    _plot(fig, "flow_c_bar", 280)
    sm = Cc["service_metrics"]
    k = st.columns(5)
    k[0].metric("Decisions / feedback events", f"{sm['decisions']} / {sm['feedback_events']}")
    k[1].metric("Bookings / cancellations", f"{sm['bookings']} / {sm['cancellations']}")
    k[2].metric("Conversion", f"{sm['conversion_rate']:.0%}")
    k[3].metric("Cumulative net margin", f"${sm['cumulative_net_margin']:.2f}")
    k[4].metric("Cumulative regret (oracle)", f"${sm['cumulative_regret']:.2f}")

    # ------------------------------------------------------------------ flow D
    st.markdown("### Flow D · Off-policy evaluation (IPS vs Doubly Robust)")
    if P:
        ope = P["ope"]
        N = {"linucb": "LinUCB", "thompson": "Contextual TS", "neural_ts": "Neural-Linear TS", "static": "Static"}
        fig = go.Figure()
        for key, lab, col in (("true_value", "True value", C["truth"]), ("ips", "IPS", C["after"]), ("dr", "Doubly Robust", C["gp"])):
            fig.add_bar(x=[N[k] for k in ope], y=[v[key] for v in ope.values()], name=lab, marker_color=col,
                        error_y=None if key == "true_value" else dict(type="data", array=[v[key + "_se"] for v in ope.values()]))
        lo = min(min(v[k] for k in ("true_value", "ips", "dr")) for v in ope.values()) * 0.9
        fig.update_layout(barmode="group", title="Policy value estimated from a uniform-random log ($/session)", yaxis=dict(range=[lo, max(v[k] for v in ope.values() for k in ('true_value', 'ips', 'dr')) * 1.04]))
        _plot(fig, "flow_d_ope")
        d = pd.DataFrame({N[k]: {"true": v["true_value"], "IPS": v["ips"], "SNIPS": v["snips"], "DR": v["dr"], "DR s.e.": v["dr_se"], "ESS": v["ess"]}
                          for k, v in ope.items()}).T
        d["|DR-true|"] = (d["DR"] - d["true"]).abs()
        d["|IPS-true|"] = (d["IPS"] - d["true"]).abs()
        st.dataframe(d.round(2), use_container_width=True)
        st.caption("Standard errors exceed the gaps between policies, so one log of this size cannot reliably rank them.")
    else:
        st.info("Run `python run_pipeline.py` to generate OPE estimates.")
