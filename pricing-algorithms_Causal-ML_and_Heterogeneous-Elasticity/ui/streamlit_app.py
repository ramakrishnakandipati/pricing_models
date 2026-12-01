"""Streamlit control plane: diagnostics, benchmarks, elasticity explorer, pricing simulator and live API tester.

    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.data.generator import CHANNELS, TIERS, load_dataset, true_elasticity  # noqa: E402
from src.optimization.price_optimizer import (build_cells, cell_scenario_frame, default_states,  # noqa: E402
                                              simulate_counterfactual, tier_demand)
from src.pipeline import service  # noqa: E402
from src.pipeline.model_store import ELASTICITY_MODELS, ModelStore, frame_from_records  # noqa: E402
from src.utils.gpu_utils import gpu_info, load_config  # noqa: E402

CFG = load_config()
C = {"truth": "#1b1b1b", "biased": "#d1495b", "causal": "#2a9d8f", "alt": "#edae49", "blue": "#3d5a80", "grey": "#9aa0a6"}
LEADS = [0, 1, 3, 7, 14, 21, 30, 45, 60, 90, 120]
st.set_page_config(page_title="Hospitality Causal Pricing", page_icon=":hotel:", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.4rem; max-width: 1500px;}
[data-testid="stMetricValue"] {font-size: 1.5rem;}
h1, h2, h3 {letter-spacing: -0.01em;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def get_store() -> ModelStore:
    return ModelStore()


@st.cache_data(show_spinner="Loading data...")
def load_all():
    mp = ROOT / "output" / "metrics" / "metrics.json"
    hp = ROOT / "output" / "metrics" / "holdout_predictions.parquet"
    if not mp.exists():
        return None
    df = load_dataset(cfg=CFG)
    return {"metrics": json.loads(mp.read_text(encoding="utf-8")), "df": df,
            "holdout": pd.read_parquet(hp) if hp.exists() else None}


def pchart(fig: go.Figure, key: str) -> None:
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), font=dict(size=13),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, key=key, config={"displaylogo": False})


store = get_store()
data = load_all()

with st.sidebar:
    st.title("Causal Pricing Engine")
    st.caption("DML | Causal Forest | Meta-learners | OrthoIV | DeepIV | Constrained RM solver")
    gi = gpu_info()
    st.success(f"GPU: {gi['device_name']} ({gi['vram_gb']} GB)" if gi["cuda_available"] else "GPU: not available (CPU mode)")
    api_url = st.text_input("Flask API base URL", f"http://{CFG['api']['host']}:{CFG['api']['port']}", key="api_url")
    st.caption(f"Models on disk: {', '.join(store.available()) or 'none'}")

if data is None:
    st.error("No trained artifacts found. Run `python -m src.pipeline.train_evaluate` (or `python scripts/run_all.py`) first.")
    st.stop()

M, DF, HOLD = data["metrics"], data["df"], data["holdout"]
OBS = DF[~DF["is_experiment"]]
EXP = DF[DF["is_experiment"]]
st.title("Hospitality Causal Pricing & Heterogeneous Elasticity")
tabs = st.tabs(["1 - End-to-End Flow", "2 - Data & Endogeneity", "3 - Model Benchmarks & Refutation", "4 - Elasticity Explorer",
                "5 - Counterfactual Pricing Simulator", "6 - Live API Playground"])
with tabs[0]:
    from ui import flow_tab
    flow_tab.render(store, M)


# ================================================ TAB 1 ========================================
def binned(d: pd.DataFrame, x: pd.Series, q: int = 20) -> tuple[pd.Series, pd.Series]:
    b = pd.qcut(x, q, duplicates="drop")
    return x.groupby(b, observed=True).mean(), d["log_demand_index"].groupby(b, observed=True).mean()


with tabs[1]:
    dg = M["diagnostics"]
    st.subheader("The price endogeneity trap")
    c = st.columns(6)
    c[0].metric("Sessions", f"{dg['n_sessions']:,}")
    c[1].metric("Cov(ln P, U) > 0", f"{dg['cov_lnP_U']:.3f}")
    c[2].metric("Raw price slope", f"{dg['raw_slope_obs']:+.2f}", help="log-demand vs ln(P / tier base ADR) in the PMS logs")
    c[3].metric("X-adjusted slope (obs)", f"{dg['relative_slope_obs']:+.2f}")
    c[4].metric("Randomised slope", f"{dg['relative_slope_experiment']:+.2f}", help="Unbiased causal slope")
    c[5].metric("True mean elasticity", f"{dg['mean_true_elasticity']:+.2f}")
    seg = st.radio("Segment", ["All", "Leisure", "Business"], horizontal=True, key="t1_seg")
    o = OBS if seg == "All" else OBS[OBS["segment"] == seg]
    e = EXP if seg == "All" else EXP[EXP["segment"] == seg]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=(
        "Raw PMS logs: ln(P / tier base)", "Observational, X-adjusted: ln(P / ref)", "Randomised experiment: ln(P / ref)"))
    for i, (d, ref, col) in enumerate(((o, "base_adr", C["biased"]), (o, "price_ref", C["alt"]), (e, "price_ref", C["causal"])), 1):
        x = np.log(d["adr_price"] / d[ref])
        bx, by = binned(d, x)
        slope = np.polyfit(bx, by, 1)[0]
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines+markers", line=dict(color=col, width=3),
                                 name=f"slope {slope:+.2f}"), row=1, col=i)
        fig.update_xaxes(title_text="log relative price", row=1, col=i)
    fig.update_yaxes(title_text="mean log-demand index", row=1, col=1)
    fig.update_layout(height=380, title="Confounded logs show higher prices with higher demand; only randomisation reveals the truth")
    pchart(fig, "t1_trap")

    left, right = st.columns(2)
    with left:
        st.markdown("**Observed vs structural demand curve (one reference session)**")
        ref_row = OBS[(OBS["segment"] == ("Leisure" if seg == "All" else seg)) & (OBS["room_tier"] == "Deluxe")
                      & (OBS["channel"] == "Direct Web")].iloc[[0]].copy()
        grid = np.linspace(0.7, 1.4, 30) * float(ref_row["price_ref"].iloc[0])
        eps_t = float(true_elasticity(ref_row)[0])
        rel = (grid / grid[len(grid) // 3]) ** eps_t
        sub = OBS[(OBS["room_tier"] == "Deluxe") & (OBS["segment"] == ref_row["segment"].iloc[0])]
        bx, by = binned(sub, np.exp(sub["ln_price"] - np.log(sub["base_adr"])) * 220, 15)
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=bx, y=np.exp(by - by.iloc[0]), name="Observed (confounded)", line=dict(color=C["biased"], width=3)))
        f2.add_trace(go.Scatter(x=grid, y=rel / rel[0], name=f"True causal curve (eps={eps_t:.2f})", line=dict(color=C["truth"], dash="dash", width=3)))
        f2.update_layout(height=340, xaxis_title="price (Deluxe)", yaxis_title="relative demand (normalised)")
        pchart(f2, "t1_curve")
    with right:
        st.markdown("**Instrument strength (first stage, residualised on X)**")
        s = dg["instrument_strength"]
        k = st.columns(2)
        k[0].metric("Partial F", f"{s['partial_F']:,.0f}")
        k[1].metric("Partial R2", f"{s['partial_R2']:.2f}")
        z = OBS["housekeeping_labor_surge_idx"]
        bx, by = binned(OBS.assign(y=np.log(OBS["adr_price"] / OBS["price_ref"])), z, 15)
        by = np.log(OBS["adr_price"] / OBS["price_ref"]).groupby(pd.qcut(z, 15, duplicates="drop"), observed=True).mean()
        f3 = go.Figure(go.Scatter(x=bx, y=by, mode="lines+markers", line=dict(color=C["blue"], width=3)))
        f3.update_layout(height=290, xaxis_title="housekeeping labour surge index (Z)", yaxis_title="mean ln(P / ref)",
                         title="Z shifts price (relevance) but is excluded from demand")
        pchart(f3, "t1_iv")
    with st.expander("Sample of simulated PMS sessions"):
        cols = ["lead_time_days", "room_tier", "channel", "segment", "loyalty_tier", "competitor_adr", "occupancy_on_books",
                "adr_price", "booked", "promo_treated", "true_elasticity"]
        st.dataframe(DF[cols].head(200), width="stretch")


# ================================================ TAB 2 ========================================
with tabs[2]:
    sc = pd.DataFrame(M["elasticity"])
    st.subheader("Elasticity recovery vs ground truth (held-out randomised sessions)")
    pick = st.multiselect("Models", sc["model"].tolist(), default=sc["model"].tolist(), key="t2_models")
    s2 = sc[sc["model"].isin(pick)]
    fig = make_subplots(rows=1, cols=3, subplot_titles=("RMSE (lower is better)", "Bias (estimate - truth)", "Wrong-sign share (%)"))
    colr = [C["biased"] if m.startswith("Biased") else C["causal"] for m in s2["model"]]
    for i, col in enumerate(("rmse", "bias", "wrong_sign_pct"), 1):
        fig.add_trace(go.Bar(x=s2["model"], y=s2[col], marker_color=colr, showlegend=False), row=1, col=i)
    fig.update_layout(height=340)
    pchart(fig, "t2_bars")
    st.dataframe(s2.round(3), width="stretch", hide_index=True)

    a, b = st.columns(2)
    with a:
        mdl = st.selectbox("Estimated vs true elasticity", pick or sc["model"].tolist(), index=min(5, len(pick) - 1) if pick else 0, key="t2_scatter")
        s = HOLD.sample(min(4000, len(HOLD)), random_state=1)
        f = go.Figure()
        f.add_trace(go.Scattergl(x=s["true_elasticity"], y=s[f"eps_{mdl}"], mode="markers", marker=dict(size=4, opacity=0.4,
                                 color=C["biased"] if mdl.startswith("Biased") else C["causal"]), name=mdl))
        f.add_trace(go.Scatter(x=[-2.6, 0.4], y=[-2.6, 0.4], mode="lines", line=dict(color=C["truth"], dash="dash"), name="perfect"))
        f.update_layout(height=380, xaxis_title="true elasticity", yaxis_title="estimated elasticity", yaxis_range=[-3.5, 3])
        pchart(f, "t2_scatter_plot")
    with b:
        st.markdown("**Refutation tests**")
        rows = []
        for r in M["refutations"]:
            rows += [{"model": r["model"], "test": "Placebo treatment", "mean eps": r["placebo"]["placebo_mean_eps"], "p-value": r["placebo"]["p_value"], "passed": r["placebo"]["passed"]},
                     {"model": r["model"], "test": "Random common cause", "mean eps": r["random_common_cause"]["refuted_mean_eps"], "p-value": r["random_common_cause"]["p_value"], "passed": r["random_common_cause"]["passed"]},
                     {"model": r["model"], "test": "Subset (80%)", "mean eps": r["subset"]["subset_mean_eps"], "p-value": r["subset"]["p_value"], "passed": r["subset"]["passed"]}]
        if rows:
            rd = pd.DataFrame(rows)
            orig = {r["model"]: r["original_mean_eps"] for r in M["refutations"]}
            f = go.Figure()
            for m_, col in zip(rd["model"].unique(), (C["blue"], C["causal"])):
                d = rd[rd["model"] == m_]
                f.add_trace(go.Bar(x=["Original"] + d["test"].tolist(), y=[orig[m_]] + d["mean eps"].tolist(), name=m_, marker_color=col))
            f.update_layout(barmode="group", height=380, yaxis_title="mean elasticity")
            pchart(f, "t2_refute")
            st.dataframe(rd.round(3), width="stretch", hide_index=True)
        else:
            st.info("Refutation was skipped in this run.")

    st.subheader("Policy evaluation: ERUPT on the randomised price experiment")
    er = pd.DataFrame(M["erupt"])
    f = go.Figure()
    f.add_trace(go.Bar(y=er["policy"], x=er["oracle_expected_revenue"], orientation="h", name="Structural expected revenue / session",
                       marker_color=[C["grey"] if "Historical" in p else C["truth"] if "Oracle" in p else C["biased"] if "Biased" in p else C["causal"] for p in er["policy"]]))
    f.update_layout(height=360, xaxis_title="expected revenue per session (oracle-evaluated)", yaxis_autorange="reversed")
    pchart(f, "t2_erupt")
    st.dataframe(er.round(3), width="stretch", hide_index=True)
    st.subheader("Promo CATE (meta-learners vs causal forest)")
    st.dataframe(pd.DataFrame(M["promo_cate"]).round(3), width="stretch", hide_index=True)


# ================================================ TAB 3 ========================================
@st.cache_data(show_spinner="Scoring grid...")
def explore_grid(model: str, tier: str, channel: str, loyalty: int, occ: float) -> dict:
    recs = [{"room_tier": tier, "channel": channel, "lead_time_days": ld, "is_business": b, "loyalty_tier": loyalty,
             "occupancy_on_books": occ} for b in (0, 1) for ld in LEADS]
    fr = frame_from_records(recs, CFG)
    p = store.elasticity(fr, model)
    return {"fr": fr, "p": p, "truth": true_elasticity(fr)}


with tabs[3]:
    st.subheader("Heterogeneous price elasticity explorer")
    k = st.columns(5)
    mdl3 = k[0].selectbox("Model", [m for m in ELASTICITY_MODELS if m in store.available() or m == "DeepIV"], key="t3_model")
    tier3 = k[1].selectbox("Room tier", TIERS, key="t3_tier")
    ch3 = k[2].selectbox("Channel", CHANNELS, key="t3_ch")
    loy3 = k[3].slider("Loyalty tier", 0, 3, 1, key="t3_loy")
    occ3 = k[4].slider("Occupancy on books", 0.2, 0.98, 0.7, key="t3_occ")
    g = explore_grid(mdl3, tier3, ch3, loy3, occ3)
    est = g["p"]["eps"].to_numpy().reshape(2, len(LEADS))
    tru = g["truth"].reshape(2, len(LEADS))
    h = make_subplots(rows=1, cols=2, subplot_titles=(f"Estimated ({mdl3})", "Ground truth"), shared_yaxes=True)
    zmin, zmax = -2.6, 0.2
    for i, z in enumerate((est, tru), 1):
        h.add_trace(go.Heatmap(z=z, x=[str(x) for x in LEADS], y=["Leisure", "Business"], zmin=zmin, zmax=zmax, colorscale="RdYlGn_r",
                               text=np.round(z, 2), texttemplate="%{text}", showscale=(i == 2), colorbar=dict(title="eps")), row=1, col=i)
        h.update_xaxes(title_text="lead time (days)", row=1, col=i)
    h.update_layout(height=300)
    pchart(h, "t3_heat")

    a, b = st.columns(2)
    with a:
        seg3 = st.radio("Segment for surfaces", ["Leisure", "Business"], horizontal=True, key="t3_seg")
        view = st.radio("View", ["Contour", "3D surface"], horizontal=True, key="t3_view")
        lead_g = np.array([0, 3, 7, 14, 30, 45, 60, 90, 120])
        recs = [{"room_tier": tier3, "channel": ch3, "lead_time_days": float(ld), "is_business": int(seg3 == "Business"),
                 "loyalty_tier": ly, "occupancy_on_books": occ3} for ly in range(4) for ld in lead_g]
        fr = frame_from_records(recs, CFG)
        zz = store.elasticity(fr, mdl3)["eps"].to_numpy().reshape(4, len(lead_g))
        if view == "Contour":
            f = go.Figure(go.Contour(z=zz, x=lead_g, y=list(range(4)), colorscale="RdYlGn_r", contours_coloring="heatmap",
                                     colorbar=dict(title="eps")))
        else:
            f = go.Figure(go.Surface(z=zz, x=lead_g, y=list(range(4)), colorscale="RdYlGn_r"))
            f.update_layout(scene=dict(xaxis_title="lead time", yaxis_title="loyalty", zaxis_title="eps"))
        f.update_layout(height=400, title=f"eps(lead time x loyalty) - {seg3}, {tier3}, {ch3}")
        if view == "Contour":
            f.update_xaxes(title_text="lead time (days)")
            f.update_yaxes(title_text="loyalty tier")
        pchart(f, "t3_surface")
    with b:
        f = go.Figure()
        for j, (seg, col) in enumerate((("Leisure", C["blue"]), ("Business", C["alt"]))):
            lo, hi = g["p"]["lo"].to_numpy().reshape(2, -1)[j], g["p"]["hi"].to_numpy().reshape(2, -1)[j]
            if not np.isnan(lo).any():
                f.add_trace(go.Scatter(x=LEADS + LEADS[::-1], y=list(hi) + list(lo[::-1]), fill="toself", fillcolor=col, opacity=0.18,
                                       line=dict(width=0), name=f"{seg} 95% band", hoverinfo="skip"))
            f.add_trace(go.Scatter(x=LEADS, y=est[j], mode="lines+markers", line=dict(color=col, width=3), name=f"{seg} estimate"))
            f.add_trace(go.Scatter(x=LEADS, y=tru[j], mode="lines", line=dict(color=col, dash="dash"), name=f"{seg} truth"))
        f.add_hline(y=-1, line_dash="dot", line_color=C["grey"], annotation_text="unit elastic")
        f.update_layout(height=400, title="Elasticity with confidence band vs lead time", xaxis_title="lead time (days)", yaxis_title="elasticity")
        pchart(f, "t3_band")

    st.markdown("**Tier x channel elasticity (selected segment, lead = 21 days)**")
    recs = [{"room_tier": t, "channel": c_, "lead_time_days": 21.0, "is_business": int(seg3 == "Business"), "loyalty_tier": loy3,
             "occupancy_on_books": occ3} for t in TIERS for c_ in CHANNELS]
    fr = frame_from_records(recs, CFG)
    z = store.elasticity(fr, mdl3)["eps"].to_numpy().reshape(len(TIERS), len(CHANNELS))
    f = go.Figure(go.Heatmap(z=z, x=CHANNELS, y=TIERS, colorscale="RdYlGn_r", zmin=-2.6, zmax=0.2, text=np.round(z, 2), texttemplate="%{text}"))
    f.update_layout(height=300)
    pchart(f, "t3_tier_channel")


# ================================================ TAB 4 ========================================
with tabs[4]:
    st.subheader("Counterfactual price & inventory simulator")
    mdl4 = st.selectbox("Elasticity model driving the optimiser", [m for m in ["OrthoIV", "DeepIV", "CausalForestDML", "LinearDML"] if m in ELASTICITY_MODELS], key="t4_model")
    cc = st.columns(4)
    inv = {t: cc[i].slider(f"Remaining rooms - {t}", 0, int(CFG["hotel"]["capacity"][t] * 1.5), int(CFG["hotel"]["capacity"][t]), key=f"inv_{t}") for i, t in enumerate(TIERS)}
    d1, d2, d3, d4 = st.columns(4)
    shift = d1.slider("Competitor ADR shift (%)", -25, 40, 0, key="t4_shift")
    ota = d2.slider("OTA commission (%)", 5.0, 30.0, 16.0, step=0.5, key="t4_ota")
    dmult = d3.slider("Demand multiplier", 0.5, 2.0, 1.0, step=0.05, key="t4_dm")
    occ4 = d4.slider("Occupancy on books", 0.2, 0.98, 0.7, key="t4_occ")
    comp = {t: CFG["hotel"]["base_adr"][t] * (1 + shift / 100) for t in TIERS}
    payload = {"model": mdl4, "remaining_inventory": {t: float(v) for t, v in inv.items()}, "competitor_rates": comp,
               "channel_commission": {"OTA": ota / 100}, "demand_multiplier": dmult, "occupancy_on_books": occ4}
    if st.button("Run constrained optimiser", type="primary", key="t4_run") or True:
        t0 = time.perf_counter()
        res = service.optimize_property(store, payload)
        dt = (time.perf_counter() - t0) * 1000
        tot = res["totals"]
        m = st.columns(5)
        m[0].metric("RevPAR", f"${tot['optimal']['revpar']:.2f}", f"{tot['revpar_lift_pct']:+.1f}% vs current")
        m[1].metric("Net profit / night", f"${tot['optimal']['net_profit']:,.0f}", f"{tot['net_profit_lift_pct']:+.1f}%")
        m[2].metric("Net margin", f"{tot['optimal']['net_margin'] * 100:.1f}%", f"{(tot['optimal']['net_margin'] - tot['current']['net_margin']) * 100:+.1f} pp")
        m[3].metric("Occupancy", f"{tot['optimal']['occupancy'] * 100:.1f}%")
        m[4].metric("Solve time", f"{dt:.0f} ms", res["solver_status"])
        if res["flags"]["at_price_ceiling"]:
            st.warning(f"Price ceiling binding (inelastic demand or tight fence) for: {', '.join(res['flags']['at_price_ceiling'])}")

        states = default_states(CFG, comp, {k: float(v) for k, v in inv.items()})
        scen = cell_scenario_frame(states, comp, occ4, CFG)
        eps_c = np.clip(store.elasticity(scen, mdl4)["eps"].to_numpy(), -6, 3)
        cells = build_cells(states, scen, eps_c, CFG, dmult, {**CFG["hotel"]["commission"], "OTA": ota / 100})
        f = make_subplots(rows=1, cols=4, subplot_titles=TIERS)
        for i, s in enumerate(states, 1):
            cs = [c_ for c_ in cells if c_.tier == s.name]
            grid = np.linspace(s.p_min, s.p_max, 80)
            dem = tier_demand(grid, cs, s.p0)
            f.add_trace(go.Scatter(x=grid, y=dem, line=dict(color=C["blue"], width=3), name="demand", showlegend=(i == 1)), row=1, col=i)
            f.add_hline(y=s.capacity, line_dash="dot", line_color=C["biased"], row=1, col=i)
            po = next(t for t in res["tiers"] if t["room_tier"] == s.name)
            f.add_trace(go.Scatter(x=[po["optimal_adr"]], y=[float(tier_demand(po["optimal_adr"], cs, s.p0))], mode="markers",
                                   marker=dict(size=13, color=C["causal"], symbol="star"), name="optimal P*", showlegend=(i == 1)), row=1, col=i)
            f.add_trace(go.Scatter(x=[s.p0], y=[float(tier_demand(s.p0, cs, s.p0))], mode="markers",
                                   marker=dict(size=10, color=C["grey"]), name="current", showlegend=(i == 1)), row=1, col=i)
            f.update_xaxes(title_text="ADR", row=1, col=i)
        f.update_yaxes(title_text="room-nights demanded", row=1, col=1)
        f.update_layout(height=360, title="Causal demand curves, capacity (dotted) and optimal price points")
        pchart(f, "t4_curves")

        left, right = st.columns(2)
        with left:
            deltas = [(t["room_tier"], t["expected_net_profit"] - t["current_net_profit"]) for t in res["tiers"]]
            wf = go.Figure(go.Waterfall(x=["Current net profit"] + [d[0] for d in deltas] + ["Optimised net profit"],
                                        measure=["absolute"] + ["relative"] * len(deltas) + ["total"],
                                        y=[tot["current"]["net_profit"]] + [d[1] for d in deltas] + [0],
                                        increasing=dict(marker=dict(color=C["causal"])), decreasing=dict(marker=dict(color=C["biased"])),
                                        totals=dict(marker=dict(color=C["blue"]))))
            wf.update_layout(height=380, title="Net margin waterfall by tier ($ / night)")
            pchart(wf, "t4_waterfall")
        with right:
            tdf = pd.DataFrame(res["tiers"])[["room_tier", "current_adr", "optimal_adr", "expected_occupancy", "expected_rooms_sold", "expected_net_profit"]]
            st.markdown("**Optimal rate card**")
            st.dataframe(tdf.round(2), width="stretch", hide_index=True)
        st.markdown("**Policy comparison under ground-truth demand** (Historical RMS vs Biased ML vs Causal ML)")
        biased = store.elasticity(scen, "Biased XGBoost")["eps"].to_numpy()
        sim, _ = simulate_counterfactual(states, scen, {"Biased ML Pricing": biased, f"Causal ML Pricing ({mdl4})": eps_c}, CFG,
                                         demand_multiplier=dmult, commission={**CFG["hotel"]["commission"], "OTA": ota / 100})
        f = make_subplots(rows=1, cols=3, subplot_titles=("RevPAR", "Net profit / night", "Net margin"))
        cols_ = [C["grey"] if "Historical" in p else C["biased"] if "Biased" in p else C["truth"] if "Oracle" in p else C["causal"] for p in sim["policy"]]
        for i, col in enumerate(("revpar", "net_profit", "net_margin"), 1):
            f.add_trace(go.Bar(x=sim["policy"], y=sim[col], marker_color=cols_, showlegend=False), row=1, col=i)
        f.update_layout(height=340)
        pchart(f, "t4_policy")
        st.dataframe(sim[["policy", "revpar", "adr", "occupancy", "net_margin", "net_profit", "revpar_lift_pct", "profit_lift_pct"]].round(3),
                     width="stretch", hide_index=True)


# ================================================ TAB 5 ========================================
TEMPLATES = {
    "POST /api/v1/elasticity/predict": ("POST", "/api/v1/elasticity/predict", {
        "model": "OrthoIV", "n_grid": 9,
        "sessions": [{"room_tier": "Deluxe", "channel": "OTA", "lead_time_days": 45, "is_business": 0, "loyalty_tier": 1,
                      "competitor_adr": 230, "occupancy_on_books": 0.72},
                     {"room_tier": "Executive Suite", "channel": "Corporate GDS", "lead_time_days": 2, "is_business": 1,
                      "loyalty_tier": 2, "competitor_adr": 360, "occupancy_on_books": 0.85}]}),
    "POST /api/v1/pricing/optimize": ("POST", "/api/v1/pricing/optimize", {
        "model": "OrthoIV", "remaining_inventory": {"Standard": 70, "Deluxe": 45, "Executive Suite": 18, "Presidential": 3},
        "competitor_rates": {"Standard": 175, "Deluxe": 240, "Executive Suite": 370, "Presidential": 840},
        "channel_commission": {"OTA": 0.16, "Direct Web": 0.025}, "occupancy_on_books": 0.75}),
    "POST /api/v1/promo/cate": ("POST", "/api/v1/promo/cate", {
        "discount_pct": 10, "sessions": [{"room_tier": "Standard", "channel": "OTA", "lead_time_days": 60, "is_business": 0,
                                          "loyalty_tier": 0, "occupancy_on_books": 0.45}]}),
    "GET /api/v1/models/metrics": ("GET", "/api/v1/models/metrics", None),
    "GET /health": ("GET", "/health", None),
}
with tabs[5]:
    st.subheader("Live Flask API playground")
    ep = st.selectbox("Endpoint", list(TEMPLATES), key="t5_ep")
    method, path, tpl = TEMPLATES[ep]
    txt = st.text_area("Request JSON (editable)", json.dumps(tpl, indent=2) if tpl else "", height=300, key=f"t5_body_{ep}",
                       disabled=tpl is None)
    if st.button("Send request", type="primary", key="t5_send"):
        url = api_url.rstrip("/") + path
        try:
            payload_obj = json.loads(txt) if tpl is not None else None
            t0 = time.perf_counter()
            r = requests.request(method, url, json=payload_obj, timeout=120)
            rt = (time.perf_counter() - t0) * 1000
            k = st.columns(4)
            k[0].metric("Status", r.status_code)
            k[1].metric("Round-trip", f"{rt:.0f} ms")
            k[2].metric("Server latency", f"{r.headers.get('X-Latency-ms', '?')} ms")
            k[3].metric("Payload", f"{len(r.content) / 1024:.1f} KB")
            try:
                st.json(r.json(), expanded=2)
            except ValueError:
                st.code(r.text)
        except json.JSONDecodeError as ex:
            st.error(f"Invalid JSON: {ex}")
        except requests.RequestException as ex:
            st.error(f"Could not reach API at {url}: {ex}. Start it with `python api/app.py`.")
