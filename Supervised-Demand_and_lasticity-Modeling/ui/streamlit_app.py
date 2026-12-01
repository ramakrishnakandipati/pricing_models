"""Revenue Management Workbench (Streamlit).

Run:  streamlit run ui/streamlit_app.py     (http://localhost:8501)
Talks to the Flask API; if the API is not running it transparently falls back to the same
Flask app executed in-process (direct local inference).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.device import gpu_info, load_config  # noqa: E402
from src.utils.features import CATS  # noqa: E402
from src.utils.pricing import build_context  # noqa: E402

CFG = load_config()
API_URL = os.environ.get("PRICING_API_URL", CFG["ui"]["api_url"]).rstrip("/")
PLOTS = ROOT / CFG["paths"]["plots_dir"]
MODEL_LABELS = {"pytorch_nn": "PyTorch Monotonic NN", "glm": "Constrained GLM",
                "xgboost": "Monotonic XGBoost", "lightgbm": "Monotonic LightGBM"}
ACCENT, WARM, GOOD, MUTED = "#58a6ff", "#f0883e", "#56d364", "#8b949e"

st.set_page_config(page_title="Hospitality Pricing Workbench", page_icon=":hotel:", layout="wide")
st.markdown("""
<style>
 .block-container {padding-top: 1.4rem;}
 div[data-testid="stMetric"] {background:#161b22; border:1px solid #2a3340; border-radius:10px; padding:12px 16px;}
 div[data-testid="stMetricValue"] {font-size:1.7rem;}
 .badge {display:inline-block; padding:2px 10px; border-radius:99px; font-size:.78rem; font-weight:600;}
 .ok {background:#12301d; color:#56d364;} .warn {background:#3a2a10; color:#f0883e;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ backend access
@st.cache_resource(show_spinner="Loading local models ...")
def local_client():
    from api.app import create_app
    return create_app().test_client()


def api_alive() -> bool:
    now = time.time()
    last = st.session_state.get("_alive_ts", 0)
    if now - last > 4:
        try:
            ok = requests.get(f"{API_URL}/api/v1/health", timeout=0.8).status_code == 200
        except requests.RequestException:
            ok = False
        st.session_state["_alive"], st.session_state["_alive_ts"] = ok, now
    return st.session_state["_alive"]


def call(path: str, payload: dict | None = None):
    """Returns (json, http_status, mode, round_trip_ms)."""
    t0 = time.perf_counter()
    if api_alive():
        try:
            r = requests.post(f"{API_URL}{path}", json=payload, timeout=60) if payload is not None \
                else requests.get(f"{API_URL}{path}", timeout=10)
            return r.json(), r.status_code, "flask-api", (time.perf_counter() - t0) * 1000
        except requests.RequestException:
            st.session_state["_alive_ts"] = 0
    c = local_client()
    r = c.post(path, json=payload) if payload is not None else c.get(path)
    return r.get_json(), r.status_code, "local-inference", (time.perf_counter() - t0) * 1000


def must(path, payload=None):
    j, code, mode, ms = call(path, payload)
    if code != 200:
        st.error(f"{path}: {j.get('error')} - {'; '.join(map(str, j.get('details', [])))}")
        st.stop()
    return j


def layout(fig, h=380, **kw):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.2), **kw)
    return fig


# ------------------------------------------------------------------ header
mode_ok = api_alive()
h1, h2 = st.columns([4, 1])
h1.title("Hospitality Dynamic Pricing Workbench")
h1.caption("Stage 1: GPU monotonic price-response models D(p, x)   |   Stage 2: constrained revenue & capacity optimization")
h2.markdown(f"<div style='text-align:right;padding-top:1.6rem'><span class='badge {'ok' if mode_ok else 'warn'}'>"
            f"{'Flask API connected' if mode_ok else 'Local inference (API offline)'}</span></div>", unsafe_allow_html=True)

tabs = st.tabs(["1 | Live Dynamic Pricer", "2 | Multi-Room & Capacity", "3 | Elasticity Explorer",
                "4 | Model Benchmark & Audit", "5 | API Playground & Telemetry", "6 | End-to-End Flow"])

# ================================================================== TAB 1
with tabs[0]:
    with st.sidebar:
        st.header("Single-quote controls")
        model = st.selectbox("Stage 1 model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, key="t1_model")
        room = st.selectbox("Room type", CATS["room_type"], key="t1_room")
        channel = st.selectbox("Booking channel", CATS["booking_channel"], key="t1_chan")
        segment = st.selectbox("Segment", CATS["segment"], key="t1_seg")
        lead = st.slider("Lead time (days)", 0, 180, 14, key="t1_lead")
        los = st.slider("Length of stay", 1, 14, 2, key="t1_los")
        occ = st.slider("Occupancy %", 10, 98, 75, key="t1_occ") / 100
        dow = st.selectbox("Day of week", range(7), index=5, format_func=lambda d: "Mon Tue Wed Thu Fri Sat Sun".split()[d], key="t1_dow")
        event = st.checkbox("Local event", value=False, key="t1_event")
        loyalty = st.slider("Loyalty tier", 0, 3, 0, key="t1_loy")
        base_ctx = build_context(dict(room_type=room, day_of_week=dow, is_local_event=int(event)), CFG)
        comp0 = float(base_ctx["comp_median_adr"].iloc[0])
        comp = st.number_input("Competitor median ADR ($)", 20.0, 2000.0, round(comp0, 2), 1.0, key=f"t1_comp_{room}_{dow}_{event}")
        tau_def = CFG["channels"][channel]["commission"] * 100
        tau = st.number_input("Commission %", 0.0, 50.0, float(tau_def), 0.5, key=f"t1_tau_{channel}") / 100
        cv = st.number_input("Variable cost per room-night ($)", 0.0, 500.0, float(CFG["optimization"]["variable_cost"]), 1.0, key="t1_cv")
        o = CFG["optimization"]
        pmin = st.number_input("Price floor ($)", 10.0, 3000.0, float(np.floor(comp * o["guardrail_min_ratio"])), 1.0, key=f"t1_pmin_{room}_{dow}_{event}_{int(comp)}")
        pmax = st.number_input("Price ceiling ($)", 10.0, 5000.0, float(np.ceil(comp * o["guardrail_max_ratio"])), 1.0, key=f"t1_pmax_{room}_{dow}_{event}_{int(comp)}")

    req = dict(model=model, room_type=room, booking_channel=channel, segment=segment, lead_time_days=lead,
               length_of_stay=los, occupancy_pct=occ, day_of_week=dow, is_local_event=int(event), loyalty_tier=loyalty,
               comp_median_adr=comp, commission=tau, variable_cost=cv, price_min=pmin, price_max=pmax)
    if pmax < pmin:
        st.error("Price ceiling must be >= floor.")
    else:
        r = must("/api/v1/optimize_price", req)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Optimal price p*", f"${r['optimal_price']:,.0f}", f"{r['optimal_price'] - r['baseline_price']:+,.0f} vs historical ${r['baseline_price']:,.0f}")
        k2.metric("Expected net profit / quote", f"${r['expected_net_profit']:,.2f}", f"{r['expected_net_profit'] - r['baseline_profit']:+,.2f}")
        k3.metric("Conversion at p*", f"{r['optimal_conversion'] * 100:.1f}%", f"{(r['optimal_conversion'] - r['baseline_conversion']) * 100:+.1f} pp")
        k4.metric("Lift vs historical", f"{r['revenue_lift_pct']:+.1f}%", f"elasticity {r['elasticity_at_optimum']:.2f}")
        if r["at_ceiling"] or r["at_floor"]:
            st.warning("Optimum sits on a guardrail - widen the " + ("ceiling" if r["at_ceiling"] else "floor") + " to see if demand supports it.")

        P, D, PR = (np.array(r[k]) for k in ("price_grid", "demand_curve", "profit_curve"))
        c1, c2 = st.columns(2)
        f = go.Figure()
        f.add_trace(go.Scatter(x=P, y=D * 100, name="D(p, x)", line=dict(color=ACCENT, width=3)))
        f.add_trace(go.Scatter(x=[r["optimal_price"]], y=[r["optimal_conversion"] * 100], mode="markers", name="p*", marker=dict(color=GOOD, size=14, symbol="star")))
        f.add_trace(go.Scatter(x=[r["baseline_price"]], y=[r["baseline_conversion"] * 100], mode="markers", name="Historical", marker=dict(color=WARM, size=11, symbol="diamond")))
        c1.plotly_chart(layout(f, title="Demand curve (monotonic, never rises with price)", xaxis_title="Quoted ADR ($)", yaxis_title="Conversion %"), width="stretch")
        g = go.Figure()
        g.add_trace(go.Scatter(x=P, y=PR, name="Net profit", fill="tozeroy", line=dict(color=WARM, width=3), fillcolor="rgba(240,136,62,.15)"))
        g.add_trace(go.Scatter(x=[r["optimal_price"]], y=[r["expected_net_profit"]], mode="markers+text", text=[f"p*=${r['optimal_price']:.0f}"], textposition="top center", name="p*", marker=dict(color=GOOD, size=14, symbol="star")))
        g.add_vline(x=r["baseline_price"], line_dash="dot", line_color=MUTED, annotation_text="historical")
        c2.plotly_chart(layout(g, title="Profit curve  (p(1-tau) - c_v) x D", xaxis_title="Quoted ADR ($)", yaxis_title="Expected net profit per quote ($)"), width="stretch")
        e = go.Figure(go.Scatter(x=P, y=r["elasticity_curve"], line=dict(color="#d2a8ff", width=2.5), name="elasticity"))
        e.add_hline(y=-1, line_dash="dash", line_color=MUTED, annotation_text="unit elastic")
        st.plotly_chart(layout(e, 260, title="Point price elasticity along the price grid", xaxis_title="Quoted ADR ($)", yaxis_title="eps"), width="stretch")
        st.caption(f"{r['n_candidates']} candidate prices evaluated in one batch | compute {r['compute_ms']:.1f} ms | backend {r['backend']} | request {r['inference_ms']:.1f} ms")

# ================================================================== TAB 2
with tabs[1]:
    st.subheader("Stay-date inventory optimizer")
    pf = CFG["optimization"]["portfolio"]
    a, b, c = st.columns(3)
    with a:
        p_model = st.selectbox("Surrogate model", ["pytorch_nn", "glm"], format_func=MODEL_LABELS.get, key="t2_model")
        p_seg = st.selectbox("Segment", CATS["segment"], key="t2_seg")
        p_occ = st.slider("Occupancy %", 10, 98, 80, key="t2_occ") / 100
    with b:
        capacity = st.slider("Available rooms  C_avail", 10, 150, int(pf["default_capacity"]), key="t2_cap")
        mult = st.slider("Demand multiplier (quote volume)", 0.25, 3.0, 1.0, 0.05, key="t2_mult")
        p_event = st.checkbox("Local event", True, key="t2_event")
    with c:
        p_lead = st.slider("Lead time (days)", 0, 180, 21, key="t2_lead")
        p_cv = st.number_input("Variable cost ($)", 0.0, 300.0, float(CFG["optimization"]["variable_cost"]), key="t2_cv")
        p_dow = st.selectbox("Day of week", range(7), index=5, format_func=lambda d: "Mon Tue Wed Thu Fri Sat Sun".split()[d], key="t2_dow")
    base = dict(segment=p_seg, occupancy_pct=p_occ, lead_time_days=p_lead, is_local_event=int(p_event), day_of_week=p_dow)
    req = dict(model=p_model, capacity=capacity, variable_cost=p_cv, demand_multiplier=mult, **base)
    r = must("/api/v1/optimize_portfolio", req)
    k = st.columns(5)
    k[0].metric("Expected profit", f"${r['total_expected_profit']:,.0f}", f"{r['total_expected_profit'] - (r['unconstrained_profit'] or r['total_expected_profit']):+,.0f} vs uncapped" if r["unconstrained_profit"] else None)
    k[1].metric("Expected bookings", f"{r['total_expected_bookings']:.1f} / {capacity}")
    k[2].metric("Shadow price of a room", f"${r['shadow_price_per_room']:,.0f}")
    k[3].metric("Capacity", "BINDING" if r["capacity_binding"] else ("INFEASIBLE" if not r["capacity_feasible"] else "slack"))
    k[4].metric("Solver", r["solver"], "converged" if r["solver_success"] else "check message")
    if not r["capacity_feasible"]:
        st.error(r["solver_message"])
    cells = pd.DataFrame(r["cells"])
    cells["label"] = cells["room_type"] + " / " + cells["booking_channel"]
    cl, cr = st.columns([3, 2])
    fig = go.Figure()
    fig.add_bar(x=cells["label"], y=cells["optimal_price"], name="Optimal (capacity-constrained)", marker_color=ACCENT)
    if cells["unconstrained_price"].notna().all():
        fig.add_bar(x=cells["label"], y=cells["unconstrained_price"], name="Uncapped optimum", marker_color="#6e7681")
    fig.update_layout(barmode="group")
    cl.plotly_chart(layout(fig, 360, title="Optimal rates by room tier and channel", yaxis_title="$ / night"), width="stretch")
    show = cells[["room_type", "booking_channel", "optimal_price", "conversion", "expected_bookings", "net_profit"]].copy()
    show["conversion"] = (show["conversion"] * 100).round(1).astype(str) + "%"
    cr.dataframe(show.round(2), hide_index=True, width="stretch")
    cr.caption(f"Parity (Direct <= OTA): {'OK' if r['constraints']['parity_ok'] else 'VIOLATED'} | "
               f"Tier spread (x{CFG['optimization']['tier_spread']}): {'OK' if r['constraints']['tier_ok'] else 'VIOLATED'} | "
               f"{r['iterations']} iterations | {r['compute_ms']:.0f} ms")

    st.markdown("##### Shadow pricing: sweep available rooms")
    if st.button("Run capacity sweep (takes a few seconds)"):
        rows = []
        prog = st.progress(0.0)
        caps = [15, 25, 35, 45, 60, 80, 110, 150]
        for i, cp in enumerate(caps):
            rr, code, _, _ = call("/api/v1/optimize_portfolio", {**req, "capacity": cp, "compute_shadow": False})
            if code == 200 and rr["solver_success"]:
                for cell in rr["cells"]:
                    rows.append({"capacity": cp, "cell": f"{cell['room_type']} / {cell['booking_channel']}", "price": cell["optimal_price"]})
            prog.progress((i + 1) / len(caps))
        st.session_state["t2_sweep"] = pd.DataFrame(rows)
    sw = st.session_state.get("t2_sweep")
    if sw is not None and len(sw):
        fig = go.Figure()
        for cell, g in sw.groupby("cell"):
            fig.add_trace(go.Scatter(x=g["capacity"], y=g["price"], mode="lines+markers", name=cell))
        fig.add_vline(x=capacity, line_dash="dot", line_color=MUTED, annotation_text="current")
        st.plotly_chart(layout(fig, 400, title="Scarcer inventory pushes every rate upward (shadow price), parity & tier spreads preserved",
                               xaxis_title="Available rooms C_avail", yaxis_title="Optimal rate ($)"), width="stretch")

# ================================================================== TAB 3
with tabs[2]:
    st.subheader("Elasticity & segment explorer")
    a, b, c, d = st.columns(4)
    e_model = a.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, key="t3_model")
    e_seg = b.selectbox("Segment", CATS["segment"], key="t3_seg")
    e_chan = c.selectbox("Channel", CATS["booking_channel"], key="t3_chan")
    e_ratio = d.slider("Price as x of comp ADR", 0.6, 2.0, 1.0, 0.05, key="t3_ratio")
    leads = list(range(0, 121, 6))
    occs = [round(x, 2) for x in np.linspace(0.30, 0.95, 14)]
    g = must("/api/v1/elasticity_grid", dict(model=e_model, segment=e_seg, booking_channel=e_chan, lead_times=leads,
                                              occupancies=occs, price_ratio=e_ratio))
    hm = go.Figure(go.Heatmap(z=g["elasticity"], x=leads, y=[o * 100 for o in occs], colorscale="Viridis_r",
                              colorbar=dict(title="eps")))
    st.plotly_chart(layout(hm, 420, title=f"Elasticity heatmap - {e_seg} / {e_chan}", xaxis_title="Lead time (days)", yaxis_title="Occupancy %"), width="stretch")

    st.markdown("##### Direct vs OTA, Leisure vs Corporate")
    occ_fix = st.slider("Occupancy for comparison %", 30, 95, 75, key="t3_occ") / 100
    fig = go.Figure()
    for seg in ("Leisure", "Corporate"):
        for ch in ("Direct", "OTA"):
            gg = must("/api/v1/elasticity_grid", dict(model=e_model, segment=seg, booking_channel=ch, lead_times=leads,
                                                       occupancies=[occ_fix], price_ratio=e_ratio))
            fig.add_trace(go.Scatter(x=leads, y=gg["elasticity"][0], name=f"{seg} / {ch}", mode="lines+markers",
                                     line=dict(dash="solid" if ch == "Direct" else "dash")))
    fig.add_hline(y=-1, line_dash="dot", line_color=MUTED)
    st.plotly_chart(layout(fig, 380, title="Elasticity vs lead time", xaxis_title="Lead time (days)", yaxis_title="eps"), width="stretch")

    st.markdown("##### Sensitivity to price")
    prices = np.arange(60, 460, 5).tolist()
    fig = go.Figure()
    for seg, lead_v in (("Leisure", 30), ("Corporate", 1)):
        rr = must("/api/v1/predict_demand", dict(model=e_model, segment=seg, booking_channel=e_chan, lead_time_days=lead_v,
                                                 occupancy_pct=occ_fix, prices=prices))
        fig.add_trace(go.Scatter(x=prices, y=np.array(rr["demand"]) * 100, name=f"{seg} (lead {lead_v}d)"))
    st.plotly_chart(layout(fig, 340, title="Conversion vs price by segment", xaxis_title="Quoted ADR ($)", yaxis_title="Conversion %"), width="stretch")

# ================================================================== TAB 4
with tabs[3]:
    st.subheader("Model benchmark & monotonicity audit")
    mj = must("/api/v1/models")
    rows = []
    for m in mj["models"]:
        v = m["validation_metrics"]
        if v:
            rows.append({"Model": m["name"], "ROC-AUC": v["roc_auc"], "Log-Loss": v["log_loss"], "Brier": v["brier_score"],
                         "ECE": v["ece"], "Monotonicity violations %": v["monotonicity_violation_rate_pct"],
                         "Rows with any violation %": v["rows_with_any_violation_pct"],
                         "Counterfactual lift %": v["counterfactual_revenue_lift_pct"]})
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({c: "{:.4f}" for c in ["ROC-AUC", "Log-Loss", "Brier", "ECE"]} | {
            "Monotonicity violations %": "{:.2f}", "Rows with any violation %": "{:.1f}", "Counterfactual lift %": "{:+.2f}"})
            .background_gradient(subset=["Monotonicity violations %"], cmap="Reds"), hide_index=True, width="stretch")
        c1, c2, c3 = st.columns(3)
        colors = [("#ff7b72" if "Unconstrained" in n else ACCENT) for n in df["Model"]]
        for col, metric, title in ((c1, "Log-Loss", "Log-loss (lower is better)"), (c2, "Monotonicity violations %", "Monotonicity violations %"),
                                   (c3, "Counterfactual lift %", "Counterfactual revenue lift %")):
            f = go.Figure(go.Bar(x=df["Model"], y=df[metric], marker_color=colors))
            col.plotly_chart(layout(f, 300, title=title), width="stretch")
        st.info("Unconstrained XGBoost matches the others on AUC / log-loss but violates monotonicity - it has learned that higher "
                "rates (set by managers in peak periods) 'cause' more bookings. Constraints remove that failure mode.")
    else:
        st.warning("No metrics found. Run: python src/pipeline/train_and_evaluate.py")
    plots = [("01_price_response_curves.png", "Price-response curves"), ("02_expected_profit_curves.png", "Expected profit curves"),
             ("03_pytorch_training_loss.png", "PyTorch training loss"), ("04_calibration_and_roc.png", "Calibration & ROC"),
             ("05_elasticity_heatmap.png", "Elasticity heatmap")]
    for fn, cap in plots:
        if (PLOTS / fn).exists():
            st.image(str(PLOTS / fn), caption=cap, width="stretch")

# ================================================================== TAB 5
with tabs[4]:
    st.subheader("Live API playground & system telemetry")
    h, code, mode, ms = call("/api/v1/health")
    gi = gpu_info()
    k = st.columns(5)
    k[0].metric("Serving mode", mode)
    k[1].metric("Compute device", (h or {}).get("device", gi["device"]).upper())
    k[2].metric("GPU", (gi["gpu_name"] or "none")[:22])
    k[3].metric("GPU memory", f"{(gi['gpu_memory_used_mb'] or 0):,.0f} / {(gi['gpu_memory_total_mb'] or 0):,.0f} MB")
    k[4].metric("GPU utilisation", f"{gi['gpu_utilization_pct']:.0f}%" if gi["gpu_utilization_pct"] is not None else "n/a")
    st.caption(f"Health round-trip {ms:.1f} ms | API {API_URL} is {'reachable' if mode_ok else 'NOT running - start it with: python api/app.py'}")
    st.json(h, expanded=False)
    st.button("Refresh telemetry")

    st.markdown("##### JSON request tester")
    endpoints = {"POST /api/v1/optimize_price": ("/api/v1/optimize_price", True),
                 "POST /api/v1/predict_demand": ("/api/v1/predict_demand", True),
                 "POST /api/v1/optimize_portfolio": ("/api/v1/optimize_portfolio", True),
                 "GET /api/v1/models": ("/api/v1/models", False)}
    sel = st.selectbox("Endpoint", list(endpoints))
    samples = {
        "/api/v1/optimize_price": {"model": "pytorch_nn", "room_type": "Deluxe", "booking_channel": "OTA", "segment": "Leisure",
                                   "lead_time_days": 21, "occupancy_pct": 0.82, "is_local_event": 1, "commission": 0.15,
                                   "variable_cost": 35, "price_min": 120, "price_max": 420},
        "/api/v1/predict_demand": {"model": "glm", "room_type": "Standard", "segment": "Corporate", "lead_time_days": 1,
                                   "prices": [120, 160, 200, 240]},
        "/api/v1/optimize_portfolio": {"model": "pytorch_nn", "capacity": 40, "occupancy_pct": 0.85, "segment": "Leisure"},
        "/api/v1/models": {}}
    path, is_post = endpoints[sel]
    txt = st.text_area("Request body (JSON)", json.dumps(samples[path], indent=2), height=240, key=f"body_{path}")
    if st.button("Send request", type="primary"):
        try:
            payload = json.loads(txt) if is_post else None
        except json.JSONDecodeError as exc:
            st.error(f"Invalid JSON: {exc}")
            st.stop()
        j, status, mode, ms = call(path, payload)
        st.write(f"**HTTP {status}** via `{mode}` in {ms:.1f} ms" + (f" (server inference {j.get('inference_ms')} ms)" if isinstance(j, dict) and 'inference_ms' in j else ""))
        trimmed = {k: (f"<array len {len(v)}>" if isinstance(v, list) and len(v) > 12 else v) for k, v in j.items()} if isinstance(j, dict) else j
        st.json(trimmed)

# ================================================================== TAB 6
with tabs[5]:
    from ui.flow_tab import render as render_flow
    render_flow(call, CFG)
