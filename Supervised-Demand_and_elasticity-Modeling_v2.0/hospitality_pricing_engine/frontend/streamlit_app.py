"""Streamlit workbench. Talks to the Flask API, or runs it in-process when the server is not up."""
from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src import load_config, output_dir  # noqa: E402
from src.evaluation.flows import STAGES, run_flows  # noqa: E402
from src.utils.device import get_device_info  # noqa: E402

st.set_page_config(page_title="Hotel Pricing Engine", layout="wide")
CFG = load_config()
OUT = output_dir(CFG)
API_URL = os.environ.get("PRICING_API_URL", f"http://{CFG['api']['host']}:{CFG['api']['port']}")


@st.cache_resource
def in_process_client():
    from api.app import create_app

    return create_app(CFG, OUT).test_client()


@st.cache_data(ttl=15)
def api_mode() -> str:
    try:
        return "http" if requests.get(f"{API_URL}/health", timeout=1).ok else "in-process"
    except requests.RequestException:
        return "in-process"


def call(path: str, payload: dict | None = None) -> tuple[int, dict]:
    if api_mode() == "http":
        response = requests.request("POST" if payload else "GET", f"{API_URL}{path}", json=payload, timeout=60)
        return response.status_code, response.json()
    client = in_process_client()
    response = client.post(path, json=payload) if payload else client.get(path)
    return response.status_code, response.get_json()


def report(name: str) -> dict | None:
    path = OUT / "evaluations" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def show_plot(name: str) -> None:
    path = OUT / "plots" / name
    if path.exists():
        st.image(str(path), width="stretch")


def show_error(body: dict) -> None:
    error = body.get("error", {})
    st.error(f"{error.get('message', body)} {'; '.join(error.get('details', []))}")


def context_inputs(prefix: str, with_segment: bool = True) -> dict:
    c1, c2, c3, c4 = st.columns(4)
    prop = c1.selectbox("Property", list(CFG["properties"]), format_func=lambda p: f"{p} {CFG['properties'][p]['name']}", key=f"{prefix}_prop")
    stay = c2.date_input("Stay date", date(2025, 11, 14), key=f"{prefix}_date")
    lead = c3.slider("Lead time (days)", 0, 180, 21, key=f"{prefix}_lead")
    event = c4.slider("Local event intensity", 0.0, 1.0, 0.0, 0.1, key=f"{prefix}_event")
    context = {"property_id": prop, "stay_date": stay.isoformat(), "lead_time": lead, "event_intensity": event}
    if with_segment:
        d1, d2 = st.columns(2)
        context["room_type"] = d1.selectbox("Room type", list(CFG["room_types"]), key=f"{prefix}_room")
        context["channel"] = d2.selectbox("Channel", list(CFG["channels"]), key=f"{prefix}_channel")
    return context


def list_rate(prop: str, room: str) -> float:
    return float(CFG["properties"][prop]["base_rate"] * CFG["room_types"][room]["rate_mult"])


def artifact_stamp() -> float:
    return (OUT / "evaluations" / "e2e_eval_report.json").stat().st_mtime


@st.cache_data(show_spinner="Running the worked examples...")
def flow_results(stamp: float) -> dict:
    from api.app import PricingService

    return run_flows(PricingService(CFG, OUT), CFG, OUT)


def fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.2f}" if isinstance(value, float) else str(value)


def side_by_side(columns: dict) -> pd.DataFrame:
    """Format before building the frame, so pandas does not turn counts into floats."""
    return pd.DataFrame({name: {k: fmt(v) for k, v in values.items()} for name, values in columns.items()})


def overall_cards(metrics: dict) -> None:
    items = list(metrics.items())
    for start in range(0, len(items), 5):
        for column, (name, value) in zip(st.columns(5), items[start:start + 5]):
            column.metric(name, fmt(value))


st.title("Hospitality Dynamic Pricing Engine")
stage1 = report("stage1_eval_report.json")
if stage1 is None:
    st.warning("No artifacts found. Run `python run_pipeline.py` first, then reload.")
    st.stop()
device = get_device_info(CFG)
st.caption(f"Champion: **{stage1['champion']}** · API: {api_mode()} · Synthetic data: results are simulator results, not real hotel performance.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["1 · Pipeline & Stage 1", "2 · Elasticity & Causal Audit", "3 · Price Optimization Studio",
     "4 · Portfolio Optimizer", "5 · Evaluation Scorecard", "6 · End-to-End Flow"]
)

with tab1:
    run = report("run_summary.json") or {}
    a, b, c, d = st.columns(4)
    a.metric("Compute", device.torch_device.upper())
    b.metric("GPU", device.gpu_name or "none", f"{device.vram_gb} GB" if device.vram_gb else None, delta_color="off")
    c.metric("Training rows (all splits)", f"{run.get('rows', 0):,}")
    d.metric("Pipeline runtime", f"{run.get('seconds', 0)} s")
    st.write("Model training devices:", run.get("model_devices", {}))
    st.subheader("Model comparison (test set)")
    st.dataframe(pd.read_csv(OUT / "evaluations" / "stage1_model_comparison.csv").round(4), width="stretch", hide_index=True)
    st.subheader("Monotonicity audit")
    st.dataframe(
        pd.DataFrame([{"model": n, "constrained": m["monotone_constrained"], **m["monotonicity_test"]} for n, m in stage1["models"].items()]),
        width="stretch", hide_index=True,
    )
    model_name = st.selectbox("Slice metrics for", list(stage1["models"]), index=list(stage1["models"]).index(stage1["champion"]))
    rows = [{"dimension": dim, "slice": s, **v} for dim, groups in stage1["models"][model_name]["slices"].items() for s, v in groups.items()]
    st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)
    show_plot("02_training_loss_curves.png")
    left, right = st.columns(2)
    with left:
        show_plot("03_calibration_deciles.png")
    with right:
        show_plot("05_shap_xgboost.png")
        show_plot("05_shap_lightgbm.png")
    show_plot("04_demand_curves_monotonicity.png")

with tab2:
    elasticity = report("elasticity_eval_report.json")
    st.subheader("Estimators against ground truth (test set)")
    methods = pd.DataFrame(elasticity["methods"]).T.reset_index(names="method")
    st.dataframe(methods.round(3), width="stretch", hide_index=True)
    st.info(elasticity["caveat"])
    segments = pd.DataFrame(elasticity["segments"])
    source = st.radio("Heatmap source", ["causal_dml", "stage1_simulated", "true", "naive_ols"], horizontal=True)
    order = ["0-7d", "8-30d", "31-90d", "91d+"]
    table = segments.pivot(index="channel", columns="lead_bucket", values=source).reindex(columns=order)
    st.plotly_chart(px.imshow(table, text_auto=".2f", color_continuous_scale="Viridis_r", title=f"Elasticity: {source}"), width="stretch")
    melted = segments.melt(id_vars=["channel", "lead_bucket"], value_vars=["true", "naive_ols", "stage1_simulated", "causal_dml"],
                           var_name="estimator", value_name="elasticity")
    st.plotly_chart(px.bar(melted, x="lead_bucket", y="elasticity", color="estimator", facet_col="channel", barmode="group",
                           category_orders={"lead_bucket": order}), width="stretch")
    st.dataframe(segments.round(3), width="stretch", hide_index=True)

    st.subheader("Live demand curve and elasticity")
    context = context_inputs("el")
    context["competitor_adr"] = st.number_input("Competitor ADR", 10.0, 10000.0, list_rate(context["property_id"], context["room_type"]), key="el_comp")
    prices = np.linspace(0.7, 1.35, 60) * context["competitor_adr"]
    status, curve = call("/api/v1/predict-demand", {"context": context, "prices": prices.round(2).tolist()})
    status2, el = call("/api/v1/elasticity", {"context": context})
    if status == 200 and status2 == 200:
        m1, m2 = st.columns(2)
        m1.metric("Stage 1 point elasticity", f"{el['point_elasticity']:.2f}")
        m2.metric("Causal DML elasticity", f"{el['causal_dml_elasticity']:.2f}" if el["causal_dml_elasticity"] is not None else "n/a")
        frame = pd.DataFrame(curve["predictions"])
        st.plotly_chart(px.line(frame, x="price", y="expected_demand", title="Demand curve"), width="stretch")
        st.dataframe(pd.DataFrame(el["arc"]), width="stretch", hide_index=True)
    else:
        show_error(curve if status != 200 else el)

with tab3:
    context = context_inputs("opt")
    channel, room, prop = context["channel"], context["room_type"], context["property_id"]
    base = list_rate(prop, room)
    suffix = f"{prop}_{room}_{channel}"          # new defaults whenever the segment changes
    c1, c2, c3 = st.columns(3)
    objective = c1.selectbox("Objective", ["profit", "revpar", "net_revpar"])
    context["competitor_adr"] = c2.slider("Competitor ADR", base * 0.5, base * 2.0, base, 1.0, key=f"comp_{suffix}")
    context["current_price"] = c3.slider("Current price p0", base * 0.5, base * 2.0, base, 1.0, key=f"p0_{suffix}")
    c4, c5, c6 = st.columns(3)
    context["commission_rate"] = c4.slider("Channel commission", 0.0, 0.35, float(CFG["channels"][channel]["commission"]), 0.01, key=f"comm_{suffix}")
    cost = CFG["room_types"][room]["marginal_cost"] * CFG["properties"][prop]["cost_factor"]
    context["marginal_cost"] = c5.slider("Servicing cost per room night", 0.0, 250.0, float(cost), 1.0, key=f"cost_{suffix}")
    context["remaining_inventory"] = c6.slider("Remaining inventory", 0, CFG["room_types"][room]["capacity"], CFG["room_types"][room]["capacity"] // 2, key=f"inv_{suffix}")
    with st.expander("Guardrails"):
        g1, g2, g3 = st.columns(3)
        step = g1.slider("Max step change", 0.05, 0.60, float(CFG["optimizer"]["max_step_change"]), 0.05)
        band = g2.slider("Competitor index band", 0.4, 2.0, tuple(float(v) for v in CFG["optimizer"]["comp_band"]), 0.05)
        margin = g3.slider("Min margin over cost", 0.0, 0.5, float(CFG["optimizer"]["min_margin_over_cost"]), 0.01)
        if st.checkbox("Apply parity reference rate"):
            context["parity_reference_price"] = st.number_input("Parity reference price", 1.0, 20000.0, float(base))
    payload = {"context": context, "objective": objective, "curve_points": 120,
               "guardrails": {"max_step_change": step, "comp_band": list(band), "min_margin_over_cost": margin}}
    status, result = call("/api/v1/optimize-price", payload)
    if status != 200:
        show_error(result)
    else:
        best, now = result["optimal"], result["current"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Optimal price p*", f"${best['price']:.2f}", f"{result['price_change_pct']:+.1f}%", delta_color="off")
        m2.metric("Rooms sold", f"{best['expected_rooms_sold']:.1f}", f"{best['expected_rooms_sold'] - now['expected_rooms_sold']:+.1f}")
        m3.metric("Profit", f"${best['profit']:,.0f}", f"{best['profit'] - now['profit']:+,.0f}")
        m4.metric("Net RevPAR", f"${best['net_revpar']:.2f}", f"{best['net_revpar'] - now['net_revpar']:+.2f}")
        curve = result["curve"]
        figure = make_subplots(specs=[[{"secondary_y": True}]])
        figure.add_trace(go.Scatter(x=curve["price"], y=curve["demand"], name="demand"), secondary_y=False)
        figure.add_trace(go.Scatter(x=curve["price"], y=curve["profit"], name="profit"), secondary_y=True)
        figure.add_vrect(x0=result["bounds"]["lo"], x1=result["bounds"]["hi"], fillcolor="green", opacity=0.08, line_width=0, annotation_text="feasible")
        figure.add_vline(x=now["price"], line_dash="dot", annotation_text="p0")
        figure.add_vline(x=best["price"], line_color="green", annotation_text="p*", annotation_position="bottom right")
        figure.update_xaxes(title="price")
        figure.update_yaxes(title="demand", secondary_y=False)
        figure.update_yaxes(title="profit", secondary_y=True)
        st.plotly_chart(figure, width="stretch")
        st.write(f"Active guardrails: **{', '.join(result['active_guardrails']) or 'none'}** · "
                 f"relaxed: **{', '.join(result['bounds']['relaxed']) or 'none'}** · feasible range "
                 f"${result['bounds']['lo']:.2f} to ${result['bounds']['hi']:.2f}")

with tab4:
    context = context_inputs("pf", with_segment=False)
    objective = st.selectbox("Objective", ["profit", "revpar", "net_revpar"], key="pf_obj")
    rooms = st.multiselect("Room types", list(CFG["room_types"]), default=list(CFG["room_types"]))
    channels = st.multiselect("Channels", list(CFG["channels"]), default=list(CFG["channels"]))
    index = st.slider("Market competitor index (x list rate)", 0.7, 1.4, 1.0, 0.05)
    inventory = st.slider("Total shared inventory (rooms)", 5, 300, 110)
    contexts = []
    for room in rooms:
        for channel in channels:
            comp = round(list_rate(context["property_id"], room) * index, 2)
            contexts.append({**context, "room_type": room, "channel": channel, "competitor_adr": comp,
                             "current_price": round(comp * float(np.exp(CFG["channels"][channel]["price_offset"])), 2)})
    if not contexts:
        st.info("Select at least one room type and channel.")
    else:
        status, result = call("/api/v1/optimize-portfolio", {"contexts": contexts, "total_inventory": inventory, "objective": objective})
        if status != 200:
            show_error(result)
        else:
            if not result["feasible"]:
                st.warning("Demand exceeds inventory even at the highest permitted prices. Prices are at their ceilings and sales are rationed.")
            m1, m2, m3, m4 = st.columns(4)
            shadow = result["shadow_price_per_room"]
            m1.metric("Shadow price per room", "n/a" if shadow is None else f"${shadow:.2f}")
            m2.metric("Expected demand / inventory", f"{result['total_expected_demand']:.1f} / {inventory}")
            m3.metric("Profit", f"${result['totals']['profit']:,.0f}")
            m4.metric("Inventory binding", "yes" if result["inventory_binding"] else "no")
            sheet = pd.DataFrame(result["allocations"])
            sheet["relaxed_guardrails"] = sheet["relaxed_guardrails"].map(", ".join)
            st.dataframe(sheet.round(2), width="stretch", hide_index=True)
            st.plotly_chart(px.bar(sheet, x="room_type", y="optimal_price", color="channel", barmode="group"), width="stretch")
            if result["relaxed_constraints"]:
                st.warning("; ".join(result["relaxed_constraints"]))
            st.download_button("Download rate sheet (CSV)", sheet.to_csv(index=False),
                               f"rate_sheet_{context['property_id']}_{context['stay_date']}.csv", "text/csv")

with tab5:
    elasticity, stage2, e2e = (report(f"{n}_eval_report.json") for n in ("elasticity", "stage2", "e2e"))
    champion = stage1["models"][stage1["champion"]]
    lift = e2e["policies"]["profit"]["lift_vs_historical"]
    st.subheader("Executive scorecard")
    r1 = st.columns(4)
    r1[0].metric("Stage 1 test WQL", f"{champion['test']['wql']:.4f}")
    r1[1].metric("Monotonicity violations", f"{champion['monotonicity_test']['violation_rate_pct']:.2f}%")
    r1[2].metric("DML elasticity MAE", f"{elasticity['methods']['causal_dml']['mae']:.3f}",
                 f"naive {elasticity['methods']['naive_ols_segment']['mae']:.3f}", delta_color="off")
    r1[3].metric("Solver p95 latency", f"{stage2['single_context']['latency_ms']['p95']:.1f} ms")
    r2 = st.columns(4)
    r2[0].metric("Profit lift (oracle)", f"{lift['contribution_profit_lift_pct']:+.2f}%")
    r2[1].metric("Gross RevPAR lift", f"{lift['gross_revpar_lift_pct']:+.2f}%")
    r2[2].metric("Net RevPAR lift", f"{lift['net_revpar_lift_pct']:+.2f}%")
    r2[3].metric("Profit regret vs oracle", f"{e2e['policies']['profit']['regret']['pct_of_oracle']:.2f}%")
    rule_only = e2e["lift_excluding_price_tests"]
    st.caption(f"Against rule-priced rows only (randomised price tests removed): profit "
               f"{rule_only['contribution_profit_lift_pct']:+.2f}%, gross RevPAR {rule_only['gross_revpar_lift_pct']:+.2f}%.")
    st.subheader("End-to-end lift by optimisation objective")
    st.dataframe(pd.DataFrame({o: p["lift_vs_historical"] for o, p in e2e["policies"].items()}).T.round(2), width="stretch")
    st.subheader("Policy regret by Stage 1 model")
    st.dataframe(pd.DataFrame(e2e["regret_by_model"]).T.round(2), width="stretch")
    off = e2e["off_policy_profit"]
    st.write(f"Off-policy profit lift: IPS {off['ips_lift_pct']:+.2f}%, doubly robust {off['dr_lift_pct']:+.2f}% "
             f"(effective sample size {off['effective_sample_size']:.0f} of {off['n']:,}).")
    show_plot("09_e2e_lift_and_regret.png")
    show_plot("08_stage2_guardrails.png")
    st.subheader("Live API diagnostics")
    status, health = call("/health")
    st.write(f"Health: **{health.get('status')}** ({status}) · mode: {api_mode()}")
    status, live = call("/api/v1/metrics")
    if status == 200 and live["api_latency"]:
        st.dataframe(pd.DataFrame(live["api_latency"]).T.round(2), width="stretch")

with tab6:
    flows = flow_results(artifact_stamp())
    st.caption("Each example is traced through six stages. 'True' values come from the simulator's known demand curve. "
               "The examples are hand-picked to show behaviour; use the test-set metrics for how well the system performs.")
    st.markdown(" → ".join(f"**{s}**" for s in STAGES))
    titles = {f["title"]: f for f in flows["flows"]}
    choice = st.radio("Flow", [*titles, "Overall metrics"], horizontal=True)
    if choice == "Overall metrics":
        st.subheader("All worked examples")
        overall_cards(flows["overall_examples"])
        st.table(side_by_side({f["title"]: f["overall"] for f in flows["flows"]}))
        st.subheader("Full test set, by stage")
        st.table(pd.DataFrame([{"stage": stage, "metric": k, "value": fmt(v)}
                               for stage, values in flows["overall_pipeline"].items() for k, v in values.items()]).set_index("stage"))
    else:
        flow = titles[choice]
        columns = st.columns(len(flow["examples"]))
        for i, (column, example) in enumerate(zip(columns, flow["examples"]), 1):
            with column:
                st.markdown(f"#### Example {i}: {example['name']}")
                st.write(example["story"].replace("$", "\$"))
                chart = example["chart"]
                figure = go.Figure()
                if flow["kind"] == "single":
                    figure.add_trace(go.Scatter(x=chart["price"], y=chart["predicted"], name="predicted demand"))
                    figure.add_trace(go.Scatter(x=chart["price"], y=chart["true"], name="true demand", line_dash="dash"))
                    figure.add_vline(x=chart["current"], line_dash="dot", annotation_text="current")
                    figure.add_vline(x=chart["recommended"], line_color="green", annotation_text="recommended",
                                     annotation_position="bottom right")
                    figure.update_xaxes(title="price")
                else:
                    figure.add_trace(go.Bar(x=chart["rate"], y=chart["current"], name="current price"))
                    figure.add_trace(go.Bar(x=chart["rate"], y=chart["recommended"], name="recommended price"))
                figure.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12))
                st.plotly_chart(figure, width="stretch", key=f"flow_{flow['id']}_{i}")
        for stage in STAGES:
            st.markdown(f"##### {stage}")
            st.table(side_by_side({f"Example {i}": e["stages"][stage] for i, e in enumerate(flow["examples"], 1)}))
        st.subheader("Flow metrics (both examples)")
        overall_cards(flow["overall"])
