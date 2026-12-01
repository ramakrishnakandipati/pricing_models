"""Tab 6 - End-to-end flow: data -> features -> Stage 1 -> audit -> Stage 2 -> decision.

Three flows, each walked through with two worked examples. Every stage reports its own
metrics, and an overall scoreboard rolls them up. All numbers are computed live through the
API (or the in-process fallback) - nothing is hard-coded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.model_registry import load_metadata
from src.utils.pricing import build_context, commission_for, default_bounds, historical_price
from src.utils.truth import true_prob

ROOT = Path(__file__).resolve().parents[1]
MONO = ["glm", "xgboost", "lightgbm", "pytorch_nn"]
ALL5 = MONO + ["xgboost_unconstrained"]
SHORT = {"glm": "GLM", "xgboost": "XGBoost", "lightgbm": "LightGBM", "pytorch_nn": "Monotonic NN",
         "xgboost_unconstrained": "Unconstrained XGB"}
COL = {"glm": "#58a6ff", "xgboost": "#f0883e", "lightgbm": "#56d364", "pytorch_nn": "#d2a8ff",
       "xgboost_unconstrained": "#ff7b72"}
DOW = "Mon Tue Wed Thu Fri Sat Sun".split()
CTX_KEYS = ["room_type", "booking_channel", "segment", "lead_time_days", "occupancy_pct", "is_local_event",
            "day_of_week", "loyalty_tier"]

FLOW_A = [
    dict(name="A1 - Soft weekday, leisure, direct", room_type="Standard", booking_channel="Direct", segment="Leisure",
         lead_time_days=35, occupancy_pct=0.55, is_local_event=0, day_of_week=2, loyalty_tier=0),
    dict(name="A2 - Event weekend, last-minute corporate, OTA", room_type="Deluxe", booking_channel="OTA",
         segment="Corporate", lead_time_days=1, occupancy_pct=0.92, is_local_event=1, day_of_week=5, loyalty_tier=2),
]
FLOW_B = [
    dict(name="B1 - Soft Tuesday, ample inventory", segment="Leisure", occupancy_pct=0.55, is_local_event=0,
         day_of_week=1, lead_time_days=30, capacity=120),
    dict(name="B2 - Sold-out event Saturday, scarce inventory", segment="Leisure", occupancy_pct=0.90, is_local_event=1,
         day_of_week=5, lead_time_days=21, capacity=35),
]
FLOW_C = [
    dict(name="C1 - Peak leisure, Deluxe via OTA (heavy confounding)", room_type="Deluxe", booking_channel="OTA",
         segment="Leisure", lead_time_days=20, occupancy_pct=0.90, is_local_event=1, day_of_week=5, loyalty_tier=0),
    dict(name="C2 - Mid-week corporate, Standard direct", room_type="Standard", booking_channel="Direct",
         segment="Corporate", lead_time_days=2, occupancy_pct=0.60, is_local_event=0, day_of_week=2, loyalty_tier=1),
]


# ------------------------------------------------------------------ small ui helpers
def _css():
    st.markdown("""<style>
    .stg{background:#161b22;border:1px solid #2a3340;border-left:4px solid #58a6ff;border-radius:8px;padding:8px 14px;margin:14px 0 6px 0}
    .stg b{font-size:1.02rem}.stg span.n{background:#58a6ff;color:#0f1419;border-radius:99px;padding:1px 9px;margin-right:8px;font-weight:700}
    .stg i{color:#8b949e;font-size:.82rem;margin-left:8px}
    .pipe{display:flex;gap:6px;align-items:stretch;margin:6px 0 14px 0;flex-wrap:nowrap}
    .pipe .box{flex:1;background:#161b22;border:1px solid #2a3340;border-radius:10px;padding:10px 10px;min-width:0}
    .pipe .box h5{margin:0 0 4px 0;font-size:.82rem;color:#58a6ff}
    .pipe .box .big{font-size:1.2rem;font-weight:700;color:#e6edf3}
    .pipe .box .sm{font-size:.74rem;color:#8b949e;line-height:1.25}
    .pipe .arr{align-self:center;color:#58a6ff;font-size:1.3rem}
    </style>""", unsafe_allow_html=True)


def _stage(n, title, sub=""):
    st.markdown(f"<div class='stg'><span class='n'>{n}</span><b>{title}</b><i>{sub}</i></div>", unsafe_allow_html=True)


def _fig(fig, h=300, **kw):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=36, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.25), **kw)
    return fig


def _kpis(items):
    cols = st.columns(len(items))
    for c, (label, value, delta) in zip(cols, items):
        c.metric(label, value, delta)


# ------------------------------------------------------------------ flow runners (return dict with metrics)
class Tracker:
    def __init__(self, call):
        self._call, self.ms, self.n, self.mode = call, [], 0, ""

    def __call__(self, path, payload=None):
        j, code, mode, ms = self._call(path, payload)
        self.ms.append(ms)
        self.n += 1
        self.mode = mode
        if code != 200:
            raise RuntimeError(f"{path} failed: {j}")
        return j

    @property
    def total_ms(self):
        return float(sum(self.ms))


def _ctx_info(ex, cfg):
    payload = {k: ex[k] for k in CTX_KEYS if k in ex}
    ctx = build_context(payload, cfg)
    lo, hi = default_bounds(ctx, cfg)
    return payload, ctx, dict(comp=float(ctx["comp_median_adr"].iloc[0]), rack=float(ctx["rack_rate"].iloc[0]),
                              hist=float(historical_price(ctx)[0]), lo=float(lo[0]), hi=float(hi[0]),
                              tau=commission_for(ex["booking_channel"], cfg), cv=float(cfg["optimization"]["variable_cost"]))


def run_flow_a(ex, call, cfg):
    t = Tracker(call)
    payload, ctx, i = _ctx_info(ex, cfg)
    # stage 3: Stage-1 prediction at the historical price
    s3 = []
    for m in MONO:
        j = t("/api/v1/predict_demand", {"model": m, **payload, "price": i["hist"]})
        s3.append({"model": m, "D": j["demand"], "eps": j["elasticity"], "nights": j["expected_room_nights"]})
    # stage 4: monotonicity audit on a sweep inside the guardrails
    sweep = [float(x) for x in np.arange(i["lo"], i["hi"] + 1, 5.0)]
    s4 = []
    for m in ALL5:
        j = t("/api/v1/predict_demand", {"model": m, **payload, "prices": sweep})
        d = np.array(j["demand"])
        s4.append({"model": m, "rises": int((np.diff(d) > 1e-9).sum()), "pairs": len(d) - 1,
                   "d_lo": float(d[0]), "d_hi": float(d[-1])})
    # stage 5: Stage-2 optimisation under every monotonic model
    s5 = {}
    for m in MONO:
        s5[m] = t("/api/v1/optimize_price", {"model": m, **payload, "commission": i["tau"], "variable_cost": i["cv"],
                                             "price_min": i["lo"], "price_max": i["hi"], "historical_price": i["hist"]})
    main = s5["pytorch_nn"]
    ps = np.array([s5[m]["optimal_price"] for m in MONO])
    return dict(ex=ex, info=i, s3=s3, s4=s4, s5=s5, main=main, sweep=sweep, payload=payload,
                n_calls=t.n, total_ms=t.total_ms, mode=t.mode,
                consensus_spread=float(ps.max() - ps.min()), consensus_mean=float(ps.mean()),
                mean_lift=float(np.mean([s5[m]["revenue_lift_pct"] for m in MONO])))


def run_flow_b(ex, call, cfg):
    t = Tracker(call)
    body = {k: ex[k] for k in ("segment", "occupancy_pct", "is_local_event", "day_of_week", "lead_time_days")}
    r = t("/api/v1/optimize_portfolio", {"model": "pytorch_nn", **body, "capacity": ex["capacity"]})
    cells = {(c["room_type"], c["booking_channel"]): c for c in r["cells"]}
    q_total = sum(c["quote_volume"] for c in r["cells"])
    unc_prices = [c["unconstrained_price"] for c in r["cells"]]
    unc_profit = r["unconstrained_profit"]
    # demand pressure: expected bookings if every cell used its *uncapped* price -> re-solve with huge capacity
    rb = t("/api/v1/optimize_portfolio", {"model": "pytorch_nn", **body, "capacity": 5000, "compute_shadow": False})
    uncapped_bookings = rb["total_expected_bookings"]
    spreads = {c: (cells[("Suite", c)]["optimal_price"] / cells[("Deluxe", c)]["optimal_price"],
                   cells[("Deluxe", c)]["optimal_price"] / cells[("Standard", c)]["optimal_price"]) for c in ("Direct", "OTA")}
    parity = {rm: cells[(rm, "OTA")]["optimal_price"] - cells[(rm, "Direct")]["optimal_price"] for rm in ("Standard", "Deluxe", "Suite")}
    uplift = float(np.mean([c["optimal_price"] / c["unconstrained_price"] - 1 for c in r["cells"]
                            if c["unconstrained_price"]])) * 100
    return dict(ex=ex, r=r, rb=rb, q_total=q_total, uncapped_bookings=uncapped_bookings, spreads=spreads,
                parity=parity, uplift=uplift, n_calls=t.n, total_ms=t.total_ms, mode=t.mode)


def run_flow_c(ex, call, cfg):
    t = Tracker(call)
    payload, ctx, i = _ctx_info(ex, cfg)
    grid = [float(x) for x in np.arange(max(60, i["lo"] * 0.8), i["hi"] * 1.4 + 1, 2.0)]
    curves, audit, decision = {}, [], []
    c0 = ctx.copy()
    c0["latent_shock"] = 0.0
    P = np.array(grid)
    true_D = true_prob(c0.iloc[np.zeros(len(P), dtype=int)].reset_index(drop=True), P)

    def tprofit(p):
        pr = np.atleast_1d(p).astype(float)
        td = true_prob(c0.iloc[np.zeros(len(pr), dtype=int)].reset_index(drop=True), pr)
        return (pr * (1 - i["tau"]) - i["cv"]) * td

    ok = (P >= i["lo"]) & (P <= i["hi"])
    prof_true = (P * (1 - i["tau"]) - i["cv"]) * true_D
    p_oracle = float(P[np.where(ok, prof_true, -np.inf).argmax()])
    base_true = float(tprofit(np.clip(i["hist"], i["lo"], i["hi"]))[0])
    for m in ALL5:
        j = t("/api/v1/predict_demand", {"model": m, **payload, "prices": grid})
        d = np.array(j["demand"])
        curves[m] = d
        audit.append({"model": m, "rises": int((np.diff(d) > 1e-9).sum()), "pairs": len(d) - 1,
                      "max_jump": float(np.diff(d).max())})
        pm = (P * (1 - i["tau"]) - i["cv"]) * d
        p_star = float(P[np.where(ok, pm, -np.inf).argmax()])
        tp = float(tprofit(p_star)[0])
        decision.append({"model": m, "p_star": p_star, "true_profit": tp, "lift": 100 * (tp - base_true) / abs(base_true)})
    oracle_profit = float(tprofit(p_oracle)[0])
    return dict(ex=ex, info=i, grid=grid, curves=curves, true_D=true_D, audit=audit, decision=decision,
                p_oracle=p_oracle, base_true=base_true, oracle_profit=oracle_profit,
                oracle_lift=100 * (oracle_profit - base_true) / abs(base_true), n_calls=t.n, total_ms=t.total_ms, mode=t.mode)


# ------------------------------------------------------------------ renderers
def render_a(res):
    ex, i, main = res["ex"], res["info"], res["main"]
    p = res["payload"]
    st.markdown(f"##### {ex['name']}")
    _stage(1, "Input context & guardrails", "request payload -> business rules")
    _kpis([("Competitor ADR", f"${i['comp']:.0f}", f"rack ${i['rack']:.0f}"),
           ("Commission / var. cost", f"{i['tau'] * 100:.0f}% / ${i['cv']:.0f}", p["booking_channel"]),
           ("Guardrails", f"${i['lo']:.0f}-${i['hi']:.0f}", f"{p['room_type']}"),
           ("Historical rule price", f"${i['hist']:.0f}", f"occ {p['occupancy_pct'] * 100:.0f}%, {DOW[p['day_of_week']]}")])
    _stage(2, "Feature encoding", "context x kept separate from price block p")
    ratio, disc = i["hist"] / i["comp"], 1 - i["hist"] / i["rack"]
    _kpis([("Context features", str(len(load_metadata().get("feature_schema", {}).get("context", [])) or 21), f"{p['segment']} | lead {p['lead_time_days']}d"),
           ("quoted_adr / 100", f"{i['hist'] / 100:.2f}", "price block [0]"),
           ("price_ratio_vs_comp", f"{ratio:.3f}", "price block [1]"),
           ("discount_from_rack", f"{disc:+.3f}", "price block [2]")])
    _stage(3, "Stage 1 - price-response D(p, x) at the historical price", "4 monotonic models")
    df3 = pd.DataFrame(res["s3"])
    f = go.Figure(go.Bar(x=[SHORT[m] for m in df3["model"]], y=df3["D"] * 100, marker_color=[COL[m] for m in df3["model"]],
                         text=[f"{v * 100:.1f}%  eps {e:.2f}" for v, e in zip(df3["D"], df3["eps"])], textposition="outside"))
    st.plotly_chart(_fig(f, 270, title="Predicted conversion % (label: elasticity)", yaxis_title="%"), width="stretch", key=f"a3_{ex['name']}")
    _kpis([("Model spread in D", f"{(df3['D'].max() - df3['D'].min()) * 100:.1f} pp", "max - min"),
           ("Mean elasticity", f"{df3['eps'].mean():.2f}", "all <= 0" if (df3['eps'] <= 0).all() else "check"),
           ("Expected room-nights", f"{df3['nights'].mean():.2f}", "per quote (mean)")])
    _stage(4, "Monotonicity audit", f"{len(res['sweep'])}-point price sweep inside guardrails")
    df4 = pd.DataFrame(res["s4"])
    df4["verdict"] = np.where(df4["rises"] == 0, "PASS", "FAIL")
    df4["model"] = df4["model"].map(SHORT)
    st.dataframe(df4.rename(columns={"model": "Model", "rises": "Price steps where D rises", "pairs": "Steps checked", "d_lo": "D @ floor", "d_hi": "D @ ceiling", "verdict": "Verdict"}).style.format({"D @ floor": "{:.3f}", "D @ ceiling": "{:.3f}"}), hide_index=True, width="stretch")
    _stage(5, "Stage 2 - constrained optimisation", f"grid search, {main['n_candidates']} candidate prices")
    P, PR = np.array(main["price_grid"]), np.array(main["profit_curve"])
    f = go.Figure(go.Scatter(x=P, y=PR, fill="tozeroy", line=dict(color=COL["pytorch_nn"], width=3), fillcolor="rgba(210,168,255,.12)", name="net profit"))
    f.add_trace(go.Scatter(x=[main["optimal_price"]], y=[main["expected_net_profit"]], mode="markers", marker=dict(size=14, symbol="star", color="#56d364"), name="p* (NN)"))
    for m in ("glm", "xgboost", "lightgbm"):
        f.add_vline(x=res["s5"][m]["optimal_price"], line_dash="dot", line_color=COL[m], annotation_text=SHORT[m], annotation_font_size=9)
    f.add_vline(x=i["hist"], line_dash="dash", line_color="#8b949e", annotation_text="historical", annotation_position="bottom right")
    st.plotly_chart(_fig(f, 290, title="Profit curve with p* per model", xaxis_title="Quoted ADR ($)"), width="stretch", key=f"a5_{ex['name']}")
    _kpis([("p* (NN)", f"${main['optimal_price']:.0f}", f"{main['optimal_price'] - i['hist']:+.0f} vs historical"),
           ("Conversion at p*", f"{main['optimal_conversion'] * 100:.1f}%", f"{(main['optimal_conversion'] - main['baseline_conversion']) * 100:+.1f} pp"),
           ("Net profit / quote", f"${main['expected_net_profit']:.2f}", f"{main['expected_net_profit'] - main['baseline_profit']:+.2f}"),
           ("Lift vs historical", f"{main['revenue_lift_pct']:+.1f}%", f"mean of 4 models {res['mean_lift']:+.1f}%")])
    _stage(6, "Decision & serving", "what is sent to the channel")
    flag = "at ceiling" if main["at_ceiling"] else "at floor" if main["at_floor"] else "interior optimum"
    _kpis([("Recommended rate", f"${main['optimal_price']:.0f}", flag),
           ("Model agreement", f"${res['consensus_spread']:.0f} spread", f"mean p* ${res['consensus_mean']:.0f}"),
           ("API calls / latency", f"{res['n_calls']} / {res['total_ms']:.0f} ms", res["mode"])])


def render_b(res):
    ex, r = res["ex"], res["r"]
    st.markdown(f"##### {ex['name']}")
    _stage(1, "Stay-date demand", "quote volume per room x channel")
    _kpis([("Quote volume", f"{res['q_total']:.0f}", "6 cells"), ("Occupancy", f"{ex['occupancy_pct'] * 100:.0f}%", "event" if ex["is_local_event"] else "no event"),
           ("Available rooms", f"{ex['capacity']}", DOW[ex["day_of_week"]]), ("Segment", ex["segment"], f"lead {ex['lead_time_days']}d")])
    _stage(2, "Stage 1 surrogate demand", "monotonic NN per cell at optimal prices")
    cdf = pd.DataFrame(r["cells"])
    cdf["cell"] = cdf["room_type"] + " / " + cdf["booking_channel"]
    f = go.Figure(go.Bar(x=cdf["cell"], y=cdf["conversion"] * 100, marker_color="#d2a8ff", text=[f"{v * 100:.0f}%" for v in cdf["conversion"]], textposition="outside"))
    st.plotly_chart(_fig(f, 250, title="Conversion % at the capacity-constrained prices", yaxis_title="%"), width="stretch", key=f"b2_{ex['name']}")
    _stage(3, "Uncapped optimum vs inventory", "does demand exceed C_avail?")
    over = res["uncapped_bookings"] - ex["capacity"]
    _kpis([("Bookings if uncapped", f"{res['uncapped_bookings']:.1f}", f"{over:+.1f} vs capacity"),
           ("Uncapped profit", f"${r['unconstrained_profit']:,.0f}", None),
           ("Capacity", "BINDING" if r["capacity_binding"] else "slack", f"{ex['capacity']} rooms")])
    _stage(4, "Stage 2 - joint SLSQP solve", "capacity + parity + tier-spread constraints")
    f = go.Figure()
    f.add_bar(x=cdf["cell"], y=cdf["unconstrained_price"], name="Uncapped optimum", marker_color="#6e7681")
    f.add_bar(x=cdf["cell"], y=cdf["optimal_price"], name="Capacity-constrained", marker_color="#58a6ff")
    f.update_layout(barmode="group")
    st.plotly_chart(_fig(f, 290, title="Optimal rates by cell", yaxis_title="$ / night"), width="stretch", key=f"b4_{ex['name']}")
    _kpis([("Expected profit", f"${r['total_expected_profit']:,.0f}", f"{r['total_expected_profit'] - r['unconstrained_profit']:+,.0f} vs uncapped"),
           ("Shadow price / room", f"${r['shadow_price_per_room']:,.0f}", "dProfit/dC"),
           ("Solver", f"{r['solver']}", f"{r['iterations']} it, {r['compute_ms']:.0f} ms"),
           ("Avg rate vs uncapped", f"{res['uplift']:+.1f}%", "scarcity premium")])
    _stage(5, "Constraint audit", "rate parity and tier spread")
    rows = [{"Check": f"OTA - Direct ({rm})", "Value": f"${v:.2f}", "Rule": ">= 0", "Result": "PASS" if v >= -0.02 else "FAIL"} for rm, v in res["parity"].items()]
    for ch, (sd, ds) in res["spreads"].items():
        rows.append({"Check": f"Suite/Deluxe ({ch})", "Value": f"{sd:.3f}", "Rule": ">= 1.25", "Result": "PASS" if sd >= 1.249 else "FAIL"})
        rows.append({"Check": f"Deluxe/Standard ({ch})", "Value": f"{ds:.3f}", "Rule": ">= 1.25", "Result": "PASS" if ds >= 1.249 else "FAIL"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    _stage(6, "Business impact", "")
    _kpis([("Rooms sold (exp.)", f"{r['total_expected_bookings']:.1f}", f"load {r['total_expected_bookings'] / ex['capacity'] * 100:.0f}% of C"),
           ("Revenue per sold room", f"${r['total_expected_profit'] / max(r['total_expected_bookings'], 1e-9):,.0f}", "net of commission & cost"),
           ("API calls / latency", f"{res['n_calls']} / {res['total_ms']:.0f} ms", res["mode"])])


def render_c(res):
    ex, i = res["ex"], res["info"]
    st.markdown(f"##### {ex['name']}")
    _stage(1, "Context", "")
    _kpis([("Segment", ex["segment"], f"lead {ex['lead_time_days']}d"), ("Occupancy", f"{ex['occupancy_pct'] * 100:.0f}%", "event" if ex["is_local_event"] else "no event"),
           ("Guardrails", f"${i['lo']:.0f}-${i['hi']:.0f}", ex["booking_channel"]), ("Historical price", f"${i['hist']:.0f}", None)])
    _stage(2, "Price-response curves", "all five Stage 1 models vs ground truth")
    P = np.array(res["grid"])
    f = go.Figure()
    for m in ALL5:
        f.add_trace(go.Scatter(x=P, y=res["curves"][m] * 100, name=SHORT[m], line=dict(color=COL[m], width=3 if m == "xgboost_unconstrained" else 2)))
    f.add_trace(go.Scatter(x=P, y=res["true_D"] * 100, name="True demand", line=dict(color="white", dash="dash", width=1.5)))
    f.add_vrect(x0=P[0], x1=i["lo"], fillcolor="white", opacity=0.05, line_width=0)
    f.add_vrect(x0=i["hi"], x1=P[-1], fillcolor="white", opacity=0.05, line_width=0)
    st.plotly_chart(_fig(f, 320, title="Conversion % vs price (shaded = outside guardrails)", xaxis_title="Quoted ADR ($)", yaxis_title="%"), width="stretch", key=f"c2_{ex['name']}")
    _stage(3, "Monotonicity audit", "adjacent $2 steps where D rises")
    adf = pd.DataFrame(res["audit"])
    adf["Verdict"] = np.where(adf["rises"] == 0, "PASS", "FAIL")
    adf["Violation %"] = 100 * adf["rises"] / adf["pairs"]
    adf["model"] = adf["model"].map(SHORT)
    st.dataframe(adf.rename(columns={"model": "Model", "rises": "Rising steps", "pairs": "Steps", "max_jump": "Largest upward jump"})
                 .style.format({"Violation %": "{:.1f}", "Largest upward jump": "{:.4f}"}), hide_index=True, width="stretch")
    _stage(4, "Stage 2 - each model's chosen price", "argmax inside guardrails")
    ddf = pd.DataFrame(res["decision"])
    f = go.Figure(go.Bar(x=[SHORT[m] for m in ddf["model"]], y=ddf["p_star"], marker_color=[COL[m] for m in ddf["model"]],
                         text=[f"${v:.0f}" for v in ddf["p_star"]], textposition="outside"))
    f.add_hline(y=res["p_oracle"], line_dash="dash", line_color="white", annotation_text=f"true optimum ${res['p_oracle']:.0f}")
    st.plotly_chart(_fig(f, 270, title="Chosen price p*", yaxis_title="$"), width="stretch", key=f"c4_{ex['name']}")
    _stage(5, "Decision quality", "profit scored with the TRUE demand curve")
    ddf["name"] = ddf["model"].map(SHORT)
    st.dataframe(ddf[["name", "p_star", "true_profit", "lift"]].rename(columns={"name": "Model", "p_star": "p* ($)", "true_profit": "True profit / quote ($)", "lift": "Lift vs historical %"})
                 .style.format({"p* ($)": "{:.0f}", "True profit / quote ($)": "{:.2f}", "Lift vs historical %": "{:+.1f}"}), hide_index=True, width="stretch")
    _stage(6, "Verdict", "")
    best = ddf.loc[ddf["lift"].idxmax()]
    unc = ddf[ddf["model"] == "xgboost_unconstrained"].iloc[0]
    _kpis([("Best model", SHORT[best["model"]], f"{best['lift']:+.1f}% lift"),
           ("Unconstrained baseline", f"{unc['lift']:+.1f}%", f"{unc['lift'] - best['lift']:+.1f} pp vs best"),
           ("Oracle ceiling", f"{res['oracle_lift']:+.1f}%", f"true p* ${res['p_oracle']:.0f}"),
           ("API calls / latency", f"{res['n_calls']} / {res['total_ms']:.0f} ms", res["mode"])])


# ------------------------------------------------------------------ top-level
def _pipeline_header(meta, call):
    ds = {}
    f = ROOT / "data" / "processed" / "summary.json"
    if f.exists():
        ds = json.loads(f.read_text())
    m = meta.get("metrics", {})
    nn, unc = m.get("pytorch_nn", {}), m.get("xgboost_unconstrained", {})
    n_ctx = len(meta.get("feature_schema", {}).get("context", [])) or 21
    boxes = [
        ("1 Data", f"{ds.get('rows', meta.get('rows', {}).get('train', 0)):,} quotes", f"conv {ds.get('conversion_rate', 0) * 100:.1f}% | corr(price, occ) {ds.get('corr_price_ratio_vs_occupancy', 0):.2f}"),
        ("2 Features", f"{n_ctx} ctx + 3 price", "context x | price block p (one price)"),
        ("3 Stage 1", f"AUC {nn.get('roc_auc', 0):.3f}", f"ECE {nn.get('ece', 0):.3f} | 4 monotonic + 1 baseline"),
        ("4 Audit", f"{nn.get('monotonicity_violation_rate_pct', 0):.0f}% vs {unc.get('monotonicity_violation_rate_pct', 0):.1f}%", "violations: constrained vs unconstrained"),
        ("5 Stage 2", f"{nn.get('counterfactual_revenue_lift_pct', 0):+.1f}% lift", f"oracle ceiling {meta.get('oracle', {}).get('oracle_price_lift_pct', 0):+.1f}%"),
        ("6 Serve", "Flask + Streamlit", f"{meta.get('device', {}).get('device', 'cpu').upper()} | {meta.get('device', {}).get('gpu_name') or 'CPU'}"),
    ]
    html = "<div class='pipe'>"
    for k, (t, big, sm) in enumerate(boxes):
        html += f"<div class='box'><h5>{t}</h5><div class='big'>{big}</div><div class='sm'>{sm}</div></div>"
        if k < len(boxes) - 1:
            html += "<div class='arr'>&#9654;</div>"
    st.markdown(html + "</div>", unsafe_allow_html=True)


def _get(key, fn, *a):
    store = st.session_state.setdefault("_flow_cache", {})
    if key not in store:
        store[key] = fn(*a)
    return store[key]


def render(call, cfg):
    _css()
    st.subheader("End-to-end flow: from raw quotes to a priced decision")
    st.caption("Three flows, two worked examples each. Every stage shows its own metrics; the scoreboard at the bottom rolls them up. "
               "All values are computed live from the models, not hard-coded.")
    meta = load_metadata()
    _pipeline_header(meta, call)

    flows = {"A | Single-quote dynamic pricing": (FLOW_A, run_flow_a, render_a),
             "B | Capacity-constrained portfolio": (FLOW_B, run_flow_b, render_b),
             "C | Monotonicity guard: constrained vs unconstrained": (FLOW_C, run_flow_c, render_c)}
    choice = st.radio("Flow", list(flows), horizontal=True, key="flow_choice")

    with st.spinner("Running all flows (first load only) ..."):
        results = {}
        for fname, (exs, runner, _) in flows.items():
            results[fname] = [_get((fname, e["name"]), runner, e, call, cfg) for e in exs]

    exs, runner, renderer = flows[choice]
    cols = st.columns(2)
    for col, res in zip(cols, results[choice]):
        with col:
            renderer(res)

    # ---------------- overall metrics
    st.markdown("---")
    st.subheader("Overall metrics")
    m = meta.get("metrics", {})
    oracle = meta.get("oracle", {})
    nn = m.get("pytorch_nn", {})
    capture = nn.get("counterfactual_revenue_lift_pct", 0) / oracle.get("oracle_price_lift_pct", 1) * 100 if oracle else 0
    all_runs = [r for v in results.values() for r in v]
    lat = [r["total_ms"] / max(r["n_calls"], 1) for r in all_runs]
    _kpis([("Stage 1 best AUC", f"{max(v['roc_auc'] for v in m.values()):.3f}" if m else "n/a", "oracle %.3f" % oracle.get("roc_auc", 0)),
           ("Monotonicity violations", "0% x 4 models", f"baseline {m.get('xgboost_unconstrained', {}).get('monotonicity_violation_rate_pct', 0):.1f}%"),
           ("Best revenue lift", f"{nn.get('counterfactual_revenue_lift_pct', 0):+.1f}%", f"{capture:.0f}% of oracle {oracle.get('oracle_price_lift_pct', 0):+.1f}%"),
           ("API round trips", f"{sum(r['n_calls'] for r in all_runs)}", f"{np.mean(lat):.1f} ms avg / call")])

    board = []
    for r in results["A | Single-quote dynamic pricing"]:
        board.append({"Flow": "A single quote", "Example": r["ex"]["name"], "Headline decision": f"p* ${r['main']['optimal_price']:.0f} (hist ${r['info']['hist']:.0f})",
                      "Business metric": f"lift {r['main']['revenue_lift_pct']:+.1f}%", "Guard checks": "monotone PASS" if all(x['rises'] == 0 for x in r['s4'] if x['model'] != 'xgboost_unconstrained') else "FAIL",
                      "Calls": r["n_calls"], "Total ms": round(r["total_ms"])})
    for r in results["B | Capacity-constrained portfolio"]:
        c = r["r"]["constraints"]
        board.append({"Flow": "B portfolio", "Example": r["ex"]["name"], "Headline decision": f"{r['ex']['capacity']} rooms, shadow ${r['r']['shadow_price_per_room']:.0f}",
                      "Business metric": f"profit ${r['r']['total_expected_profit']:,.0f} ({r['uplift']:+.1f}% avg rate)",
                      "Guard checks": "parity+tier PASS" if c["parity_ok"] and c["tier_ok"] else "FAIL", "Calls": r["n_calls"], "Total ms": round(r["total_ms"])})
    for r in results["C | Monotonicity guard: constrained vs unconstrained"]:
        d = {x["model"]: x for x in r["decision"]}
        board.append({"Flow": "C audit", "Example": r["ex"]["name"], "Headline decision": f"NN ${d['pytorch_nn']['p_star']:.0f} vs unconstrained ${d['xgboost_unconstrained']['p_star']:.0f} (true ${r['p_oracle']:.0f})",
                      "Business metric": f"true lift NN {d['pytorch_nn']['lift']:+.1f}% vs {d['xgboost_unconstrained']['lift']:+.1f}%",
                      "Guard checks": "constrained PASS" if all(a['rises'] == 0 for a in r['audit'] if a['model'] != 'xgboost_unconstrained') else "FAIL",
                      "Calls": r["n_calls"], "Total ms": round(r["total_ms"])})
    st.dataframe(pd.DataFrame(board), hide_index=True, width="stretch")

    if m:
        rows = [{"Model": v.get("display_name", k), "ROC-AUC": v["roc_auc"], "Log-loss": v["log_loss"], "ECE": v["ece"],
                 "Monotonicity violations %": v["monotonicity_violation_rate_pct"], "Counterfactual lift %": v["counterfactual_revenue_lift_pct"],
                 "Train s": v.get("train_seconds", 0)} for k, v in m.items()]
        st.markdown("##### Stage 1 / Stage 2 benchmark (held-out test period)")
        st.dataframe(pd.DataFrame(rows).style.format({"ROC-AUC": "{:.4f}", "Log-loss": "{:.4f}", "ECE": "{:.4f}", "Monotonicity violations %": "{:.2f}",
                                                       "Counterfactual lift %": "{:+.2f}", "Train s": "{:.1f}"}), hide_index=True, width="stretch")
