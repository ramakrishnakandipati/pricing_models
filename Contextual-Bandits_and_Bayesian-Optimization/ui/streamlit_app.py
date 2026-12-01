"""5-tab Streamlit Revenue Management control plane (Flask API or local GPU-engine fallback).

    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402
import torch  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from data.synthetic_generator import generate_online_stream, sample_contexts  # noqa: E402
from models.bayesian_opt import simulate_bo  # noqa: E402
from models.contextual_bandits import make_policy, warm_start  # noqa: E402
from models.engine import PricingEngine  # noqa: E402
from models.evaluator import run_online_simulation  # noqa: E402
from models.features import CHANNELS, LOYALTY, OUT, ROOM_TYPES, feature_names, load_config, tiers  # noqa: E402
from models.gpu_utils import device_info  # noqa: E402
from ui import flow_tab  # noqa: E402

CFG = load_config()
API_URL = os.environ.get("PRICING_API_URL", "http://127.0.0.1:5055")
MULT, LABELS = tiers(CFG)
ALGO_MAP = {"LinUCB": "linucb", "Contextual Thompson Sampling": "thompson", "Neural-Linear TS": "neural_ts",
            "Bayesian Optimization GP": "bo"}
PAL = {"linucb": "#2a6fdb", "thompson": "#e07b00", "neural_ts": "#1b9e77", "static": "#7a7a7a"}
NICE = {"linucb": "LinUCB", "thompson": "Contextual TS", "neural_ts": "Neural-Linear TS", "static": "Static historical"}

st.set_page_config(page_title="Hospitality Online Pricing", layout="wide", page_icon="🏨")


# ----------------------------------------------------------------------------- backend
@st.cache_resource(show_spinner="Loading GPU pricing engine...")
def local_engine() -> PricingEngine:
    return PricingEngine(persist=False, warm_rows=6000)


@st.cache_data(ttl=8, show_spinner=False)
def api_alive(url: str) -> bool:
    try:
        return requests.get(f"{url}/api/v1/health", timeout=1.0).ok
    except Exception:
        return False


class Backend:
    def __init__(self):
        self.api = api_alive(API_URL)
        self.mode = f"Flask API ({API_URL})" if self.api else "Local GPU engine (API offline)"

    def _post(self, path, body):
        r = requests.post(f"{API_URL}{path}", json=body, timeout=60)
        r.raise_for_status()
        return r.json()

    def health(self):
        return requests.get(f"{API_URL}/api/v1/health", timeout=5).json() if self.api else local_engine().health()

    def recommend(self, ctx, algo, guard):
        if self.api:
            return self._post("/api/v1/price/bandit/recommend", {"context": ctx, "algorithm": algo, "guardrails": guard})
        return local_engine().recommend(ctx, algo, guard)

    def feedback(self, did, booked, cancelled, final=True):
        if self.api:
            return self._post("/api/v1/price/bandit/feedback", {"decision_id": did, "booked": booked, "cancelled": cancelled, "final": final})
        return local_engine().feedback(did, booked, cancelled, None, final)

    def metrics(self):
        return requests.get(f"{API_URL}/api/v1/metrics/summary", timeout=30).json() if self.api else local_engine().metrics_summary()


be = Backend()
dev = device_info()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🏨 Pricing control")
    badge = "🟢" if dev["cuda_available"] and dev["device"].startswith("cuda") else "🟡"
    st.markdown(f"**{badge} Compute:** {dev['device_name']}  \n"
                + (f"VRAM {dev.get('vram_used_mb', 0)}/{dev.get('vram_total_mb', 0)} MB  \n" if "vram_total_mb" in dev else "")
                + f"**Backend:** {be.mode}")
    algo_label = st.selectbox("Algorithm", list(ALGO_MAP), index=0)
    algo = ALGO_MAP[algo_label]
    alpha = st.slider("alpha (LinUCB exploration)", 0.0, 0.2, float(CFG["bandit"]["alpha"]), 0.005)
    v_ts = st.slider("v (Thompson posterior scale)", 0.0, 0.2, float(CFG["bandit"]["v"]), 0.005)
    beta = st.slider("beta (GP-UCB)", 0.5, 4.0, float(CFG["bayes_opt"]["beta"]), 0.1)
    room_sel = st.selectbox("Room type (guardrails / BO)", ROOM_TYPES)
    g = CFG["rooms"][room_sel]
    floor = st.slider("Hard rate floor ($)", float(g["base_rate"] * 0.5), float(g["base_rate"]), float(g["floor"]), 1.0)
    ceil_ = st.slider("Hard rate ceiling ($)", float(g["base_rate"]), float(g["base_rate"] * 2.0), float(g["ceiling"]), 1.0)
    n_batch = st.slider("Sessions per simulation batch", 200, 5000, 1500, 100)
    run_batch = st.button("▶ Run Online Simulation Batch", use_container_width=True)
    st.caption("Alpha / v / batch apply to UI-side simulations; the live API keeps its configured values.")

if "events" not in st.session_state:
    st.session_state.events = []
    st.session_state.sim_logs = {}
    st.session_state.last = None


# ----------------------------------------------------------------------------- simulations
def make_sim_policy(name):
    pol = make_policy(name, cfg=CFG, seed=CFG["seed"], **({"alpha": alpha} if name == "linucb" else {"v": v_ts} if name in ("thompson", "neural_ts") else {}))
    for r in ROOM_TYPES:
        lo, hi = (floor, ceil_) if r == room_sel else (CFG["rooms"][r]["floor"], CFG["rooms"][r]["ceiling"])
        pol.set_guardrails(r, lo, hi)
    warm_start(pol, local_engine()._history(), CFG)
    return pol


def sim_one(name, n, seed=5):
    pol = make_sim_policy(name)
    stream = generate_online_stream(n, seed)
    lg = run_online_simulation(pol, local_engine().oracle, stream, seed=seed)
    lg = lg.merge(stream.reset_index(drop=True)[["booking_channel", "loyalty_tier", "remaining_inventory_pct"]], left_on="t", right_index=True)
    return lg, pol


if run_batch:
    names = [algo] if algo != "bo" else ["linucb"]
    with st.spinner(f"Simulating {n_batch} sessions on {dev['device_name']}..."):
        for nm in dict.fromkeys(names + ["static"]):
            st.session_state.sim_logs[nm], pol = sim_one(nm, n_batch)
            if nm != "static":
                st.session_state.sim_policy = (nm, pol)
    st.sidebar.success(f"Simulated {n_batch} sessions.")


@st.cache_resource(show_spinner="Running quick policy comparison...")
def quick_compare(n=2500):
    out = {}
    for nm in ["linucb", "thompson", "static"]:
        pol = make_policy(nm, cfg=CFG, seed=CFG["seed"])
        warm_start(pol, local_engine()._history(), CFG)
        stream = generate_online_stream(n, 5)
        lg = run_online_simulation(pol, local_engine().oracle, stream, seed=5)
        out[nm] = lg.merge(stream.reset_index(drop=True)[["booking_channel", "loyalty_tier", "remaining_inventory_pct"]], left_on="t", right_index=True)
    return out


def load_logs():
    """Preference: UI batch > pipeline artifacts > quick in-UI comparison."""
    if st.session_state.sim_logs:
        base = dict(quick_compare()) if "linucb" not in st.session_state.sim_logs else {}
        return {**base, **st.session_state.sim_logs}, "UI simulation batch"
    p = OUT / "metrics" / "online_log_seed0.csv"
    if p.exists():
        df = pd.read_csv(p)
        return {k: g.reset_index(drop=True) for k, g in df.groupby("policy")}, "run_pipeline.py artifacts"
    return quick_compare(), "quick in-UI comparison (run run_pipeline.py for full results)"


st.title("Hospitality Online Exploration Pricing Engine")
st.caption("GPU contextual bandits + Bayesian optimisation · safe price exploration under floors, ceilings and delayed feedback")
tabs = st.tabs(["1 · Live Session Pricing", "2 · Bayesian Optimization", "3 · Bandit Policy & Regret",
                "4 · Segment Elasticity & Arms", "5 · API Playground & Architecture", "6 · End-to-End Flow"])

# ============================================================================== TAB 1
with tabs[0]:
    st.subheader("Live session pricing & decision simulator")
    if algo == "bo":
        st.info("Bayesian optimisation proposes *continuous* rates (see tab 2). The session simulator below uses LinUCB.")
    use_algo = "linucb" if algo == "bo" else algo
    with st.form("ctx"):
        c = st.columns(4)
        lead = c[0].slider("Lead time (days)", 0, 90, 12)
        los = c[1].slider("Length of stay (nights)", 1, 7, 2)
        inv = c[2].slider("Remaining inventory %", 5, 100, 35) / 100
        dow = c[3].selectbox("Day of week", list(range(7)), index=4, format_func=lambda i: "Mon Tue Wed Thu Fri Sat Sun".split()[i])
        c = st.columns(4)
        channel = c[0].selectbox("Booking channel", CHANNELS, index=3)
        loyalty = c[1].selectbox("Loyalty tier", LOYALTY, index=2)
        comp = c[2].slider("Competitor rate index", 0.8, 1.25, 1.0, 0.01)
        season = c[3].slider("Seasonality index", 0.7, 1.4, 1.1, 0.01)
        room = st.selectbox("Room type", ROOM_TYPES, index=ROOM_TYPES.index(room_sel))
        go_rec = st.form_submit_button("Get price recommendation")
    ctx = {"lead_time_days": lead, "day_of_week": dow, "length_of_stay": los, "remaining_inventory_pct": inv,
           "booking_channel": channel, "loyalty_tier": loyalty, "competitor_rate_index": comp, "seasonality_index": season,
           "room_type": room}
    if go_rec:
        guard = {"floor": floor, "ceiling": ceil_} if room == room_sel else None
        t0 = time.time()
        st.session_state.last = {"ctx": ctx, "algo": use_algo, "rec": be.recommend(ctx, use_algo, guard), "ms": (time.time() - t0) * 1000,
                                 "outcome": None}
    last = st.session_state.last
    if last:
        rec = last["rec"]
        m = st.columns(6)
        m[0].metric("Recommended rate", f"${rec['price']:.2f}", rec["tier_label"])
        m[1].metric("Expected conversion", f"{rec['expected_conversion']:.1%}")
        m[2].metric("Expected net margin", f"${rec['expected_net_margin']:.2f}")
        m[3].metric("Score (UCB / sample)", f"${rec['score']:.2f}")
        m[4].metric("Propensity π", f"{rec['propensity']:.3f}")
        m[5].metric("Decision type", "explore" if rec["explored"] else "exploit", f"{last['ms']:.0f} ms")
        arms = pd.DataFrame(rec["arms"])
        fig = go.Figure()
        fig.add_bar(x=arms["label"], y=arms["expected_margin"], name="Posterior-mean margin",
                    marker_color=["#c9c9c9" if not a else "#2a6fdb" for a in arms["allowed"]],
                    error_y=dict(type="data", array=arms["uncertainty"], visible=True))
        fig.add_scatter(x=arms["label"], y=arms["score"], mode="markers+lines", name="Score (mean + exploration / TS draw)",
                        line=dict(color="#e07b00"))
        fig.add_vline(x=rec["tier_index"], line_dash="dot", line_color="#1b9e77")
        fig.update_layout(template="plotly_white", height=380, yaxis_title="Net margin ($)", title="Arm scores and uncertainty (grey = blocked by guardrail)",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(arms.round(3), hide_index=True, use_container_width=True)
        o1, o2 = st.columns([1, 3])
        if o1.button("🎲 Simulate booking outcome + update posterior"):
            lo = local_engine().oracle
            df1 = pd.DataFrame([last["ctx"]])
            rng = np.random.default_rng(int(time.time() * 1000) % 2**31)
            bk, cx = lo.sample_outcome(df1, np.array([rec["price"]]), rng)
            fb = be.feedback(rec["decision_id"], bool(bk[0]), bool(cx[0]))
            last["outcome"] = {"booked": bool(bk[0]), "cancelled": bool(cx[0]), **fb}
            st.session_state.events.append({"time": time.strftime("%H:%M:%S"), "algo": last["algo"], "tier": rec["tier_label"],
                                            "price": rec["price"], "booked": bool(bk[0]), "cancelled": bool(cx[0]), "reward": fb["reward"],
                                            "n_updates": fb["n_updates"]})
        if last["outcome"]:
            oc = last["outcome"]
            o2.success(f"Booked: **{oc['booked']}** · cancelled: **{oc['cancelled']}** · realised net margin **${oc['reward']:.2f}** · "
                       f"posterior updated online (total updates {oc['n_updates']}).")

# ============================================================================== TAB 2
with tabs[1]:
    st.subheader("Bayesian optimisation: demand & revenue curve")
    c = st.columns(4)
    acq = c[0].selectbox("Acquisition", ["EI", "UCB", "qEI"], index=1 if algo == "bo" else 0)
    n_iter = c[1].slider("BO iterations", 3, 25, 10)
    qn = c[2].slider("Batch size q (qEI)", 1, 5, 3)
    room_bo = c[3].selectbox("Segment", ROOM_TYPES, index=ROOM_TYPES.index(room_sel), key="room_bo")

    @st.cache_resource(show_spinner="Fitting GPU Gaussian process...")
    def run_bo(room_, acq_, n_, b_, q_, lo_, hi_):
        ctx_ = sample_contexts(8000, np.random.default_rng(5))
        r = simulate_bo(local_engine().oracle, ctx_, room_, lo_, hi_, acq=acq_, n_iter=n_, beta=b_, q=q_ if acq_ == "qEI" else 1,
                        sessions_per_eval=5000, seed=CFG["seed"], cfg=CFG)
        opt = r["optimizer"]
        c_ = opt.posterior_curve(n=200, acq=acq_, beta=b_)
        return r, c_, opt.suggest(acq_, b_, q_)

    gb = CFG["rooms"][room_bo]
    lo_b, hi_b = (floor, ceil_) if room_bo == room_sel else (gb["floor"], gb["ceiling"])
    r, cv, nxt = run_bo(room_bo, acq, n_iter, beta, qn, lo_b, hi_b)
    true = local_engine().oracle.segment_curve(r["contexts"], cv["grid"])
    band_lo, band_hi = gb["hist_band"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    fig.add_vrect(x0=band_lo, x1=band_hi, fillcolor="#2a6fdb", opacity=0.12, line_width=0, annotation_text="narrow historical band", row=1, col=1)
    fig.add_scatter(x=np.r_[cv["grid"], cv["grid"][::-1]], y=np.r_[cv["upper"], cv["lower"][::-1]], fill="toself", fillcolor="rgba(224,123,0,.22)",
                    line=dict(width=0), name="95% credible band", row=1, col=1)
    fig.add_scatter(x=cv["grid"], y=cv["mu"], line=dict(color="#e07b00"), name="GP posterior mean μ(p)", row=1, col=1)
    fig.add_scatter(x=cv["grid"], y=true, line=dict(color="black", dash="dash"), name="True latent revenue curve", row=1, col=1)
    n_h = 4
    fig.add_scatter(x=r["prices"][:n_h], y=r["rewards"][:n_h], mode="markers", marker=dict(color="#2a6fdb", size=9), name="Historical-band data", row=1, col=1)
    fig.add_scatter(x=r["prices"][n_h:], y=r["rewards"][n_h:], mode="markers", marker=dict(color="#1b9e77", size=8, symbol="diamond"), name="BO-explored", row=1, col=1)
    fig.add_scatter(x=cv["grid"], y=cv["acq"], line=dict(color="#7a3fbf"), name=f"{acq} acquisition", row=2, col=1)
    for p in nxt["prices"]:
        fig.add_vline(x=float(p), line_dash="dot", line_color="#1b9e77")
    fig.update_layout(template="plotly_white", height=640, legend=dict(orientation="h", y=-0.2), xaxis2_title="Rate ($)",
                      yaxis_title="Expected net margin / session ($)", yaxis2_title="Acquisition")
    st.plotly_chart(fig, use_container_width=True)
    k = st.columns(4)
    k[0].metric("Next test price(s)", ", ".join(f"${p:.0f}" for p in nxt["prices"]))
    k[1].metric("GP argmax μ(p)", f"${cv['argmax_mu']:.0f}")
    k[2].metric("True optimum", f"${cv['grid'][true.argmax()]:.0f}")
    k[3].metric("Band coverage of truth", f"{np.mean((true >= cv['lower']) & (true <= cv['upper'])):.0%}")
    st.caption("Naive offline regression is only trustworthy inside the shaded band; the GP's credible interval widens outside it and the acquisition "
               "function directs exploration there.")

# ============================================================================== TAB 3
logs, src = load_logs()
with tabs[2]:
    st.subheader("Contextual bandit policy & regret analytics")
    st.caption(f"Source: {src}")
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Cumulative expected net margin ($)", "Cumulative regret vs oracle ($)",
                                                        "Exploration share (rolling 300)", "Rolling average regret per session"))
    for nm, lg in logs.items():
        col = PAL.get(nm, "#444")
        sm = max(len(lg) // 400, 1)
        x = lg["t"].to_numpy()[::sm]
        fig.add_scatter(x=x, y=lg["cum_reward"].to_numpy()[::sm] if "cum_reward" in lg else lg["chosen_expected"].cumsum().to_numpy()[::sm],
                        name=NICE.get(nm, nm), line=dict(color=col), legendgroup=nm, row=1, col=1)
        fig.add_scatter(x=x, y=lg["cum_regret"].to_numpy()[::sm], name=NICE.get(nm, nm), line=dict(color=col), legendgroup=nm, showlegend=False, row=1, col=2)
        fig.add_scatter(x=x, y=lg["explored"].astype(float).rolling(300, min_periods=20).mean().to_numpy()[::sm], line=dict(color=col), legendgroup=nm, showlegend=False, row=2, col=1)
        fig.add_scatter(x=x, y=lg["regret"].rolling(500, min_periods=50).mean().to_numpy()[::sm], line=dict(color=col), legendgroup=nm, showlegend=False, row=2, col=2)
    fig.update_layout(template="plotly_white", height=640, legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, use_container_width=True)
    summ = pd.DataFrame({NICE.get(n, n): {"avg regret / session ($)": lg["regret"].mean(), "last-third regret ($)": lg["regret"].iloc[-len(lg) // 3:].mean(),
                                          "explore share": lg["explored"].mean(), "cum. expected margin ($)": lg["chosen_expected"].sum(),
                                          "conversion": lg["booked"].mean()} for n, lg in logs.items()}).T
    st.dataframe(summ.round(3), use_container_width=True)
    st.markdown("#### Off-policy evaluation (IPS vs Doubly Robust)")
    mp = OUT / "metrics" / "metrics.json"
    if mp.exists():
        ope = json.loads(mp.read_text())["ope"]
        fig = go.Figure()
        for key, lab, colr in [("true_value", "True value (oracle)", "#222"), ("ips", "IPS", "#2a6fdb"), ("dr", "Doubly Robust", "#e07b00")]:
            fig.add_bar(x=[NICE.get(k, k) for k in ope], y=[v[key] for v in ope.values()], name=lab, marker_color=colr,
                        error_y=None if key == "true_value" else dict(type="data", array=[v[key + "_se"] for v in ope.values()]))
        lo_y = min(min(v[k] for k in ("true_value", "ips", "dr")) for v in ope.values()) * 0.9
        fig.update_layout(template="plotly_white", barmode="group", height=380, yaxis=dict(range=[lo_y, None], title="Policy value ($/session)"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Estimated from a uniform-random exploration log with recorded propensities; the offline baselines are the *Static historical* policy and the trained bandits.")
    else:
        st.info("Run `python run_pipeline.py` to generate OPE estimates.")

# ============================================================================== TAB 4
with tabs[3]:
    st.subheader("Segment elasticity & arm allocation")
    st.caption("Learned weights θ̂ₐ are the posterior means of per-tier ridge regressions on the normalised margin.")
    wsrc = st.selectbox("Policy", ["linucb", "thompson"], format_func=lambda k: NICE[k])
    state = None
    if st.session_state.get("sim_policy", ("", None))[0] == wsrc:
        W = st.session_state.sim_policy[1].weights()
    else:
        ck = OUT / "models" / f"{wsrc}.pt"
        if ck.exists():
            sd = torch.load(ck, map_location="cpu", weights_only=False)
            W = torch.einsum("kde,ke->kd", sd["A_inv"], sd["b"]).numpy()
        else:
            W = sim_one(wsrc, 1500)[1].weights()
    fig = go.Figure(go.Heatmap(z=W, x=feature_names(), y=LABELS, colorscale="RdBu", zmid=0, colorbar=dict(title="θ̂")))
    fig.update_layout(template="plotly_white", height=420, title=f"{NICE[wsrc]}: learned context weights per price tier", xaxis_tickangle=-40)
    st.plotly_chart(fig, use_container_width=True)
    pol_choice = st.selectbox("Arm-allocation source", [k for k in logs if k != "static"], format_func=lambda k: NICE.get(k, k))
    L = logs[pol_choice].iloc[len(logs[pol_choice]) // 2:].copy()
    L["scarcity"] = pd.cut(1 - L["remaining_inventory_pct"], [0, .25, .5, .75, 1.0], labels=["<25% sold", "25-50%", "50-75%", ">75% sold"])
    cols = st.columns(3)
    for cc, (col, order) in zip(cols, [("loyalty_tier", LOYALTY), ("booking_channel", CHANNELS), ("scarcity", None)]):
        tab = L.groupby(col, observed=True)["arm"].apply(lambda s: s.value_counts(normalize=True)).unstack().reindex(columns=range(len(LABELS))).fillna(0)
        if order:
            tab = tab.reindex(order)
        f = go.Figure(go.Heatmap(z=tab.values, x=LABELS, y=[str(i) for i in tab.index], colorscale="Viridis", text=np.round(tab.values, 2), texttemplate="%{text}"))
        f.update_layout(template="plotly_white", height=330, title=f"Arm share by {col}", margin=dict(l=10, r=10, t=40, b=10), xaxis_tickangle=-40)
        cc.plotly_chart(f, use_container_width=True)

# ============================================================================== TAB 5
MERMAID = """flowchart LR
  subgraph Clients
    UI[Streamlit control plane]
    PMS[PMS / Booking engine]
  end
  subgraph API[Flask REST API - pydantic validated]
    H[/health/]
    R[/bandit/recommend/]
    F[/bandit/feedback/]
    O[/bayesian/optimize/]
    M[/metrics/summary/]
  end
  subgraph GPU[GPU engine - PyTorch / BoTorch]
    LU[LinUCB]
    TS[Contextual TS]
    NT[Neural-Linear TS]
    GP[GP + EI / UCB / qEI]
    G[Guardrails + epsilon cap + propensity log]
    CK[(Checkpoints)]
  end
  PMS --> R --> G --> LU & TS & NT
  PMS --> F --> LU & TS & NT
  F --> CK
  UI --> O --> GP
  UI --> M
  H --> GPU
"""
with tabs[4]:
    st.subheader("Live Flask API playground & system architecture")
    components.html(f"""<pre class="mermaid">{MERMAID}</pre>
      <script type="module">import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{startOnLoad:true,theme:'neutral'}});</script>""", height=430, scrolling=True)
    with st.expander("Architecture diagram source (Mermaid)"):
        st.code(MERMAID, language="text")
    st.markdown("#### API request tester")
    ENDPOINTS = {
        "GET /api/v1/health": ("GET", "/api/v1/health", None),
        "POST /api/v1/price/bandit/recommend": ("POST", "/api/v1/price/bandit/recommend",
                                                {"context": {"lead_time_days": 5, "day_of_week": 2, "length_of_stay": 2, "remaining_inventory_pct": 0.3,
                                                             "booking_channel": "Corporate", "loyalty_tier": "Gold", "competitor_rate_index": 1.0,
                                                             "seasonality_index": 1.1, "room_type": "Standard"}, "algorithm": "linucb"}),
        "POST /api/v1/price/bandit/feedback": ("POST", "/api/v1/price/bandit/feedback", {"decision_id": "<paste decision_id>", "booked": True, "cancelled": False}),
        "POST /api/v1/price/bayesian/optimize": ("POST", "/api/v1/price/bayesian/optimize",
                                                 {"room_type": "Standard", "acquisition": "EI",
                                                  "observations": [{"price": 182, "reward": 62}, {"price": 190, "reward": 64}, {"price": 230, "reward": 55}]}),
        "GET /api/v1/metrics/summary": ("GET", "/api/v1/metrics/summary", None)}
    ep = st.selectbox("Endpoint", list(ENDPOINTS))
    meth, path, body = ENDPOINTS[ep]
    if st.session_state.last and "feedback" in path:
        body = {**body, "decision_id": st.session_state.last["rec"]["decision_id"]}
    txt = st.text_area("Request body (JSON)", json.dumps(body, indent=2) if body else "", height=220, key=f"body_{ep}_{bool(st.session_state.last)}", disabled=body is None)
    if st.button("Send request"):
        if not api_alive(API_URL):
            st.warning(f"Flask API not reachable at {API_URL}. Start it with `python api/app.py`.")
        else:
            t0 = time.time()
            try:
                resp = requests.request(meth, f"{API_URL}{path}", json=json.loads(txt) if body is not None else None, timeout=60)
                st.write(f"**HTTP {resp.status_code}** · {(time.time() - t0) * 1000:.0f} ms")
                st.json(resp.json())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Request failed: {exc}")
    st.markdown("#### Online feedback event log")
    if st.session_state.events:
        st.dataframe(pd.DataFrame(st.session_state.events)[::-1], hide_index=True, use_container_width=True)
    else:
        st.info("No feedback yet - use tab 1 to get a recommendation and simulate an outcome.")
    st.markdown("#### Service metrics")
    try:
        st.json(be.metrics())
    except Exception as exc:  # noqa: BLE001
        st.warning(f"metrics unavailable: {exc}")


# ============================================================================== TAB 6
with tabs[5]:
    flow_tab.render()
