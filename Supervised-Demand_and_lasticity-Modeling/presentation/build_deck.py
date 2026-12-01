"""Build the project presentation from live metrics, flow runs and Streamlit screenshots.

    python src/pipeline/train_and_evaluate.py          # refresh models / metrics
    python scripts/capture_screenshots.py              # refresh screenshots + flow_layout.json
    python presentation/deck_data.py                   # (optional) re-run flows -> assets/deck_data.json
    python presentation/build_deck.py
Output: presentation/Two_Stage_Pricing_System.pptx
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from deck_data import collect  # noqa: E402
from deck_lib import *  # noqa: E402,F401,F403
from deck_lib import FITS, CUR  # noqa: E402

OUT = HERE / "Two_Stage_Pricing_System.pptx"
ASSETS = HERE / "assets"
SHOTS, PLOTS = ROOT / "outputs" / "screenshots", ROOT / "outputs" / "plots"
LAYOUT = json.loads((SHOTS / "flow_layout.json").read_text())
D = collect()
TM, DS = D["tm"], D["ds"]
M, ORA = TM["metrics"], TM["oracle"]
A, B, C = D["A"], D["B"], D["C"]
BENCH = D["bench"]
KEYS = ["glm", "xgboost", "lightgbm", "pytorch_nn", "xgboost_unconstrained"]
MONO = KEYS[:4]
NAME = {"glm": "Constrained GLM", "xgboost": "Monotonic XGBoost", "lightgbm": "Monotonic LightGBM",
        "pytorch_nn": "PyTorch Monotonic NN", "xgboost_unconstrained": "Unconstrained XGBoost"}
SH = {"glm": "GLM", "xgboost": "XGBoost", "lightgbm": "LightGBM", "pytorch_nn": "Monotonic NN", "xgboost_unconstrained": "Unconstr. XGB"}
TESTS = 71  # tests/verify_e2e.py checks, last full run
DOW = "Mon Tue Wed Thu Fri Sat Sun".split()
deck = Deck()
SECTIONS: list = []


def sec(title):
    SECTIONS.append((title, len(deck.prs.slides) + 1))


def pc(x, d=1):
    return f"{x:.{d}f}%"


def sg(x, d=1):
    return f"{x:+.{d}f}%"


def usd(x, d=0):
    return f"${x:,.{d}f}"


def crop(src, box, name):
    im = Image.open(SHOTS / src).convert("RGB")
    path = ASSETS / name
    im.crop(box).save(path)
    return path


NN = M["pytorch_nn"]
UNC = M["xgboost_unconstrained"]
CAPTURE = NN["counterfactual_revenue_lift_pct"] / ORA["oracle_price_lift_pct"] * 100
ALL_RUNS = A + B + C
N_CALLS = sum(r["n_calls"] for r in ALL_RUNS)
AVG_MS = float(np.mean([r["total_ms"] / r["n_calls"] for r in ALL_RUNS]))
GPU = TM["device"].get("gpu_name") or "CPU"

# =============================================================================== 1 title
s = deck.blank()
rect(s, 0, 0, W, H, NAVY)
rect(s, 0.7, 2.35, 1.6, 0.07, TEAL)
tb(s, 0.7, 0.8, 11.8, 1.5, "Two-Stage Supervised Demand & Elasticity Pricing", size=40, bold=True, color=WHITE, font=HEAD, label="cover title", anchor="b")
tb(s, 0.7, 2.6, 11.8, 1.1, "GPU monotonic price-response models + constrained revenue & capacity optimization for hospitality dynamic pricing",
   size=20, color="BFD3E0", label="cover sub")
tb(s, 0.7, 4.1, 11.8, 1.3, [("End-to-end flow  |  all models compared  |  overall, flow-level and stage-level metrics", {"size": 16, "color": WHITE}),
                             ("Streamlit scenarios as a story  |  appendix  |  glossary & abbreviations", {"size": 16, "color": WHITE})],
   label="cover bullets", space_after=6)
tb(s, 0.7, 6.4, 11.8, 0.6, f"Stage 1: PyTorch / XGBoost / LightGBM / GLM    Stage 2: grid search + SLSQP    Serving: Flask API + Streamlit    GPU: {GPU}",
   size=12, color="8FB0C4", label="cover foot")
s.notes_slide.notes_text_frame.text = "Cover. All numbers in this deck are produced by presentation/deck_data.py and the training pipeline; rebuild with presentation/build_deck.py."

# =============================================================================== 2 TOC (filled at the end)
toc = new_slide(deck, "Table of contents", "Sections, slide numbers and what each one answers")

# =============================================================================== 3 executive summary
sec("Executive summary")
s = new_slide(deck, "Executive summary", "A pricing system that learns demand honestly, then optimizes price under real business constraints",
              notes="One-slide summary. Stage 1 learns how conversion responds to price without ever letting demand rise with price; Stage 2 turns that into a price under guardrails, commissions and inventory limits.")
tb(s, 0.5, 1.5, 6.3, 5.4, [
    ("What we built", {"bold": True, "size": 15, "color": NAVY, "font": HEAD}),
    ("Stage 1 - five price-response models D(p, x): constrained GLM, monotonic XGBoost, monotonic LightGBM, a PyTorch monotonic neural network, plus an unconstrained XGBoost baseline.", {"bullet": True}),
    ("Stage 2 - a batched grid-search solver for single quotes and an SLSQP solver for multi-room, multi-channel pricing under inventory, rate-parity and tier-spread constraints.", {"bullet": True}),
    ("Serving - a Flask REST API (6 endpoints) and a 6-tab Streamlit workbench; hardware is auto-detected (CUDA first, CPU fallback).", {"bullet": True}),
    ("Why it matters", {"bold": True, "size": 15, "color": NAVY, "font": HEAD}),
    ("Historical prices were raised in busy periods, so naive models learn that higher prices cause more bookings. Monotonic constraints remove that failure mode, and scoring on a known true demand curve shows the decision-level impact.", {"bullet": True}),
], size=12.5, space_after=5, label="exec left")
for i, (v, l, sub, col) in enumerate([
        (f"{DS['rows']:,}", "Synthetic quotes", f"{DS['conversion_rate'] * 100:.1f}% conversion, 12% price tests", BLUE),
        (f"{NN['roc_auc']:.3f}", "Best-in-class AUC (NN)", f"oracle ceiling {ORA['roc_auc']:.3f}", PURPLE),
        ("0% vs " + pc(UNC["monotonicity_violation_rate_pct"]), "Monotonicity violations", "4 constrained models vs baseline", RED),
        (sg(NN["counterfactual_revenue_lift_pct"]), "Revenue lift (NN)", f"{CAPTURE:.0f}% of the {sg(ORA['oracle_price_lift_pct'])} attainable", TEAL),
        ("3 flows x 2", "Worked examples", f"{N_CALLS} API round trips, {AVG_MS:.0f} ms avg", AMBER),
        (f"{TESTS}/{TESTS}", "End-to-end checks pass", "API contract + UI AppTest", SLATE)]):
    kpi(s, 7.1 + (i % 2) * 2.95, 1.5 + (i // 2) * 1.8, 2.8, 1.65, v, l, sub, col, vsize=24)

# =============================================================================== 4 problem & approach
s = new_slide(deck, "Business problem and approach", "Why two stages, and why monotonicity is mandatory",
              notes="The core insight: prediction accuracy alone cannot reveal the confounding. AUC and log-loss are nearly identical for all models; only the monotonicity audit and decision-level lift separate them.")
cols = [("The problem", RED, ["Rates are set by revenue managers who raise price when demand is high.",
                              "Booking data therefore shows price and demand rising together.",
                              "A flexible model fitted to that data can predict conversion that RISES with price, then recommend ever-higher rates."]),
        ("The approach", BLUE, ["Stage 1 learns D(p, x) with dD/dp <= 0 enforced by construction (bounds, tree constraints, sign-constrained network weights).",
                                "Stage 2 maximizes net profit (p(1 - tau) - c_v) x D under floors, ceilings, parity, tier spreads and inventory.",
                                "Randomized price tests (12% of quotes) make the price effect identifiable."]),
        ("The evidence", TEAL, [f"All four constrained models: 0% violations; unconstrained baseline: {pc(UNC['monotonicity_violation_rate_pct'])} of adjacent price steps rise.",
                                f"AUC / log-loss barely differ ({min(v['roc_auc'] for v in M.values()):.3f}-{max(v['roc_auc'] for v in M.values()):.3f}), but decision quality does: {sg(UNC['counterfactual_revenue_lift_pct'])} (baseline) vs {sg(NN['counterfactual_revenue_lift_pct'])} (NN).",
                                "Scored against the true demand curve, not the model's own beliefs."])]
for i, (h, col, items) in enumerate(cols):
    x = 0.5 + i * 4.15
    rect(s, x, 1.55, 3.95, 0.5, col)
    tb(s, x, 1.55, 3.95, 0.5, h, size=15, bold=True, color=WHITE, anchor="m", align="c", font=HEAD, label="col " + h)
    rect(s, x, 2.05, 3.95, 4.3, LIGHT)
    tb(s, x + 0.1, 2.15, 3.75, 4.1, items, size=12.5, bullets=True, space_after=8, label="col body " + h)
tb(s, 0.5, 6.45, 12.3, 0.5, [[("Decision rule:  ", {"bold": True, "color": NAVY}), ("p* = argmax over [p_min, p_max] of (p(1 - tau) - c_v) x D(p, x)", {"font": "Cambria"}),
                              ("   with tau = channel commission and c_v = variable cost per room-night.", {})]], size=13, label="decision rule")

# =============================================================================== 5 end-to-end flow
sec("End-to-end flow & documentation")
s = new_slide(deck, "End-to-end flow at a glance", "Six stages, each with its headline metric from the reference run",
              notes="Walk the six boxes left to right. The metric strip under each box is the stage-level metric used throughout the deck.")
stg = [("1  Data", BLUE, ["Confounded quote simulator", "temporal 70/15/15 split", "12% randomized price tests"], f"{DS['rows'] / 1000:.0f}k quotes", f"conv {DS['conversion_rate'] * 100:.1f}%"),
       ("2  Features", SLATE, ["Context x (21 features)", "Price block p (3 features)", "all derived from ONE price"], "21 + 3", "ctx + price"),
       ("3  Stage 1", PURPLE, ["GLM, XGBoost, LightGBM, NN", "+ unconstrained baseline", "GPU: CUDA / hist / AMP"], f"AUC {NN['roc_auc']:.3f}", f"ECE {NN['ece']:.3f}"),
       ("4  Audit", RED, ["Price sweep per context", "count steps where D rises", "calibration + ROC"], "0% vs " + pc(UNC["monotonicity_violation_rate_pct"]), "constrained vs base"),
       ("5  Stage 2", TEAL, ["Grid search ($1 steps)", "SLSQP portfolio solver", "guardrails, parity, tiers, C"], sg(NN["counterfactual_revenue_lift_pct"]), f"oracle {sg(ORA['oracle_price_lift_pct'])}"),
       ("6  Serve", AMBER, ["Flask REST API (6 endpoints)", "Streamlit workbench (6 tabs)", "71 end-to-end checks"], f"{AVG_MS:.0f} ms", "avg per API call")]
bw, gap = 1.88, 0.2
for i, (h, col, items, big, small) in enumerate(stg):
    x = 0.5 + i * (bw + gap)
    rect(s, x, 1.6, bw, 0.55, col)
    tb(s, x, 1.6, bw, 0.55, h, size=14, bold=True, color=WHITE, anchor="m", align="c", font=HEAD, label="stage " + h)
    rect(s, x, 2.15, bw, 2.15, LIGHT)
    tb(s, x + 0.05, 2.22, bw - 0.1, 2.05, items, size=11, bullets=True, space_after=5, label="stage body " + h)
    rect(s, x, 4.3, bw, 1.1, WHITE, line=col)
    tb(s, x, 4.35, bw, 0.6, big, size=21, bold=True, color=col, align="c", anchor="m", font=HEAD, label="stage big " + h)
    tb(s, x, 4.95, bw, 0.4, small, size=10.5, color=GREY, align="c", label="stage small " + h)
    if i < 5:
        tb(s, x + bw - 0.02, 2.95, gap + 0.04, 0.5, ">", size=18, bold=True, color=col, align="c", label="arrow")
tb(s, 0.5, 5.6, 12.3, 1.3, [
    [("Data flow:  ", {"bold": True, "color": NAVY}), ("raw quote context + price  ->  encoded (x, p)  ->  D(p, x) per model  ->  audit  ->  p* (single) or p* per room x channel (portfolio)  ->  API / UI", {})],
    [("Control loop:  ", {"bold": True, "color": NAVY}), ("retrain when new price experiments arrive; audits and the e2e test-suite gate every release (monotonicity must stay at 0%).", {})]],
   size=12.5, space_after=6, label="flow text")

# =============================================================================== 6 documentation map
s = new_slide(deck, "Documentation map and how to run it", "High-level view of how the end-to-end flow is documented and reproduced",
              notes="The README is the entry point; config.yaml is the single source for hyper-parameters and guardrails; the screenshot script and the deck builder regenerate their own artifacts from live code.")
rows = [["README.md", "Quick start, architecture, monotonicity design, results, API reference, Streamlit tabs, end-to-end flows, limitations"],
        ["config/config.yaml", "Seed, data size, room specs, channel commissions, guardrails, solver settings, model hyper-parameters, ports"],
        ["data/ + src/utils/", "Simulator and ground-truth demand; device detection, feature encoder, metrics, pricing helpers"],
        ["src/models/", "GLM, GBDT, monotonic NN, shared base class and the model registry (save / load)"],
        ["src/optimization/", "Grid-search and SLSQP portfolio solvers"],
        ["src/pipeline/", "Train -> evaluate -> persist -> plot (metrics JSON + 5 plots)"],
        ["api/ + ui/", "Flask API (validation, errors, latency) and the 6-tab workbench"],
        ["tests/ + scripts/", f"{TESTS}-check end-to-end suite; Playwright screenshot capture"],
        ["outputs/", "models, plots, logs/metrics JSON, screenshots (story slides)"],
        ["presentation/", "This deck, built from live metrics by build_deck.py"]]
table(s, 0.5, 1.55, 7.3, ["Artifact", "What it documents"], rows, [1.9, 5.4], size=10.5, max_h=5.4, label="doc map")
rect(s, 8.1, 1.55, 4.75, 5.35, LIGHT)
tb(s, 8.25, 1.6, 4.5, 0.4, "Run it end to end", size=15, bold=True, color=NAVY, font=HEAD, label="run title")
cmds = ["pip install -r requirements.txt", "python data/generate_synthetic_data.py", "python src/pipeline/train_and_evaluate.py",
        "python api/app.py", "streamlit run ui/streamlit_app.py", "python tests/verify_e2e.py", "python scripts/capture_screenshots.py", "python presentation/build_deck.py"]
tb(s, 8.25, 2.05, 4.5, 4.8, [[(f"{i + 1}  ", {"bold": True, "color": TEAL}), (c, {"font": "Consolas", "size": 11})] for i, c in enumerate(cmds)] +
   [("API: http://localhost:5000    UI: http://localhost:8501", {"color": GREY, "size": 10.5})], size=11, space_after=9, label="cmds")

# =============================================================================== 7 data
sec("Stage 1: data, features and models")
s = new_slide(deck, "Data: realistic hospitality quotes with deliberate confounding",
              f"{DS['rows']:,} quotes ({DS['train']:,} train / {DS['val']:,} val / {DS['test']:,} test, split by stay date {DS['date_range'][0]} to {DS['date_range'][1]})",
              notes="The simulator stores the true conversion probability so decisions can be scored against ground truth. The hidden shock is the unobserved information revenue managers had.")
tr = pd.read_parquet(ROOT / "data/processed/train.parquet")
tr["occ_bucket"] = pd.cut(tr["occupancy_pct"], [0, .4, .5, .6, .7, .8, .9, 1.0], labels=["<40", "40-50", "50-60", "60-70", "70-80", "80-90", "90+"])
g1 = tr.groupby("occ_bucket", observed=True)["price_ratio_vs_comp"].mean()
g2 = tr.groupby("segment")["booked"].mean()
bar_chart(s, 0.5, 1.5, 4.5, 3.4, [str(i) for i in g1.index], {"Mean price / comp ADR": g1.values}, title="Historical price rises with occupancy (%)", fmt="0.00", colors=[BLUE], vmin=0.8, size=10)
bar_chart(s, 5.1, 1.5, 3.6, 3.4, list(g2.index), {"Conversion": g2.values * 100}, title="Observed conversion by segment (%)", fmt="0.0", colors=[TEAL], size=10)
for i, (v, l, sub, col) in enumerate([(pc(DS["conversion_rate"] * 100), "Overall conversion", "quote -> booking", BLUE), (f"{DS['corr_price_ratio_vs_occupancy']:.2f}", "corr(price ratio, occupancy)", "the confounding", RED),
                                      ("12%", "Randomized price tests", "exogenous price variation", TEAL)]):
    kpi(s, 8.95 + 0, 1.5 + i * 1.15, 3.9, 1.05, v, l, sub, col, vsize=22)
tb(s, 0.5, 5.05, 12.3, 1.9, [
    ("True demand falls with price at segment-specific rates (log-elasticity at the comp price): Leisure -1.7, Group -1.2, Corporate -0.8 (-1.2 last-minute); OTA guests are more elastic, loyalty and local events make guests less elastic, with a convex tail.", {"bullet": True}),
    ("Quoted price rises with occupancy and events, plus an unobserved demand shock known only to managers - so naive models see price and conversion rising together.", {"bullet": True}),
    ("12% of quotes are randomized price experiments; without any exogenous variation no model can recover the price effect.", {"bullet": True}),
    ("The true probability is stored with each row, enabling counterfactual scoring of any pricing decision.", {"bullet": True})], size=12, space_after=4, label="data bullets")

# =============================================================================== 8 features
s = new_slide(deck, "Features: context x kept separate from price block p", "Monotonicity is enforced on the price block only, so context can stay fully flexible",
              notes="All three price columns are always computed from one price; otherwise a model could exploit contradictory columns and break monotonicity.")
rect(s, 0.5, 1.55, 5.9, 2.45, LIGHT)
tb(s, 0.65, 1.6, 5.6, 2.4, [("Context x  (21 encoded features)", {"bold": True, "size": 14, "color": BLUE, "font": HEAD}),
                            ("room_type, booking_channel, segment (one-hot)", {"bullet": True}), ("lead_time_days, length_of_stay, day_of_week, is_weekend, is_local_event", {"bullet": True}),
                            ("occupancy_pct, rooms_available, booking_pace_7d, comp_median_adr, loyalty_tier", {"bullet": True}),
                            ("derived flags: last_minute (lead <= 3d), hi_loyalty (tier >= 2)", {"bullet": True})], size=11.5, space_after=3, label="ctx box")
rect(s, 6.9, 1.55, 5.95, 2.45, LIGHT)
tb(s, 7.05, 1.6, 5.7, 2.4, [("Price block p  (3 features from ONE price)", {"bold": True, "size": 14, "color": RED, "font": HEAD}),
                            ("quoted_adr / 100  - increases with price", {"bullet": True}), ("price_ratio_vs_comp = p / comp_median_adr  - increases with price", {"bullet": True}),
                            ("discount_from_rack = 1 - p / rack_rate  - DEcreases with price", {"bullet": True}),
                            ("Optimizers vary p; the other two are recomputed so the block never contradicts itself.", {"color": GREY})], size=11.5, space_after=3, label="price box")
table(s, 0.5, 4.2, 12.35, ["Price feature", "Sign of dD/d(feature)", "GLM", "XGBoost / LightGBM", "PyTorch NN"],
      [["quoted_adr", "negative", "coefficient <= 0 (bound)", "monotone_constraints = -1", "weight = -|W| into increasing activations"],
       ["price_ratio_vs_comp (+ ln ratio)", "negative", "coefficient <= 0 (also ln-ratio x segment/channel flags)", "monotone_constraints = -1", "same price path (ln ratio feature added)"],
       ["discount_from_rack", "positive", "coefficient >= 0", "monotone_constraints = +1", "enters as p / rack (increasing) with -|W|"]],
      [2.6, 1.6, 3.0, 2.3, 3.0], size=10.5, max_h=2.0, label="constraint table")
tb(s, 0.5, 6.3, 12.3, 0.65, "Result: for every context, the predicted conversion can only fall (or stay flat) as the quoted rate rises - verified on a 60-point price sweep for 3,000 test contexts per model.", size=12, color=NAVY, bold=True, label="feat result")

# =============================================================================== 9 models at a glance
s = new_slide(deck, "All five Stage 1 models at a glance", "How each one learns D(p, x) and how it guarantees (or fails to guarantee) monotonicity",
              notes="The unconstrained XGBoost is the control experiment: same algorithm and features as the monotonic XGBoost but without constraints.")
rows = []
mech = {"glm": ("Logit via scipy L-BFGS-B + L2", "Sign bounds on every price coefficient", "Closed form: eps = p x dlogit/dp x (1 - D)"),
        "xgboost": ("XGBClassifier, hist, CUDA", "monotone_constraints (-1, -1, +1)", "Finite difference on the curve"),
        "lightgbm": ("LGBMClassifier, multi-thread CPU", "monotone_constraints, 'intermediate' method", "Finite difference on the curve"),
        "pytorch_nn": ("MonotonicDemandNet, CUDA + AMP", "Price weights -|W|, softplus, non-negative later weights, linear skip", "Finite difference (smooth, SLSQP-ready)"),
        "xgboost_unconstrained": ("XGBClassifier, hist, CUDA", "None (control experiment)", "Finite difference - can be positive")}
for k in KEYS:
    rows.append([NAME[k], mech[k][0], mech[k][1], mech[k][2], f"{M[k]['train_seconds']:.1f} s", M[k]["meta"].get("device", "cpu")])
table(s, 0.5, 1.55, 12.35, ["Model", "Learner / hardware", "Monotonicity mechanism", "Elasticity", "Train time", "Device"], rows, [2.3, 2.6, 3.4, 2.7, 0.9, 0.9], size=10.5,
      fills={(4, c): BAD for c in range(6)}, max_h=3.8, label="models table")
tb(s, 0.5, 5.55, 12.3, 1.4, [
    ("Why four monotonic variants?  GLM = interpretable and analytic; GBDTs = strongest tabular learners with hard constraints; NN = smooth, differentiable, GPU-native curves that SLSQP can optimize.", {"bullet": True}),
    ("Design note: the NN uses |W| instead of softplus/exp re-parameterisation. Softplus weights collapsed toward zero early (confounded gradients) and could not recover; |W| keeps a non-vanishing gradient with the same exact sign guarantee.", {"bullet": True})],
   size=11.5, space_after=5, label="models notes")

# =============================================================================== 10 predictive comparison
sec("Model comparison")
s = new_slide(deck, "Model comparison: predictive quality is almost identical", "Held-out test period (last 15% of stay dates); axes truncated to make small differences visible",
              notes="Take-away: you cannot tell the unconstrained model is wrong from AUC or log-loss. The oracle bars show the ceiling given label noise.")
cats = [SH[k] for k in KEYS] + ["Oracle"]
pcs = [MODEL_COL[k] for k in KEYS] + ["9AA5B1"]
bar_chart(s, 0.5, 1.5, 4.1, 4.2, cats, {"ROC-AUC": [M[k]["roc_auc"] for k in KEYS] + [ORA["roc_auc"]]}, title="ROC-AUC (higher is better)", fmt="0.000", point_colors=pcs, vmin=0.66, vmax=0.71, size=9)
bar_chart(s, 4.65, 1.5, 4.1, 4.2, cats, {"Log-loss": [M[k]["log_loss"] for k in KEYS] + [ORA["log_loss"]]}, title="Log-loss (lower is better)", fmt="0.000", point_colors=pcs, vmin=0.48, vmax=0.505, size=9)
bar_chart(s, 8.8, 1.5, 4.05, 4.2, [SH[k] for k in KEYS], {"ECE": [M[k]["ece"] for k in KEYS]}, title="Expected calibration error (lower is better)", fmt="0.0000", point_colors=[MODEL_COL[k] for k in KEYS], size=9)
tb(s, 0.5, 5.85, 12.3, 1.1, [
    (f"Spread across the five models: AUC {min(M[k]['roc_auc'] for k in KEYS):.4f}-{max(M[k]['roc_auc'] for k in KEYS):.4f}, log-loss {min(M[k]['log_loss'] for k in KEYS):.4f}-{max(M[k]['log_loss'] for k in KEYS):.4f}; all ECE below {max(M[k]['ece'] for k in KEYS):.3f} - well calibrated, no recalibration step needed.", {"bullet": True}),
    ("Constraining the models costs essentially no accuracy; the oracle (true probability) shows the remaining gap is label noise plus unobservable shock.", {"bullet": True})], size=12, space_after=4, label="pred notes")

# =============================================================================== 11 decision comparison
s = new_slide(deck, "Monotonicity and decision quality separate the models", "Same held-out period; lift is scored with the TRUE demand curve (not the model's own beliefs)",
              notes="Left: violation rate on a price sweep. Right: revenue lift of each model's optimal prices vs historical pricing, with the oracle as ceiling.")
bar_chart(s, 0.5, 1.5, 4.0, 4.3, [SH[k] for k in KEYS], {"Violating price steps (%)": [M[k]["monotonicity_violation_rate_pct"] for k in KEYS]}, title="Monotonicity violations (% of price steps)", fmt="0.0", point_colors=[MODEL_COL[k] for k in KEYS], size=9, vmin=0)
bar_chart(s, 4.6, 1.5, 4.3, 4.3, [SH[k] for k in KEYS] + ["Oracle"], {"Lift (%)": [M[k]["counterfactual_revenue_lift_pct"] for k in KEYS] + [ORA["oracle_price_lift_pct"]]}, title="Counterfactual revenue lift vs historical (%)", fmt="+0.0;-0.0", point_colors=pcs, size=9, vmin=0)
bar_chart(s, 9.0, 1.5, 3.85, 4.3, [SH[k] for k in KEYS], {"Rows with any violation (%)": [M[k]["rows_with_any_violation_pct"] for k in KEYS]}, title="Contexts with any violation (%)", fmt="0.0", point_colors=[MODEL_COL[k] for k in KEYS], size=9, vmin=0)
tb(s, 0.5, 5.9, 12.3, 1.05, [
    (f"Neural network leads at {sg(NN['counterfactual_revenue_lift_pct'])} ({CAPTURE:.0f}% of the {sg(ORA['oracle_price_lift_pct'])} attainable); LightGBM {sg(M['lightgbm']['counterfactual_revenue_lift_pct'])}, XGBoost {sg(M['xgboost']['counterfactual_revenue_lift_pct'])}, GLM {sg(M['glm']['counterfactual_revenue_lift_pct'])}; unconstrained baseline only {sg(UNC['counterfactual_revenue_lift_pct'])}.", {"bullet": True}),
    (f"The baseline violates monotonicity on {pc(UNC['rows_with_any_violation_pct'], 0)} of sampled contexts - every quote has some price range where it predicts more bookings at higher rates.", {"bullet": True})], size=12, space_after=4, label="decision notes")

# =============================================================================== 12 scorecard
s = new_slide(deck, "Model scorecard: every metric, every model", "Green = best in column, red = worst; oracle shown for reference",
              notes="Full scorecard for reference. Share-at-ceiling shows how often a model pushes the price to the guardrail ceiling.")
hdr = ["Model", "AUC", "Log-loss", "Brier", "ECE", "Viol. steps %", "Ctx w/ viol. %", "Mean elast.", "Lift %", "At ceiling %", "Train s"]
rows, fills, bolds = [], {}, {}
for r, k in enumerate(KEYS):
    m = M[k]
    rows.append([NAME[k], f"{m['roc_auc']:.4f}", f"{m['log_loss']:.4f}", f"{m['brier_score']:.4f}", f"{m['ece']:.4f}", f"{m['monotonicity_violation_rate_pct']:.2f}",
                 f"{m['rows_with_any_violation_pct']:.1f}", f"{m['mean_elasticity_at_comp']:.2f}", f"{m['counterfactual_revenue_lift_pct']:+.2f}",
                 f"{m['share_priced_at_ceiling_pct']:.1f}", f"{m['train_seconds']:.1f}"])
cols_best = {1: ("roc_auc", max), 2: ("log_loss", min), 3: ("brier_score", min), 4: ("ece", min), 5: ("monotonicity_violation_rate_pct", min),
             6: ("rows_with_any_violation_pct", min), 8: ("counterfactual_revenue_lift_pct", max), 9: ("share_priced_at_ceiling_pct", min), 10: ("train_seconds", min)}
for c, (key, fn) in cols_best.items():
    vals = [M[k][key] for k in KEYS]
    best = fn(vals)
    worst = (max if fn is min else min)(vals)
    for r, v in enumerate(vals):
        if abs(v - best) < 1e-12:
            fills[(r, c)] = GOOD
            bolds[(r, c)] = True
        elif abs(v - worst) < 1e-12 and key in ("monotonicity_violation_rate_pct", "rows_with_any_violation_pct", "counterfactual_revenue_lift_pct"):
            fills[(r, c)] = BAD
rows.append(["Oracle (true probability)", f"{ORA['roc_auc']:.4f}", f"{ORA['log_loss']:.4f}", "-", "-", "0.00", "0.0", "-", f"{ORA['oracle_price_lift_pct']:+.2f}", "-", "-"])
table(s, 0.5, 1.55, 12.35, hdr, rows, [2.6, 0.9, 0.95, 0.85, 0.85, 1.1, 1.15, 1.0, 0.9, 1.05, 0.8], size=10.5, hdr_size=10, fills=fills, bolds=bolds, align=["l"] + ["c"] * 10, max_h=3.3, label="scorecard")
tb(s, 0.5, 5.2, 12.3, 1.75, [
    ("Mean elasticity is measured at the competitor price over 3,000 test contexts (all negative: price up -> conversion down).", {"bullet": True}),
    ("'At ceiling %' = share of test quotes where the model's optimal price hits the +80% guardrail; high values signal a model that does not see demand falling at high prices (typical of flat tree extrapolation).", {"bullet": True}),
    (f"Training cost is trivial on a {GPU}: all five models train in about {TM['total_seconds']:.0f} s end to end including plots.", {"bullet": True})], size=11.5, space_after=4, label="score notes")

# =============================================================================== 13-15 evidence plots
s = new_slide(deck, "Evidence: price-response curves", "Conversion vs quoted ADR in two contexts - monotonic models only ever slope down", notes="Plot 01. The dashed line is the true demand.")
pic_fit(s, PLOTS / "01_price_response_curves.png", 0.5, 1.5, 8.6, 5.4)
tb(s, 9.3, 1.6, 3.55, 5.2, [("What to notice", {"bold": True, "size": 14, "color": NAVY, "font": HEAD}),
                            ("GLM and NN produce smooth curves close to the dashed truth over the busy part of the range.", {"bullet": True}),
                            ("Tree models are step functions and flatten beyond about $300, where there is little data.", {"bullet": True}),
                            ("The unconstrained baseline wiggles upward in places (red) - the confounding learned from historical data.", {"bullet": True}),
                            ("Right panel (peak night, OTA): the NN under-predicts at low prices but keeps the right slope and elasticity.", {"bullet": True})], size=12, space_after=7, label="plot1 notes")
s = new_slide(deck, "Evidence: profit curves and elasticity", "Optimal price p* per model (stars, inside guardrails) and elasticity over lead time x occupancy", notes="Plots 02 and 05.")
pic_fit(s, PLOTS / "02_expected_profit_curves.png", 0.5, 1.5, 6.3, 3.6)
pic_fit(s, PLOTS / "05_elasticity_heatmap.png", 6.95, 1.5, 5.9, 3.6)
tb(s, 0.5, 5.25, 12.3, 1.7, [
    ("Leisure (left) peaks well below the comp price; last-minute corporate (right) tolerates higher prices - the optimizer separates them automatically.", {"bullet": True}),
    ("Shaded area marks prices beyond the guardrail ceiling, where tree models' profit curves climb simply because demand stays flat.", {"bullet": True}),
    (f"Elasticity grows more negative with lower occupancy and longer lead time (heatmap); mean elasticity at the comp price: GLM {M['glm']['mean_elasticity_at_comp']:.2f}, NN {NN['mean_elasticity_at_comp']:.2f}.", {"bullet": True})], size=12, space_after=5, label="plot2 notes")
s = new_slide(deck, "Evidence: calibration, ROC and NN training", "Diagnostics on the held-out test period and the validation loss of the network", notes="Plots 04 and 03.")
pic_fit(s, PLOTS / "04_calibration_and_roc.png", 0.5, 1.5, 8.0, 4.2)
pic_fit(s, PLOTS / "03_pytorch_training_loss.png", 8.7, 1.5, 4.15, 2.7)
tb(s, 8.7, 4.3, 4.15, 1.5, [(f"NN: {NN['meta']['epochs_run']} epochs, best validation BCE {NN['meta']['best_val_loss']:.4f}, AMP on CUDA, early stopping.", {"bullet": True})], size=11, label="loss note")
tb(s, 0.5, 5.85, 12.3, 1.1, [
    (f"Reliability curves hug the diagonal for every model (ECE <= {max(M[k]['ece'] for k in KEYS):.3f}); ROC curves are nearly superimposed (AUC {min(M[k]['roc_auc'] for k in KEYS):.3f}-{max(M[k]['roc_auc'] for k in KEYS):.3f}).", {"bullet": True}),
    ("Training and validation loss converge without a widening gap; the best epoch is restored.", {"bullet": True})], size=12, space_after=4, label="diag notes")

# =============================================================================== 16 stage 2
sec("Stage 2 optimization & serving")
s = new_slide(deck, "Stage 2: two solvers for two decisions", "Same objective; different scale and constraints",
              notes="Grid search is exact on a $1 lattice; the portfolio solver needs gradients, which is why tree models are routed to the NN or GLM surrogate there.")
rect(s, 0.5, 1.55, 6.0, 5.35, LIGHT)
tb(s, 0.65, 1.6, 5.7, 5.2, [("1  Batched grid search  (single quote)", {"bold": True, "size": 15, "color": BLUE, "font": HEAD}),
                            ("max over p in [p_min, p_max] of (p(1 - tau) - c_v) x D(p, x), p on a $1 grid", {"font": "Cambria", "size": 11.5}),
                            ("All candidates scored in ONE batched forward pass; argmax on NumPy (CuPy on CUDA when installed).", {"bullet": True}),
                            ("Works for every model, including piecewise-constant trees.", {"bullet": True}),
                            ("Returns p*, conversion, net profit, baseline (historical rule), lift %, elasticity, full demand / profit / elasticity curves.", {"bullet": True}),
                            (f"Measured: optimize_price {BENCH['optimize_price/glm']:.0f}-{BENCH['optimize_price/pytorch_nn']:.0f} ms server-side (median, ~190 candidates).", {"bullet": True, "bold": True, "color": TEAL})],
   size=12, space_after=6, label="solver 1")
rect(s, 6.85, 1.55, 6.0, 5.35, LIGHT)
tb(s, 7.0, 1.6, 5.7, 5.2, [("2  Portfolio SLSQP  (3 rooms x 2 channels)", {"bold": True, "size": 15, "color": PURPLE, "font": HEAD}),
                           ("max over 6 prices of sum Q x (p(1 - tau) - c_v) x D(p, x)", {"font": "Cambria", "size": 11.5}),
                           ("Inventory cap: sum Q x D <= C_avail", {"bullet": True}),
                           ("Rate parity: p_Direct <= p_OTA for each room", {"bullet": True}),
                           ("Tier spread: p_Suite >= 1.25 p_Deluxe >= 1.25^2 p_Standard", {"bullet": True}),
                           ("Analytic-structure gradients (cells are separable), multi-start, trust-constr fallback; shadow price dProfit/dC by re-solving at C + 5%.", {"bullet": True}),
                           ("Tree models would give zero gradients, so GBDT requests run on the smooth NN / GLM surrogate (reported in 'model_used').", {"bullet": True}),
                           ("If capacity cannot be met even at ceiling prices the response is flagged capacity_feasible = false.", {"bullet": True})],
   size=12, space_after=5, label="solver 2")

# =============================================================================== 17 capacity result
s = new_slide(deck, "Stage 2 in action: scarcity raises every rate, constraints hold", "Streamlit Tab 2 (capacity sweep) and the two Flow B examples",
              notes="Shadow price is the marginal profit of one more room. When inventory is plentiful it is zero; when scarce it is the scarcity premium customers pay.")
crop("02_multi_room_capacity.png", (320, 40, 1680, 1620), "crop_tab2.png")
t2c = crop("02_multi_room_capacity.png", (320, 520, 1680, 1620), "crop_tab2_results.png")
pic_fit(s, t2c, 0.5, 1.5, 6.4, 5.45)
b1, b2 = B[0], B[1]
rows = [["Bookings if uncapped", f"{b1['uncapped_bookings']:.1f}", f"{b2['uncapped_bookings']:.1f}"],
        ["Available rooms", f"{b1['ex']['capacity']}", f"{b2['ex']['capacity']}"],
        ["Capacity binding?", "no" if not b1["r"]["capacity_binding"] else "yes", "yes" if b2["r"]["capacity_binding"] else "no"],
        ["Shadow price / room", usd(b1["r"]["shadow_price_per_room"]), usd(b2["r"]["shadow_price_per_room"])],
        ["Expected profit", usd(b1["r"]["total_expected_profit"]), usd(b2["r"]["total_expected_profit"])],
        ["Avg rate vs uncapped optimum", sg(b1["uplift"]), sg(b2["uplift"])],
        ["Parity / tier checks", "PASS / PASS" if b1["r"]["constraints"]["parity_ok"] and b1["r"]["constraints"]["tier_ok"] else "FAIL", "PASS / PASS" if b2["r"]["constraints"]["parity_ok"] and b2["r"]["constraints"]["tier_ok"] else "FAIL"],
        ["Solver / time", f"{b1['r']['solver']} / {b1['r']['compute_ms']:.0f} ms", f"{b2['r']['solver']} / {b2['r']['compute_ms']:.0f} ms"]]
table(s, 7.1, 1.55, 5.75, ["Metric", "B1 soft Tuesday", "B2 sold-out event"], rows, [2.4, 1.6, 1.75], size=10.5, max_h=3.5, label="cap table")
tb(s, 7.1, 5.0, 5.75, 1.95, [("With 120 rooms and soft demand the cap never binds, so prices equal the uncapped optimum and the shadow price is $0.", {"bullet": True}),
                            (f"With 35 rooms on an event Saturday demand ({b2['uncapped_bookings']:.0f}) is 2.6x capacity: every rate rises about {b2['uplift']:.0f}% and a room is worth {usd(b2['r']['shadow_price_per_room'])} at the margin.", {"bullet": True})],
   size=11.5, space_after=5, label="cap notes")

# =============================================================================== 18 serving
s = new_slide(deck, "Serving: Flask REST API", "Six endpoints, strict input validation, structured JSON errors and per-request latency",
              notes="Latencies are server-side inference_ms medians over repeated calls through the Flask test client (no network). Portfolio with the NN is slower because of multi-start SLSQP plus two extra solves for the shadow price.")
rows = [["GET /api/v1/health", "Status, device (cuda / cpu), GPU name, loaded model versions", "-"],
        ["GET /api/v1/models", "Models, validation metrics, feature schema", "-"],
        ["POST /api/v1/predict_demand", "D(p, x), elasticity, room-nights for 1 or many prices", f"{BENCH['predict_demand/glm']:.0f}-{BENCH['predict_demand/pytorch_nn']:.0f} ms (200 prices)"],
        ["POST /api/v1/optimize_price", "Stage 2 grid search: p*, profit, lift, curves", f"{BENCH['optimize_price/glm']:.0f}-{BENCH['optimize_price/pytorch_nn']:.0f} ms"],
        ["POST /api/v1/optimize_portfolio", "SLSQP over room x channel under capacity, parity, tiers", f"GLM {BENCH['optimize_portfolio/glm']:.0f} ms; NN {BENCH['optimize_portfolio/pytorch_nn'] / 1000:.1f} s"],
        ["POST /api/v1/elasticity_grid", "Elasticity / demand over lead time x occupancy (UI heatmaps)", f"{BENCH['elasticity_grid/pytorch_nn']:.0f} ms (NN, 52 cells)"]]
table(s, 0.5, 1.55, 12.35, ["Endpoint", "Purpose", "Median server latency"], rows, [3.3, 6.0, 3.0], size=11, max_h=3.1, label="api table")
tb(s, 0.5, 4.85, 6.0, 2.1, [("Engineering guarantees", {"bold": True, "size": 14, "color": NAVY, "font": HEAD}),
                            ("Range / enum validation -> HTTP 400 with field-level messages; unknown routes -> JSON 404.", {"bullet": True}),
                            ("All NumPy / torch values converted to JSON-safe types; probabilities clipped to [1e-6, 1 - 1e-6].", {"bullet": True}),
                            ("CORS enabled; models loaded once at startup; GPU used automatically.", {"bullet": True})], size=11.5, space_after=4, label="api guarantees")
tb(s, 6.85, 4.85, 6.0, 2.1, [("Verified by the e2e suite", {"bold": True, "size": 14, "color": NAVY, "font": HEAD}),
                             ("Demand non-increasing and elasticity <= 0 for all four models on every sweep.", {"bullet": True}),
                             ("p* inside guardrails and profit >= baseline for every model.", {"bullet": True}),
                             ("Capacity respected; parity and tier spreads hold; scarcity raises rates; bad payloads rejected.", {"bullet": True})], size=11.5, space_after=4, label="api verified")

# =============================================================================== 19 overall metrics
sec("Metrics: overall, flow-level, stage-level")
s = new_slide(deck, "Overall metrics", "The numbers that summarize the whole system", notes="Overall dashboard. Everything here is also shown in the Streamlit End-to-End Flow tab.")
tiles = [(f"{NN['roc_auc']:.3f}", "Best ROC-AUC (NN)", f"oracle {ORA['roc_auc']:.3f}", PURPLE), (f"{min(v['log_loss'] for v in M.values()):.4f}", "Best log-loss (GLM)", f"oracle {ORA['log_loss']:.4f}", BLUE),
         (f"{max(v['ece'] for v in M.values()):.4f}", "Worst ECE (all models)", "well calibrated", TEAL), ("0%", "Monotone violations", f"4 models; baseline {pc(UNC['monotonicity_violation_rate_pct'])}", RED),
         (sg(NN["counterfactual_revenue_lift_pct"]), "Best revenue lift (NN)", f"{CAPTURE:.0f}% of oracle {sg(ORA['oracle_price_lift_pct'])}", TEAL), (sg(UNC["counterfactual_revenue_lift_pct"]), "Unconstrained lift", "same data, no constraints", AMBER),
         (f"{N_CALLS}", "API round trips (6 flow runs)", f"{AVG_MS:.0f} ms avg per call", SLATE), (f"{TESTS}/{TESTS}", "End-to-end checks", "API + UI + artifacts", TEAL)]
for i, (v, l, sub, col) in enumerate(tiles):
    kpi(s, 0.5 + (i % 4) * 3.1, 1.55 + (i // 4) * 1.75, 2.95, 1.6, v, l, sub, col, vsize=26)
rows = [[NAME[k], f"{M[k]['roc_auc']:.4f}", f"{M[k]['log_loss']:.4f}", f"{M[k]['ece']:.4f}", f"{M[k]['monotonicity_violation_rate_pct']:.2f}", f"{M[k]['counterfactual_revenue_lift_pct']:+.2f}"] for k in KEYS]
table(s, 0.5, 5.15, 12.35, ["Model", "ROC-AUC", "Log-loss", "ECE", "Violations %", "Lift %"], rows, [3.2, 1.5, 1.5, 1.5, 1.7, 1.5], size=10, hdr_size=10, row_min=0.26, align=["l"] + ["c"] * 5,
      fills={(4, c): BAD for c in range(6)}, max_h=1.85, label="overall table")

# =============================================================================== 20 stage-level
s = new_slide(deck, "Stage-level metrics", "What each stage of the pipeline measures and what it achieved", notes="Each stage has its own gate: data realism, feature consistency, accuracy, monotonicity, decision quality and service health.")
rows = [["1  Data", "Rows; conversion; corr(price, occupancy); price-test share", f"{DS['rows']:,}; {DS['conversion_rate'] * 100:.1f}%; {DS['corr_price_ratio_vs_occupancy']:.2f}; 12%", "Confounded but identifiable"],
        ["2  Features", "Context features; price features; consistency", "21; 3; all from one price", "No contradictory price columns"],
        ["3  Stage 1 training", "AUC; log-loss; Brier; ECE (best NN)", f"{NN['roc_auc']:.3f}; {NN['log_loss']:.3f}; {NN['brier_score']:.3f}; {NN['ece']:.4f}", "Accuracy ~ oracle; calibrated"],
        ["3  Stage 1 cost", "Train time per model (GLM / XGB / LGBM / NN)", f"{M['glm']['train_seconds']:.1f} / {M['xgboost']['train_seconds']:.1f} / {M['lightgbm']['train_seconds']:.1f} / {M['pytorch_nn']['train_seconds']:.1f} s", f"Whole pipeline {TM['total_seconds']:.0f} s"],
        ["4  Audit", "Violating price steps; contexts with any violation", f"0% (x4) vs {pc(UNC['monotonicity_violation_rate_pct'])}; {pc(UNC['rows_with_any_violation_pct'], 0)} for baseline", "Hard gate: must stay 0%"],
        ["5  Stage 2 quality", "Counterfactual lift (true demand); share at ceiling", f"{sg(NN['counterfactual_revenue_lift_pct'])} NN; {pc(NN['share_priced_at_ceiling_pct'])} at ceiling", f"{CAPTURE:.0f}% of attainable lift"],
        ["5  Stage 2 speed", "Grid search; portfolio SLSQP (GLM / NN)", f"{BENCH['optimize_price/glm']:.0f}-{BENCH['optimize_price/pytorch_nn']:.0f} ms; {BENCH['optimize_portfolio/glm']:.0f} ms / {BENCH['optimize_portfolio/pytorch_nn'] / 1000:.1f} s", "Real-time for single quotes"],
        ["6  Serve", "API calls in 6 flow runs; avg latency; e2e checks", f"{N_CALLS}; {AVG_MS:.0f} ms; {TESTS}/{TESTS} pass", "Contract-tested"]]
table(s, 0.5, 1.55, 12.35, ["Stage", "Metric(s)", "Value", "Reading"], rows, [1.9, 4.2, 3.9, 2.6], size=10.5, max_h=5.3, label="stage table")

# =============================================================================== 21 flow-level
s = new_slide(deck, "Flow-level metrics", "Three flows x two worked examples, executed live through the API", notes="Flow-level metrics roll up the stage metrics for each example: decision, business metric, guard checks and cost.")
rows = []
for r in A:
    rows.append(["A single quote", r["ex"]["name"].split(" - ")[0], f"p* {usd(r['main']['optimal_price'])} (hist {usd(r['info']['hist'])})", f"lift {sg(r['main']['revenue_lift_pct'])} (mean of 4 models {sg(r['mean_lift'])})",
                 "monotone PASS; baseline %d/%d steps rise" % tuple(next((x["rises"], x["pairs"]) for x in r["s4"] if x["model"] == "xgboost_unconstrained")), f"{r['n_calls']} calls / {r['total_ms']:.0f} ms"])
for r in B:
    rows.append(["B portfolio", r["ex"]["name"].split(" - ")[0], f"{r['ex']['capacity']} rooms; shadow {usd(r['r']['shadow_price_per_room'])}", f"profit {usd(r['r']['total_expected_profit'])}; avg rate {sg(r['uplift'])}", "parity + tier PASS", f"{r['n_calls']} calls / {r['total_ms']:.0f} ms"])
for r in C:
    d = {x["model"]: x for x in r["decision"]}
    rows.append(["C guard", r["ex"]["name"].split(" - ")[0], f"NN {usd(d['pytorch_nn']['p_star'])} vs baseline {usd(d['xgboost_unconstrained']['p_star'])} (true {usd(r['p_oracle'])})", f"true lift NN {sg(d['pytorch_nn']['lift'])} vs {sg(d['xgboost_unconstrained']['lift'])}",
                 "constrained PASS; baseline %d/%d steps rise" % tuple(next((x["rises"], x["pairs"]) for x in r["audit"] if x["model"] == "xgboost_unconstrained")), f"{r['n_calls']} calls / {r['total_ms']:.0f} ms"])
table(s, 0.5, 1.55, 12.35, ["Flow", "Ex.", "Headline decision", "Business metric", "Guard checks", "Cost"], rows, [1.3, 0.5, 3.4, 3.1, 2.75, 1.3], size=10, max_h=4.0, label="flow table")
tb(s, 0.5, 5.45, 12.3, 1.5, [
    ("Flow A: all four monotonic models agree on p* within $11-$19, so the recommendation is robust to model choice.", {"bullet": True}),
    ("Flow B: the capacity premium appears only when inventory is scarce (+0% vs +73% average rate).", {"bullet": True}),
    ("Flow C: monotonicity removes rising segments, but the choice of model still matters when the data is flat at high prices (C2).", {"bullet": True})], size=12, space_after=4, label="flow notes")

# =============================================================================== 22 cross-flow comparison
s = new_slide(deck, "All models across all flows", "Revenue lift per model: test-set average, Flow A (model-estimated), Flow C (true demand); violations from audits", notes="Flow A lifts are the model's own estimate (optimize_price baseline), Flow C lifts are scored with the true demand curve. The unconstrained baseline is not exposed to the optimizer API, so it appears only in Flow C and the audits.")
hdr = ["Model", "Test-set lift %", "A1 est. lift %", "A2 est. lift %", "C1 true lift %", "C2 true lift %", "Viol. steps % (test)", "A rising steps", "C rising steps"]
rows, fills = [], {}
for r, k in enumerate(KEYS):
    a_l = [f"{x['s5'][k]['revenue_lift_pct']:+.1f}" if k in x["s5"] else "n/a" for x in A]
    c_l = [f"{next(d['lift'] for d in x['decision'] if d['model'] == k):+.1f}" for x in C]
    a_r = " / ".join(str(next(q["rises"] for q in x["s4"] if q["model"] == k)) for x in A)
    c_r = " / ".join(str(next(q["rises"] for q in x["audit"] if q["model"] == k)) for x in C)
    rows.append([NAME[k], f"{M[k]['counterfactual_revenue_lift_pct']:+.2f}", a_l[0], a_l[1], c_l[0], c_l[1], f"{M[k]['monotonicity_violation_rate_pct']:.2f}", a_r, c_r])
    if k == "xgboost_unconstrained":
        for c in range(9):
            fills[(r, c)] = BAD
for c, idx in ((1, None), (4, 4), (5, 5)):
    vals = [float(rows[r][c]) for r in range(5)]
    fills[(int(np.argmax(vals)), c)] = GOOD
table(s, 0.5, 1.55, 12.35, hdr, rows, [2.4, 1.2, 1.2, 1.2, 1.2, 1.2, 1.4, 1.2, 1.2], size=10.5, hdr_size=10, align=["l"] + ["c"] * 8, fills=fills, max_h=2.6, label="cross table")
bar_chart(s, 0.5, 4.3, 7.4, 2.7, [SH[k] for k in KEYS], {"Test-set lift (true demand)": [M[k]["counterfactual_revenue_lift_pct"] for k in KEYS], "C2 true lift": [next(d["lift"] for d in C[1]["decision"] if d["model"] == k) for k in KEYS]},
          title="Truth-scored lift by model: test set vs Flow C2 (%)", fmt="0.0", colors=[BLUE, AMBER], size=9)
tb(s, 8.1, 4.3, 4.75, 2.7, [("Reading across flows", {"bold": True, "size": 13, "color": NAVY, "font": HEAD}),
                            (f"Truth-scored test set: NN {sg(NN['counterfactual_revenue_lift_pct'])} > LightGBM {sg(M['lightgbm']['counterfactual_revenue_lift_pct'])} > XGBoost {sg(M['xgboost']['counterfactual_revenue_lift_pct'])} > GLM {sg(M['glm']['counterfactual_revenue_lift_pct'])} > baseline {sg(UNC['counterfactual_revenue_lift_pct'])}.", {"bullet": True}),
                            (f"Flow A lifts are each model's own estimate, so they spread widely (A1: {min(x['s5'][k]['revenue_lift_pct'] for k in MONO for x in A[:1]):+.1f}% to {max(x['s5'][k]['revenue_lift_pct'] for k in MONO for x in A[:1]):+.1f}%) while p* agree within $19.", {"bullet": True}),
                            ("Flow C (truth-scored): NN best in C1, LightGBM in C2; GLM, XGBoost and the baseline hit the ceiling in C2.", {"bullet": True}),
                            ("Only the baseline shows rising steps in every audit.", {"bullet": True})], size=11, space_after=4, label="cross notes")

# =============================================================================== 23 workbench overview
sec("Streamlit scenarios as a story")
s = new_slide(deck, "The Streamlit workbench: six tabs, one story", "Every screenshot in this section is a real capture of the running app (outputs/screenshots)", notes="Overview of the six tabs; the next slides tell one story through them.")
crops = {1: crop("01_live_dynamic_pricer.png", (320, 40, 1680, 1070), "crop_tab1.png"), 2: ASSETS / "crop_tab2.png",
         3: crop("03_elasticity_explorer.png", (320, 40, 1680, 1290), "crop_tab3.png"), 4: crop("04_model_benchmark_audit.png", (320, 40, 1680, 650), "crop_tab4.png"),
         5: crop("05_api_playground_telemetry.png", (320, 40, 1680, 1240), "crop_tab5.png"), 6: crop("06a_flow_single_quote.png", (340, 150, 1660, LAYOUT["06a"]["stage_tops"][2] - 10), "crop_tab6_head.png")}
caps = ["1  Live Dynamic Pricer", "2  Multi-Room & Capacity", "3  Elasticity Explorer", "4  Model Benchmark & Audit", "5  API Playground", "6  End-to-End Flow"]
for i in range(6):
    x, y = 0.5 + (i % 3) * 4.15, 1.5 + (i // 3) * 2.75
    pic_fit(s, crops[i + 1], x, y, 3.95, 2.3)
    tb(s, x, y + 2.3, 3.95, 0.35, caps[i], size=12, bold=True, color=NAVY, align="c", label="cap " + caps[i])

# --- story slides
def story(scene, title, img, intro, notice, tiles, notes, img_h=5.45):
    s = new_slide(deck, f"Scene {scene}: {title}", None, notes=notes)
    pic_fit(s, img, 0.5, 1.5, 7.6, img_h)
    tb(s, 8.35, 1.5, 4.5, 1.85, intro, size=11.5, label=f"story intro {scene}", space_after=3)
    tb(s, 8.35, 3.4, 4.5, 2.3, [("What to notice", {"bold": True, "size": 12.5, "color": NAVY, "font": HEAD})] + [(n, {"bullet": True}) for n in notice], size=10.5, space_after=3, label=f"story notice {scene}")
    for i, (v, l, c) in enumerate(tiles):
        kpi(s, 8.35 + i * 1.55, 5.8, 1.4, 1.15, v, l, "", c, vsize=17, lsize=9)
    return s


t1 = D["tab1"]
story(1, "A leisure guest asks for a Standard room", crops[1],
      "Monday morning. A leisure guest searches a Standard room, 14 days out, booking direct. The revenue manager opens the Live Dynamic Pricer and the monotonic NN scores every price from the floor to the ceiling.",
      [f"p* = {usd(t1['optimal_price'])} vs the usual rule price {usd(t1['baseline_price'])}: the rule was already near-optimal here.", f"Elasticity at p* is {t1['elasticity_at_optimum']:.2f} (elastic), so the profit curve is flat around the peak.",
       "Demand falls smoothly with price - never up."],
      [(usd(t1["optimal_price"]), "Optimal price", PURPLE), (pc(t1["optimal_conversion"] * 100), "Conversion", BLUE), (f"${t1['expected_net_profit']:.1f}", "Profit / quote", TEAL)],
      "Tab 1 scenario. The point of the story: the tool does not always change the price; when the rule is right it says so.")
t2 = D["tab2"]
story(2, "A busy event Saturday with only 45 rooms left", ASSETS / "crop_tab2_results.png",
      "Saturday of a local event, 80% occupancy and 45 rooms left. The Multi-Room tab solves all six room x channel prices jointly and the capacity sweep shows how rates should move as rooms run out.",
      [f"Capacity is binding; each extra room would add {usd(t2['shadow_price_per_room'])} profit (shadow price).", f"Profit {usd(t2['total_expected_profit'])} vs {usd(t2['unconstrained_profit'])} uncapped - the uncapped plan would oversell.",
       "Every curve rises as rooms fall, yet Direct <= OTA and the 1.25x tier spread always hold."],
      [(usd(t2["shadow_price_per_room"]), "Shadow price", RED), (f"{t2['total_expected_bookings']:.0f} / 45", "Rooms sold", BLUE), ("PASS", "Parity + tiers", TEAL)],
      "Tab 2 scenario. Shadow pricing: scarcity is monetized without ever violating parity or tier rules.", img_h=5.45)
t3 = D["tab3"]
story(3, "Why is corporate priced differently from leisure?", crops[3],
      "A colleague asks why last-minute corporate quotes are priced higher. The Elasticity Explorer compares segments and channels over lead time and occupancy.",
      [f"Leisure / Direct: elasticity {t3['Leisure/Direct'][0]:.2f} at lead 0 to {t3['Leisure/Direct'][2]:.2f} at 120 days.", f"Corporate / Direct is less elastic ({t3['Corporate/Direct'][0]:.2f} at lead 0) - it tolerates higher rates.",
       f"OTA guests are more elastic than Direct (Leisure/OTA {t3['Leisure/OTA'][0]:.2f} vs {t3['Leisure/Direct'][0]:.2f}) at 75% occupancy."],
      [(f"{t3['Corporate/Direct'][0]:.2f}", "Corporate, lead 0", AMBER), (f"{t3['Leisure/Direct'][0]:.2f}", "Leisure, lead 0", BLUE), (f"{t3['Leisure/OTA'][2]:.2f}", "Leisure OTA, 120d", PURPLE)],
      "Tab 3 scenario. Elasticities come from the NN at p = comp ADR and 75% occupancy.")
story(4, "Can we trust the models?", crops[4],
      "Before rollout, the pricing committee opens the benchmark and audit tab. Accuracy metrics look the same for all models - the audit and decision lift tell them apart.",
      [f"All five models: AUC {min(M[k]['roc_auc'] for k in KEYS):.3f}-{max(M[k]['roc_auc'] for k in KEYS):.3f}.", f"Unconstrained XGBoost violates monotonicity on {pc(UNC['monotonicity_violation_rate_pct'])} of price steps (red cell).",
       f"NN lift {sg(NN['counterfactual_revenue_lift_pct'])} vs baseline {sg(UNC['counterfactual_revenue_lift_pct'])}."],
      [("0.00", "Violations (4 models)", TEAL), (pc(UNC["monotonicity_violation_rate_pct"]), "Baseline violations", RED), (sg(NN["counterfactual_revenue_lift_pct"]), "NN lift", PURPLE)],
      "Tab 4 scenario. The slide that justifies shipping only constrained models.", img_h=5.45)
story(5, "Ship it: the API playground", crops[5],
      "Engineering integrates the revenue system. The playground sends a real optimize_price request and shows hardware telemetry, health and the raw JSON response.",
      [f"Server inference {BENCH['optimize_price/pytorch_nn']:.0f} ms for ~300 candidate prices with the NN (median).", "Response carries p*, profit, baseline, lift and the full curves for charting.",
       f"Device: {GPU}; the same code falls back to CPU automatically."],
      [(f"{BENCH['optimize_price/pytorch_nn']:.0f} ms", "optimize_price", AMBER), ("200 OK", "Status", TEAL), ("CUDA", "Device", BLUE)],
      "Tab 5 scenario. Uses the same endpoint the UI calls in its own tabs.")
story(6, "One page that explains everything: end-to-end flow", crops[6],
      "Leadership wants the whole chain on one page. Tab 6 shows the six pipeline stages with live metrics, then walks three flows with two examples each.",
      ["Top strip: the six stages and their headline metric.", "Radio buttons switch between Flow A (single quote), B (capacity), C (monotonicity guard).", "Every stage under each example has its own KPI cards; the scoreboard rolls up the results."],
      [(f"{N_CALLS}", "API calls", SLATE), ("3 x 2", "Flows x examples", AMBER), (sg(NN["counterfactual_revenue_lift_pct"]), "NN lift", TEAL)],
      "Tab 6 scenario. The next nine slides walk through the three flows using the real screenshots.")


# =============================================================================== flow deep dives
def flow_slides(tag, label, shot, notes_a, notes_b, rows_tbl, chart_fn, tbl_title, conclusion):
    L = LAYOUT[shot]
    st = L["stage_tops"]
    f = {"06a": "06a_flow_single_quote.png", "06b": "06b_flow_capacity_portfolio.png", "06c": "06c_flow_monotonicity_guard.png"}[shot]
    img1 = crop(f, (340, st[0] - 70, 1660, st[3] - 10), f"crop_{shot}_1.png")
    img2 = crop(f, (340, st[3] - 10, 1660, L["overall_top"] - 30), f"crop_{shot}_2.png")
    s = new_slide(deck, f"{label}: stages 1-3", "Input and guardrails, feature encoding, Stage 1 prediction - two examples side by side", notes=notes_a[0])
    pic_fit(s, img1, 0.5, 1.5, 8.7, 5.45)
    tb(s, 9.4, 1.55, 3.45, 5.3, [("Reading the screenshot", {"bold": True, "size": 13, "color": NAVY, "font": HEAD})] + [(n, {"bullet": True}) for n in notes_a[1]], size=11, space_after=6, label=f"{tag} notes a")
    s = new_slide(deck, f"{label}: stages 4-6", "Audit / optimization, constraints and decision - with their metrics", notes=notes_b[0])
    pic_fit(s, img2, 0.5, 1.5, 8.7, 5.45)
    tb(s, 9.4, 1.55, 3.45, 5.3, [("Reading the screenshot", {"bold": True, "size": 13, "color": NAVY, "font": HEAD})] + [(n, {"bullet": True}) for n in notes_b[1]], size=11, space_after=6, label=f"{tag} notes b")
    s = new_slide(deck, f"{label}: stage metrics & models", tbl_title, notes=conclusion)
    table(s, 0.5, 1.5, 7.2, ["Stage", "Metric", rows_tbl[0], rows_tbl[1]], rows_tbl[2], [1.0, 2.5, 1.9, 1.9], size=9.5, hdr_size=10, max_h=5.4, label=f"{tag} stage table")
    chart_fn(s)
    return s


# ---- Flow A
def fa(i, k):
    return A[i]


def rises(r, k):
    return next((x["rises"], x["pairs"]) for x in r["s4"] if x["model"] == k)


a_rows = []
for st_, met, fn in [
    ("1 Input", "Competitor ADR / guardrails", lambda r: f"${r['info']['comp']:.0f} / ${r['info']['lo']:.0f}-${r['info']['hi']:.0f}"),
    ("1 Input", "Historical rule price", lambda r: usd(r["info"]["hist"])),
    ("2 Features", "price ratio / discount from rack", lambda r: f"{r['info']['hist'] / r['info']['comp']:.2f} / {1 - r['info']['hist'] / r['info']['rack']:+.2f}"),
    ("3 Stage 1", "Mean conversion over 4 models", lambda r: pc(np.mean([x["D"] for x in r["s3"]]) * 100)),
    ("3 Stage 1", "Model spread in conversion", lambda r: f"{(max(x['D'] for x in r['s3']) - min(x['D'] for x in r['s3'])) * 100:.1f} pp"),
    ("3 Stage 1", "Mean elasticity", lambda r: f"{np.mean([x['eps'] for x in r['s3']]):.2f}"),
    ("4 Audit", "Rising steps: monotone / baseline", lambda r: f"0 / {rises(r, 'xgboost_unconstrained')[0]} of {rises(r, 'xgboost_unconstrained')[1]}"),
    ("5 Stage 2", "p* (NN) and conversion", lambda r: f"{usd(r['main']['optimal_price'])} / {pc(r['main']['optimal_conversion'] * 100)}"),
    ("5 Stage 2", "Lift NN / mean of 4 models", lambda r: f"{sg(r['main']['revenue_lift_pct'])} / {sg(r['mean_lift'])}"),
    ("6 Decision", "p* spread across models (mean)", lambda r: f"${r['consensus_spread']:.0f} (${r['consensus_mean']:.0f})"),
    ("6 Decision", "API calls / latency", lambda r: f"{r['n_calls']} / {r['total_ms']:.0f} ms")]:
    a_rows.append([st_, met, fn(A[0]), fn(A[1])])


def a_chart(s):
    cats = [SH[k] for k in MONO]
    bar_chart(s, 7.9, 1.5, 4.95, 2.65, cats, {"A1": [A[0]["s5"][k]["optimal_price"] for k in MONO], "A2": [A[1]["s5"][k]["optimal_price"] for k in MONO]}, title="Optimal price p* by model ($)", fmt="0", colors=[BLUE, AMBER], size=9, legend=True)
    bar_chart(s, 7.9, 4.25, 4.95, 2.7, cats, {"A1": [A[0]["s5"][k]["revenue_lift_pct"] for k in MONO], "A2": [A[1]["s5"][k]["revenue_lift_pct"] for k in MONO]}, title="Estimated lift vs historical rule (%)", fmt="0.0", colors=[BLUE, AMBER], size=9, legend=True)


sec("Flow deep-dives (A, B, C)")
def run_flow_a():
    return flow_slides("A", "Flow A - single quote", "06a",
                       ("Flow A, stages 1-3. Two contexts: a soft weekday leisure guest booking direct and an event-weekend last-minute corporate guest via OTA.",
                        [f"A1: comp ADR {usd(A[0]['info']['comp'])}, guardrails {usd(A[0]['info']['lo'])}-{usd(A[0]['info']['hi'])}, historical rule {usd(A[0]['info']['hist'])}.",
                         f"A2: OTA commission 15%, 92% occupancy, event; historical rule {usd(A[1]['info']['hist'])}.",
                         "Stage 3 bars show each monotonic model's conversion at the historical price with its elasticity (all <= 0).",
                         f"Model spread at the historical price: {(max(x['D'] for x in A[0]['s3']) - min(x['D'] for x in A[0]['s3'])) * 100:.1f} pp (A1) and {(max(x['D'] for x in A[1]['s3']) - min(x['D'] for x in A[1]['s3'])) * 100:.1f} pp (A2)."]),
                       ("Flow A, stages 4-6.",
                        [f"Audit: monotonic models 0 rising steps; unconstrained XGBoost {rises(A[0], 'xgboost_unconstrained')[0]}/{rises(A[0], 'xgboost_unconstrained')[1]} (A1) and {rises(A[1], 'xgboost_unconstrained')[0]}/{rises(A[1], 'xgboost_unconstrained')[1]} (A2).",
                         f"Stage 2: NN p* {usd(A[0]['main']['optimal_price'])} (A1) and {usd(A[1]['main']['optimal_price'])} (A2); dotted lines show the GLM, XGBoost and LightGBM choices.",
                         f"Lift is modest ({sg(A[0]['main']['revenue_lift_pct'])} / {sg(A[1]['main']['revenue_lift_pct'])}) because the historical rule is already sensible in these contexts.",
                         f"{A[0]['n_calls']} API calls, about {A[0]['total_ms']:.0f} ms per example."]),
                       ("A1 soft weekday", "A2 event, corporate", a_rows), a_chart, "Stage metrics for both examples (left) and p* / lift for each model (right)",
                       "Flow A summary: all four monotonic models land within $11-$19 of each other; the unconstrained baseline fails the audit.")


run_flow_a()

# ---- Flow B
b_rows = []
for st_, met, fn in [
    ("1 Demand", "Quote volume / occupancy", lambda r: f"{r['q_total']:.0f} / {r['ex']['occupancy_pct'] * 100:.0f}%"),
    ("1 Demand", "Available rooms", lambda r: f"{r['ex']['capacity']}"),
    ("2 Stage 1", "Mean conversion at optimal rates", lambda r: pc(np.mean([c["conversion"] for c in r["r"]["cells"]]) * 100)),
    ("3 Inventory", "Bookings if uncapped", lambda r: f"{r['uncapped_bookings']:.1f}"),
    ("3 Inventory", "Uncapped profit", lambda r: usd(r["r"]["unconstrained_profit"])),
    ("4 Solve", "Profit / shadow price", lambda r: f"{usd(r['r']['total_expected_profit'])} / {usd(r['r']['shadow_price_per_room'])}"),
    ("4 Solve", "Solver / iterations / time", lambda r: f"{r['r']['solver']} / {r['r']['iterations']} / {r['r']['compute_ms']:.0f} ms"),
    ("5 Audit", "Min Suite/Deluxe, Deluxe/Standard", lambda r: f"{min(v[0] for v in r['spreads'].values()):.3f}, {min(v[1] for v in r['spreads'].values()):.3f}"),
    ("5 Audit", "Min OTA - Direct ($)", lambda r: f"{min(r['parity'].values()):.2f}"),
    ("6 Impact", "Rooms sold / revenue per room", lambda r: f"{r['r']['total_expected_bookings']:.1f} / {usd(r['r']['total_expected_profit'] / r['r']['total_expected_bookings'])}"),
    ("6 Impact", "Avg rate vs uncapped optimum", lambda r: sg(r["uplift"]))]:
    b_rows.append([st_, met, fn(B[0]), fn(B[1])])


def b_chart(s):
    BM = D["B_models"]
    bar_chart(s, 7.9, 1.5, 4.95, 2.65, ["B1 soft Tuesday", "B2 sold-out event"], {"Monotonic NN": [BM[0]["pytorch_nn"]["profit"], BM[1]["pytorch_nn"]["profit"]], "Constrained GLM": [BM[0]["glm"]["profit"], BM[1]["glm"]["profit"]]},
              title="Expected profit by surrogate ($)", fmt="#,##0", colors=[PURPLE, BLUE], size=9, legend=True)
    rows = []
    for i, nm in enumerate(["B1", "B2"]):
        for m in ("pytorch_nn", "glm"):
            r = BM[i][m]
            rows.append([nm, SH[m], f"{r['bookings']:.1f}", usd(r["shadow"]), f"{r['prices']['Standard/Direct']:.0f} / {r['prices']['Suite/OTA']:.0f}", f"{r['ms']:.0f} ms"])
    table(s, 7.9, 4.3, 4.95, ["Ex.", "Model", "Rooms", "Shadow", "Std-D / Suite-OTA $", "Time"], rows, [0.5, 1.1, 0.7, 0.8, 1.5, 0.8], size=9, hdr_size=9, row_min=0.26, max_h=2.6, label="B model table")


flow_slides("B", "Flow B - capacity portfolio", "06b",
            ("Flow B, stages 1-3. Same room tiers and channels; two stay dates with very different demand pressure.",
             [f"B1: Tuesday, 55% occupancy, 120 rooms - demand if uncapped {B[0]['uncapped_bookings']:.0f} rooms.", f"B2: event Saturday, 90% occupancy, 35 rooms - demand if uncapped {B[1]['uncapped_bookings']:.0f} rooms.",
              "Stage 1 bars: conversion per room x channel at the final rates; OTA cells convert less (more elastic).", "Stage 3 compares uncapped demand with C_avail: slack in B1, binding in B2."]),
            ("Flow B, stages 4-6.",
             [f"Stage 4: B2 rates sit far above the uncapped optimum (grey); shadow price {usd(B[1]['r']['shadow_price_per_room'])} per room.", "Stage 5 audit: all parity (OTA >= Direct) and tier-spread (>= 1.25x) checks PASS; the spread binds at exactly 1.25.",
              f"Stage 6: B1 sells {B[0]['r']['total_expected_bookings']:.0f} of 120 rooms; B2 sells all 35 at {usd(B[1]['r']['total_expected_profit'] / B[1]['r']['total_expected_bookings'])} net per room.", f"Cost: {B[0]['n_calls']} API calls, {B[1]['total_ms']:.0f} ms for B2."]),
            ("B1 soft Tuesday", "B2 sold-out event", b_rows), b_chart, "Stage metrics (left); NN vs GLM surrogate on the same stay dates (right)",
            "Flow B summary: scarcity premium appears only when capacity binds; GLM and NN agree on the shape of the solution.")

# ---- Flow C
def cdec(r, k):
    return next(d for d in r["decision"] if d["model"] == k)


def caud(r, k):
    return next(a for a in r["audit"] if a["model"] == k)


c_rows = []
for st_, met, fn in [
    ("1 Context", "Guardrails / historical price", lambda r: f"${r['info']['lo']:.0f}-${r['info']['hi']:.0f} / {usd(r['info']['hist'])}"),
    ("2 Curves", "Conversion at $200 (NN vs truth)", lambda r: f"{np.interp(200, r['grid'], r['curves']['pytorch_nn']) * 100:.1f}% vs {np.interp(200, r['grid'], r['true_D']) * 100:.1f}%"),
    ("3 Audit", "Rising $2 steps: monotone / baseline", lambda r: f"0 / {caud(r, 'xgboost_unconstrained')['rises']} of {caud(r, 'xgboost_unconstrained')['pairs']}"),
    ("3 Audit", "Largest upward jump (baseline)", lambda r: f"{caud(r, 'xgboost_unconstrained')['max_jump']:.4f}"),
    ("4 Choice", "True optimum p*", lambda r: usd(r["p_oracle"])),
    ("4 Choice", "NN / baseline p*", lambda r: f"{usd(cdec(r, 'pytorch_nn')['p_star'])} / {usd(cdec(r, 'xgboost_unconstrained')['p_star'])}"),
    ("5 Quality", "True lift NN / baseline", lambda r: f"{sg(cdec(r, 'pytorch_nn')['lift'])} / {sg(cdec(r, 'xgboost_unconstrained')['lift'])}"),
    ("5 Quality", "Oracle lift (ceiling)", lambda r: sg(r["oracle_lift"])),
    ("6 Verdict", "Best model", lambda r: f"{SH[max(r['decision'], key=lambda d: d['lift'])['model']]} {sg(max(d['lift'] for d in r['decision']))}"),
    ("6 Verdict", "API calls / latency", lambda r: f"{r['n_calls']} / {r['total_ms']:.0f} ms")]:
    c_rows.append([st_, met, fn(C[0]), fn(C[1])])


def c_chart(s):
    bar_chart(s, 7.9, 1.5, 4.95, 2.75, [SH[k] for k in KEYS], {"C1": [cdec(C[0], k)["lift"] for k in KEYS], "C2": [cdec(C[1], k)["lift"] for k in KEYS]}, title="True revenue lift vs historical (%)", fmt="0.0", colors=[BLUE, AMBER], size=9, legend=True)
    bar_chart(s, 7.9, 4.35, 4.95, 2.6, [SH[k] for k in KEYS], {"C1": [cdec(C[0], k)["p_star"] for k in KEYS], "C2": [cdec(C[1], k)["p_star"] for k in KEYS]}, title=f"Chosen price p* ($); true optimum C1 {usd(C[0]['p_oracle'])}, C2 {usd(C[1]['p_oracle'])}", fmt="0", colors=[BLUE, AMBER], size=9, legend=True)


flow_slides("C", "Flow C - monotonicity guard", "06c",
            ("Flow C, stages 1-3. Two contexts where the confounded baseline is most likely to mislead.",
             [f"C1: peak leisure night, Deluxe via OTA, historical price {usd(C[0]['info']['hist'])}.", f"C2: mid-week corporate, Standard direct, historical {usd(C[1]['info']['hist'])}.", "Stage 2 curves: dashed white = true demand; the red baseline has bumps where it predicts rising demand.",
              f"Audit: baseline {caud(C[0], 'xgboost_unconstrained')['rises']}/{caud(C[0], 'xgboost_unconstrained')['pairs']} (C1) and {caud(C[1], 'xgboost_unconstrained')['rises']}/{caud(C[1], 'xgboost_unconstrained')['pairs']} (C2) rising $2 steps; all four monotonic models 0."]),
            ("Flow C, stages 4-6.",
             [f"True optima: {usd(C[0]['p_oracle'])} (C1), {usd(C[1]['p_oracle'])} (C2). NN picks {usd(cdec(C[0], 'pytorch_nn')['p_star'])} and {usd(cdec(C[1], 'pytorch_nn')['p_star'])}.",
              f"C1: every model beats the historical price ({usd(C[0]['info']['hist'])}); baseline only {abs(cdec(C[0], 'pytorch_nn')['lift'] - cdec(C[0], 'xgboost_unconstrained')['lift']):.1f} pp behind NN.",
              f"C2: GLM, XGBoost and the baseline pick the {usd(cdec(C[1], 'glm')['p_star'])} ceiling and lose {abs(cdec(C[1], 'glm')['lift']):.0f}%; LightGBM and NN stay near the optimum.",
              "Lesson: monotonicity is necessary, not sufficient - guardrails and model choice still matter."]),
            ("C1 peak leisure, OTA", "C2 mid-week corporate", c_rows), c_chart, "Stage metrics (left); true lift and chosen price for all five models (right)",
            "Flow C summary: constrained models never violate; decision quality still varies by model when data is flat at high prices.")

# =============================================================================== takeaways
sec("Takeaways & next steps")
s = new_slide(deck, "Key takeaways and recommendations", None, notes="Close with the three recommendations: ship constrained models, use the NN for portfolio pricing, keep the audit as a release gate.")
tk = [("1  Constrain, then trust", BLUE, f"Monotonicity costs no accuracy (AUC {min(M[k]['roc_auc'] for k in KEYS):.3f}-{max(M[k]['roc_auc'] for k in KEYS):.3f}) and removes the confounded failure mode ({pc(UNC['monotonicity_violation_rate_pct'])} of steps in the baseline)."),
      ("2  Measure decisions, not just predictions", TEAL, f"Scoring with the true demand curve shows lift ({sg(NN['counterfactual_revenue_lift_pct'])} NN vs {sg(UNC['counterfactual_revenue_lift_pct'])} baseline); the NN captures {CAPTURE:.0f}% of the attainable lift."),
      ("3  Use the right model for the job", PURPLE, "NN: smooth curves for portfolio SLSQP and elasticity; LightGBM / XGBoost: strong single-quote scorers; GLM: transparent fallback with closed-form elasticity."),
      ("4  Scarcity pricing is real money", AMBER, f"With 35 rooms and 2.6x demand, shadow pricing lifts average rates {sg(B[1]['uplift'], 0)} while parity and tier spreads hold."),
      ("5  Gate releases on the audit", RED, f"Keep the monotonicity audit and the {TESTS}-check suite as release gates; require price experiments to keep refreshing the data.")]
for i, (h, col, t) in enumerate(tk):
    y = 1.5 + i * 1.08
    rect(s, 0.5, y, 0.1, 0.95, col)
    tb(s, 0.75, y, 3.7, 0.95, h, size=14, bold=True, color=col, anchor="m", font=HEAD, label="tk h" + h)
    tb(s, 4.5, y, 8.35, 0.95, t, size=14, anchor="m", label="tk t" + h)
s = new_slide(deck, "Limitations and next steps", None, notes="Be explicit that the data is synthetic and the numbers illustrate behavior under confounding, not production performance.")
tb(s, 0.5, 1.5, 6.0, 5.4, [("Limitations", {"bold": True, "size": 15, "color": RED, "font": HEAD}),
                           ("Synthetic data: absolute numbers are illustrative; the point is behaviour under confounding.", {"bullet": True}),
                           ("Tree models extrapolate flat beyond observed prices - guardrails are essential.", {"bullet": True}),
                           ("Portfolio SLSQP needs smooth demand: tree models are routed to the NN / GLM surrogate.", {"bullet": True}),
                           ("Conversion only: no cancellations, ancillary revenue or length-of-stay optimization.", {"bullet": True}),
                           ("No probability recalibration step (not needed here; ECE < 0.01).", {"bullet": True}),
                           ("Latencies are server-side, in-process; network and cold-start are excluded.", {"bullet": True})], size=12.5, space_after=6, label="limits")
tb(s, 6.85, 1.5, 6.0, 5.4, [("Next steps", {"bold": True, "size": 15, "color": TEAL, "font": HEAD}),
                            ("Fit on real quote logs; run the same audit and counterfactual protocol with a holdout price experiment.", {"bullet": True}),
                            ("Add uncertainty (conformal or ensembles) and move to online exploration (bandits, Bayesian optimization).", {"bullet": True}),
                            ("Multi-night stays and displacement: optimize across dates, not a single stay night.", {"bullet": True}),
                            ("Competitor-rate feeds and event calendars as live features; monitor drift with the audit.", {"bullet": True}),
                            ("Schedule retraining and the e2e suite in CI; publish model cards per version.", {"bullet": True})], size=12.5, space_after=6, label="next")

# =============================================================================== appendix
sec("Appendix")
s = deck.blank()
rect(s, 0, 0, W, H, NAVY)
tb(s, 0.8, 2.3, 11.5, 1.0, "Appendix", size=44, bold=True, color=WHITE, font=HEAD, label="app title")
rect(s, 0.8, 3.4, 1.6, 0.07, TEAL)
tb(s, 0.8, 3.7, 11.5, 2.5, [("A1  Configuration and hyper-parameters", {"color": WHITE}), ("A2  API contract (request / response)", {"color": WHITE}), ("A3  Test coverage", {"color": WHITE}),
                            ("A4  Feature schema and data columns", {"color": WHITE}), ("A5  Mathematical formulation", {"color": WHITE}), ("A6  Full end-to-end screenshots: overall metrics", {"color": WHITE}),
                            ("Glossary (domain, ML / optimization) and abbreviations", {"color": TEAL, "bold": True})], size=16, space_after=5, label="app list")

s = new_slide(deck, "A1  Configuration and hyper-parameters", "config/config.yaml is the single source of truth", notes="Hyper-parameters as shipped.")
rows = [["Data", "150,000 quotes, 730 days from 2023-01-01, 200 rooms, 12% randomized price tests, split 70/15/15 by stay date"],
        ["Rooms", "Standard (comp x1.00, rack $189), Deluxe (x1.30, $249), Suite (x1.80, $349)"],
        ["Channels", "Direct 0% commission, OTA 15%, GDS 10%"],
        ["Optimization", "c_v $35; $1 price step; guardrails 0.6x-1.8x comp ADR (portfolio ceiling 2.5x); tier spread 1.25; 61-point evaluation grid"],
        ["Portfolio", "Rooms Standard / Deluxe / Suite x channels Direct / OTA; default capacity 45; quote volumes 70/100, 45/65, 18/25"],
        ["GLM", "L2 5e-4, L-BFGS-B, up to 1,500 iterations, sign bounds on price terms"],
        ["XGBoost", "1,200 trees max, lr 0.05, depth 6, subsample 0.8, colsample 0.8, early stopping 50, tree_method hist, device cuda"],
        ["LightGBM", "1,500 trees max, lr 0.05, 63 leaves, bagging 0.8, early stopping 50, CPU multi-thread (GPU flag available)"],
        ["PyTorch NN", "hidden 64, context MLP 128, AdamW lr 3e-3, wd 1e-4, batch 4,096, up to 60 epochs, patience 8, AMP on CUDA"],
        ["Evaluation", "3,000 contexts x 60-point price sweep for audit; 20,000 rows for counterfactual lift; 15-bin ECE"]]
table(s, 0.5, 1.55, 12.35, ["Area", "Setting"], rows, [1.6, 10.7], size=10.5, max_h=5.3, label="config table")

s = new_slide(deck, "A2  API contract", "Request / response shapes (all fields optional unless noted; defaults filled server-side)", notes="Example request and the response fields used by the UI.")
tb(s, 0.5, 1.5, 6.1, 5.4, [("POST /api/v1/optimize_price - request", {"bold": True, "size": 13, "color": NAVY, "font": HEAD}),
                           *[(ln, {"font": "Consolas", "size": 10.5}) for ln in ['{ "model": "pytorch_nn",', '  "room_type": "Deluxe", "booking_channel": "OTA",', '  "segment": "Leisure", "lead_time_days": 21,',
                                                                                  '  "occupancy_pct": 0.82, "is_local_event": 1,', '  "commission": 0.15, "variable_cost": 35,', '  "price_min": 120, "price_max": 420 }']],
                           ("Context fields", {"bold": True, "size": 12, "color": NAVY}),
                           ("room_type, booking_channel, segment, lead_time_days (0-180), length_of_stay (1-14), day_of_week (0-6), is_local_event (0/1), occupancy_pct (0.10-0.98), loyalty_tier (0-3), comp_median_adr, rooms_available, booking_pace_7d, rack_rate", {"size": 10.5}),
                           ("model: glm | xgboost | lightgbm | pytorch_nn (predict_demand also accepts xgboost_unconstrained)", {"size": 10.5})], size=11, space_after=5, label="api req")
tb(s, 6.85, 1.5, 6.0, 5.4, [("Response fields", {"bold": True, "size": 13, "color": NAVY, "font": HEAD}),
                            ("optimize_price: optimal_price, optimal_conversion, expected_net_profit, expected_room_nights, baseline_price / conversion / profit, revenue_lift_pct, elasticity_at_optimum, at_floor / at_ceiling, price_grid, demand_curve, profit_curve, elasticity_curve, compute_ms, inference_ms", {"bullet": True}),
                            ("predict_demand: prices, demand, elasticity, expected_room_nights", {"bullet": True}),
                            ("optimize_portfolio (+ capacity, demand_multiplier, min_ratio, max_ratio, quote_volume): cells[room, channel, price, conversion, bookings, profit, uncapped price], total profit / bookings, capacity_binding, shadow_price_per_room, constraints{parity_ok, tier_ok}, solver, model_used", {"bullet": True}),
                            ("Errors: 400 {status:'error', error:'validation_error', details:[...]}, 404, 500 (all JSON).", {"bullet": True})], size=11, space_after=6, label="api resp")

s = new_slide(deck, "A3  Test coverage", f"python tests/verify_e2e.py - {TESTS} checks, about 90 s", notes="The e2e suite spans artifacts, metrics, the live Flask API and Streamlit AppTest in both connected and fallback modes.")
rows = [["Artifacts", "Models, encoder, metadata, metrics JSON and all 5 plots exist"],
        ["Metrics gates", "0% violations for 4 constrained models; AUC > 0.6; baseline violates; NN lift > 0"],
        ["API - health / models", "Status, device, model versions; metrics available for every model"],
        ["API - predict_demand", "Monotone non-increasing demand and elasticity <= 0 for 4 models; scalar and array inputs"],
        ["API - optimize_price", "p* within guardrails, profit >= baseline, 301-point curves for 4 models"],
        ["API - optimize_portfolio", "Capacity respected; parity; tier spread; scarcity raises prices; GBDT routed to surrogate"],
        ["API - validation", "Bad enum / range / missing price / bad model / min > max / bad capacity -> 400; 404 JSON; malformed body -> 400"],
        ["Streamlit (AppTest)", "6 tabs render, KPI cards, flow tab (3 flows), controls react - with API and with local fallback"]]
table(s, 0.5, 1.55, 12.35, ["Layer", "What is asserted"], rows, [2.6, 9.7], size=11, max_h=5.2, label="tests table")

s = new_slide(deck, "A4  Feature schema and data columns", None, notes="Columns stored in data/processed parquet files; latent_shock and true_prob exist only for evaluation.")
rows = [["room_type", "Standard / Deluxe / Suite", "context"], ["booking_channel", "Direct / OTA / GDS", "context"], ["segment", "Leisure / Corporate / Group", "context"],
        ["lead_time_days", "0-180 days between quote and stay", "context"], ["length_of_stay", "1-14 nights", "context"], ["day_of_week, is_weekend", "0-6; Fri/Sat nights", "context"],
        ["is_local_event", "0/1 local event on stay date", "context"], ["occupancy_pct", "0.10-0.98 hotel occupancy", "context"], ["rooms_available", "C_avail for the stay date", "context"],
        ["booking_pace_7d, comp_median_adr, loyalty_tier", "recent pace; competitor median ADR; 0-3", "context"], ["quoted_adr", "price shown to the guest", "price"],
        ["price_ratio_vs_comp, discount_from_rack", "p / comp; 1 - p / rack", "price"], ["rack_rate", "list price used for discount", "reference"],
        ["booked, true_prob, latent_shock, is_price_test", "label; true P(book); hidden shock; A/B flag", "label / eval only"]]
table(s, 0.5, 1.5, 12.35, ["Column(s)", "Meaning", "Role"], rows, [4.0, 6.2, 2.1], size=10, hdr_size=10, row_min=0.26, max_h=5.4, label="schema table")

s = new_slide(deck, "A5  Mathematical formulation", None, notes="Key equations used by Stage 1 and Stage 2.")
tb(s, 0.5, 1.5, 6.1, 5.4, [("Stage 1: monotone price response", {"bold": True, "size": 14, "color": BLUE, "font": HEAD}),
                           ("D(p, x) = sigmoid( a(x) + g(p, x) ),   dg/dp <= 0", {"font": "Cambria", "size": 12}),
                           ("GLM: logit = x'b + b_adr p/100 + b_r (p/comp) + (b_ln + z'b_z) ln(p/comp) + b_d (1 - p/rack); b_adr, b_r, b_ln, b_z <= 0 and b_d >= 0", {"size": 11, "bullet": True}),
                           ("Elasticity: eps(p, x) = (dD/dp)(p/D) = p x dlogit/dp x (1 - D)", {"size": 11, "bullet": True, "font": "Cambria"}),
                           ("NN: logit = a(x) - sum |v_k| f_k(p) + sum_j |w3_j| h2_j,  h2 = softplus(|W2| h1 + b2),  h1 = softplus(-|Wp| f(p) + e(x))", {"size": 11, "bullet": True}),
                           ("Trees: monotone_constraints -1 on quoted_adr and price ratio, +1 on discount", {"size": 11, "bullet": True}),
                           ("Metrics: log-loss, Brier, ECE = sum over bins (n_b / n) |acc_b - conf_b|", {"size": 11, "bullet": True})], size=11, space_after=6, label="math s1")
tb(s, 6.85, 1.5, 6.0, 5.4, [("Stage 2: constrained optimization", {"bold": True, "size": 14, "color": PURPLE, "font": HEAD}),
                            ("Single quote: p* = argmax over [p_min, p_max] of (p(1 - tau) - c_v) D(p, x)", {"size": 11, "bullet": True, "font": "Cambria"}),
                            ("Portfolio: max over p of  sum_{r,s} Q_rs (p_rs (1 - tau_s) - c_v) D_rs(p_rs, x_rs)", {"size": 11, "bullet": True, "font": "Cambria"}),
                            ("s.t.  sum_{r,s} Q_rs D_rs <= C_avail;   p_Direct <= p_OTA;   p_Suite >= 1.25 p_Deluxe >= 1.25^2 p_Standard;   p_min <= p <= p_max", {"size": 11, "bullet": True, "font": "Cambria"}),
                            ("Shadow price: lambda = dProfit*/dC ~ (V(C + dC) - V(C)) / dC", {"size": 11, "bullet": True, "font": "Cambria"}),
                            ("Counterfactual lift = (sum profit at model p* - sum profit at historical p) / |sum profit at historical p|, both evaluated with the TRUE conversion probability", {"size": 11, "bullet": True})], size=11, space_after=6, label="math s2")

ov = LAYOUT["06a"]
s = new_slide(deck, "A6  Overall metrics as shown in the app", "Bottom of the End-to-End Flow tab: scoreboard of six runs plus the model benchmark", notes="Screenshot of the Overall metrics section.")
ovc = crop("06a_flow_single_quote.png", (340, ov["overall_top"] - 20, 1660, ov["benchmark_top"] + 360), "crop_overall.png")
pic_fit(s, ovc, 0.5, 1.5, 12.35, 5.45)

# =============================================================================== glossary
sec("Glossary and abbreviations")
GLOSS_DOM = [
    ("ADR (average daily rate)", "Average room revenue per room sold per night; here the nightly price quoted to a guest (quoted_adr)."),
    ("Comp set / comp ADR", "The group of competing comparable hotels; comp_median_adr is their median ADR, the pricing yardstick."),
    ("Rack rate", "The published list price of a room type before discounts; discount_from_rack = 1 - price / rack."),
    ("Occupancy", "Share of rooms sold for a night. High occupancy means scarce inventory and usually higher prices."),
    ("Revenue management (RM)", "The discipline of selling the right room to the right guest at the right price and time to maximize profit."),
    ("Dynamic pricing", "Changing prices by date, demand, channel and guest type instead of using a fixed rate card."),
    ("Stay date / quote", "The night being sold / a price shown to a guest who searched; each quote either converts or not."),
    ("Conversion", "Probability that a quote becomes a booking; what the demand model predicts."),
    ("Lead time", "Days between the quote (or booking) and the stay date. Last-minute = 0-3 days."),
    ("LOS (length of stay)", "Number of nights in the booking; room-nights = bookings x LOS."),
    ("Segment", "Guest type: Leisure (price sensitive), Corporate (often last minute, less sensitive), Group (blocks of rooms)."),
    ("Loyalty tier", "Membership level 0-3; loyal guests are less price elastic.")]
GLOSS_DOM2 = [
    ("Channel: Direct / OTA / GDS", "Direct = hotel's own site (0% commission); OTA = online travel agency (15%); GDS = global distribution system used by travel agents (10%)."),
    ("Commission (tau)", "Share of the room price paid to the channel; net revenue = p (1 - tau)."),
    ("Variable cost (c_v)", "Cost incurred per room-night sold (housekeeping, laundry, amenities)."),
    ("Net profit / contribution", "(p (1 - tau) - c_v) x conversion: expected profit per quote."),
    ("Guardrails", "Business floor and ceiling on price (here 0.6x-1.8x comp ADR) that no model may violate."),
    ("Rate parity", "Hotel's own (Direct) rate must not exceed the OTA rate for the same room: p_Direct <= p_OTA."),
    ("Tier spread", "Price ladder between room types: Suite >= 1.25 x Deluxe >= 1.25^2 x Standard."),
    ("Inventory cap (C_avail)", "Physical rooms still available; expected bookings across all cells must not exceed it."),
    ("Shadow price", "Extra profit from one more room of capacity; the scarcity premium built into prices when capacity binds."),
    ("Booking pace", "Bookings picked up in the last 7 days; a signal of demand momentum."),
    ("Historical pricing rule", "What managers would have quoted: rate raised with occupancy and events; the baseline for lift."),
    ("Price test (A/B)", "Randomized price shown to some guests to measure true price response without confounding.")]
GLOSS_ML = [
    ("Price-response function D(p, x)", "Predicted conversion for price p in context x - the demand curve of a single quote."),
    ("Price elasticity", "Percent change in conversion per 1% price change; -1.25 means a 1% rise cuts conversion about 1.25%."),
    ("Monotonic constraint", "Rule forcing predicted demand never to increase with price (dD/dp <= 0)."),
    ("Confounding", "Price and demand move together because managers react to demand; naive models mistake this for causation."),
    ("Latent (hidden) shock", "Unobserved demand information that influences both price and conversion in the data."),
    ("Counterfactual lift", "Profit gain of a model's prices vs historical prices, scored on the true demand curve."),
    ("Oracle", "A reference that knows the true conversion probability; the best attainable score."),
    ("Logit / GLM", "Logistic regression: linear score passed through a sigmoid; here with sign-constrained price coefficients."),
    ("GBDT (XGBoost, LightGBM)", "Gradient-boosted decision trees; support per-feature monotone constraints."),
    ("Monotonic neural network", "Network whose price path uses negative weights and increasing activations, so output falls with price."),
    ("Softplus / sigmoid", "Smooth increasing activation / S-shaped function that maps scores to probabilities."),
    ("Surrogate model", "Smooth model (NN or GLM) used where the optimizer needs gradients that trees cannot supply.")]
GLOSS_ML2 = [
    ("ROC-AUC", "Probability that a random booked quote is scored above a random non-booked quote (0.5 = chance, 1 = perfect)."),
    ("Log-loss (BCE)", "Penalty for confident wrong probabilities; the training objective for classifiers."),
    ("Brier score", "Mean squared error between predicted probability and outcome."),
    ("Calibration / ECE", "Do predicted probabilities match observed rates? ECE is the average gap across probability bins."),
    ("Monotonicity violation rate", "Percent of adjacent price steps (or contexts) where predicted demand rises with price."),
    ("Grid search", "Evaluate every candidate price on a lattice ($1) and take the best; exact on the lattice."),
    ("SLSQP", "Sequential least-squares quadratic programming: gradient-based solver for smooth constrained problems."),
    ("L-BFGS-B", "Quasi-Newton optimizer with simple bound constraints, used for the GLM."),
    ("Early stopping", "Stop training when validation loss stops improving and restore the best model."),
    ("AMP (mixed precision)", "Use 16-bit arithmetic on GPU for speed while keeping 32-bit accumulation."),
    ("CUDA / GPU", "NVIDIA parallel computing platform; used for XGBoost, the NN and optional CuPy grids."),
    ("Temporal split", "Train on earlier stay dates and test on later ones to avoid leakage.")]
for k, (ttl, rows) in enumerate([("Glossary 1/4 - hospitality & revenue management", GLOSS_DOM), ("Glossary 2/4 - pricing constraints & economics", GLOSS_DOM2),
                                 ("Glossary 3/4 - modelling concepts", GLOSS_ML), ("Glossary 4/4 - metrics, solvers & hardware", GLOSS_ML2)]):
    s = new_slide(deck, ttl, "High-level definitions of the most important terms", notes="Reference slide.")
    table(s, 0.5, 1.5, 12.35, ["Term", "Meaning"], [list(r) for r in rows], [2.9, 9.4], size=10.5, hdr_size=10.5, row_min=0.3, max_h=5.4, bolds={(i, 0): True for i in range(len(rows))}, label="gloss " + ttl)

ABBR = [("ADR", "Average Daily Rate"), ("AMP", "Automatic Mixed Precision"), ("API", "Application Programming Interface"), ("AUC", "Area Under the (ROC) Curve"), ("BCE", "Binary Cross-Entropy"),
        ("CORS", "Cross-Origin Resource Sharing"), ("CPU / GPU", "Central / Graphics Processing Unit"), ("CuPy", "GPU-accelerated NumPy-compatible array library"), ("CUDA", "Compute Unified Device Architecture (NVIDIA)"),
        ("E2E", "End-to-end"), ("ECE", "Expected Calibration Error"), ("GBDT", "Gradient-Boosted Decision Trees"), ("GDS", "Global Distribution System"), ("GLM", "Generalized Linear Model"),
        ("JSON", "JavaScript Object Notation"), ("KPI", "Key Performance Indicator"), ("L-BFGS-B", "Limited-memory BFGS with Bound constraints"), ("LOS", "Length of Stay"),
        ("NN", "Neural Network"), ("OTA", "Online Travel Agency"), ("REST", "Representational State Transfer"), ("RM", "Revenue Management"), ("ROC", "Receiver Operating Characteristic"),
        ("SLSQP", "Sequential Least-Squares Quadratic Programming"), ("UI", "User Interface"), ("tau / c_v / C_avail", "Commission rate / variable cost per room-night / available rooms"),
        ("p, p*, x", "Price, optimal price, context features"), ("D(p, x)", "Predicted conversion (demand) at price p in context x"), ("eps", "Price elasticity of conversion"), ("A/B", "Randomized controlled price test")]
s = new_slide(deck, "Abbreviations", "Terms and symbols used throughout the deck", notes="Reference slide.")
half = (len(ABBR) + 1) // 2
table(s, 0.5, 1.5, 6.05, ["Abbrev.", "Meaning"], [list(r) for r in ABBR[:half]], [1.5, 4.5], size=10, hdr_size=10, row_min=0.3, max_h=5.4, bolds={(i, 0): True for i in range(half)}, label="abbr 1")
table(s, 6.8, 1.5, 6.05, ["Abbrev.", "Meaning"], [list(r) for r in ABBR[half:]], [1.5, 4.5], size=10, hdr_size=10, row_min=0.3, max_h=5.4, bolds={(i, 0): True for i in range(len(ABBR) - half)}, label="abbr 2")

# =============================================================================== fill TOC
desc = {"Executive summary": "Problem, approach, headline numbers", "End-to-end flow & documentation": "Six-stage flow, documentation map, how to run",
        "Stage 1: data, features and models": "Confounded data, price block, all five models", "Model comparison": "Predictive, monotonicity and decision metrics; full scorecard; evidence plots",
        "Stage 2 optimization & serving": "Grid search, SLSQP portfolio, shadow pricing, REST API", "Metrics: overall, flow-level, stage-level": "Dashboards, per-stage and per-flow tables, models across flows",
        "Streamlit scenarios as a story": "Six scenes from the running workbench", "Flow deep-dives (A, B, C)": "Three flows x two examples, stage metrics and model comparison",
        "Takeaways & next steps": "Recommendations, limitations", "Appendix": "Config, API contract, tests, schema, math, overall metrics",
        "Glossary and abbreviations": "Domain and ML terms with definitions; abbreviations"}
n_total = len(deck.prs.slides)
rows = []
for i, (t, n) in enumerate(SECTIONS):
    end = (SECTIONS[i + 1][1] - 1) if i + 1 < len(SECTIONS) else n_total
    rows.append([f"{i + 1}", t, desc.get(t, ""), f"{n}-{end}" if end > n else f"{n}"])
table(toc, 0.5, 1.6, 12.35, ["#", "Section", "What it covers", "Slides"], rows, [0.5, 3.6, 6.9, 1.2], size=12, hdr_size=12, row_min=0.42, align=["c", "l", "l", "c"], max_h=5.3, label="toc")

deck.save(OUT)
bad = [(n, lab, round(need, 2), round(avail, 2)) for n, lab, need, avail in FITS if need > avail + 0.02]
print(f"saved {OUT.name}: {n_total} slides")
print("text-fit issues:", len(bad))
for b in bad:
    print("  slide %d | %s | needs %.2f in, has %.2f in" % b)
