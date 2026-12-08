"""Build presentation/Hospitality_Pricing_Engine.pptx from assets/deck_data.json, outputs/plots and outputs/screenshots.

    python presentation/deck_data.py     # refresh numbers (after run_pipeline.py)
    python presentation/build_deck.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHOTS, PLOTS, ASSETS = ROOT / "outputs" / "screenshots", ROOT / "outputs" / "plots", HERE / "assets"
D = json.loads((ASSETS / "deck_data.json").read_text(encoding="utf-8"))
S1, EL, S2, E2E = D["stage1"], D["elasticity"], D["stage2"], D["e2e"]
FM = D["flows_by_model"]
CHAMP = D["champion"]
FLOW = FM[CHAMP]
MODELS = list(FM)
NAMES = {"loglog_glm": "Log-log GLM", "xgboost": "XGBoost", "lightgbm": "LightGBM", "monotonic_nn": "Monotonic NN",
         "xgboost_unconstrained": "XGBoost (no constraint)"}
STAGES = list(FLOW["flows"][0]["examples"][0]["stages"])

NAVY, TEAL, CORAL = RGBColor(0x14, 0x2D, 0x4C), RGBColor(0x0F, 0x76, 0x6E), RGBColor(0xC2, 0x41, 0x2D)
INK, MUTED, TINT, WHITE = RGBColor(0x1F, 0x29, 0x33), RGBColor(0x5B, 0x67, 0x75), RGBColor(0xEE, 0xF4, 0xF4), RGBColor(255, 255, 255)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
theme_font = "Calibri"
sections: list[tuple[str, int]] = []


# ------------------------------------------------------------------ helpers
def text(slide, x, y, w, h, content, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(content if isinstance(content, list) else [content]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.alignment, p.space_after = line, align, Pt(8)
        p.font.size, p.font.bold, p.font.name = Pt(size), bold, theme_font
        p.font.color.rgb = color
    return box


def base(title, notes="", dark=False):
    slide = prs.slides.add_slide(prs.slide_layouts[5])                 # Title Only: real titles for navigation
    if dark:
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = NAVY
    ph = slide.shapes.title
    ph.left, ph.top, ph.width, ph.height = Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8)
    ph.text = title
    tf = ph.text_frame
    tf.word_wrap, tf.vertical_anchor, tf.margin_left = True, MSO_ANCHOR.MIDDLE, 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.font.size, p.font.bold, p.font.name = Pt(28), True, "Cambria"
    p.font.color.rgb = WHITE if dark else NAVY
    number = len(prs.slides)
    if number > 1:
        text(slide, 12.2, 7.08, 0.7, 0.25, str(number), 11, MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def section(name, subtitle):
    sections.append((name, len(prs.slides) + 1))
    slide = base(name, dark=True)
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.9), Inches(2.6), Inches(11.5), Inches(1.2)
    t.text_frame.paragraphs[0].font.size = Pt(44)
    text(slide, 0.9, 4.0, 11, 0.8, subtitle, 20, RGBColor(0xCB, 0xE3, 0xE1))


def table(slide, rows, x, y, w, widths=None, size=13, row_h=0.34, highlight=None, first_bold=False):
    """rows[0] is the header. highlight = set of (row, col) cells to emphasise."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    widths = widths or [1] * len(rows[0])
    for j, share in enumerate(widths):
        tbl.columns[j].width = Inches(w * share / sum(widths))
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 == 0 else WHITE)
            p = cell.text_frame.paragraphs[0]
            p.text = str(value)
            p.font.size, p.font.name = Pt(size), theme_font
            p.font.bold = i == 0 or (first_bold and j == 0)
            p.font.color.rgb = WHITE if i == 0 else INK
            if highlight and (i, j) in highlight:
                p.font.bold, p.font.color.rgb = True, TEAL
    return shape


def card(slide, x, y, w, h, head, body, size=14, fill=TINT, head_color=TEAL):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    text(slide, x + 0.15, y + 0.12, w - 0.3, 0.35, head, 16, head_color, True)
    text(slide, x + 0.15, y + 0.56, w - 0.3, h - 0.64, body, size)


def kpis(slide, items, y=1.5, x=0.6, w=12.1, h=1.35):
    each = (w - 0.2 * (len(items) - 1)) / len(items)
    for i, (value, label) in enumerate(items):
        left = x + i * (each + 0.2)
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(y), Inches(each), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = TINT
        shape.line.fill.background()
        shape.shadow.inherit = False
        text(slide, left, y + 0.12, each, 0.65, value, 32, TEAL, True, PP_ALIGN.CENTER)
        text(slide, left + 0.1, y + 0.82, each - 0.2, 0.45, label, 12, MUTED, align=PP_ALIGN.CENTER)


def bars(slide, x, y, w, h, title, categories, series, fmt="0.00", legend=False):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    chart.font.size, chart.font.name = Pt(11), theme_font
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    chart.chart_title.text_frame.paragraphs[0].font.size = Pt(14)
    chart.has_legend = legend
    if legend:
        chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.visible = False
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(10)
    for s, color in zip(plot.series, [TEAL, NAVY, CORAL, RGBColor(0x8A, 0x9B, 0xA8), RGBColor(0xD9, 0x8E, 0x04)]):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = color
        s.invert_if_negative = False


def picture(slide, path, x, y, w, h, crop=None, alt=""):
    path = Path(path)
    if crop:
        target = ASSETS / f"{path.stem}_{crop[1]}.png"
        Image.open(path).crop(crop).save(target)
        path = target
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y), Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt or path.stem)
    return pic


def flow_boxes(slide, y, items, h=2.0):
    each = (12.1 - 0.3 * (len(items) - 1)) / len(items)
    for i, (head, body) in enumerate(items):
        x = 0.6 + i * (each + 0.3)
        card(slide, x, y, each, h, head, body, 12)
        if i:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x - 0.27), Inches(y + h / 2 - 0.12), Inches(0.24), Inches(0.24))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = CORAL
            arrow.line.fill.background()


def fmt(v):
    if v is None:
        return "n/a"
    return f"{v:,.2f}" if isinstance(v, float) else str(v)


def best_cells(rows, rules):
    """rules: {column index: min|max}; returns cells holding the best value of their column (ties included)."""
    out = set()
    for col, pick in rules.items():
        values = [float(str(r[col]).replace(",", "").replace("%", "")) for r in rows[1:]]
        target = pick(values)
        out |= {(i + 1, col) for i, v in enumerate(values) if v == target}
    return out


champ = S1["models"][CHAMP]
lift = E2E["policies"]["profit"]["lift_vs_historical"]
regret = E2E["policies"]["profit"]["regret"]
parity = E2E["parity"]
SYNTH = "All results come from a synthetic market with a known demand curve. They are not real-world forecasts."

# ------------------------------------------------------------------ title, contents, summary
slide = base("Hospitality Dynamic Pricing Engine", SYNTH, dark=True)
t = slide.shapes.title
t.left, t.top, t.width, t.height = Inches(0.9), Inches(2.1), Inches(11.5), Inches(1.3)
t.text_frame.paragraphs[0].font.size = Pt(44)
text(slide, 0.9, 3.55, 11.5, 0.6, "Two-stage supervised demand and elasticity pricing: end-to-end flow, models, metrics", 22, RGBColor(0xCB, 0xE3, 0xE1))
text(slide, 0.9, 5.9, 11.5, 0.5, SYNTH, 14, RGBColor(0xCB, 0xE3, 0xE1))

toc = base("Table of contents")

slide = base("Executive summary", "Lead with the decision and say 'in simulation' whenever the lift is quoted. " + SYNTH)
kpis(slide, [(f"+{lift['contribution_profit_lift_pct']:.1f}%", "contribution profit vs historical pricing"),
             (f"{regret['pct_of_oracle']:.2f}%", "profit lost against a perfect-knowledge policy"),
             (f"{champ['monotonicity_test']['violation_rate_pct']:.0f}%", "price curves that rise with price"),
             (f"{S2['single_context']['latency_ms']['p95']:.0f} ms", "p95 to price one request")])
card(slide, 0.6, 3.2, 3.9, 3.5, "The decision", "One rate for each property, room type, channel and stay date, inside business guardrails and the rooms left.")
card(slide, 4.7, 3.2, 3.9, 3.5, "The method", "Stage 1 predicts demand at any price with a model that can never predict more bookings at a higher price. Stage 2 searches for the most profitable allowed price.")
card(slide, 8.8, 3.2, 3.9, 3.5, "The caveat", f"Synthetic data. Off-policy estimates, which is all real data would give, read lower: {E2E['off_policy_profit']['dr_lift_pct']:+.1f}% (doubly robust). Next step is shadow mode, not rollout.")

# ------------------------------------------------------------------ 1. end to end
section("1. End-to-end flow", "From raw booking history to a served price")
slide = base("Six stages from request to measured outcome", "The same six stages are used in the app's End-to-End Flow tab and in the scenario slides.")
flow_boxes(slide, 1.5, [("1. Input", "Property, room, channel, date, lead time, competitor rate, current price, rooms left"),
                        ("2. Demand", "Expected booking requests at any price, from the champion model"),
                        ("3. Elasticity", "Percent change in demand per percent change in price, with a causal cross-check"),
                        ("4. Guardrails", "Turn business rules into one allowed price range"),
                        ("5. Optimise", "Pick the price with the highest profit; share inventory across rates"),
                        ("6. Outcome", "Score the price on the true demand curve")], h=2.5)
p = FLOW["overall_pipeline"]
table(slide, [["Stage", "Headline test-set metric", "Value"],
              ["2. Demand", "Weighted quantile loss (lower is better)", fmt(p[STAGES[1]]["Test WQL"])],
              ["3. Elasticity", "Mean absolute error: model / DML / naive", f"{p[STAGES[2]]['Model MAE']:.2f} / {p[STAGES[2]]['DML MAE']:.2f} / {p[STAGES[2]]['Naive regression MAE']:.2f}"],
              ["4. Guardrails", "Quotes with at least one guardrail or inventory limit active", f"{S2['guardrail_activation_pct']['any_active']:.1f}%"],
              ["5. Optimise", "Solver convergence / portfolio cases feasible", f"{S2['single_context']['convergence_rate_pct']:.0f}% / {S2['portfolio']['feasible_rate_pct']:.0f}%"],
              ["6. Outcome", "Profit lift / regret vs oracle", f"+{lift['contribution_profit_lift_pct']:.2f}% / {regret['pct_of_oracle']:.2f}%"]],
      0.6, 4.4, 12.1, [2.2, 7, 2.9], 14, 0.4)

slide = base("System architecture", "One pipeline command produces every artifact the API, UI and tests read.")
flow_boxes(slide, 1.6, [("Data", "Synthetic generator and point-in-time features; chronological split"),
                        ("Training", "Five demand models; champion chosen on validation loss among 0%-violation models"),
                        ("Evaluation", "Stage 1, elasticity, Stage 2, end-to-end and parity reports (JSON and plots)"),
                        ("Serving", "Flask REST API with validation, logging and latency metrics"),
                        ("Workbench", "Streamlit app, six tabs; runs the API in-process if no server is up")], h=2.4)
card(slide, 0.6, 4.5, 5.95, 2.2, "Compute", f"{D['run']['device']['gpu_name']}: XGBoost and PyTorch train on CUDA. LightGBM trains on CPU (build without GPU tree learner). Automatic CPU fallback.")
card(slide, 6.75, 4.5, 5.95, 2.2, "Reproduce", ["python run_pipeline.py", "pytest tests/test_e2e_flow.py -v", "python api/app.py", "streamlit run frontend/streamlit_app.py"])

slide = base("Documentation map", "High-level guide: where to read about each stage of the flow.")
table(slide, [["Document", "Flow stage", "What it explains"],
              ["README.md", "All", "Commands, headline results, worked flows with metrics, screenshots"],
              ["docs/STAGE1_DEMAND_DOCS.md", "1, 2", "Data generator, features, the demand models, monotonicity, champion rule"],
              ["docs/ELASTICITY_DOCS.md", "3", "Point and arc elasticity, Double Machine Learning, limits of causal claims"],
              ["docs/STAGE2_OPTIMIZATION_DOCS.md", "4, 5", "Objectives, guardrail priority, portfolio solver, shadow price"],
              ["docs/EVALUATION_FRAMEWORK.md", "6", "Metrics, oracle and off-policy evaluation, parity, known limits"],
              ["docs/API_SPEC.md", "Serving", "Endpoints, request fields, validation errors"],
              ["docs/PRESENTATION_DECK.md", "All", "Short 16-slide narrative with governance and A/B rollout proposal"]],
      0.6, 1.5, 12.1, [3.4, 1.2, 7.5], 15, 0.55, first_bold=True)

# ------------------------------------------------------------------ 2. data and models
section("2. Data and demand models", "Five models, one target: expected booking requests")
slide = base("Data with a known truth", "A known demand curve is what makes elasticity error and regret measurable.")
picture(slide, PLOTS / "01_eda_overview.png", 0.6, 1.4, 8.3, 5.4, alt="Exploratory data overview")
card(slide, 9.2, 1.4, 3.5, 5.4, "Generator", [f"{D['run']['rows']:,} rows, two years",
     "4 properties x 3 room types x 3 channels", "True demand: D = A(x) · exp(-β(x)(p/comp - 1))",
     "Historical price follows season, events, inventory and a hidden shock (confounding)",
     "10% randomised price tests", "Chronological 70 / 15 / 15 split by stay date"])

slide = base("Model catalogue", "The unconstrained XGBoost is a control: it shows what the monotonic constraint buys.")
table(slide, [["Model", "How it works", "Price constraint", "Trained on", "Fit (s)"]] +
      [[NAMES[m], how, rule, S1["models"][m]["trained_on"], f"{S1['models'][m]['fit_seconds']:.1f}"] for m, how, rule in [
          ("loglog_glm", "Ridge regression of log demand on log price ratio and context", "Sign-constrained coefficient"),
          ("xgboost", "Gradient-boosted trees, Poisson loss", "Monotone -1 on price features"),
          ("lightgbm", "Leaf-wise boosted trees, Poisson loss", "Monotone -1 on price features"),
          ("monotonic_nn", "log D = f(x) - softplus(g(x)) · h(price), h increasing", "Built into the architecture"),
          ("xgboost_unconstrained", "Same trees as XGBoost, control only", "None")]],
      0.6, 1.5, 12.1, [2.6, 5.2, 2.6, 1.1, 0.8], 14, 0.6, first_bold=True)
text(slide, 0.6, 5.5, 12.1, 0.8, f"Champion rule: lowest validation WQL among models with 0% monotonicity violations. Winner: {NAMES[CHAMP]}. Test data is not used to choose.", 16)

rows = [["Model", "WQL", "RMSE", "MAE", "MAPE %", "R²", "Calibration slope", "Violations %", "Error vs true curve"]]
for m in MODELS:
    v = S1["models"][m]
    t_ = v["test"]
    rows.append([NAMES[m], f"{t_['wql']:.4f}", f"{t_['rmse']:.3f}", f"{t_['mae']:.3f}", f"{t_['mape_nonzero_pct']:.1f}", f"{t_['r2']:.3f}",
                 f"{v['calibration']['slope'] if isinstance(v['calibration'], dict) and 'slope' in v['calibration'] else 0:.3f}",
                 f"{v['monotonicity_test']['violation_rate_pct']:.2f}", f"{v['oracle_demand_rmse']:.2f}"])
if rows[1][6] == "0.000":                                              # slope lives in the comparison CSV
    import csv
    slopes = {r["model"]: float(r["calibration_slope"]) for r in csv.DictReader(open(ROOT / "outputs" / "evaluations" / "stage1_model_comparison.csv"))}
    for row, m in zip(rows[1:], MODELS):
        row[6] = f"{slopes[m]:.3f}"
slide = base("Stage 1: all models on the test set", "Best value per column is highlighted. MAPE is high for every model because counts are small and noisy.")
table(slide, rows, 0.6, 1.5, 12.1, [2.8, 1.1, 1.1, 1.1, 1.1, 1, 1.4, 1.3, 1.5], 13, 0.45,
      best_cells(rows, {1: min, 2: min, 3: min, 4: min, 5: max, 7: min, 8: min}), True)
bars(slide, 0.6, 4.45, 6, 2.55, "Weighted quantile loss", [NAMES[m] for m in MODELS], [("WQL", [S1["models"][m]["test"]["wql"] for m in MODELS])], "0.000")
bars(slide, 6.7, 4.45, 6, 2.55, "RMSE against the true demand curve", [NAMES[m] for m in MODELS], [("RMSE", [S1["models"][m]["oracle_demand_rmse"] for m in MODELS])])

slide = base("Demand curves: why monotonicity matters", f"The unconstrained control violates monotonicity in {S1['models']['xgboost_unconstrained']['monotonicity_test']['violation_rate_pct']:.2f}% of checked price pairs; an optimiser would exploit those bumps.")
picture(slide, PLOTS / "04_demand_curves_monotonicity.png", 0.6, 1.4, 12.1, 4.5, alt="Demand curves of all models against ground truth")
text(slide, 0.6, 6.1, 12.1, 0.8, f"Constrained models: 0% violations. Unconstrained XGBoost: {S1['models']['xgboost_unconstrained']['monotonicity_test']['violation_rate_pct']:.2f}% of price pairs, in {S1['models']['xgboost_unconstrained']['monotonicity_test']['contexts_with_violation_pct']:.1f}% of contexts. Trees give step-shaped curves; the network is smooth.", 16)

slide = base("Training behaviour and calibration")
picture(slide, PLOTS / "02_training_loss_curves.png", 0.6, 1.3, 12.1, 2.7, alt="Training loss curves")
picture(slide, PLOTS / "03_calibration_deciles.png", 0.6, 4.15, 6, 2.9, alt="Decile calibration")
card(slide, 6.9, 4.15, 5.8, 2.9, "Reading it", ["Validation loss flattens for both tree models; the network stops early.", "Predicted and realised demand agree by decile; the log-log GLM is furthest off (slope below 1)."])

slide = base("Which features drive demand", "SHAP values for the two tree models; the network is not covered by these plots.")
picture(slide, PLOTS / "05_shap_xgboost.png", 0.6, 1.4, 6, 5.4, alt="SHAP XGBoost")
picture(slide, PLOTS / "05_shap_lightgbm.png", 6.75, 1.4, 6, 5.4, alt="SHAP LightGBM")
card(slide, 0.6, 4.4, 12.1, 2.4, "Reading it", ["Recent demand for the same series, lead time and season matter most, then price relative to the competitor.",
     "Price features push demand down as they rise, as the constraint requires.", "Commission and cost are deliberately not features: guests do not see them."], 16)

slide = base("Stage 1 by segment: weighted quantile loss", "The ranking is stable across segments. Suites and Corporate are hardest for every model.")
dims = [("channel", ["Direct", "OTA", "Corporate"]), ("room_type", ["Standard", "Deluxe", "Suite"]), ("lead_time_bucket", ["0-7d", "8-30d", "31-90d", "91d+"])]
rows = [["Segment"] + [NAMES[m] for m in MODELS]]
for dim, groups in dims:
    for g in groups:
        rows.append([g] + [f"{S1['models'][m]['slices'][dim][g]['wql']:.3f}" for m in MODELS])
marks = {(i, j) for i, r in enumerate(rows) if i for j in range(1, 6) if r[j] == min(r[1:])}
table(slide, rows, 0.6, 1.4, 12.1, [2.2, 1.8, 1.6, 1.6, 1.8, 2.4], 13, 0.47, marks, True)

# ------------------------------------------------------------------ 3. elasticity and optimisation
section("3. Elasticity and optimisation", "How price-sensitive each segment is, and what to charge")
slide = base("Elasticity: four estimators against the truth", EL["caveat"])
methods = [("naive_ols_pooled", "Naive regression, pooled"), ("naive_ols_segment", "Naive regression, by segment"),
           ("causal_dml", "Causal Double ML"), ("stage1_simulated", "Stage 1 simulated")]
table(slide, [["Estimator", "Mean estimate", "Bias", "MAE", "RMSE", "Correct sign %"]] +
      [[n, f"{EL['methods'][k]['mean_estimate']:.2f}", f"{EL['methods'][k]['bias']:.2f}", f"{EL['methods'][k]['mae']:.2f}",
        f"{EL['methods'][k]['rmse']:.2f}", f"{EL['methods'][k]['sign_consistency_pct']:.1f}"] for k, n in methods],
      0.6, 1.4, 12.1, [3.4, 1.7, 1.3, 1.3, 1.3, 1.6], 14, 0.45, first_bold=True)
bars(slide, 0.6, 3.9, 7.4, 3.1, "Elasticity error by demand model (MAE)", [NAMES[m] for m in MODELS], [("MAE", [D["elasticity_by_model"][m]["mae"] for m in MODELS])])
card(slide, 8.3, 3.9, 4.4, 3.1, "Reading it", f"True mean is {EL['methods']['causal_dml']['mean_truth']:.2f}. Naive regression says guests barely react to price. DML is an independent check, not the better estimator here. The unconstrained model gets the sign wrong for {D['elasticity_by_model']['xgboost_unconstrained']['positive_pct']:.1f}% of rows.")

slide = base("Elasticity by channel and booking window", "DML confidence intervals contain the truth in few segments: they exclude hidden-confounder bias.")
order = ["0-7d", "8-30d", "31-90d", "91d+"]
segs = sorted(EL["segments"], key=lambda s: (["Direct", "OTA", "Corporate"].index(s["channel"]), order.index(s["lead_bucket"])))
table(slide, [["Channel", "Lead time", "True", "Naive", "Stage 1", "DML", "DML 95% interval", "Truth inside"]] +
      [[s["channel"], s["lead_bucket"], f"{s['true']:.2f}", f"{s['naive_ols']:.2f}", f"{s['stage1_simulated']:.2f}", f"{s['causal_dml']:.2f}",
        f"{s['dml_ci_low']:.2f} to {s['dml_ci_high']:.2f}", "yes" if s["truth_inside_ci"] else "no"] for s in segs],
      0.6, 1.35, 12.1, [1.8, 1.4, 1, 1, 1.1, 1, 2.4, 1.3], 13, 0.42)

slide = base("Stage 2: guardrails and single-quote search", "A conflicting lower-priority rule is relaxed and reported, never silently ignored.")
flow_boxes(slide, 1.4, [("1. Cost floor", "Never below cost after commission, plus margin"), ("2. Brand limits", "0.6x to 1.8x list rate"),
                        ("3. Rate parity", "OTA ≥ Direct ≥ Corporate"), ("4. Step cap", "At most ±20% from the current price"),
                        ("5. Competitor band", "0.75x to 1.35x competitor rate")], h=1.8)
g_ = S2["guardrail_activation_pct"]
bars(slide, 0.6, 3.5, 7.4, 3.5, "Limit active at the recommended price (% of quotes)", ["Step cap", "Inventory", "Competitor band", "Brand floor"],
     [("%", [g_["step_cap"], g_["inventory"], g_["competitor_band"], g_["brand_floor"]])], "0.0")
card(slide, 8.3, 3.5, 4.4, 3.5, "Search", [f"121-point grid, then bounded Brent refinement", f"Gap to a 500-point brute force, p95: {S2['single_context']['optimality_gap_pct']['p95']:.2f}%",
     f"Latency p50 / p95: {S2['single_context']['latency_ms']['p50']:.0f} / {S2['single_context']['latency_ms']['p95']:.0f} ms", "The step cap is the most consequential business setting."])

pf = S2["portfolio"]
slide = base("Stage 2: portfolio pricing with shared inventory", "Shadow price is the value of one more room: a floor for accepting group or discount business.")
card(slide, 0.6, 1.4, 6, 2.5, "Problem solved", ["Maximise total value over all rates", "subject to total expected demand ≤ rooms R", "and rate parity, each price inside its range", "Solver: SLSQP with a Lagrangian warm start"])
card(slide, 6.75, 1.4, 5.95, 2.5, "Shadow price", ["λ ≈ [V(R+δ) - V(R-δ)] / 2δ", "Zero when rooms are spare, positive when scarce.", "Undefined when even ceiling prices cannot fit demand."])
table(slide, [["Portfolio metric (stress cases)", "Value"], ["Cases / with inventory binding", f"{pf['cases']} / {pf['binding_cases']}"],
              ["Feasible under guardrails", f"{pf['feasible_rate_pct']:.0f}%"], ["Converged, of feasible", f"{pf['convergence_rate_pct_feasible']:.0f}%"],
              ["Mean shadow price when binding", f"${pf['shadow_price']['mean_when_binding']:.2f}"],
              ["Latency p50 / p95", f"{pf['latency_ms']['p50']:.0f} / {pf['latency_ms']['p95']:.0f} ms"]], 0.6, 4.3, 12.1, [7, 5], 14, 0.42)

# ------------------------------------------------------------------ 4. metrics
section("4. Metrics", "Overall, stage level and flow level")
slide = base("Overall metrics on the full test set", "Occupancy rises and ADR falls: the lift comes mostly from selling more rooms at lower rates in price-sensitive segments.")
kpis(slide, [(f"+{lift['contribution_profit_lift_pct']:.1f}%", "contribution profit"), (f"+{lift['gross_revpar_lift_pct']:.1f}%", "gross RevPAR"),
             (f"+{lift['net_revpar_lift_pct']:.1f}%", "net RevPAR"), (f"+{lift['occupancy_change_pts']:.1f} pts", "occupancy"), (f"{lift['adr_change_pct']:.1f}%", "ADR")])
objectives = [("profit", "Profit"), ("revpar", "RevPAR"), ("net_revpar", "Net RevPAR")]
table(slide, [["Optimise for", "Profit lift %", "Gross RevPAR lift %", "Net RevPAR lift %", "Regret %"]] +
      [[n, f"{E2E['policies'][k]['lift_vs_historical']['contribution_profit_lift_pct']:.2f}", f"{E2E['policies'][k]['lift_vs_historical']['gross_revpar_lift_pct']:.2f}",
        f"{E2E['policies'][k]['lift_vs_historical']['net_revpar_lift_pct']:.2f}", f"{E2E['policies'][k]['regret']['pct_of_oracle']:.2f}"] for k, n in objectives],
      0.6, 3.2, 12.1, [2.5, 2, 2.4, 2.4, 1.5], 14, 0.4, first_bold=True)
op = E2E["off_policy_profit"]
table(slide, [["Same policy, other estimators of profit lift", "Value"], ["Oracle (simulator truth)", f"+{lift['contribution_profit_lift_pct']:.2f}%"],
              ["Excluding randomised price-test rows", f"+{E2E['lift_excluding_price_tests']['contribution_profit_lift_pct']:.2f}%"],
              ["Inverse propensity scoring (IPS)", f"{op['ips_lift_pct']:+.2f}%"], [f"Doubly robust (effective sample {op['effective_sample_size']:.0f} of {op['n']:,})", f"{op['dr_lift_pct']:+.2f}%"]],
      0.6, 5.0, 12.1, [8, 2.8], 14, 0.4)

slide = base("Stage-level metrics: release gates and results", "Gates marked 'tested' are asserted in tests/test_e2e_flow.py.")
table(slide, [["Stage", "Metric", "Result", "Gate"],
              ["1. Input", "Date overlap between train, validation and test", "none", "tested"],
              ["2. Demand", "Champion monotonicity violations", f"{champ['monotonicity_test']['violation_rate_pct']:.2f}%", "tested: 0%"],
              ["2. Demand", "Champion test WQL / R²", f"{champ['test']['wql']:.4f} / {champ['test']['r2']:.3f}", "reported"],
              ["3. Elasticity", "DML bias smaller than naive bias", f"{EL['methods']['causal_dml']['bias']:.2f} vs {EL['methods']['naive_ols_segment']['bias']:.2f}", "tested"],
              ["3. Elasticity", "Confounding bias removed by DML", f"{EL['confounding_bias_reduction_pct']['causal_dml']:.0f}%", "reported"],
              ["4. Guardrails", "Price jumps beyond the step cap", f"{S2['price_change_audit']['jumps_beyond_step_cap_pct']:.1f}%", "tested: 0%"],
              ["5. Optimise", "Optimality gap p95", f"{S2['single_context']['optimality_gap_pct']['p95']:.2f}%", "tested: < 0.5%"],
              ["5. Optimise", "Single / portfolio p95 latency", f"{S2['single_context']['latency_ms']['p95']:.0f} / {pf['latency_ms']['p95']:.0f} ms", "API SLA tested"],
              ["6. Outcome", "Profit lift positive", f"+{lift['contribution_profit_lift_pct']:.2f}%", "tested"],
              ["6. Outcome", "Share of achievable gain captured", f"{regret['share_of_achievable_gain_captured_pct']:.0f}%", "reported"]],
      0.6, 1.35, 12.1, [2, 5.5, 2.6, 2], 14, 0.45, first_bold=True)

slide = base("Flow-level metrics: champion model", "Six hand-picked examples show behaviour; they are not a performance sample.")
keys = list(FLOW["overall_examples"])
table(slide, [["Metric"] + [f["title"] for f in FLOW["flows"]] + ["All six"]] +
      [[k] + [fmt(f["overall"][k]) for f in FLOW["flows"]] + [fmt(FLOW["overall_examples"][k])] for k in keys],
      0.6, 1.4, 12.1, [3.4, 2.3, 2.6, 2.6, 1.6], 14, 0.46, first_bold=True)
text(slide, 0.6, 6.3, 12.1, 0.6, "The guardrail flow has the largest demand error because its first example starts outside the price range the model was trained on.", 14, MUTED)

slide = base("Channel parity: what it costs", "Same-moment is the better measure of parity's cost; matched rows is a conservative floor. Neither shares one inventory across channels.")
views = [("same_moment", "Same moment"), ("matched_test_rows", "Matched test rows")]
table(slide, [["Test", "Lift without parity %", "Lift with parity %", "History breaking parity %", "Relaxed triples %"]] +
      [[n, f"{parity[k]['without_parity']['contribution_profit_lift_pct']:.2f}", f"{parity[k]['with_parity']['contribution_profit_lift_pct']:.2f}",
        f"{parity[k]['parity_violation_pct']['baseline']:.0f}", f"{parity[k]['triples_with_relaxed_parity_pct']:.1f}"] for k, n in views],
      0.6, 1.4, 12.1, [3, 2.4, 2.3, 2.6, 1.8], 14, 0.45, first_bold=True)
ch = parity["same_moment"]["profit_lift_by_channel"]
bars(slide, 0.6, 3.1, 12.1, 3.9, "Profit lift by channel, same-moment test (%)", list(ch),
     [("Without parity", [ch[c]["without_parity"] for c in ch]), ("With parity", [ch[c]["with_parity"] for c in ch])], "0.0", True)

# ------------------------------------------------------------------ 5. model comparison across the flow
section("5. All models across the flow", "Same data, same guardrails, same optimiser: only the demand model changes")
reg = E2E["regret_by_model"]
slide = base("Decision quality: profit on the full test set", "Models with nearly identical accuracy differ about threefold in lost profit.")
bars(slide, 0.6, 1.4, 6, 3.6, "Profit lift vs historical (%)", [NAMES[m] for m in MODELS], [("lift", [reg[m]["contribution_profit_lift_pct"] for m in MODELS])])
bars(slide, 6.7, 1.4, 6, 3.6, "Profit regret vs oracle (%)", [NAMES[m] for m in MODELS], [("regret", [reg[m]["profit_regret_pct"] for m in MODELS])])
table(slide, [["Model"] + [NAMES[m] for m in MODELS], ["Money left on the table ($ thousand)"] + [f"{reg[m]['profit_regret'] / 1000:,.0f}" for m in MODELS]],
      0.6, 5.5, 12.1, [3.2, 1.7, 1.5, 1.5, 1.7, 2.4], 13, 0.45)

rows = [["Model", "2. Demand: WQL", "2. Violations %", "3. Elasticity MAE", "6. Profit lift %", "6. Regret %"]]
rows += [[NAMES[m], f"{S1['models'][m]['test']['wql']:.4f}", f"{S1['models'][m]['monotonicity_test']['violation_rate_pct']:.2f}",
          f"{D['elasticity_by_model'][m]['mae']:.3f}", f"{reg[m]['contribution_profit_lift_pct']:.2f}", f"{reg[m]['profit_regret_pct']:.2f}"] for m in MODELS]
slide = base("Scorecard: every model, every stage, full test set", "Guardrail and optimiser stages use identical code for every model.")
table(slide, rows, 0.6, 1.5, 12.1, [3, 1.9, 1.8, 2, 1.8, 1.6], 15, 0.55, best_cells(rows, {1: min, 2: min, 3: min, 4: max, 5: min}), True)
text(slide, 0.6, 5.2, 12.1, 1.2, f"{NAMES[CHAMP]} leads or ties on every column. Its edge partly reflects the smooth shape of the simulated demand, which suits a smooth network; confirm on real data.", 16)

for index, flow in enumerate(FLOW["flows"]):
    rows = [["Model", "Demand error %", "Elasticity error", "Price: example 1", "Price: example 2", "True profit change %", "Regret %"]]
    for m in MODELS:
        f = FM[m]["flows"][index]
        prices = [e["stages"][STAGES[4]].get("Recommended price ($)", e["stages"][STAGES[4]].get("Mean recommended price ($)")) for e in f["examples"]]
        o = f["overall"]
        rows.append([NAMES[m], f"{o['Mean demand error (%)']:.2f}", f"{o['Mean elasticity abs. error']:.2f}", f"{prices[0]:.2f}", f"{prices[1]:.2f}",
                     f"{o['True profit change (%)']:.2f}", f"{o['Regret vs best achievable (%)']:.2f}"])
    slide = base(f"Flow {index + 1} by model: {flow['title']}", "Highlighted: best in column. Two examples per flow, so treat differences as illustrations.")
    table(slide, rows, 0.6, 1.4, 12.1, [3, 1.7, 1.7, 1.6, 1.6, 2, 1.1], 13, 0.45, best_cells(rows, {1: min, 2: min, 5: max, 6: min}), True)
    bars(slide, 0.6, 4.4, 12.1, 2.65, "Profit regret vs best achievable in this flow (%)", [NAMES[m] for m in MODELS],
         [("regret", [FM[m]["flows"][index]["overall"]["Regret vs best achievable (%)"] for m in MODELS])])

rows = [["Model", "Demand error %", "Elasticity error", "True profit change %", "Regret %", "Slowest solve (ms)"]]
for m in MODELS:
    o = FM[m]["overall_examples"]
    rows.append([NAMES[m], f"{o['Mean demand error (%)']:.2f}", f"{o['Mean elasticity abs. error']:.2f}", f"{o['True profit change (%)']:.2f}",
                 f"{o['Regret vs best achievable (%)']:.2f}", f"{o['Slowest solve (ms)']:.0f}"])
slide = base("All six examples combined, by model", "Solve time depends on machine load; the slowest solve is always a nine-rate portfolio.")
table(slide, rows, 0.6, 1.5, 12.1, [3, 1.9, 1.9, 2.2, 1.4, 1.9], 15, 0.55, best_cells(rows, {1: min, 2: min, 3: max, 4: min, 5: min}), True)
text(slide, 0.6, 5.2, 12.1, 1.2, f"{NAMES[CHAMP]} has the lowest error and regret overall in these examples. In single flows another model can win a column. Solve times vary with machine load.", 16)

# ------------------------------------------------------------------ 6. story
section("6. Scenarios: the app as a story", "A revenue manager's day, told with screenshots of the running app")


def scene(title, shot, crop, story, takeaway, notes=""):
    slide = base(title, notes or takeaway)
    picture(slide, SHOTS / f"{shot}.png", 0.6, 1.35, 9.0, 5.65, crop, title)
    card(slide, 9.85, 1.35, 2.85, 2.9, "Situation", story, 14, TINT)
    card(slide, 9.85, 4.45, 2.85, 2.55, "Takeaway", takeaway, 14, WHITE, CORAL)


scene("Scene 1: Can we trust the demand model?", "01_pipeline_stage1", (60, 650, 1440, 1225),
      "Monday morning: the manager checks the models behind today's rates.", "Four constrained models never predict more demand at a higher price.")
scene("Scene 2: How price-sensitive are guests?", "02_elasticity_audit", (60, 735, 1440, 1610),
      "Which channel can absorb an increase?", "OTA guests react most, Corporate least; early bookers react more than late ones.")
scene("Scene 3: Price one room", "03_price_studio", (60, 665, 1440, 1290),
      "City Centre Standard, Direct, 30 rooms left, at the competitor's $180.", "Cut to about $149: all 30 rooms sell. The inventory limit is what stops the price going lower.")
scene("Scene 4: Share 110 rooms across nine rates", "04_portfolio", (60, 775, 1440, 1235),
      "Three room types and three channels compete for the same rooms.", "One more room is worth about $45. Parity makes the three channel prices equal within each room type.")
scene("Scene 5: Report to leadership", "05_scorecard", (60, 285, 1440, 1100),
      "Month end: what did the engine deliver?", "Double-digit simulated lift with small regret. Quote it as a simulation result.")

stories = {"single_quote": ("06a_flow_single_quote", "Cut an overpriced rate to fill rooms; raise a scarce suite by the full 20% allowed."),
           "portfolio": ("06b_flow_portfolio", "Spare rooms: lower rates. Scarce rooms: raise rates and put a value on each room."),
           "guardrails": ("06c_flow_guardrails_parity", "Rules win over the model: the 20% cap in one case, the parity floor in the other.")}
for index, flow in enumerate(FLOW["flows"]):
    shot, takeaway = stories[flow["id"]]
    a, b = flow["examples"]
    slide = base(f"Scene {index + 6}: {flow['title']}", f"Example 1: {a['story']} Example 2: {b['story']}")
    picture(slide, SHOTS / f"{shot}.png", 0.6, 1.3, 12.1, 4.2, (60, 440, 1440, 920), flow["title"])
    card(slide, 0.6, 5.6, 4.9, 1.45, "Example 1", ". ".join(a["story"].split(". ")[:2]).rstrip(".") + ".", 12)
    card(slide, 5.65, 5.6, 3.9, 1.45, "Example 2", b["story"], 12)
    card(slide, 9.7, 5.6, 3.0, 1.45, "Takeaway", takeaway, 12, WHITE, CORAL)
    for number, example in enumerate(flow["examples"], 1):
        slide = base(f"Flow {index + 1}, example {number}: stage by stage", f"{example['name']}. {example['story']}")
        text(slide, 0.6, 1.2, 12.1, 0.35, example["name"], 16, TEAL, True)
        for k, stage in enumerate(STAGES):
            column, row = k % 3, k // 3
            items = list(example["stages"][stage].items())
            x, y = 0.6 + column * 4.07, 1.7 + row * 2.7
            data = [[stage, ""]] + [[key.replace(" ($)", " $").replace(" (%)", " %"), fmt(v)] for key, v in items]
            table(slide, data, x, y, 3.95, [2.55, 1.4], 11, 0.31)

scene("Scene 9: Overall result of the six examples", "06d_flow_overall_metrics", (60, 455, 1440, 1015),
      "All three flows side by side.", f"All six gained true profit; combined change {FLOW['overall_examples']['True profit change (%)']:+.1f}%. Hand-picked, so not a forecast.")

# ------------------------------------------------------------------ 7. takeaways
section("7. Takeaways and next steps", "What to do with this")
slide = base("Recommendations and limits", "The ask is approval for shadow mode on real data.")
card(slide, 0.6, 1.4, 6, 3.4, "Recommendations", [f"Use the {NAMES[CHAMP].replace('NN', 'network')} as champion.", "Judge pricing models on the price curve and regret, not accuracy alone.",
     "Confirm the guardrail priority and the 20% step cap with the commercial team.", "Keep randomised price tests running."])
card(slide, 6.75, 1.4, 5.95, 3.4, "Known limits", ["Synthetic data; competitors do not react.", "DML cannot remove hidden confounding.",
     "Portfolio solver drops parity, not the step cap, when price ranges do not overlap (differs from the stated priority).", "No live drift monitoring yet."])
flow_boxes(slide, 5.1, [("Shadow mode", "4 weeks, no live prices"), ("One property", "±5% cap"), ("Randomised A/B", "±10% cap, switchback by stay date"), ("All properties", "Review the cap")], h=1.6)

# ------------------------------------------------------------------ appendix
section("Appendix", "Configuration, API, tests, formulas, metrics by stage")
slide = base("A1. Key configuration (configs/config.yaml)")
table(slide, [["Channel", "Commission", "Base demand", "Price sensitivity β"], ["Direct", "3%", "14", "1.8"], ["OTA", "18%", "18", "2.5"], ["Corporate", "8%", "10", "1.1"]],
      0.6, 1.4, 12.1, None, 14, 0.42, first_bold=True)
table(slide, [["Room type", "Rate multiplier", "Capacity", "Servicing cost"], ["Standard", "1.0", "60", "$32"], ["Deluxe", "1.4", "36", "$44"], ["Suite", "2.3", "16", "$75"]],
      0.6, 3.4, 12.1, None, 14, 0.42, first_bold=True)
table(slide, [["Property", "P001 City Centre", "P002 Airport", "P003 Beach Resort", "P004 Boutique Downtown"], ["Base rate", "$180", "$140", "$220", "$260"]],
      0.6, 5.4, 12.1, None, 14, 0.42, first_bold=True)

slide = base("A2. REST API", "Full contract in docs/API_SPEC.md.")
table(slide, [["Endpoint", "Method", "Purpose"], ["/health", "GET", "Model name, device, readiness"], ["/api/v1/predict-demand", "POST", "Demand at one or many prices"],
              ["/api/v1/elasticity", "POST", "Point, arc and causal DML elasticity"], ["/api/v1/optimize-price", "POST", "Best price for one context under guardrails"],
              ["/api/v1/optimize-portfolio", "POST", "Joint prices with shared inventory"], ["/api/v1/metrics", "GET", "Evaluation reports and live latency"]],
      0.6, 1.5, 12.1, [3.6, 1.2, 7.3], 15, 0.52, first_bold=True)

slide = base("A3. Test coverage (tests/test_e2e_flow.py)")
table(slide, [["Area", "What is checked"], ["Data", "Oracle elasticity matches a numeric derivative; no date overlap between splits"],
              ["Guardrails", "Priority order; step cap relaxed below cost"], ["API", "Round trip, invalid input returns structured 400, missing models return 503"],
              ["Edge cases", "Zero inventory, sell-out, binding and infeasible portfolios, commission does not move demand"],
              ["Release gates", "0% violations, DML beats naive, optimality gap, parity, positive lift"], ["Flows", "Two examples per flow; price inside bounds; no parity breaches"]],
      0.6, 1.5, 12.1, [2.4, 9.7], 15, 0.55, first_bold=True)

slide = base("A4. Formulas")
table(slide, [["Quantity", "Formula"], ["Elasticity", "ε = (∂D/∂p) · (p / D)"], ["Contribution profit", "(p · (1 - commission) - cost) · min(D, rooms)"],
              ["RevPAR / net RevPAR", "p · sold / capacity  ;  p · (1 - commission) · sold / capacity"],
              ["Double ML", "log D - E[log D | X] = θ(x) · (log p - E[log p | X]) + e"], ["Monotonic network", "log D = f(x) - softplus(g(x)) · (h(z) - h(1)), z = p / competitor"],
              ["Cost floor", "cost / (1 - commission) · (1 + margin)"], ["Regret", "(oracle profit - policy profit) / oracle profit"]],
      0.6, 1.4, 12.1, [3, 9.1], 15, 0.55, first_bold=True)

slide = base("A5. Test-set metrics by stage")
table(slide, [["Stage", "Metric", "Value"]] + [[stage, k, fmt(v)] for stage, values in FLOW["overall_pipeline"].items() for k, v in values.items()],
      0.6, 1.3, 12.1, [3.5, 6.5, 2.1], 13, 0.37, first_bold=True)

# ------------------------------------------------------------------ glossary and abbreviations
section("Glossary and abbreviations", "Domain terms, modelling terms and short forms")
GLOSSARY = {
    "Hotel and revenue management": [
        ("ADR (Average Daily Rate)", "Room revenue divided by rooms sold."), ("RevPAR", "Room revenue per available room, sold or not; combines rate and occupancy."),
        ("Net RevPAR", "RevPAR after channel commission."), ("Occupancy", "Share of available rooms that are sold."),
        ("Lead time", "Days between the booking and the stay."), ("Booking window", "A range of lead times, such as 0-7 days."),
        ("Channel", "Route a booking arrives by: Direct, OTA or Corporate."), ("OTA", "Online travel agency that sells rooms for a commission."),
        ("Commission", "Share of the rate paid to the channel."), ("Rate parity", "Rule on how rates may differ by channel: OTA ≥ Direct ≥ Corporate here."),
        ("Competitor set rate", "The comparable market price a guest sees elsewhere."), ("Contribution profit", "Net revenue minus the cost of servicing the sold rooms.")],
    "Pricing and optimisation": [
        ("Demand curve", "Expected booking requests at each price."), ("Price elasticity", "Percent change in demand for a 1% price change; -2 means very price sensitive."),
        ("Unconstrained demand", "Requests that would arrive if rooms never ran out."), ("Inventory", "Rooms still available to sell."),
        ("Guardrail", "Business rule that limits the allowed price."), ("Step cap", "Maximum price move from the current rate."),
        ("Binding constraint", "A limit that actually stops the optimiser."), ("Shadow price", "Extra value one more room would bring."),
        ("Feasible", "A set of prices exists that satisfies every constraint."), ("Oracle", "Policy that knows the true demand curve; the best achievable."),
        ("Regret", "Profit lost compared with the oracle."), ("Lift", "Improvement over historical pricing.")],
    "Modelling and evaluation": [
        ("Monotonic constraint", "Model rule: predicted demand never rises when price rises."), ("Champion", "The model chosen for serving."),
        ("Confounding", "A hidden or shared cause moves both price and demand, distorting the estimate."), ("Double Machine Learning", "Removes the effect of observed drivers from price and demand before estimating elasticity."),
        ("Propensity", "How likely the old pricing rule was to choose a given price."), ("Off-policy evaluation", "Estimating a new policy's value from data logged under the old one."),
        ("Calibration slope", "Realised vs predicted demand; 1.0 is ideal."), ("Weighted quantile loss", "Forecast error that weighs over- and under-prediction at several quantiles."),
        ("Backtest", "Applying a policy to past situations to measure what it would have done."), ("Shadow mode", "Producing recommendations without acting on them."),
        ("Switchback test", "A/B test that alternates treatment over time units."), ("Price support", "Price range seen in training; predictions outside it are weaker.")],
}
for group, terms in GLOSSARY.items():
    slide = base(f"Glossary: {group.lower()}")
    table(slide, [["Term", "Meaning"]] + [list(t_) for t_ in terms], 0.6, 1.3, 12.1, [3, 9.1], 13, 0.44, first_bold=True)

ABBR = [("A/B", "Randomised comparison of two variants"), ("ADR", "Average Daily Rate"), ("API", "Application Programming Interface"), ("CI", "Confidence interval"),
        ("CPU / GPU", "Central / graphics processing unit"), ("CSV", "Comma-separated values"), ("CUDA", "NVIDIA's GPU computing platform"), ("DML", "Double Machine Learning"),
        ("DR", "Doubly robust estimator"), ("EDA", "Exploratory data analysis"), ("GBDT", "Gradient-boosted decision trees"), ("GLM", "Generalised linear model"),
        ("IPS", "Inverse propensity scoring"), ("JSON", "JavaScript Object Notation"), ("KPI", "Key performance indicator"), ("MAE", "Mean absolute error"),
        ("MAPE", "Mean absolute percentage error"), ("NN", "Neural network"), ("OLS", "Ordinary least squares"), ("OTA", "Online travel agency"),
        ("p50 / p95", "50th / 95th percentile"), ("PCHIP", "Shape-preserving cubic interpolation"), ("PSI", "Population stability index"), ("REST", "Representational State Transfer"),
        ("RevPAR", "Revenue per available room"), ("RMSE", "Root mean squared error"), ("R²", "Share of variance explained"), ("SHAP", "Shapley additive explanations"),
        ("SLA", "Service level agreement"), ("SLSQP", "Sequential least squares programming"), ("UI", "User interface"), ("WQL", "Weighted quantile loss")]
slide = base("Abbreviations")
for column, part in enumerate((ABBR[:16], ABBR[16:])):
    table(slide, [["Short", "Meaning"]] + [list(a) for a in part], 0.6 + column * 6.15, 1.3, 5.95, [1.5, 4.45], 12, 0.33, first_bold=True)

# ------------------------------------------------------------------ fill contents (slide numbers known only now)
ends = [start - 1 for _, start in sections[1:]] + [len(prs.slides)]
table(toc, [["Section", "Slides"], ["Executive summary", "3"]] + [[name, f"{start}-{end}"] for (name, start), end in zip(sections, ends)],
      0.6, 1.4, 12.1, [9.5, 2.6], 16, 0.5)

target = HERE / "Hospitality_Pricing_Engine.pptx"
import datetime

meta = prs.core_properties                      # replace the python-pptx template's metadata
meta.title, meta.last_modified_by, meta.comments = "Hospitality Dynamic Pricing Engine", "", ""
meta.created = meta.modified = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
prs.save(target)
print(f"{target.name}: {len(prs.slides)} slides")
