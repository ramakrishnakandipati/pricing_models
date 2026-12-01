"""Build the project presentation from live metrics and Streamlit screenshots.

    python run_pipeline.py && python scripts/make_readme.py && python verification/verify_e2e.py   # refresh inputs
    python presentation/build_deck.py
Output: presentation/Hospitality_Online_Pricing_Engine.pptx
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "Hospitality_Online_Pricing_Engine.pptx"
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)
SHOTS, PLOTS = ROOT / "outputs" / "screenshots", ROOT / "outputs" / "plots"
SEC = SHOTS / "tab6_sections"

M = json.loads((ROOT / "outputs/metrics/metrics.json").read_text(encoding="utf-8"))
FL = json.loads((ROOT / "outputs/metrics/flows.json").read_text(encoding="utf-8"))
ON, OFF, BO, OPE, OV = M["online"], M["offline_baseline"], M["bayes_opt"], M["ope"], FL["overall"]
FA, FB, FC = FL["A"], FL["B"], FL["C"]
LABELS = FA["labels"]
GPU = M["device"]["device_name"]
NAMES = {"linucb": "LinUCB", "thompson": "Contextual TS", "neural_ts": "Neural-Linear TS", "static": "Static rack rate"}

NAVY, TEAL, AMBER, RED, SLATE, BLUE = "0F2A3D", "1B9E77", "E07B00", "D1495B", "3D5A80", "2A6FDB"
LIGHT, GREY, INK, WHITE, MIST = "F4F7F9", "5F6B78", "1B1B1B", "FFFFFF", "DCE6EC"
GOOD, BAD = "E1F3F0", "FBE3E7"
HEAD, BODY = "Cambria", "Calibri"
FOOT = "Hospitality Online Exploration Pricing Engine"


def rgb(h):
    return RGBColor.from_string(h)


# ----------------------------------------------------------------------------- extra computation (cached)
def acquisition_compare() -> dict:
    cache = ASSETS / "acq_compare.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from data.synthetic_generator import HospitalityOracle, sample_contexts
    from models.bayesian_opt import simulate_bo
    from models.features import load_config
    cfg = load_config()
    o = HospitalityOracle(cfg)
    ctx = sample_contexts(8000, np.random.default_rng(5))
    res = {}
    for acq, q, it in (("EI", 1, 10), ("UCB", 1, 10), ("qEI", 3, 4)):
        rows = []
        for room in ("Standard", "Suite"):
            g = cfg["rooms"][room]
            r = simulate_bo(o, ctx, room, g["floor"], g["ceiling"], acq=acq, n_iter=it, beta=2.0, q=q, seed=cfg["seed"], cfg=cfg)
            c = r["optimizer"].posterior_curve(n=160, acq=acq if acq != "qEI" else "EI", beta=2.0)
            true = o.segment_curve(r["contexts"], c["grid"])
            at = lambda p: float(np.interp(p, c["grid"], true))  # noqa: E731
            rows.append({"room": room, "regret": float(true.max() - at(c["argmax_mu"])), "argmax_err": abs(float(c["argmax_mu"]) - float(c["grid"][true.argmax()])),
                         "coverage": float(np.mean((true >= c["lower"]) & (true <= c["upper"]))), "n_obs": int(len(r["prices"])),
                         "best_tested_regret": float(true.max() - max(at(p) for p in r["prices"][4:]))})
        res[acq] = {"mean_regret": float(np.mean([x["regret"] for x in rows])), "mean_argmax_err": float(np.mean([x["argmax_err"] for x in rows])),
                    "mean_coverage": float(np.mean([x["coverage"] for x in rows])), "mean_best_tested_regret": float(np.mean([x["best_tested_regret"] for x in rows])),
                    "n_obs": rows[0]["n_obs"], "rows": rows}
    cache.write_text(json.dumps(res, indent=1))
    return res


ACQ = acquisition_compare()

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SLIDES: list[dict] = []
TOC: dict = {}


# ----------------------------------------------------------------------------- primitives
def box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def text(slide, x, y, w, h, content, size=14, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, spacing=None, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", italic)
            r.font.color.rgb = rgb(o.get("color", color))
    if name:
        tb.name = name
    return tb


def bullets(slide, x, y, w, h, items, size=15, color=INK, gap=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        head, body = it if isinstance(it, tuple) else (None, it)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", "228600")
        pPr.set("indent", "-228600")
        bu = etree.SubElement(pPr, "{http://schemas.openxmlformats.org/drawingml/2006/main}buChar")
        bu.set("char", "•")
        if head:
            r = p.add_run()
            r.text = head + " "
            r.font.bold, r.font.size, r.font.name = True, Pt(size), BODY
            r.font.color.rgb = rgb(SLATE)
        r = p.add_run()
        r.text = body
        r.font.size, r.font.name = Pt(size), BODY
        r.font.color.rgb = rgb(color)
    return tb


def new_slide(title, section="", dark=False, notes_text="", subtitle=""):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(NAVY if dark else WHITE)
    n = len(prs.slides)
    SLIDES.append({"title": title, "section": section, "n": n})
    if not dark:
        if section:
            text(s, 0.6, 0.28, 8, 0.3, section.upper(), 11, TEAL, True, name="section_label")
        text(s, 0.6, 0.55, 12.1, 0.8, title, 28, NAVY, True, HEAD, name="title")
        if subtitle:
            text(s, 0.6, 1.22, 12.1, 0.4, subtitle, 14, GREY, name="subtitle")
        text(s, 0.6, 7.05, 9, 0.3, FOOT, 10, GREY, name="footer")
        text(s, 11.9, 7.05, 0.85, 0.3, str(n), 10, GREY, align=PP_ALIGN.RIGHT, name="slide_number")
    if notes_text:
        s.notes_slide.notes_text_frame.text = notes_text
    return s


def table(slide, x, y, w, rows, col_w=None, size=12, row_h=0.34, first_col_bold=True, fills=None, aligns=None, header_fill=NAVY):
    nr, nc = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gs.table
    tblPr = gs._element.graphic.graphicData.tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(w * cw / tot)
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = aligns[c] if aligns else (PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)
            run = p.add_run()
            run.text = str(rows[r][c])
            run.font.name = BODY
            run.font.size = Pt(size)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(header_fill)
                run.font.bold = True
                run.font.color.rgb = rgb(WHITE)
            else:
                cell.fill.fore_color.rgb = rgb((fills or {}).get((r, c)) or (WHITE if r % 2 else LIGHT))
                run.font.color.rgb = rgb(INK)
                run.font.bold = bool(first_col_bold and c == 0)
    return gs


def card(slide, x, y, w, h, title, value, sub="", accent=NAVY, vsize=28):
    box(slide, x, y, w, h, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    while len(value) * vsize * 0.62 / 72 > w - 0.3 and vsize > 14:
        vsize -= 2
    vh = vsize / 72 * 1.3
    text(slide, x + 0.15, y + 0.08, w - 0.3, 0.3, title, 11, GREY, True)
    text(slide, x + 0.15, y + 0.36, w - 0.3, vh, value, vsize, accent, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    if sub:
        text(slide, x + 0.15, y + 0.36 + vh + 0.02, w - 0.3, max(0.3, h - vh - 0.42), sub, 10.5, GREY)


def picture(slide, path, x, y, w, h, border=True):
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if border:
        pic.line.color.rgb = rgb(MIST)
        pic.line.width = Pt(1)
    return pic


def bar_chart(slide, x, y, w, h, cats, series, colors, title="", fmt_="0.00", legend=False, size=11, point_colors=None, horizontal=False):
    cd = CategoryChartData()
    cd.categories = cats
    for k, v in series.items():
        cd.add_series(k, v)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED,
                                Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.size, ch.font.name = Pt(size), BODY
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.color.rgb = Pt(13), True, rgb(NAVY)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
    va, ca = ch.value_axis, ch.category_axis
    va.major_gridlines.format.line.color.rgb = rgb(MIST)
    va.format.line.fill.background()
    va.tick_labels.font.color.rgb = rgb(GREY)
    ca.format.line.color.rgb = rgb(MIST)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if horizontal:
        ca.reverse_order = True
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt_, False
    dl.font.size = Pt(size)
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
        s.invert_if_negative = False
    if point_colors:
        s = plot.series[0]
        for i, c in enumerate(point_colors):
            s.points[i].format.fill.solid()
            s.points[i].format.fill.fore_color.rgb = rgb(c)
        for dpt in s._element.findall("{http://schemas.openxmlformats.org/drawingml/2006/chart}dPt"):
            if dpt.find("{http://schemas.openxmlformats.org/drawingml/2006/chart}invertIfNegative") is None:
                inv = etree.Element("{http://schemas.openxmlformats.org/drawingml/2006/chart}invertIfNegative")
                inv.set("val", "0")
                dpt.insert(1, inv)
    return ch


def pill(slide, x, y, w, label, fill=TEAL, color=WHITE, size=11, h=0.32):
    box(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    text(slide, x, y, w, h, label, size, color, True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def callout(slide, x, y, w, h, head, body, fill=LIGHT, size=12.5):
    box(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(slide, x + 0.18, y + 0.1, w - 0.36, 0.35, head, size + 1, NAVY, True)
    text(slide, x + 0.18, y + 0.5, w - 0.36, h - 0.58, body, size, INK)


def caption(slide, x, y, w, t, size=11):
    text(slide, x, y, w, 0.5, t, size, GREY, italic=True)


def divider(title, sub=""):
    s = new_slide(title, dark=True)
    text(s, 0.8, 2.8, 11.5, 1.2, title, 44, WHITE, True, HEAD)
    if sub:
        text(s, 0.8, 4.1, 11.5, 0.8, sub, 18, MIST)
    return s


def usd(v, d=2):
    return f"${v:,.{d}f}"


def shot(name):
    return SHOTS / name


CROPS = {"tab1_live_session_pricing.png": (40, 960), "tab2_bayesian_optimization.png": (110, 1230), "tab3_bandit_regret.png": (110, 1150),
         "tab4_segment_arms.png": (110, 1150), "tab5_api_playground.png": (110, 1150)}


def crop_side(name: str) -> Path:
    """Drop the Streamlit sidebar and the empty tail so the main content fills the story frame."""
    out = ASSETS / f"crop_{name}"
    im = Image.open(SHOTS / name)
    y0, y1 = CROPS.get(name, (0, im.height))
    im.crop((305, y0, im.width, min(y1, im.height))).save(out)
    return out


def story_frame(slide, img, caption_text, speaker, x=0.6, y=1.5, w=8.2, h=5.4, side_title="What happens"):
    picture(slide, img, x, y, w, h)
    box(slide, 9.0, 1.5, 3.75, 5.4, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(slide, 9.2, 1.62, 3.4, 0.35, side_title, 14, NAVY, True)
    text(slide, 9.2, 2.05, 3.4, 4.8, caption_text, 12, INK, spacing=8)
    slide.notes_slide.notes_text_frame.text = speaker


MODEL_ROWS = {  # for catalogue / comparison
    "Static rack rate": ("Baseline", "Always the rack rate (0% tier)", "No", "None"),
}

# ========================================================================================= SLIDES
# 1 title
s = new_slide("Title", dark=True)
text(s, 0.8, 1.5, 11.8, 1.9, "Hospitality Online Exploration\nPricing Engine", 46, WHITE, True, HEAD)
text(s, 0.8, 3.55, 11.5, 0.9, "GPU contextual bandits + Bayesian optimisation: end-to-end flow, model comparison, metrics at every level, and a scenario story told with the live Streamlit app", 18, MIST)
for i, (a, b) in enumerate([(f"{M['config']['n_hist']:,}", "logged history sessions (narrow band)"), (f"{M['config']['n_online']:,} x {M['config']['seeds']}", "online sessions x seeds per policy"),
                            ("9", "models and acquisition variants compared"), (GPU.replace("NVIDIA GeForce ", ""), "GPU-accelerated")]):
    text(s, 0.8 + i * 3.05, 5.0, 2.9, 0.6, a, 28, "F2B84B", True, HEAD)
    text(s, 0.8 + i * 3.05, 5.6, 2.9, 0.7, b, 13, MIST)
text(s, 0.8, 6.8, 11, 0.35, "December 2026  |  Principal ML Engineering & Revenue Management Architecture", 12, MIST)
s.notes_slide.notes_text_frame.text = "Opening: when historical prices barely vary, the system must explore safely online instead of trusting offline elasticity."

# 2 TOC placeholder
s = new_slide("Table of contents", "Navigation")
TOC["slide"] = s

# 3 exec summary
s = new_slide("Executive summary: explore safely, stay inside guardrails", "Overview",
              notes_text="Headline numbers come from the 3-seed pipeline run; the single-guest flow examples are illustrative only.")
card(s, 0.6, 1.5, 2.9, 1.6, "Offline ridge regret / session", usd(OFF["policy"]["ridge"]["avg_regret"]), f"rack rate costs {usd(OFF['static_regret'])}; MLP {usd(OFF['policy']['mlp']['avg_regret'])}", RED)
card(s, 3.67, 1.5, 2.9, 1.6, "LinUCB online regret / session", usd(ON["linucb"]["avg_regret"]), f"static {usd(ON['static']['avg_regret'])}; last third {usd(ON['linucb']['avg_regret_last_third'])}", BLUE)
card(s, 6.74, 1.5, 2.9, 1.6, "Bayesian opt regret (demo)", usd(OV["bo_mean_regret_gp"]), f"naive in-band fit {usd(OV['bo_mean_regret_naive'])}", TEAL)
card(s, 9.81, 1.5, 2.9, 1.6, "GP 95% band coverage", f"{np.mean([v['coverage95'] for v in BO.values()]):.0%}", "mean over 4 room types", NAVY)
bullets(s, 0.6, 3.4, 12.1, 3.6, [
    ("Problem.", "Hotels log prices in a narrow band (Standard $180-195, Suite $280-305). Offline elasticity models trained there cannot be trusted at -15% or +20% rates."),
    ("Approach.", "Three GPU contextual bandits (LinUCB, Contextual Thompson Sampling, Neural-Linear TS) choose discrete price tiers; a GPyTorch/BoTorch Gaussian process optimises continuous rates with EI, UCB or qEI."),
    ("Finding 1.", f"Offline models mis-price outside the band (greedy regret {usd(OFF['policy']['ridge']['avg_regret'])} ridge, {usd(OFF['policy']['mlp']['avg_regret'])} MLP vs {usd(OFF['static_regret'])} for the rack rate)."),
    ("Finding 2.", f"All three online bandits end below static regret ({usd(ON['linucb']['avg_regret'])} / {usd(ON['thompson']['avg_regret'])} / {usd(ON['neural_ts']['avg_regret'])} vs {usd(ON['static']['avg_regret'])}); the neural variant is not clearly better."),
    ("Finding 3.", "Off-policy evaluation cannot rank policies from one log of this size: standard errors exceed the gaps."),
    ("Delivery.", "Flask API (5 endpoints + Swagger), six-tab Streamlit control plane, Playwright verification, 28 automated tests."),
], size=14, gap=5)

# ---------------------------------------------------------------- Section: context & documentation
s = new_slide("The business problem and why exploration is needed", "Context & documentation")
for i, (h, b) in enumerate([
    ("Narrow price variation", "Rate changes are small and cautious, so logs cover only ~$15-25 around the rack rate. Demand elsewhere is unobserved."),
    ("Cold start", "New room types, ancillaries and channels have little or no history; a model has nothing to learn from."),
    ("Hard guardrails", "Rate floors and ceilings per room type must never be violated, whatever the model proposes."),
    ("Cancellations", "A booking is only worth its revenue if it stays; cancellation risk and displacement cost change the best rate."),
    ("Delayed feedback", "The cancellation outcome arrives days or weeks after the booking, so learning must not wait for it."),
    ("Exploration cost", "Every test price risks revenue; exploration must be capped (here at 5% of traffic) and logged with propensities."),
]):
    cx, cy = 0.6 + (i % 3) * 4.1, 1.55 + (i // 3) * 2.6
    callout(s, cx, cy, 3.95, 2.4, h, b, size=13)
caption(s, 0.6, 6.7, 12, "Domain terms are defined in the glossary (ADR, RevPAR, rack rate, displacement cost, OTA, ...).")

s = new_slide("High-level documentation: the end-to-end flow in six stages", "Context & documentation",
              notes_text="This is the one-slide summary of the README: each stage maps to code, an artifact and a Streamlit view.")
stages = [("1 Data", "Simulate narrow-band history + hidden demand/cancel oracle", "data/synthetic_generator.py", f"{M['config']['n_hist']:,} sessions"),
          ("2 Offline baseline", "Ridge / MLP margin models trained on history only", "models/evaluator.py", f"regret {usd(OFF['policy']['ridge']['avg_regret'])} / {usd(OFF['policy']['mlp']['avg_regret'])}"),
          ("3 Online bandits", "LinUCB, TS, Neural-Linear TS pick price tiers under guardrails", "models/contextual_bandits.py", f"LinUCB {usd(ON['linucb']['avg_regret'])}"),
          ("4 Bayesian opt", "GP + EI / UCB / qEI propose continuous test rates", "models/bayesian_opt.py", f"regret {usd(OV['bo_mean_regret_gp'])}"),
          ("5 Feedback loop", "Booking / cancellation outcomes update posteriors online", "models/engine.py, api/app.py", f"{len(FC['events'])} events traced"),
          ("6 Evaluate & serve", "IPS / DR off-policy evaluation, Flask API, Streamlit UI", "models/evaluator.py, ui/", "IPS vs DR vs truth")]
for i, (t, d, code, met) in enumerate(stages):
    x = 0.6 + i * 2.05
    box(s, x, 1.6, 1.95, 0.7, fill=NAVY, shape=MSO_SHAPE.PENTAGON)
    text(s, x + 0.08, 1.6, 1.7, 0.7, t, 13, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
    box(s, x, 2.4, 1.95, 3.1, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(s, x + 0.1, 2.5, 1.75, 1.5, d, 12, INK)
    text(s, x + 0.1, 4.05, 1.75, 0.6, code, 10, GREY, italic=True)
    pill(s, x + 0.12, 4.85, 1.7, met, TEAL, WHITE, 10.5, 0.45)
bullets(s, 0.6, 5.75, 12.1, 1.2, [
    ("Run it.", "python run_pipeline.py (all stages) → python api/app.py → streamlit run ui/streamlit_app.py → python verification/verify_e2e.py."),
    ("Where to look.", "README.md (math, curl, results), Streamlit tab 6 (live end-to-end flow), outputs/ (models, plots, screenshots, metrics.json, flows.json)."),
], size=13)

s = new_slide("System architecture", "Context & documentation")
cols = [("Clients", ["PMS / booking engine", "Streamlit control plane (6 tabs)", "curl / Swagger UI"], SLATE),
        ("Flask API (pydantic)", ["GET /health", "POST /bandit/recommend", "POST /bandit/feedback", "POST /bayesian/optimize", "GET /metrics/summary"], BLUE),
        ("GPU engine (PyTorch / BoTorch)", ["GPULinUCB  (A, A^-1, b on CUDA)", "GPUContextualTS  (Cholesky samples)", "GPUNeuralLinearTS  (MLP + Bayesian head)", "GP optimiser  (EI / UCB / qEI)", "Guardrails + epsilon cap + propensity log"], TEAL),
        ("Artifacts", ["outputs/models  (checkpoints)", "outputs/plots  (300 dpi)", "outputs/screenshots  (Playwright)", "outputs/metrics  (json)"], AMBER)]
for i, (h, items, col) in enumerate(cols):
    x = 0.6 + i * 3.1
    box(s, x, 1.6, 2.9, 0.55, fill=col, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
    text(s, x, 1.6, 2.9, 0.55, h, 14, WHITE, True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    box(s, x, 2.25, 2.9, 3.5, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    bullets(s, x + 0.12, 2.38, 2.7, 3.3, items, size=12, gap=7)
    if i < 3:
        text(s, x + 2.88, 3.5, 0.3, 0.5, "→", 22, GREY, True, align=PP_ALIGN.CENTER)
bullets(s, 0.6, 5.95, 12.1, 1.0, [
    ("Thread safety.", "One RLock guards posterior state; run one worker process (gunicorn -w 1 --threads N)."),
    ("Fallback.", "CUDA when available, CPU otherwise (PRICING_DEVICE=cpu); the Streamlit UI uses the API if reachable, else a local engine."),
], size=12.5)

s = new_slide("Documentation map: what lives where", "Context & documentation")
rows = [["Path", "Purpose", "Run / read"],
        ["README.md", "Setup, math, architecture, results, curl for every endpoint, screenshots", "generated by scripts/make_readme.py"],
        ["config/pricing_config.yaml", "Rooms, rack rates, floors/ceilings, tiers, alpha, v, beta, epsilon cap", "edit, then rerun the pipeline"],
        ["data/synthetic_generator.py", "Booking simulator with narrow history and hidden demand + cancellation oracle", "python data/synthetic_generator.py"],
        ["models/", "gpu_utils, features, reward_engine, contextual_bandits, bayesian_opt, evaluator, engine, flows", "imported by every other layer"],
        ["api/app.py", "Flask REST API, pydantic schemas, /docs and /openapi.json", "python api/app.py  (port 5055)"],
        ["ui/streamlit_app.py, ui/flow_tab.py", "Six-tab control plane incl. the live end-to-end flow", "streamlit run ui/streamlit_app.py"],
        ["run_pipeline.py", "Data → baseline → warm start → bandits + BO → OPE → plots", "python run_pipeline.py [--quick]"],
        ["verification/verify_e2e.py", "Boots API + UI, drives 6 tabs with Playwright, saves screenshots", "python verification/verify_e2e.py"],
        ["tests/", "28 pytest tests: linear algebra, guardrails, OPE, API", "pytest tests -q"],
        ["presentation/", "This deck and its build script", "python presentation/build_deck.py"]]
table(s, 0.6, 1.5, 12.1, rows, [3.2, 6.2, 3.2], size=11.5, row_h=0.47, aligns=[PP_ALIGN.LEFT] * 3)

s = new_slide("From domain concept to modelling choice", "Context & documentation")
rows = [["Hospitality concern", "How the engine models it", "Where"],
        ["Rack rate and price tiers (-15% … +20%)", "8 bandit arms = multipliers on each room's rack rate", "contextual_bandits.py"],
        ["Rate floor / ceiling", "Arms outside the range are masked; the final rate is clipped", "BasePolicy._prices_and_mask"],
        ["Heterogeneous guests (corporate vs OTA)", "Context features + interactions (corporate x short lead, OTA x long lead)", "features.encode"],
        ["Cancellation risk", "Online logistic c_hat shrinks revenue by (1 - c_hat)", "reward_engine.CancelRiskModel"],
        ["Displacement cost", "Convex in scarcity, charged when a room is sold", "reward_engine.displacement_cost"],
        ["Delayed cancellation", "Pending reward with c_hat, then a posterior correction", "engine.feedback, policy.correct"],
        ["Safe exploration budget", "epsilon cap 5% + logged propensities pi(a|x)", "BasePolicy.set_epsilon"],
        ["Continuous rate search", "GP over price with EI / UCB / qEI inside the guardrails", "bayesian_opt.py"]]
table(s, 0.6, 1.5, 12.1, rows, [3.6, 5.6, 2.9], size=12, row_h=0.52, aligns=[PP_ALIGN.LEFT] * 3)

# ---------------------------------------------------------------- Section: data & environment
s = new_slide("Stage 1 · Data: narrow-band history and a hidden oracle", "Data & environment")
hist = M["history"]
rows = [["Room type", "Logged price band", "Min", "Max", "Conversion"]] + [
    [k, {"Standard": "$180-195", "Deluxe": "$228-245", "Suite": "$280-305", "Ancillary_Bundle": "$55-65"}[k], usd(v["min_price"], 0), usd(v["max_price"], 0), f"{v['conversion']:.1%}"]
    for k, v in hist.items()]
table(s, 0.6, 1.55, 6.2, rows, [2.2, 1.7, 1, 1, 1.3], size=12, row_h=0.42)
bullets(s, 0.6, 3.85, 6.2, 3.1, [
    ("Context (9 features).", "lead time, day of week, length of stay, remaining inventory, channel, loyalty tier, competitor rate index, seasonality, room type."),
    ("Hidden oracle.", "Non-linear price response with heterogeneous elasticity: corporate short-lead guests inelastic, OTA long-lead leisure highly elastic; plus P(cancel | x, p)."),
    ("Why it matters.", "Agents never see the oracle; it only produces outcomes and the regret ground truth."),
], size=12.5)
picture(s, PLOTS / "offline_extrapolation.png", 7.0, 1.5, 5.8, 3.0)
caption(s, 7.0, 4.55, 5.8, "Offline ridge/MLP vs the true margin by tier: accurate only in the logged band (shaded).")
callout(s, 7.0, 5.2, 5.8, 1.7, "Takeaway", f"Greedy pricing from the offline models loses {usd(OFF['policy']['ridge']['avg_regret'])} (ridge) and {usd(OFF['policy']['mlp']['avg_regret'])} (MLP) per session; just keeping the rack rate loses {usd(OFF['static_regret'])}.", fill=BAD)

s = new_slide("Reward and guardrails", "Data & environment")
box(s, 0.6, 1.55, 12.1, 1.2, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
text(s, 0.8, 1.65, 11.7, 0.5, "R = p · y_book · (1 − ĉ)  −  C_var · y_book  −  C_disp(inv) · y_book", 24, NAVY, True, HEAD, align=PP_ALIGN.CENTER)
text(s, 0.8, 2.2, 11.7, 0.5, "p offered rate · y_book booked (0/1) · ĉ expected cancellation probability · C_var housekeeping cost · C_disp displacement opportunity cost", 12, GREY, align=PP_ALIGN.CENTER)
bullets(s, 0.6, 3.0, 6.0, 3.9, [
    ("Deviation from the brief.", "Displacement cost is charged on booked sessions only. Charged unconditionally it does not depend on price and could never change which tier is best."),
    ("Normalisation.", "Rewards are divided by each room's rack rate so one alpha / v works for rooms ($187) and ancillaries ($60)."),
    ("ĉ is learned.", "An online logistic model (not the oracle) estimates cancellation; realised cancellations train it."),
], size=13)
rows = [["Guardrail / safety control", "Setting"], ["Standard floor / ceiling", "$150 / $250"], ["Suite floor / ceiling", "$235 / $390"],
        ["Ancillary floor / ceiling", "$45 / $85"], ["epsilon cap (exploration traffic)", "5%"], ["TS propensity draws", "200 per decision"],
        ["Propensity logged", "pi(a | x) for every decision"]]
table(s, 6.9, 3.0, 5.8, rows, [3.6, 2.2], size=12.5, row_h=0.46)

# ---------------------------------------------------------------- Section: models
s = new_slide("Model catalogue: everything compared in this deck", "Models")
rows = [["Model", "Family", "Role in the flow", "Exploration mechanism", "GPU use"],
        ["Static rack rate", "Baseline", "What the legacy RMS effectively does", "None", "-"],
        ["Offline ridge", "Supervised regression", "Margin model on narrow history (greedy)", "None", "-"],
        ["Offline MLP", "Supervised neural net", "Same, non-linear (greedy)", "None", "-"],
        ["GPU LinUCB", "Contextual bandit", "Online tier choice", "Optimism: mean + alpha·sd", "A, A^-1, b on CUDA"],
        ["GPU Contextual TS", "Contextual bandit", "Online tier choice", "Posterior sampling (Cholesky)", "Batched sampling"],
        ["GPU Neural-Linear TS", "Neural + Bayesian head", "Online tier choice, learned embedding", "Sampling on last layer", "Encoder + head"],
        ["GP + EI", "Bayesian optimisation", "Continuous rate search", "Expected improvement", "BoTorch / CUDA"],
        ["GP + UCB", "Bayesian optimisation", "Continuous rate search", "mean + beta·sd", "BoTorch / CUDA"],
        ["GP + qEI", "Bayesian optimisation", "Batch of q parallel test rates", "Monte-Carlo batch EI", "BoTorch / CUDA"]]
table(s, 0.6, 1.5, 12.1, rows, [2.3, 2.3, 3.4, 2.7, 1.9], size=11.5, row_h=0.5, aligns=[PP_ALIGN.LEFT] * 5)
caption(s, 0.6, 6.6, 12, "A uniform-random logging policy is also used (only) to generate the log for off-policy evaluation.")

s = new_slide("Contextual bandits in detail", "Models")
for i, (h, b) in enumerate([
    ("GPU LinUCB", ["Per tier a: A = λI + Σ x xᵀ, b = Σ r x", "θ̂ = A⁻¹b; score = θ̂ᵀx + α·√(xᵀA⁻¹x)", "A⁻¹ kept by Sherman-Morrison (rank-1) or Cholesky inverse", f"alpha = 0.02, deterministic base policy; hit rate {ON['linucb']['best_arm_hit_rate_last_third']:.0%} (last third)"]),
    ("GPU Contextual TS", ["Sample θ̃ ~ N(θ̂, v²A⁻¹) via torch.linalg.cholesky", "Pick argmax θ̃ᵀx over valid tiers", "Propensity = Monte-Carlo win frequency (200 draws)", f"v = 0.02; explore share {ON['thompson']['explore_rate']:.1%}"]),
    ("GPU Neural-Linear TS", ["MLP encoder φ(x) trained on GPU from a replay buffer", "Exact Bayesian ridge per arm on [φ(x), x, 1]", "Head statistics rebuilt after each encoder retrain", f"Retrain every 1,000 updates; explore share {ON['neural_ts']['explore_rate']:.1%}"])]):
    x = 0.6 + i * 4.1
    box(s, x, 1.55, 3.95, 0.55, fill=[BLUE, AMBER, TEAL][i], shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
    text(s, x, 1.55, 3.95, 0.55, h, 15, WHITE, True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    box(s, x, 2.2, 3.95, 3.3, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    bullets(s, x + 0.12, 2.32, 3.7, 3.1, b, size=12, gap=7)
callout(s, 0.6, 5.7, 12.1, 1.2, "Shared safety layer", "Arms whose rate leaves [floor, ceiling] are masked; the chosen rate is clipped; epsilon-mixing is capped at 5%; pi(a|x) = (1−ε)·pi_base + ε/|valid| is logged for off-policy evaluation. Delayed outcomes call policy.correct().", size=12)

s = new_slide("Bayesian optimisation in detail", "Models")
bullets(s, 0.6, 1.55, 6.3, 5.3, [
    ("Surrogate.", "SingleTaskGP, Matérn-5/2 kernel × ScaleKernel, input normalised to the guardrail range, outcome standardised, fitted by fit_gpytorch_mll in float64 on CUDA."),
    ("Noise.", "Each tested rate's squared standard error enters as known (heteroskedastic) noise."),
    ("EI.", "Expected improvement over the best observed margin: exploits near the current best, explores where σ is large."),
    ("UCB.", "μ(p) + β·σ(p) with β = 2: an explicit optimism knob."),
    ("qEI.", "Monte-Carlo batch EI: q = 3 simultaneous rate proposals for parallel markets or room types."),
    ("Outputs.", "μ(p), σ(p), 95% band μ ± 1.96σ, acquisition scores over the whole rate grid, and the next test price(s)."),
], size=13)
picture(s, PLOTS / "gp_posterior.png", 7.1, 1.5, 5.7, 3.6)
caption(s, 7.1, 5.15, 5.7, "GP posterior vs the true latent curve for each room type (UCB, 14 iterations after 4 in-band seeds).")
callout(s, 7.1, 5.75, 5.7, 1.15, "Seeding", "The loop starts from 4 observations inside the historical band only, so every improvement comes from exploration.", size=12)

# ---------------------------------------------------------------- Section: flow with metrics
s = new_slide("Metric framework: overall, flow-level and stage-level", "Metrics across the flow")
rows = [["Level", "Question it answers", "Where measured", "Headline metric"],
        ["Stage level", "Is this step doing its job?", "Each of the 6 stages", "Offline regret · online regret · GP regret/coverage · feedback reward · OPE error"],
        ["Flow level", "Does a worked scenario end well?", "Flows A-D, 2+ examples each", "Per-example regret vs oracle-best tier · BO regret naive vs GP · reward per event"],
        ["Overall", "Is the whole system better than the legacy approach?", "3-seed pipeline over 10,000 sessions", f"LinUCB {usd(ON['linucb']['avg_regret'])} vs static {usd(ON['static']['avg_regret'])} regret/session; GP coverage {np.mean([v['coverage95'] for v in BO.values()]):.0%}"]]
table(s, 0.6, 1.55, 12.1, rows, [1.5, 3.3, 3.0, 5.0], size=12.5, row_h=0.8, aligns=[PP_ALIGN.LEFT] * 4)
bullets(s, 0.6, 5.2, 12.1, 1.7, [
    ("Regret.", "Oracle-best expected margin minus the chosen tier's expected margin, in $ per session (lower is better)."),
    ("Coverage.", "Share of the rate grid where the true latent curve lies inside the GP's 95% band."),
    ("Honesty rule.", "Single guests are noisy illustrations; overall, multi-seed numbers are the headline."),
], size=13)

s = new_slide("Stage-level metrics at a glance", "Metrics across the flow")
rows = [["Stage", "Metric", "Value", "Reference / comparison"],
        ["1 Data", "Logged sessions · price band", f"{M['config']['n_hist']:,} · ~$15-25 wide", "Rack rate +/-20% never observed"],
        ["2 Offline baseline", "Greedy regret / session (ridge · MLP)", f"{usd(OFF['policy']['ridge']['avg_regret'])} · {usd(OFF['policy']['mlp']['avg_regret'])}", f"static {usd(OFF['static_regret'])}"],
        ["3 Online bandits", "Avg regret / session (LinUCB · TS · Neural TS)", f"{usd(ON['linucb']['avg_regret'])} · {usd(ON['thompson']['avg_regret'])} · {usd(ON['neural_ts']['avg_regret'])}", f"static {usd(ON['static']['avg_regret'])}"],
        ["3 Online bandits", "Last-third regret (LinUCB · TS · Neural TS)", f"{usd(ON['linucb']['avg_regret_last_third'])} · {usd(ON['thompson']['avg_regret_last_third'])} · {usd(ON['neural_ts']['avg_regret_last_third'])}", f"static {usd(ON['static']['avg_regret_last_third'])}"],
        ["4 Bayesian opt", "Regret at GP argmax (EI · UCB · qEI)", f"{usd(ACQ['EI']['mean_regret'])} · {usd(ACQ['UCB']['mean_regret'])} · {usd(ACQ['qEI']['mean_regret'])}", f"naive in-band fit {usd(OV['bo_mean_regret_naive'])}"],
        ["4 Bayesian opt", "GP 95% coverage (4 rooms, pipeline)", f"{np.mean([v['coverage95'] for v in BO.values()]):.0%}", "Ancillary_Bundle lowest"],
        ["5 Feedback loop", "Reward: booked · not booked · cancelled", " · ".join(usd(e["final_reward"]) for e in FC["events"]), "delayed case corrected"],
        ["6 OPE", "|DR − true| (LinUCB · TS · Neural TS · static)", " · ".join(usd(abs(OPE[k]["dr"] - OPE[k]["true_value"])) for k in ("linucb", "thompson", "neural_ts", "static")), "DR s.e. ≈ $2.6-2.8"]]
table(s, 0.6, 1.5, 12.1, rows, [1.7, 4.2, 3.4, 2.8], size=11.5, row_h=0.55, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT])

s = new_slide("Stage 2 · Offline baseline fails outside the logged band", "Metrics across the flow", subtitle="Models trained only on narrow-band history, evaluated on the full tier range")
bar_chart(s, 0.6, 1.7, 5.4, 3.7, ["Static rack rate", "Offline ridge", "Offline MLP"], {"Regret $/session": [OFF["static_regret"], OFF["policy"]["ridge"]["avg_regret"], OFF["policy"]["mlp"]["avg_regret"]]},
          [SLATE], "Greedy-pricing regret per session ($)", point_colors=[SLATE, RED, RED])
rows = [["Tier"] + LABELS, ["Ridge RMSE $"] + [f"{v:.1f}" for v in OFF["per_tier_rmse"]["ridge"]], ["MLP RMSE $"] + [f"{v:.1f}" for v in OFF["per_tier_rmse"]["mlp"]]]
fills = {(r, c): (GOOD if c == 4 else None) for r in (1, 2) for c in (4,)}
table(s, 6.2, 1.9, 6.6, rows, [1.6] + [1] * 8, size=10, row_h=0.45, fills=fills)
bullets(s, 6.2, 3.5, 6.6, 3.4, [
    ("Error is smallest at the base tier", "(inside the logged band) and grows with distance: 2-3× larger at -15% and +20%."),
    ("The MLP is worse than ridge", f"({usd(OFF['policy']['mlp']['avg_regret'])} vs {usd(OFF['policy']['ridge']['avg_regret'])}): flexibility without data overfits the band."),
    ("Neither beats the rack rate", f"({usd(OFF['static_regret'])}), which is why online exploration is needed."),
], size=13)

s = new_slide("Stage 3 · Online bandits: all models compared", "Metrics across the flow", subtitle=f"{M['config']['n_online']:,} sessions, {M['config']['seeds']} seeds, mean per policy")
order = ["linucb", "thompson", "neural_ts", "static"]
rows = [["Model", "Avg regret $", "First-third $", "Last-third $", "Explore", "Best-tier hit (last third)", "Cum. margin $"]]
for k in order:
    v = ON[k]
    rows.append([NAMES[k], f"{v['avg_regret']:.2f}", f"{v['avg_regret_first_third']:.2f}", f"{v['avg_regret_last_third']:.2f}", f"{v['explore_rate']:.1%}", f"{v['best_arm_hit_rate_last_third']:.0%}", f"{v['cumulative_expected_margin']:,.0f}"])
best = min(order[:3], key=lambda k: ON[k]["avg_regret"])
fills = {(1 + order.index(best), 1): GOOD}
table(s, 0.6, 1.75, 7.2, rows, [2.2, 1.1, 1.2, 1.2, 1, 1.5, 1.4], size=11, row_h=0.5, fills=fills)
bar_chart(s, 8.0, 1.65, 4.8, 3.2, [NAMES[k] for k in order], {"Avg regret": [ON[k]["avg_regret"] for k in order]}, [BLUE], "Average regret per session ($)",
          point_colors=[BLUE, AMBER, TEAL, SLATE], size=10)
bullets(s, 0.6, 4.55, 7.2, 2.4, [
    ("All three bandits beat static", f"by {usd(ON['static']['avg_regret'] - ON['linucb']['avg_regret'])}-{usd(ON['static']['avg_regret'] - ON['thompson']['avg_regret'])} per session on average and about ${ON['static']['avg_regret_last_third'] - ON['linucb']['avg_regret_last_third']:.1f} in the last third."),
    ("Thompson variants explore more", f"({ON['thompson']['explore_rate']:.1%} / {ON['neural_ts']['explore_rate']:.1%}) than LinUCB ({ON['linucb']['explore_rate']:.1%}) but end at similar regret."),
    ("Neural-Linear TS is not clearly better:", "the simulator's heterogeneity is mostly captured by the engineered interaction features."),
    ("Best-tier hit rate is low (about a quarter) for all:", "neighbouring tiers differ little in margin, so choosing a near-best tier is the realistic goal."),
], size=12, gap=4)
caption(s, 8.0, 5.0, 4.8, "Green cell = lowest average regret among the learning policies.")

s = new_slide("Stage 3 · Regret and margin over time", "Metrics across the flow")
picture(s, PLOTS / "regret_curves.png", 0.6, 1.5, 6.0, 4.1)
picture(s, PLOTS / "explore_rate.png", 6.75, 1.5, 6.0, 4.1)
bullets(s, 0.6, 5.75, 12.1, 1.2, [
    ("Regret grows more slowly than static", "once the posteriors have learned (the gap opens after roughly 5,000-6,000 sessions)."),
    ("Right: exploration share over time", "(rolling 300) - LinUCB stays near its epsilon floor, Thompson variants explore more."),
    ("Seed spread (shaded, left) is large:", f"{usd(ON['linucb']['cumulative_regret'], 0)} cumulative regret for LinUCB vs {usd(ON['static']['cumulative_regret'], 0)} static over 10,000 sessions, so read claims as ranges."),
], size=13)

s = new_slide("Stage 3 · What the policies learned: arm allocation by segment", "Metrics across the flow")
picture(s, PLOTS / "arm_heatmaps.png", 0.6, 1.45, 7.6, 5.4)
bullets(s, 8.4, 1.6, 4.4, 5.2, [
    ("Rows:", "loyalty tier, booking channel and inventory scarcity; columns: the 8 price tiers; cell = share of sessions priced at that tier (second half of the run)."),
    ("Corporate guests", "are steered to higher tiers (mean tier index 5.3 of 0-7) than OTA guests (2.9) in the LinUCB run - the heterogeneity the oracle encodes."),
    ("Scarce inventory", "shifts allocation upward, consistent with displacement cost."),
    ("The three policies agree", "on direction but differ in how concentrated their choices are."),
], size=13)

s = new_slide("Stage 4 · Bayesian optimisation: EI vs UCB vs qEI", "Metrics across the flow", subtitle="Standard and Suite, 4 in-band seeds then exploration; metrics averaged over both rooms")
rows = [["Acquisition", "Evals", "Regret at GP argmax $", "Best-tested regret $", "|argmax error| $", "95% coverage"]]
for a in ("EI", "UCB", "qEI"):
    v = ACQ[a]
    rows.append([a + (" (q=3)" if a == "qEI" else ""), v["n_obs"], f"{v['mean_regret']:.2f}", f"{v['mean_best_tested_regret']:.2f}", f"{v['mean_argmax_err']:.1f}", f"{v['mean_coverage']:.0%}"])
rows.append(["Naive in-band linear fit", "4", f"{OV['bo_mean_regret_naive']:.2f}", "-", "-", "-"])
bestacq = min(("EI", "UCB", "qEI"), key=lambda a: ACQ[a]["mean_regret"])
table(s, 0.6, 1.8, 7.4, rows, [2.4, 1.1, 1.7, 1.6, 1.4, 1.2], size=11.5, row_h=0.55, fills={(1 + ("EI", "UCB", "qEI").index(bestacq), 2): GOOD})
bar_chart(s, 8.2, 1.7, 4.6, 3.3, ["EI", "UCB", "qEI", "Naive fit"], {"Regret": [ACQ["EI"]["mean_regret"], ACQ["UCB"]["mean_regret"], ACQ["qEI"]["mean_regret"], OV["bo_mean_regret_naive"]]},
          [TEAL], "Regret at chosen rate ($/session)", point_colors=[TEAL, TEAL, TEAL, RED])
bullets(s, 0.6, 4.9, 12.1, 2.0, [
    ("Every GP variant removes almost all the regret", f"of the naive in-band extrapolation ({usd(OV['bo_mean_regret_naive'])}), which jumps to a rate boundary because the in-band slope is tiny."),
    ("qEI buys parallelism, not accuracy:", "q = 3 proposals per round, fewer rounds for a similar number of evaluations."),
    ("Caveat:", "two rooms and one noise seed; differences between acquisitions are within noise and should not be over-read."),
], size=12.5)

s = new_slide("Stage 4 · GP posterior quality by room type", "Metrics across the flow", subtitle="Pipeline run: UCB, beta = 2, 14 iterations after 4 in-band seeds")
rows = [["Room type", "Historical band $", "GP argmax $", "True optimum $", "|error| $", "Next EI price $", "95% coverage"]]
fills = {}
for i, (k, v) in enumerate(BO.items(), 1):
    rows.append([k, f"{v['hist_band'][0]}-{v['hist_band'][1]}", f"{v['gp_argmax']:.0f}", f"{v['true_argmax']:.0f}", f"{abs(v['gp_argmax'] - v['true_argmax']):.1f}", f"{v['next_price_EI']:.0f}", f"{v['coverage95']:.0%}"])
    fills[(i, 6)] = GOOD if v["coverage95"] >= 0.9 else BAD
table(s, 0.6, 1.8, 12.1, rows, [2.3, 1.8, 1.5, 1.7, 1.2, 1.7, 1.5], size=12.5, row_h=0.5, fills=fills)
bullets(s, 0.6, 4.5, 6.0, 2.4, [
    ("Argmax within ~$6", "of the true optimum for every room type."),
    ("Coverage is uneven:", f"Suite {BO['Suite']['coverage95']:.0%}, Deluxe {BO['Deluxe']['coverage95']:.0%}, but Standard {BO['Standard']['coverage95']:.0%} and Ancillary_Bundle {BO['Ancillary_Bundle']['coverage95']:.0%} - the GP is over-confident far from its data."),
    ("EI proposes edge rates", "where σ is largest - that is exploration working as designed."),
], size=12.5)
picture(s, PLOTS / "bo_convergence.png", 6.9, 4.5, 5.9, 2.45)

s = new_slide("Stage 5 · Feedback loop: three outcomes through the engine", "Metrics across the flow", subtitle="Same guest context (corporate, short lead), recommend → feedback")
rows = [["Outcome", "Rate", "Propensity", "Feedback steps", "Final reward $", "‖Δθ‖ chosen arm"]]
for e in FC["events"]:
    rows.append([e["case"], usd(e["price"]), f"{e['propensity']:.3f}", " → ".join(f"{x['step']}: {usd(x['reward'])}" for x in e["stages"]), usd(e["final_reward"]), f"{e['theta_shift']:.4f}"])
table(s, 0.6, 1.8, 12.1, rows, [2.6, 1, 1.1, 4.4, 1.3, 1.5], size=11.5, row_h=0.62, fills={(3, 4): BAD, (1, 4): GOOD})
bar_chart(s, 0.6, 4.35, 5.3, 2.6, ["Booked", "No booking", "Cancelled"], {"Reward": [e["final_reward"] for e in FC["events"]]}, [TEAL], "Realised net margin per event ($)",
          point_colors=[TEAL, SLATE, RED], size=10)
sm = FC["service_metrics"]
bullets(s, 6.2, 4.4, 6.6, 2.5, [
    ("Delayed cancellation:", f"first applied with ĉ ({usd(FC['events'][2]['stages'][0]['reward'])}), then corrected to {usd(FC['events'][2]['final_reward'])} when the cancellation arrives - without counting the session twice."),
    ("Service metrics:", f"{sm['decisions']} decisions, {sm['bookings']} bookings, {sm['cancellations']} cancellation, conversion {sm['conversion_rate']:.0%}, cumulative net margin {usd(sm['cumulative_net_margin'])}."),
    ("‖Δθ‖", "shows each outcome moves the chosen arm's weights; larger shifts for outcomes that contradict the prediction."),
], size=12, gap=4)

s = new_slide("Stage 6 · Off-policy evaluation: IPS vs Doubly Robust", "Metrics across the flow", subtitle="Estimated from an 8,000-session uniform-random log with recorded propensities")
ok = ["linucb", "thompson", "neural_ts", "static"]
cd = CategoryChartData()
cd.categories = [NAMES[k] for k in ok]
for lab, key in (("True value", "true_value"), ("IPS", "ips"), ("Doubly Robust", "dr")):
    cd.add_series(lab, [OPE[k][key] for k in ok])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.7), Inches(6.3), Inches(3.6), cd)
ch = gf.chart
ch.font.size, ch.font.name = Pt(10), BODY
ch.has_legend = True
ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 70, 84
ch.value_axis.major_gridlines.format.line.color.rgb = rgb(MIST)
ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
for sr, c in zip(ch.plots[0].series, ("1B1B1B", BLUE, AMBER)):
    sr.format.fill.solid()
    sr.format.fill.fore_color.rgb = rgb(c)
ch.plots[0].has_data_labels = True
ch.plots[0].data_labels.number_format, ch.plots[0].data_labels.number_format_is_linked = "0.0", False
ch.plots[0].data_labels.font.size = Pt(9)
ch.has_title = True
ch.chart_title.text_frame.text = "Policy value ($ / session; axis starts at 70)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
rows = [["Policy", "True", "IPS ± se", "SNIPS", "DR ± se", "|DR−true|", "ESS"]]
for k in ok:
    v = OPE[k]
    rows.append([NAMES[k], f"{v['true_value']:.2f}", f"{v['ips']:.2f} ± {v['ips_se']:.1f}", f"{v['snips']:.2f}", f"{v['dr']:.2f} ± {v['dr_se']:.1f}", f"{abs(v['dr'] - v['true_value']):.2f}", f"{v['ess']:.0f}"])
table(s, 7.1, 1.8, 5.7, rows, [1.9, 0.9, 1.4, 0.9, 1.4, 1.0, 0.8], size=10, row_h=0.48)
bullets(s, 7.1, 4.4, 5.7, 2.5, [
    ("Estimates land within ~$0.6-3.6 of the truth,", "but standard errors (~$2.6-3.7) exceed the gaps between policies."),
    ("DR is not uniformly better than IPS here:", "its reward model is a simple per-arm ridge."),
    ("Implication:", "ranking policies needs a larger log or online A/B tests."),
], size=12, gap=4)
caption(s, 0.6, 5.5, 6.3, "ESS = effective sample size of the importance weights (out of 8,000).")

# ---------------------------------------------------------------- Section: flows (examples)
s = new_slide("Flow A · Bandit session pricing: two guests, four decisions each", "Flow-level examples",
              subtitle="LinUCB warm-started on narrow history, then 10,000 online sessions; regret vs the oracle-best tier")
for i, e in enumerate(FA["examples"]):
    x = 0.6 + i * 6.2
    c = e["ctx"]
    text(s, x, 1.65, 5.9, 0.3, f"Example {i + 1}: {e['name']}", 14, NAVY, True)
    text(s, x, 1.97, 5.9, 0.3, f"lead {c['lead_time_days']}d · {c['booking_channel']} · {c['loyalty_tier']} · inventory {c['remaining_inventory_pct']:.0%} · oracle-best: {LABELS[e['best_arm']]}", 11, GREY)
    names = list(e["picks"].keys())
    pc = [SLATE, RED, AMBER, BLUE]
    bar_chart(s, x, 2.25, 5.9, 2.75, ["Static", "Offline ridge", "LinUCB warm", "LinUCB learned"], {"Regret": [e["picks"][n]["regret"] for n in names]}, [BLUE],
              "Regret of each decision ($)", point_colors=pc, size=10)
    rows = [["Decision", "Tier", "Rate", "True margin"]] + [[n.replace("LinUCB - ", "LinUCB "), v["label"], usd(v["price"], 0), usd(v["margin"])] for n, v in e["picks"].items()]
    table(s, x, 5.08, 5.9, rows, [2.8, 1.5, 0.8, 1.2], size=10, row_h=0.3)
text(s, 0.6, 6.7, 12.1, 0.25, "Single guests are noisy: ridge happens to pick the best tier for example 1 yet is worst for example 2; the multi-seed result on the previous slides is the reliable one.", 10, GREY, italic=True)

s = new_slide("Flow B · Bayesian optimisation: two room types", "Flow-level examples", subtitle="4 in-band seeds, then 10 UCB evaluations; naive = linear fit on the in-band points")
for i, r in enumerate(FB["rooms"]):
    x = 0.6 + i * 6.2
    m = r["metrics"]
    text(s, x, 1.65, 5.9, 0.3, f"Example {i + 1}: {r['room']} (true optimum {usd(m['true_optimum'], 0)})", 14, NAVY, True)
    bar_chart(s, x, 2.0, 5.9, 2.5, ["Naive linear", "GP before", "GP after"], {"Regret": [m["regret_naive"], m["regret_gp_before"], m["regret_gp_after"]]}, [TEAL],
              "Regret at chosen rate ($)", point_colors=[RED, AMBER, TEAL], size=10)
    rows = [["Metric", "Value"], ["Chosen rate: naive → GP before → GP after", f"{usd(m['naive_linear_pick'], 0)} → {usd(m['gp_argmax_before'], 0)} → {usd(m['gp_argmax_after'], 0)}"],
            ["95% coverage before → after", f"{m['coverage_before']:.0%} → {m['coverage_after']:.0%}"], ["σ inside band / outside band", f"{m['mean_sigma_in_band']:.2f} / {m['mean_sigma_outside']:.2f}"],
            ["Observations used", str(m["n_obs"])]]
    table(s, x, 4.6, 5.9, rows, [3.6, 2.3], size=11, row_h=0.4)
text(s, 0.6, 6.75, 12.1, 0.25, "σ is ~2.5× larger outside the band than inside - the GP knows where it does not know, which is what directs exploration.", 10, GREY, italic=True)

s = new_slide("Flow C · Feedback loop: booked, not booked, cancelled", "Flow-level examples")
picture(s, SEC / "flowC.png", 0.6, 1.45, 8.4, 5.4)
bullets(s, 9.2, 1.55, 3.6, 5.3, [
    ("Booked, stayed:", f"reward {usd(FC['events'][0]['final_reward'])} = price × (1−0) − C_var − C_disp; posterior moves toward this tier for similar guests."),
    ("Not booked:", "reward $0, but the arm still learns that this rate lost the sale (conversion head too)."),
    ("Booked then cancelled:", f"pending reward uses ĉ ({usd(FC['events'][2]['stages'][0]['reward'])}); when the cancellation arrives the posterior is corrected to {usd(FC['events'][2]['final_reward'])}."),
    ("Why it matters:", "the system learns at booking time instead of waiting weeks for stay completion."),
], size=12.5)

s = new_slide("Flow-level metrics summary", "Flow-level examples")
rows = [["Flow", "Examples", "Flow-level metric", "Result", "Takeaway"],
        ["A  Bandit session pricing", "2 guests", "Mean per-guest regret: static · offline ridge · LinUCB", f"{usd(OV['mean_example_regret_static'])} · {usd(OV['mean_example_regret_offline'])} · {usd(OV['mean_example_regret_linucb'])}", "Individual guests are noisy; trust stream-level regret"],
        ["A  (stream)", "10,000 sessions", "LinUCB vs static avg regret; best-tier hit rate", f"{usd(OV['online_avg_regret'])} vs {usd(OV['online_static_regret'])}; {OV['online_best_arm_hit_last_third']:.0%}", "Small but consistent edge in one seed"],
        ["B  Bayesian optimisation", "2 rooms", "Mean regret: naive fit vs GP after exploration", f"{usd(OV['bo_mean_regret_naive'])} vs {usd(OV['bo_mean_regret_gp'])}", "Clear win: GP finds the optimum near the true rate"],
        ["C  Feedback loop", "3 events", "Total reward · corrections applied", f"{usd(OV['feedback_reward_total'])} · 1", "Delayed cancellation handled without double counting"],
        ["D  Off-policy evaluation", "4 policies", "|DR − true| range · DR s.e.", f"{min(abs(OPE[k]['dr'] - OPE[k]['true_value']) for k in OPE):.2f}-{max(abs(OPE[k]['dr'] - OPE[k]['true_value']) for k in OPE):.2f} · ~$2.7", "Estimates are unbiased-ish but too noisy to rank"]]
table(s, 0.6, 1.55, 12.1, rows, [2.3, 1.3, 3.5, 2.4, 3.2], size=11.5, row_h=0.8, aligns=[PP_ALIGN.LEFT] * 5)

# ---------------------------------------------------------------- Section: model comparison
s = new_slide("Cross-model comparison across the whole flow", "Model comparison", subtitle="Lower is better for every $ column; '-' = not applicable at that stage")
def dre(k):
    return usd(abs(OPE[k]["dr"] - OPE[k]["true_value"]))
rows = [["Model", "Stage 2 offline regret", "Stage 3 online regret", "Stage 3 last-third", "Stage 4 BO regret", "Flow A guest regret", "Stage 6 |DR−true|", "Verdict"],
        ["Static rack rate", usd(OFF["static_regret"]), usd(ON["static"]["avg_regret"]), usd(ON["static"]["avg_regret_last_third"]), "-", usd(OV["mean_example_regret_static"]), dre("static"), "Safe floor, never improves"],
        ["Offline ridge", usd(OFF["policy"]["ridge"]["avg_regret"]), "-", "-", "-", usd(OV["mean_example_regret_offline"]), "-", "Fails outside band"],
        ["Offline MLP", usd(OFF["policy"]["mlp"]["avg_regret"]), "-", "-", "-", "-", "-", "Worst offline model"],
        ["LinUCB", "-", usd(ON["linucb"]["avg_regret"]), usd(ON["linucb"]["avg_regret_last_third"]), "-", usd(OV["mean_example_regret_linucb"]), dre("linucb"), "Best simple choice"],
        ["Contextual TS", "-", usd(ON["thompson"]["avg_regret"]), usd(ON["thompson"]["avg_regret_last_third"]), "-", "-", dre("thompson"), "Comparable; more exploration"],
        ["Neural-Linear TS", "-", usd(ON["neural_ts"]["avg_regret"]), usd(ON["neural_ts"]["avg_regret_last_third"]), "-", "-", dre("neural_ts"), "No gain; ~1.3× slower"],
        ["GP + EI", "-", "-", "-", usd(ACQ["EI"]["mean_regret"]), "-", "-", "Continuous rates"],
        ["GP + UCB", "-", "-", "-", usd(ACQ["UCB"]["mean_regret"]), "-", "-", "Continuous rates, tunable β"],
        ["GP + qEI", "-", "-", "-", usd(ACQ["qEI"]["mean_regret"]), "-", "-", "Parallel batches"]]
fills = {(1, 2): BAD, (2, 1): BAD, (3, 1): BAD}
for k, r_ in (("linucb", 4), ("thompson", 5), ("neural_ts", 6)):
    fills[(r_, 2)] = GOOD
for r_ in (7, 8, 9):
    fills[(r_, 4)] = GOOD
table(s, 0.6, 1.7, 12.1, rows, [1.9, 1.3, 1.3, 1.2, 1.2, 1.3, 1.3, 2.6], size=10.5, row_h=0.47, fills=fills, aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 6 + [PP_ALIGN.LEFT])
caption(s, 0.6, 6.5, 12, "Green = learns better than the rack rate at that stage; red = worse than or equal to the rack rate. Pipeline log: ~61s for Neural-Linear TS vs ~45-47s for the linear variants (3 seeds, GPU).")

s = new_slide("Which model for which job?", "Model comparison")
rows = [["Situation", "Recommended", "Why (evidence in this deck)"],
        ["Choose among discrete price tiers, little data", "GPU LinUCB", f"Lowest average regret ({usd(ON['linucb']['avg_regret'])}), deterministic, cheapest, easy to audit"],
        ["Need diversified exploration / parallel shoppers", "Contextual TS", f"Regret {usd(ON['thompson']['avg_regret'])}; sampling spreads tests across concurrent sessions"],
        ["Strongly non-linear context effects, lots of data", "Neural-Linear TS", f"Matches linear here ({usd(ON['neural_ts']['avg_regret'])}); only worth the cost if features fail"],
        ["Search a continuous rate for one segment", "GP + UCB (or EI)", f"Regret {usd(ACQ['UCB']['mean_regret'])}-{usd(ACQ['EI']['mean_regret'])} vs naive {usd(OV['bo_mean_regret_naive'])}"],
        ["Test several rooms / markets at once", "GP + qEI", "q proposals per round"],
        ["Judge a new policy before launch", "DR / IPS from logged propensities", "Useful as a sanity check; too noisy to rank close policies"],
        ["Never", "Offline-model greedy pricing", f"Regret {usd(OFF['policy']['ridge']['avg_regret'])}-{usd(OFF['policy']['mlp']['avg_regret'])} outside the band"]]
table(s, 0.6, 1.5, 12.1, rows, [3.8, 2.6, 5.7], size=12, row_h=0.62, aligns=[PP_ALIGN.LEFT] * 3)

s = new_slide("Overall metrics dashboard", "Model comparison")
card(s, 0.6, 1.5, 2.9, 1.5, "Offline ridge regret", usd(OFF["policy"]["ridge"]["avg_regret"]), f"MLP {usd(OFF['policy']['mlp']['avg_regret'])}", RED)
card(s, 3.67, 1.5, 2.9, 1.5, "LinUCB regret", usd(ON["linucb"]["avg_regret"]), f"static {usd(ON['static']['avg_regret'])}", BLUE)
card(s, 6.74, 1.5, 2.9, 1.5, "Contextual TS regret", usd(ON["thompson"]["avg_regret"]), f"explore {ON['thompson']['explore_rate']:.1%}", AMBER)
card(s, 9.81, 1.5, 2.9, 1.5, "Neural-Linear TS regret", usd(ON["neural_ts"]["avg_regret"]), f"explore {ON['neural_ts']['explore_rate']:.1%}", TEAL)
card(s, 0.6, 3.15, 2.9, 1.5, "GP argmax error (mean)", f"${np.mean([abs(v['gp_argmax'] - v['true_argmax']) for v in BO.values()]):.1f}", "4 room types", TEAL)
card(s, 3.67, 3.15, 2.9, 1.5, "GP 95% coverage", f"{np.mean([v['coverage95'] for v in BO.values()]):.0%}", "pipeline, 4 rooms", NAVY)
card(s, 6.74, 3.15, 2.9, 1.5, "BO regret (GP vs naive)", usd(OV["bo_mean_regret_gp"]), f"naive {usd(OV['bo_mean_regret_naive'])}", TEAL)
card(s, 9.81, 3.15, 2.9, 1.5, "OPE DR std. error", "≈ $2.7", "per policy value estimate", SLATE)
rows = [["Run facts", "Value"], ["Device", GPU], ["Pipeline runtime (3 seeds, 4 policies, BO)", f"{M['runtime_sec']:.0f} s"], ["History / online sessions", f"{M['config']['n_hist']:,} / {M['config']['n_online']:,} × {M['config']['seeds']} seeds"],
        ["Automated tests", "28 passing (GPU and CPU)"], ["End-to-end verification", "API + 6 Streamlit tabs captured by Playwright"]]
table(s, 0.6, 4.8, 12.1, rows, [4.5, 7.6], size=11.5, row_h=0.34)

# ---------------------------------------------------------------- Section: story
s = new_slide("The story: a revenue manager's morning in the app", "Scenario story",
              notes_text="Eight scenes, each using a real screenshot from the Playwright run.")
scenes = ["Sees the whole picture (tab 6)", "Prices an incoming corporate guest (tab 1)", "Compares decisions for corporate vs OTA guests (flow A)", "Searches for a better rate with the GP (tab 2)",
          "Monitors regret and exploration (tab 3)", "Checks what the policy learned per segment (tab 4)", "Handles a delayed cancellation (flow C)", "Integrates via the API and checks OPE (tab 5, flow D)"]
for i, t in enumerate(scenes):
    x, y = 0.6 + (i % 2) * 6.1, 1.6 + (i // 2) * 1.25
    box(s, x, y, 5.9, 1.05, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(s, x + 0.15, y, 0.7, 1.05, str(i + 1), 30, TEAL, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.95, y, 4.8, 1.05, t, 15, NAVY, True, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.65, 12.1, 0.3, "Cast: Priya, revenue manager at a 300-room city hotel; goal: lift margin without breaking rate floors or trust.", 12, GREY, italic=True)

s = new_slide("Scene 1 · The whole picture on one screen", "Scenario story")
story_frame(s, SEC / "header.png", ["Priya opens tab 6, the end-to-end flow. The six-stage banner shows the system's story at a glance.",
                                    f"Offline ridge regret {usd(OFF['policy']['ridge']['avg_regret'])} vs the rack rate {usd(OFF['static_regret'])}: the legacy models cannot be trusted off-band.",
                                    f"LinUCB online regret {usd(ON['linucb']['avg_regret'])} vs static {usd(ON['static']['avg_regret'])}; BO regret {usd(OV['bo_mean_regret_gp'])}.",
                                    "She decides to let the engine explore, within guardrails."],
            "Tab 6 header: stage banner.")
s = new_slide("Scene 2 · Pricing an incoming corporate guest", "Scenario story")
story_frame(s, crop_side("tab1_live_session_pricing.png"), ["A corporate Gold member books 12 days out; inventory is 35%.",
                                                       "Tab 1 shows every tier's expected margin with uncertainty bars; grey bars would be blocked by guardrails.",
                                                       "LinUCB recommends +20% ($224.40): high expected conversion, margin well above the rack rate.",
                                                       "Propensity and decision type (explore/exploit) are shown so the choice is auditable.",
                                                       "Clicking 'Simulate booking outcome' updates the posterior online."],
            "Tab 1: live session pricing.")
s = new_slide("Scene 3 · Two very different guests, two different answers", "Scenario story")
story_frame(s, SEC / "flowA.png", [f"Corporate guest: oracle-best tier {LABELS[FA['examples'][0]['best_arm']]}; OTA leisure guest: {LABELS[FA['examples'][1]['best_arm']]}.",
                                   "The offline ridge picks +20% for both - right for one, badly wrong for the other.",
                                   "LinUCB warm start and learned decisions sit between; per-guest results are noisy.",
                                   f"Over the stream LinUCB averages {usd(OV['online_avg_regret'])} vs {usd(OV['online_static_regret'])} for static."],
            "Flow A crop from tab 6.")
s = new_slide("Scene 4 · Searching for a better rate with the Gaussian process", "Scenario story")
story_frame(s, crop_side("tab2_bayesian_optimization.png"), ["For the Standard room Priya wants the best continuous rate, not just a tier.",
                                                        "The GP posterior (orange) tracks the dashed true curve inside the blue historical band and widens outside it.",
                                                        "The purple acquisition curve peaks where exploration is most valuable; the dotted line is the next test rate.",
                                                        "A naive fit on the in-band points would jump to a boundary."],
            "Tab 2: Bayesian optimisation.")
s = new_slide("Scene 5 · Monitoring regret and exploration", "Scenario story")
story_frame(s, crop_side("tab3_bandit_regret.png"), ["After a simulation batch Priya checks cumulative margin and regret against the oracle.",
                                                "The learning policies bend away from the static line; exploration share hovers near the epsilon-driven floor instead of dying out.",
                                                "The OPE panel at the bottom compares IPS and DR to the true value.",
                                                f"Neural-Linear TS ({usd(ON['neural_ts']['avg_regret'])}) is no better than LinUCB ({usd(ON['linucb']['avg_regret'])}), so she keeps the simpler model."],
            "Tab 3: regret analytics.")
s = new_slide("Scene 6 · What did the policy learn per segment?", "Scenario story")
story_frame(s, crop_side("tab4_segment_arms.png"), ["Tab 4 shows learned context weights θ̂ per tier and arm-share heatmaps.",
                                               "Corporate and high-loyalty guests drift to upper tiers; OTA guests to lower ones.",
                                               "Scarce inventory pushes allocation up, as displacement cost suggests.",
                                               "This is the explanation she can give her commercial director."],
            "Tab 4: segments and arms.")
s = new_slide("Scene 7 · A cancellation arrives after the booking", "Scenario story")
story_frame(s, SEC / "flowC.png", ["A booking is recorded as pending: reward uses the expected cancellation risk ĉ.",
                                   f"Days later the guest cancels: the posterior is corrected from {usd(FC['events'][2]['stages'][0]['reward'])} to {usd(FC['events'][2]['final_reward'])}.",
                                   "No double counting; the cancellation model also learns from the outcome.",
                                   f"Service metrics after three events: {FC['service_metrics']['bookings']} bookings, {FC['service_metrics']['cancellations']} cancellation."],
            "Flow C crop from tab 6.")
s = new_slide("Scene 8 · Integrating through the API and checking OPE", "Scenario story")
picture(s, crop_side("tab5_api_playground.png"), 0.6, 1.5, 4.6, 5.4)
picture(s, SEC / "flowD.png", 5.35, 1.5, 4.5, 5.4)
box(s, 10.0, 1.5, 2.8, 5.4, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
text(s, 10.15, 1.6, 2.5, 0.35, "What happens", 14, NAVY, True)
text(s, 10.15, 2.0, 2.55, 4.8, ["The booking engine calls /recommend and /feedback; tab 5 lets Priya test each endpoint live.", "Before trusting a new policy she reads OPE: IPS and DR both land within a few dollars of truth, but the error bars overlap.", "Decision: roll out gradually with the epsilon cap and re-check weekly."], 11.5, INK, spacing=8)

s = new_slide("Conclusions and next steps", "Wrap-up")
bullets(s, 0.6, 1.5, 6.0, 5.4, [
    ("Offline is not enough:", f"narrow-band logs give models that lose {usd(OFF['policy']['ridge']['avg_regret'])}-{usd(OFF['policy']['mlp']['avg_regret'])}/session off-band."),
    ("Online learning pays:", f"all three bandits end at {usd(min(ON[k]['avg_regret'] for k in order[:3]))}-{usd(max(ON[k]['avg_regret'] for k in order[:3]))} vs {usd(ON['static']['avg_regret'])} static."),
    ("Prefer the simple model:", "LinUCB matches the neural variant at lower cost."),
    ("GP search works:", f"regret {usd(OV['bo_mean_regret_gp'])} vs {usd(OV['bo_mean_regret_naive'])} naive."),
    ("Be honest about uncertainty:", "OPE and per-guest results are too noisy to rank close options."),
], size=14)
callout(s, 6.9, 1.5, 5.9, 2.6, "Limits to keep in mind", "All results come from a simulator; real demand differs. GP bands are over-confident for some rooms. The UI's alpha / v / beta sliders affect UI-side simulations only.", fill=BAD, size=12.5)
callout(s, 6.9, 4.3, 5.9, 2.6, "Next steps", "1) Shadow-mode pilot on one room type with epsilon ≤ 2%.  2) Larger logs for OPE.  3) Per-room GP length-scales and calibration.  4) Contextual GP (price × context) to unify bandits and BO.", fill=GOOD, size=12.5)

# ---------------------------------------------------------------- Appendix
divider("Appendix", "Configuration · oracle details · full metrics · API · tests · limitations · glossary")
s = new_slide("A1 · Configuration", "Appendix")
rows = [["Parameter", "Value", "Meaning"], ["tiers", "-15, -10, -5, 0, +5, +10, +15, +20 %", "Arms = multipliers on rack rate"], ["bandit.alpha", "0.02", "LinUCB exploration width (rewards normalised by rack rate)"],
        ["bandit.v", "0.02", "Thompson posterior scale"], ["bandit.epsilon_max", "0.05", "Hard cap on exploration traffic"], ["bandit.ridge_lambda", "2.0", "Ridge prior strength"],
        ["bandit.warm_start_weight", "0.2", "Down-weight of offline prior so exploration survives"], ["bandit.neural", "hidden [32], emb 32, retrain/1000, 3 epochs", "Neural-Linear encoder"],
        ["bayes_opt.beta / q", "2.0 / 3", "GP-UCB width; qEI batch size"], ["simulation.n_history / n_online", "20,000 / 10,000", "History and online stream sizes"],
        ["device", "cuda with CPU fallback; fp32 bandits, fp64 GP", "PRICING_DEVICE=cpu forces CPU"]]
table(s, 0.6, 1.5, 12.1, rows, [3, 3.7, 5.4], size=11.5, row_h=0.46, aligns=[PP_ALIGN.LEFT] * 3)
s = new_slide("A2 · Oracle and engine design notes", "Appendix")
bullets(s, 0.6, 1.5, 12.1, 5.4, [
    ("Booking probability.", "logit = a(x) − e(x)·ln(p / p_ref) − 6·max(ln(p / p_ref), 0)²: steeper above the reference rate (sticker shock)."),
    ("Heterogeneous elasticity e(x).", "Higher for OTA and long lead, lower for corporate/short lead and loyalty members; clipped to [0.9, 9]."),
    ("Cancellation.", "logit rises with lead time, OTA and price; falls for corporate and loyalty."),
    ("Regret.", "Oracle-best expected margin over the 8 tiers (after guardrail clipping) minus the chosen tier's expected margin."),
    ("Warm start.", "Narrow history weakly seeds each arm (weight 0.2); only tiers inside the band receive data."),
    ("Propensities.", "LinUCB base policy is deterministic, so IPS weights depend on the epsilon mix; Thompson propensities come from 200 Monte-Carlo draws, floored at 1/(4M)."),
    ("Checkpoints.", "Bandit state (A, A⁻¹, b, counts, encoder) saved every N feedback events and loaded on API start."),
], size=13)
s = new_slide("A3 · Per-room Bayesian optimisation and acquisition detail", "Appendix")
rows = [["Acquisition", "Room", "Regret $", "|argmax error| $", "Coverage", "Obs."]]
for a in ("EI", "UCB", "qEI"):
    for r in ACQ[a]["rows"]:
        rows.append([a, r["room"], f"{r['regret']:.2f}", f"{r['argmax_err']:.1f}", f"{r['coverage']:.0%}", r["n_obs"]])
table(s, 0.6, 1.5, 7.2, rows, [1.4, 1.5, 1.2, 1.6, 1.2, 0.8], size=11.5, row_h=0.5)
for i, r in enumerate(FB["rooms"]):
    m = r["metrics"]
    text(s, 8.1, 1.55 + i * 1.6, 4.7, 1.5, [[(f"{r['room']} (flow B)", {"bold": True, "color": NAVY, "size": 13})], f"true optimum {usd(m['true_optimum'], 0)}; naive {usd(m['naive_linear_pick'], 0)} (regret {usd(m['regret_naive'])}); GP {usd(m['gp_argmax_after'], 0)} (regret {usd(m['regret_gp_after'])}); coverage {m['coverage_before']:.0%} → {m['coverage_after']:.0%}"], 12, INK, spacing=4)
s = new_slide("A4 · API reference", "Appendix")
rows = [["Endpoint", "Purpose", "Key fields"], ["GET /api/v1/health", "Status, GPU name, VRAM, model versions", "gpu.device_name, models.*"],
        ["POST /api/v1/price/bandit/recommend", "Recommend a price tier for a session", "context, algorithm (linucb | thompson | neural_ts), guardrails → price, propensity, decision_id"],
        ["POST /api/v1/price/bandit/feedback", "Ingest outcome, update posterior online", "decision_id, booked, cancelled, realized_revenue, final (false = pending)"],
        ["POST /api/v1/price/bayesian/optimize", "Fit GP, propose next rate(s), return curve", "room_type, observations, acquisition (EI | UCB | qEI), beta, q"],
        ["GET /api/v1/metrics/summary", "Revenue, regret vs oracle, explore ratio, live OPE", "off_policy_evaluation after ≥ 60 feedback events"],
        ["GET /docs · /openapi.json", "Swagger UI and generated OpenAPI 3 spec", "built from the pydantic schemas"]]
table(s, 0.6, 1.5, 12.1, rows, [3.6, 3.7, 4.8], size=11.5, row_h=0.68, aligns=[PP_ALIGN.LEFT] * 3)
s = new_slide("A5 · Testing and verification", "Appendix")
bullets(s, 0.6, 1.5, 6.0, 5.3, [
    ("28 pytest tests", "pass on GPU and with PRICING_DEVICE=cpu."),
    ("Linear algebra:", "LinUCB equals closed-form ridge; Sherman-Morrison equals batch update; Cholesky inverse; TS sample covariance."),
    ("Safety:", "guardrails never violated, propensities sum to 1, epsilon cap enforced."),
    ("Statistics:", "IPS/DR unbiased on a known policy; oracle heterogeneity; narrow history band."),
    ("API:", "round trips for all algorithms, delayed cancellation correction, validation 400s, unknown id 404, BO endpoints."),
], size=13)
picture(s, shot("api_docs.png"), 6.9, 1.5, 5.9, 3.0)
bullets(s, 6.9, 4.7, 5.9, 2.2, [("Playwright e2e:", "boots Flask + Streamlit, asserts /health, an API round trip, clicks all six tabs, checks no Streamlit exception blocks, saves screenshots.")], size=12.5)
s = new_slide("A6 · Known limitations and caveats", "Appendix")
bullets(s, 0.6, 1.5, 12.1, 5.4, [
    ("Simulator only.", "Every number is from synthetic data with a known oracle; real demand, competitor reactions and seasonality will differ."),
    ("Small per-tier differences.", "Neighbouring price tiers differ little in margin, so learning is slow and best-tier hit rates are ~25%."),
    ("Neural-Linear TS", "gave no accuracy gain here and is slower; do not infer it is useless on richer real data."),
    ("GP calibration.", "95% bands cover the truth only 52-100% depending on the room; the GP is over-confident far from data."),
    ("OPE noise.", "One 8,000-session log cannot rank policies whose values differ by ~1-2 $."),
    ("UI sliders.", "alpha / v / beta change UI-side simulations only; the live API uses the config file."),
    ("Swagger page", "logs a harmless 'None is not defined' JavaScript error (flasgger)."),
    ("Mermaid diagram", "in UI tab 5 loads from a CDN; offline the source is shown."),
], size=13)

# glossary
s = new_slide("Glossary 1 · Abbreviations", "Appendix · Glossary")
abbr = [("ADR", "Average Daily Rate", "Room revenue ÷ rooms sold"), ("RevPAR", "Revenue Per Available Room", "ADR × occupancy"), ("RMS", "Revenue Management System", "Software that sets rates"),
        ("OTA", "Online Travel Agency", "Booking.com-style third-party channel"), ("PMS", "Property Management System", "Hotel's booking / front-desk system"), ("LOS", "Length of Stay", "Nights booked"),
        ("UCB", "Upper Confidence Bound", "Optimism under uncertainty"), ("TS", "Thompson Sampling", "Act on a posterior sample"), ("GP", "Gaussian Process", "Probabilistic curve fit"),
        ("EI / qEI", "Expected Improvement / batch EI", "Acquisition functions"), ("OPE", "Off-Policy Evaluation", "Judge a policy from logs"), ("IPS / SNIPS / DR", "Inverse Propensity Scoring / self-normalised / Doubly Robust", "OPE estimators")]
table(s, 0.6, 1.5, 12.1, [["Abbreviation", "Expansion", "One-line meaning"]] + [list(a) for a in abbr], [2, 5, 5], size=12, row_h=0.38, aligns=[PP_ALIGN.LEFT] * 3)
s = new_slide("Glossary 2 · More abbreviations", "Appendix · Glossary")
abbr2 = [("MLP", "Multi-Layer Perceptron", "Feed-forward neural network"), ("ESS", "Effective Sample Size", "How many equal-weight samples the importance weights are worth"), ("SE / s.e.", "Standard Error", "Uncertainty of an estimate"),
         ("CI", "Confidence / credible interval", "Range likely to contain the truth (95% here)"), ("CUDA", "Compute Unified Device Architecture", "NVIDIA GPU compute platform"), ("VRAM", "Video RAM", "GPU memory"),
         ("API", "Application Programming Interface", "How the booking engine calls the model"), ("REST", "Representational State Transfer", "HTTP + JSON API style"), ("UI", "User Interface", "The Streamlit control plane"),
         ("e2e", "End to end", "Whole workflow, data to screenshot"), ("MC", "Monte Carlo", "Estimate by random sampling"), ("SPD", "Symmetric Positive Definite", "Matrix class safe for Cholesky")]
table(s, 0.6, 1.5, 12.1, [["Abbreviation", "Expansion", "One-line meaning"]] + [list(a) for a in abbr2], [2, 4, 6], size=12, row_h=0.38, aligns=[PP_ALIGN.LEFT] * 3)
s = new_slide("Glossary 3 · Hospitality (domain) terms", "Appendix · Glossary")
dom = [("Rack rate", "The standard published room price before discounts or premiums; here the 0% tier."), ("ADR", "Average Daily Rate: average revenue per occupied room per night."),
       ("RevPAR", "Revenue per available room: ADR × occupancy, the industry headline metric."), ("Lead time", "Days between booking and arrival; short lead = late bookers, often business travellers."),
       ("Inventory / remaining %", "Unsold rooms for a night; low remaining % means scarcity."), ("Displacement cost", "Opportunity cost of selling a room now that could sell later at a higher rate."),
       ("Cancellation risk", "Probability a booking is cancelled; lowers the revenue worth counting."), ("Rate floor / ceiling", "Hard minimum and maximum price allowed for a room type."),
       ("Booking channel", "Direct web, mobile app, OTA or corporate contract; channels differ in price sensitivity."), ("Loyalty tier", "Member status (None, Silver, Gold, Platinum) that shifts price tolerance."),
       ("Ancillary bundle", "Add-ons sold with a stay (breakfast, parking, spa) priced like a small room type."), ("Competitor rate index", "Competitors' average price relative to the hotel's reference rate.")]
table(s, 0.6, 1.5, 12.1, [["Term", "High-level definition"]] + [list(a) for a in dom], [2.6, 9.5], size=11.5, row_h=0.4, aligns=[PP_ALIGN.LEFT] * 2)
s = new_slide("Glossary 4 · Pricing and ML terms", "Appendix · Glossary")
ml = [("Price elasticity", "Percentage change in demand per 1% price change; more negative = more price-sensitive."), ("Contextual bandit", "Repeatedly picks an action (price tier) given a context and learns from the reward of the chosen action only."),
      ("Exploration vs exploitation", "Trying uncertain options to learn vs using the best-known option to earn now."), ("Regret", "Reward lost versus the best possible choice; here oracle-best margin minus chosen margin."),
      ("Propensity", "Probability the logging policy chose the action; needed to correct for selection in OPE."), ("Posterior", "Updated belief about model parameters after seeing data."),
      ("Cold start", "Little or no data for a new segment; exploration is needed to learn."), ("Guardrail", "Hard business constraint (rate floor / ceiling, epsilon cap) the policy cannot violate."),
      ("Acquisition function", "Score that tells Bayesian optimisation which rate to test next (EI, UCB, qEI)."), ("Credible band", "Bayesian range for the unknown curve; μ ± 1.96σ gives about 95%."),
      ("Warm start", "Initialising a policy from historical data before online learning."), ("Delayed feedback", "Outcome (cancellation) arrives long after the decision; handled by pending reward + correction.")]
table(s, 0.6, 1.5, 12.1, [["Term", "High-level definition"]] + [list(a) for a in ml], [2.6, 9.5], size=11.5, row_h=0.4, aligns=[PP_ALIGN.LEFT] * 2)

# ---------------------------------------------------------------- TOC fill
s = TOC["slide"]
secs: dict[str, int] = {}
for sl in SLIDES:
    key = sl["section"] if not sl["section"].startswith("Appendix · Glossary") else "Appendix & glossary"
    if sl["title"] in ("Title",):
        continue
    if sl["section"] == "" and sl["title"] == "Appendix":
        key = "Appendix & glossary"
    if sl["section"] == "Appendix":
        key = "Appendix & glossary"
    if key and key not in secs and sl["title"] != "Table of contents":
        secs[key] = sl["n"]
desc = {"Navigation": "", "Overview": "Headline results", "Context & documentation": "Problem, high-level documentation, architecture, domain mapping",
        "Data & environment": "Narrow-band history, oracle, reward and guardrails", "Models": "Every model and acquisition function",
        "Metrics across the flow": "Stage-level metrics for all six stages", "Flow-level examples": "Flows A-C with two or more worked examples",
        "Model comparison": "Cross-model matrix, recommendations, overall metrics", "Scenario story": "Eight scenes told with Streamlit screenshots",
        "Wrap-up": "Conclusions and next steps", "Appendix & glossary": "Config, oracle, full metrics, API, tests, limitations, abbreviations and glossary"}
secs = {k: v for k, v in secs.items() if k != "Navigation"}
items = list(secs.items())
half = (len(items) + 1) // 2
for col, chunk in enumerate((items[:half], items[half:])):
    for i, (k, n) in enumerate(chunk):
        x, y = 0.6 + col * 6.2, 1.55 + i * 1.0
        box(s, x, y, 0.85, 0.8, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
        text(s, x, y, 0.85, 0.8, str(n), 20, WHITE, True, HEAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 1.0, y - 0.02, 5.0, 0.4, k, 16, NAVY, True)
        text(s, x + 1.0, y + 0.36, 5.0, 0.5, desc.get(k, ""), 11.5, GREY)

prs.save(OUT)
print(f"saved {OUT} with {len(prs.slides)} slides")
