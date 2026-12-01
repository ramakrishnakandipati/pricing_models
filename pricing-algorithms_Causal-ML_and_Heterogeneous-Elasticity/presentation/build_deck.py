"""Build the project presentation from live metrics and Streamlit screenshots.

    python presentation/build_deck.py
Output: presentation/Hospitality_Causal_Pricing_Engine.pptx   (render check: presentation/render_check.ps1)
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "Hospitality_Causal_Pricing_Engine.pptx"
SHOTS = ROOT / "output" / "screenshots"
PLOTS = ROOT / "output" / "plots"
ASSETS = Path(__file__).resolve().parent / "assets"

M = json.loads((ROOT / "output/metrics/metrics.json").read_text(encoding="utf-8"))
F = json.loads((ROOT / "output/metrics/flow_examples.json").read_text(encoding="utf-8"))
OV, DG, TIM, BENCH = F["overall"], M["diagnostics"], M["timings_s"], M["gpu_benchmark"]
EL = {r["model"]: r for r in M["elasticity"]}
PROMO = {r["model"]: r for r in M["promo_cate"]}
SIM = {r["policy"]: r for r in M["pricing_simulation"]}
ER = {r["policy"]: r for r in M["erupt"]}
REF = {r["model"]: r for r in M["refutations"]}

NAVY, TEAL, AMBER, RED, SLATE = "0F2A3D", "2A9D8F", "EDAE49", "D1495B", "3D5A80"
LIGHT, GREY, INK, WHITE, MIST = "F4F7F9", "5F6B78", "1B1B1B", "FFFFFF", "DCE6EC"
GOOD, BAD = "E1F3F0", "FBE3E7"
HEAD, BODY = "Cambria", "Calibri"


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SLIDES: list[dict] = []          # {title, section}
TOC_BOX: dict = {}


# ------------------------------------------------------------------------------------- primitives
def box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, name=None, radius=None):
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
    if name:
        s.name = name
    return s


def text(slide, x, y, w, h, content, size=14, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, name=None, spacing=None):
    """content: str | list of str | list of (str, dict) runs per paragraph. Paragraph = str or list[(str, opts)]."""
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
        from lxml import etree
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


def notes(slide, t: str) -> None:
    slide.notes_slide.notes_text_frame.text = t


def new_slide(title: str, section: str = "", dark: bool = False, notes_text: str = "", subtitle: str = ""):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(NAVY if dark else WHITE)
    n = len(prs.slides)
    SLIDES.append({"title": title, "section": section, "n": n})
    if not dark:
        if section:
            text(s, 0.6, 0.28, 8, 0.3, section.upper(), 11, TEAL, True, name="section_label")
        text(s, 0.6, 0.55, 12.1, 0.85, title, 30, NAVY, True, HEAD, anchor=MSO_ANCHOR.TOP, name="title")
        if subtitle:
            text(s, 0.6, 1.28, 12.1, 0.4, subtitle, 14, GREY, name="subtitle")
        text(s, 0.6, 7.05, 9, 0.3, "Hospitality Causal Pricing & Heterogeneous Elasticity Engine", 10, GREY, name="footer")
        text(s, 11.9, 7.05, 0.85, 0.3, str(n), 10, GREY, align=PP_ALIGN.RIGHT, name="slide_number")
    if notes_text:
        notes(s, notes_text)
    return s


def fmt(v, d=3, sign=False):
    if v is None:
        return "-"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def table(slide, x, y, w, rows, col_w=None, size=12, header_fill=NAVY, row_h=0.34, first_col_bold=True, fills=None, aligns=None,
          header_size=None):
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
            val = rows[r][c]
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (aligns[c] if aligns else (PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER))
            run = p.add_run()
            run.text = str(val)
            run.font.name = BODY
            run.font.size = Pt(header_size or size) if r == 0 else Pt(size)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(header_fill)
                run.font.bold = True
                run.font.color.rgb = rgb(WHITE)
            else:
                f = (fills or {}).get((r, c))
                cell.fill.fore_color.rgb = rgb(f or (WHITE if r % 2 else LIGHT))
                run.font.color.rgb = rgb(INK)
                run.font.bold = bool(first_col_bold and c == 0)
    return gs


def card(slide, x, y, w, h, title, value, sub="", accent=TEAL, vsize=30, dark=False):
    box(slide, x, y, w, h, fill=(SLATE if dark else LIGHT), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    c1, c2, c3 = (WHITE, WHITE, MIST) if dark else (GREY, accent if accent != TEAL else NAVY, GREY)
    while len(value) * vsize * 0.64 / 72 > w - 0.3 and vsize > 16:
        vsize -= 2
    vh = vsize / 72 * 1.3
    text(slide, x + 0.15, y + 0.08, w - 0.3, 0.3, title, 12, c1, True)
    text(slide, x + 0.15, y + 0.36, w - 0.3, vh, value.replace("-", "−") if value[:1] in "+-" or value[:1].isdigit() else value, vsize, c2, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    if sub:
        text(slide, x + 0.15, y + 0.36 + vh + 0.02, w - 0.3, max(0.3, h - vh - 0.42), sub, 11, c3)


def picture(slide, path: Path, x, y, w, h, border=True):
    """Fit image into box preserving aspect; returns the placed rectangle."""
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if border:
        pic.line.color.rgb = rgb(MIST)
        pic.line.width = Pt(1)
    return pic


def bar_chart(slide, x, y, w, h, cats, series: dict, colors, title="", fmt_="0.00", horizontal=False, legend=False, size=11,
              point_colors=None, gap=60, max_v=None, min_v=None):
    cd = CategoryChartData()
    cd.categories = cats
    for k, v in series.items():
        cd.add_series(k, v)
    ct = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(ct, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.size, ch.font.name = Pt(size), BODY
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(13), True, rgb(NAVY), BODY
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(MIST)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.font.color.rgb = rgb(GREY)
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = rgb(INK)
    ca.format.line.color.rgb = rgb(MIST)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if max_v is not None:
        va.maximum_scale = max_v
    if min_v is not None:
        va.minimum_scale = min_v
    if horizontal:
        ca.reverse_order = True
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt_, False
    dl.font.size, dl.font.color.rgb = Pt(size), rgb(INK)
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
        s.invert_if_negative = False
    if point_colors:
        s = plot.series[0]
        for i, c in enumerate(point_colors):
            pt = s.points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
            dpt = pt._element if hasattr(pt, "_element") else None
        for dpt in s._element.findall("{http://schemas.openxmlformats.org/drawingml/2006/chart}dPt"):
            if dpt.find("{http://schemas.openxmlformats.org/drawingml/2006/chart}invertIfNegative") is None:
                from lxml import etree
                inv = etree.Element("{http://schemas.openxmlformats.org/drawingml/2006/chart}invertIfNegative")
                inv.set("val", "0")
                dpt.insert(1, inv)
    return ch


def pcol(models):
    return [RED if m.startswith("Biased") else (AMBER if m in ("LinearDML", "NonParamDML", "CausalForestDML") else TEAL if m == "OrthoIV" else SLATE)
            for m in models]


def pill(slide, x, y, w, label, fill=TEAL, color=WHITE, size=11, h=0.32):
    box(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    text(slide, x, y, w, h, label, size, color, True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def callout(slide, x, y, w, h, head, body, fill=LIGHT, size=13):
    box(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(slide, x + 0.18, y + 0.12, w - 0.36, 0.35, head, size + 1, NAVY, True)
    text(slide, x + 0.18, y + 0.5, w - 0.36, h - 0.6, body, size, INK)


# ======================================================================================== SLIDES
# 1 ---- Title
s = new_slide("Title", dark=True)
s.shapes.title if False else None
text(s, 0.8, 1.55, 11.5, 1.9, "Hospitality Causal Pricing &\nHeterogeneous Elasticity Engine", 46, WHITE, True, HEAD, name="title")
text(s, 0.8, 3.65, 11.5, 0.9, "End-to-end flow, model comparison, metrics at every stage, and scenario stories from the live Streamlit app", 20, MIST)
for i, (a, b) in enumerate([(f"{DG['n_sessions']:,}", "simulated booking sessions"), ("11", "models compared"), ("4", "end-to-end flows, 2 examples each"),
                            (OV["gpu"].replace("NVIDIA GeForce ", ""), "GPU-accelerated")]):
    text(s, 0.8 + i * 3.0, 5.0, 2.8, 0.6, a, 28, AMBER, True, HEAD)
    text(s, 0.8 + i * 3.0, 5.6, 2.8, 0.6, b, 13, MIST)
text(s, 0.8, 6.8, 11, 0.35, "December 2026  |  Principal ML Engineering & Revenue Management Architecture", 12, MIST)
notes(s, "Opening: the engine corrects the price endogeneity that makes standard ML recommend higher prices exactly when it should not.")

# 2 ---- TOC (filled at the end)
s = new_slide("Table of contents", "Navigation", notes_text="Slide numbers are generated from the deck structure.")
TOC_BOX["slide"] = s

# 3 ---- Exec summary
s = new_slide("Executive summary: causal pricing beats correlation", "Overview",
              notes_text="Biased models see higher prices coinciding with higher demand and conclude demand is inelastic. The instrument-based models recover the truth.")
card(s, 0.6, 1.55, 2.9, 1.65, "Elasticity error (RMSE)", f"{OV['rmse_biased']:.2f} → {OV['rmse_orthoiv']:.3f}", f"Biased XGBoost → OrthoIV (−{OV['rmse_reduction_pct']:.0f}%)")
card(s, 3.67, 1.55, 2.9, 1.65, "Bias vs truth", f"{OV['bias_biased_pct']:+.0f}% → {OV['bias_orthoiv_pct']:+.1f}%", "Biased XGBoost → OrthoIV")
card(s, 6.74, 1.55, 2.9, 1.65, "RevPAR vs historical", f"{OV['revpar_lift_causal_pct']:+.1f}%", f"causal pricing; biased pricing {OV['revpar_lift_biased_pct']:+.1f}%")
card(s, 9.81, 1.55, 2.9, 1.65, "Net profit vs historical", f"{OV['profit_lift_causal_pct']:+.1f}%", f"CI coverage {100 * OV['ci_coverage_orthoiv']:.0f}% (OrthoIV)")
bullets(s, 0.6, 3.55, 12.1, 3.4, [
    ("Problem.", "The legacy RMS raises rates when an unlogged demand shock (convention, weather, flight disruption) hits, so raw logs show higher price with higher demand."),
    ("Approach.", "Simulate 150k sessions with known ground-truth elasticity, then benchmark 11 models: biased GBDTs, three DML variants, OrthoIV, GPU DeepIV, four meta-learners, causal-forest promo CATE."),
    ("Finding 1.", "Only instrument-based models (OrthoIV, DeepIV) remove the hidden-shock bias; DML and causal forests fix observed confounding only."),
    ("Finding 2.", f"Priced through a constrained optimiser, causal elasticities lift RevPAR {OV['revpar_lift_causal_pct']:+.1f}%; biased elasticities destroy it ({OV['revpar_lift_biased_pct']:+.1f}%)."),
    ("Delivery.", "Flask REST API, six-tab Streamlit control plane, Playwright-generated screenshots and README, 42 automated end-to-end checks."),
], size=15)

# 4 ---- Key terms primer
s = new_slide("Key terms in one minute", "Overview", subtitle="The six ideas the rest of the deck builds on (full glossary in the appendix)",
              notes_text="Keep this slide as a reference; every later slide uses these terms.")
terms = [("ADR", "Average Daily Rate", "Room revenue ÷ rooms sold. The price a hotel actually achieves per occupied room."),
         ("RevPAR", "Revenue Per Available Room", "Room revenue ÷ rooms available = ADR × occupancy. The headline hotel KPI."),
         ("Price elasticity", "% change in demand per 1% price change", "−1.5 means a 1% price rise cuts bookings ≈1.5%. Above −1, raising price raises revenue."),
         ("Endogeneity", "Price is not set independently of demand", "A hidden shock raises both price and demand, so raw data hides the true downward slope."),
         ("Instrumental variable", "A cost shifter that moves price but not demand", "Labour-cost surges and competitor outages let us isolate the price effect."),
         ("CATE", "Conditional Average Treatment Effect", "The causal effect for a specific type of guest: a promo's uplift, or elasticity by segment.")]
for i, (t, sub, d) in enumerate(terms):
    cx, cy = 0.6 + (i % 3) * 4.1, 1.85 + (i // 3) * 2.55
    box(s, cx, cy, 3.9, 2.35, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(s, cx + 0.2, cy + 0.12, 3.5, 0.5, t, 22, NAVY, True, HEAD)
    text(s, cx + 0.2, cy + 0.62, 3.5, 0.35, sub, 12, TEAL, True)
    text(s, cx + 0.2, cy + 1.0, 3.5, 1.3, d, 14, INK)

# 5 ---- Problem
s = new_slide("The problem: price endogeneity in hotel revenue management", "1 · Context & approach",
              notes_text="The raw slope is positive (+1.13) although the true mean elasticity is -1.28. Randomised price tests reveal -1.28.")
picture(s, PLOTS / "01_endogeneity_trap.png", 0.6, 1.6, 7.6, 3.0)
text(s, 0.6, 4.75, 7.6, 0.6, "Slope of log-demand on log price: confounded logs show a positive slope; only the randomised experiment recovers the truth.", 12, GREY, italic=True)
bullets(s, 8.5, 1.65, 4.3, 4.0, [
    ("Hidden shock U", "(conventions, weather, flight disruptions) is seen by the RMS but not logged."),
    ("RMS reacts:", f"price rises with U, so Cov(ln P, U) = {DG['cov_lnP_U']:+.3f}."),
    ("Demand also rises with U,", "so price and bookings move together."),
    ("Result:", "supervised ML learns inelastic or positive elasticity and recommends over-pricing."),
], size=14)
for i, (a, b, c) in enumerate([("Raw PMS logs", f"{DG['raw_slope_obs']:+.2f}", RED), ("X-adjusted logs", f"{DG['relative_slope_obs']:+.2f}", AMBER),
                               ("Randomised test", f"{DG['relative_slope_experiment']:+.2f}", TEAL), ("True mean", f"{DG['mean_true_elasticity']:+.2f}", NAVY)]):
    card(s, 0.6 + i * 3.08, 5.4, 2.9, 1.45, a + " slope", b, "", accent=c, vsize=30)

# 6 ---- Approach / architecture diagram
s = new_slide("High-level end-to-end architecture", "1 · Context & approach", subtitle="Six stages from data to decisions, each with its own metric",
              notes_text="Walk left to right; the same flow is replayed live in the Streamlit End-to-End Flow tab.")
stages = [("1  Data", "GPU structural DGP\n150k sessions\nU hidden, Z observed", NAVY), ("2  Diagnose", "Endogeneity slopes\nInstrument strength\nCov(ln P, U)", SLATE),
          ("3  Estimate", "Biased GBDT, DML ×3\nOrthoIV, DeepIV\nMeta-learners", TEAL), ("4  Refute", "Placebo, random cause\nSubset stability\nERUPT policy test", TEAL),
          ("5  Optimise", "Constrained solver\nCapacity, fences, tiers\nHistorical vs Biased vs Causal", SLATE), ("6  Serve", "Flask REST API\nStreamlit control plane\nPlaywright + README", NAVY)]
for i, (t, d, c) in enumerate(stages):
    x = 0.6 + i * 2.05
    box(s, x, 1.95, 1.85, 2.5, fill=c, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    text(s, x + 0.1, 2.05, 1.65, 0.5, t, 17, WHITE, True, HEAD)
    text(s, x + 0.1, 2.65, 1.65, 1.7, d.split("\n"), 12, WHITE, spacing=4)
    if i < 5:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 1.86), Inches(3.0), Inches(0.18), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = rgb(AMBER); a.line.fill.background()
metrics_row = [f"{DG['n_experiment']:,} randomised", f"IV F = {DG['instrument_strength']['partial_F']:,.0f}", f"RMSE −{OV['rmse_reduction_pct']:.0f}%",
               f"{OV['refutations_passed']} pass", f"RevPAR {OV['revpar_lift_causal_pct']:+.1f}%", f"promo {OV['promo_decisions_correct']} correct"]
for i, mtxt in enumerate(metrics_row):
    pill(s, 0.6 + i * 2.05, 4.6, 1.85, mtxt, fill=AMBER, color=NAVY, size=11)
bullets(s, 0.6, 5.25, 12.1, 1.7, [
    ("Ground truth everywhere:", "because the simulator knows ε*(X) and the promo CATE, every stage is scored against truth, not a proxy."),
    ("One shared service layer", "feeds the API, the UI and the README, so numbers cannot drift between surfaces."),
], size=14)

# 7 ---- Documentation overview
s = new_slide("Documentation at a glance: repository and modules", "1 · Context & approach",
              notes_text="The README is auto-generated from output/metrics and the screenshots, so documentation always matches the latest run.")
rows = [["Area", "Path", "What it does"],
        ["Config", "config/config.yaml", "Seed 42, 150k sessions, tiers, costs, capacities, GPU switches, hyper-parameters"],
        ["GPU utilities", "src/utils/gpu_utils.py", "CUDA detection, XGBoost / LightGBM / CatBoost GPU builders, automatic CPU fallback"],
        ["Data", "src/data/generator.py", "GPU-vectorised structural DGP with hidden shock U, instruments Z, ground-truth ε* and promo τ*"],
        ["Models", "src/models/", "baseline_supervised, dml_models, meta_learners, iv_models (OrthoIV + DeepIV), refutation"],
        ["Optimiser", "src/optimization/price_optimizer.py", "DP + SLSQP constrained solver; Historical vs Biased vs Causal counterfactuals"],
        ["Pipeline", "src/pipeline/", "train_evaluate, plots, model_store, service, flows (worked examples)"],
        ["API", "api/app.py", "Flask REST: /health, metrics, elasticity/predict, pricing/optimize, promo/cate (+ Swagger)"],
        ["UI", "ui/streamlit_app.py, flow_tab.py", "Six tabs, from the End-to-End Flow to the Live API Playground"],
        ["Automation", "scripts/", "run_all, capture_screenshots (Playwright), update_readme, verify_e2e (42 checks)"],
        ["Tests", "tests/test_core.py", "13 tests: DGP, GPU fallback, optimiser edge cases, API contract"]]
table(s, 0.6, 1.55, 12.1, rows, col_w=[1.4, 3.2, 7.5], size=12, row_h=0.45, aligns=[PP_ALIGN.LEFT] * 3)
text(s, 0.6, 6.6, 12.1, 0.4, "Quickstart: pip install -r requirements.txt  →  playwright install chromium  →  python scripts/run_all.py", 13, SLATE, True)

# 8 ---- How to run / interfaces
s = new_slide("Documentation: how the system is run and consumed", "1 · Context & approach",
              notes_text="run_all.py takes about four minutes on the RTX 3090 and exits non-zero if any verification check fails.")
callout(s, 0.6, 1.6, 3.9, 2.55, "One command", "python scripts/run_all.py\ndata → train → evaluate → plots → start servers → Playwright screenshots → README → verify → stop servers", size=13)
callout(s, 4.7, 1.6, 3.9, 2.55, "Flask REST API  (port 5055)", "GET /health\nGET /api/v1/models/metrics\nPOST /api/v1/elasticity/predict\nPOST /api/v1/pricing/optimize\nPOST /api/v1/promo/cate", size=13)
callout(s, 8.8, 1.6, 3.9, 2.55, "Streamlit UI  (port 8517)", "1 End-to-End Flow\n2 Data & Endogeneity\n3 Model Benchmarks & Refutation\n4 Elasticity Explorer\n5 Counterfactual Pricing Simulator\n6 Live API Playground", size=13)
rows = [["Quality gate", "Result"], ["Unit / API tests", "13 passed"], ["End-to-end verification checks", "42 / 42 passed"],
        ["Total training + evaluation time (RTX 3090)", f"{OV['total_train_seconds']:.0f} s"], ["Reproducibility", "seed = 42 for torch, numpy, XGBoost, CatBoost, EconML"]]
table(s, 0.6, 4.45, 12.1, rows, col_w=[5, 7], size=13, row_h=0.45, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])

# ---- Section: flow stage by stage
# 9 ---- Stage 1 data
s = new_slide("Stage 1 · Data: a structural simulator with known truth", "2 · End-to-end flow",
              notes_text="Equations are intentionally simple so that bias sources are fully controlled.")
rows = [["Element", "Specification"],
        ["Scale", f"{DG['n_sessions']:,} sessions · 4 room tiers · 3 channels · 2 segments"],
        ["Observed X", "lead time, length of stay, weekday, seasonality, competitor ADR, occupancy on books, loyalty, segment, tier, channel"],
        ["Hidden shock U", "N(0,1) latent compression (conventions, weather); drives price AND demand; never a feature"],
        ["Instruments Z", "housekeeping labour-surge index, competitor outage rooms: move price, excluded from demand"],
        ["Price", "ln P = ln P_ref(X) + γ_U·U + γ_Z·Z + noise  (observational);  randomised multipliers 0.85–1.15 (experiment)"],
        ["True elasticity", "ε*(X) = −1.40 + 0.65·Business + 0.45·e^(−lead/15) − 0.35·OTA − 0.15·loyalty"],
        ["Promo", "≈12% treated, propensity depends on X; true CATE τ*(X) known"],
        ["Outcome", "log-demand index and booking probability min(e^index, 0.98)"]]
table(s, 0.6, 1.55, 8.2, rows, col_w=[1.5, 6.7], size=12, row_h=0.5, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])
card(s, 9.1, 1.55, 3.6, 1.35, "Observational / experiment", f"{DG['n_observational']:,} / {DG['n_experiment']:,}", "80% PMS logs, 20% randomised price test", vsize=24)
card(s, 9.1, 3.05, 3.6, 1.35, "Cov(ln P, U) · corr", f"{DG['cov_lnP_U']:+.3f} · {DG['corr_lnP_U']:+.2f}", "positive endogeneity by construction", vsize=24)
card(s, 9.1, 4.55, 3.6, 1.35, "Promo treated", f"{100 * DG['promo_rate']:.1f}%", "imbalanced treatment for meta-learners", vsize=24)
text(s, 9.1, 6.1, 3.6, 0.8, f"Generated on {OV['gpu']} in {TIM['data_generation']:.2f} s", 12, GREY, italic=True)

# 10 --- Stage 2 diagnostics
s = new_slide("Stage 2 · Diagnose: how badly is the data confounded?", "2 · End-to-end flow",
              notes_text="The relative slope removes the effect of X; what remains is the hidden-shock bias.")
bar_chart(s, 0.6, 1.5, 6.9, 4.6, ["Raw PMS logs", "X-adjusted logs", "Randomised test", "True mean ε*"],
          {"slope": [DG["raw_slope_obs"], DG["relative_slope_obs"], DG["relative_slope_experiment"], DG["mean_true_elasticity"]]}, [TEAL],
          title="Slope of log-demand on log price", point_colors=[RED, AMBER, TEAL, NAVY], fmt_="+0.00;-0.00", min_v=-2, max_v=1.6)
card(s, 7.9, 1.6, 2.35, 1.5, "IV partial F", f"{DG['instrument_strength']['partial_F']:,.0f}", "≫ 10: strong", vsize=24)
card(s, 10.4, 1.6, 2.35, 1.5, "IV partial R²", f"{DG['instrument_strength']['partial_R2']:.2f}", "share of price explained by Z", vsize=24)
bullets(s, 7.9, 3.35, 4.9, 3.3, [
    ("Raw slope +1.13:", "the trap. Higher prices coincide with higher demand."),
    ("Adjusting for X", "moves the slope to −0.55: still biased toward zero."),
    ("Randomised test −1.28", "matches the truth (−1.28): price variation independent of U."),
    ("Instruments are strong,", "so IV methods are well-posed."),
], size=14)

# 11 --- Model catalog
s = new_slide("Stage 3 · Estimate: the 11 models in the comparison", "2 · End-to-end flow",
              notes_text="Every model is GPU-backed where the library allows. LightGBM falls back to CPU because the Windows wheel has no GPU support.")
rows = [["Model", "Family", "How it works", "Hidden U?", "GPU"],
        ["Biased XGBoost / LightGBM", "Supervised", "GBDT on (X, ln P) → booking; elasticity = slope over ±25% price window", "No", "CUDA / CPU"],
        ["LinearDML", "Double ML", "Cross-fit GBDT nuisances; linear effect on engineered segment basis", "No", "CUDA"],
        ["NonParamDML", "Double ML", "GBDT final stage, bootstrap CIs (40k rows)", "No", "CUDA"],
        ["CausalForestDML", "Causal forest", "Honest forest on DML residuals, 400 trees (60k rows)", "No", "CUDA"],
        ["OrthoIV", "IV + DML", "Projected IV with labour-surge and competitor-outage instruments", "Yes", "CUDA"],
        ["DeepIV", "Deep IV", "PyTorch MDN (K=5) stage 1 + structural net stage 2, ensemble of 3", "Yes", "CUDA"],
        ["S / T / X / R-Learner", "Meta-learners", "Promo CATE with GPU XGB base learners and propensity model", "n/a (promo)", "CUDA"],
        ["PromoCausalForest", "Causal forest", "CausalForestDML with a discrete promo treatment", "n/a (promo)", "CUDA"]]
fills = {(5, 3): GOOD, (6, 3): GOOD, (1, 3): BAD, (2, 3): BAD, (3, 3): BAD, (4, 3): BAD}
table(s, 0.6, 1.55, 12.1, rows, col_w=[2.5, 1.4, 5.9, 1.1, 1.2], size=12, row_h=0.55, fills=fills, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
text(s, 0.6, 6.6, 12.1, 0.4, "'Hidden U?' = does the estimator remove bias from the unobserved shock. Only instrument-based models do.", 12, GREY, italic=True)

# 12 --- Elasticity table
order = ["Biased XGBoost", "Biased LightGBM", "LinearDML", "NonParamDML", "CausalForestDML", "OrthoIV", "DeepIV"]
ft = {"Biased XGBoost": TIM["baselines"], "Biased LightGBM": TIM["baselines"], "LinearDML": TIM["LinearDML"], "NonParamDML": TIM["NonParamDML"],
      "CausalForestDML": TIM["CausalForestDML"], "OrthoIV": TIM["OrthoIV"], "DeepIV": TIM["DeepIV"]}
s = new_slide("Stage 3 · Elasticity accuracy: all models against ground truth", "2 · End-to-end flow",
              subtitle=f"{DG['n_experiment']:,} held-out randomised sessions; lower RMSE / MAE / |bias| is better",
              notes_text="DML variants reduce nothing here: the bias is from the hidden shock, not from observed confounders.")
rows = [["Model", "MAE", "RMSE", "Bias", "Bias %", "Wrong-sign %", "95% CI cover", "Fit time (s)"]]
fills = {}
for i, m in enumerate(order, 1):
    r = EL[m]
    rows.append([m, fmt(r["mae"]), fmt(r["rmse"]), fmt(r["bias"], 3, True), f"{r['bias_pct']:+.1f}%", f"{r['wrong_sign_pct']:.1f}%",
                 "-" if r["ci_coverage_95"] is None else f"{100 * r['ci_coverage_95']:.0f}%", f"{ft[m]:.1f}"])
    good = m in ("OrthoIV", "DeepIV")
    for c in range(1, 6):
        fills[(i, c)] = GOOD if good else (BAD if m.startswith("Biased") else None)
table(s, 0.6, 1.8, 12.1, rows, col_w=[2.6, 1, 1, 1, 1.1, 1.5, 1.6, 1.3], size=14, row_h=0.5, fills=fills)
callout(s, 0.6, 5.95, 12.1, 0.95, "Reading the table", "OrthoIV: RMSE 0.034, bias −0.2%, 93% CI coverage. DeepIV: RMSE 0.084 (its band is an ensemble spread, not a formal CI). DML variants and biased GBDTs sit at bias +57% to +64%.", size=13)

# 13 --- Charts RMSE + bias
s = new_slide("Stage 3 · Error and bias at a glance", "2 · End-to-end flow", notes_text="Red = biased supervised; amber = DML without IV; teal/blue = instrument-based.")
bar_chart(s, 0.6, 1.5, 6.1, 4.9, order, {"RMSE": [EL[m]["rmse"] for m in order]}, [TEAL], title="RMSE vs true elasticity (lower is better)",
          point_colors=pcol(order), size=11, fmt_="0.000")
bar_chart(s, 6.85, 1.5, 6.0, 4.9, order, {"Bias": [EL[m]["bias"] for m in order]}, [TEAL], title="Mean bias (estimate − truth)",
          point_colors=pcol(order), size=11, fmt_="+0.00;-0.00", max_v=1.0)
text(s, 0.6, 6.5, 12.1, 0.45, "Red: biased supervised   |   Amber: DML family (observed confounders only)   |   Teal / blue: instrument-based (OrthoIV, DeepIV)", 12, GREY)

# 14 --- scatter
s = new_slide("Stage 3 · Estimated vs true elasticity per session", "2 · End-to-end flow",
              notes_text="Points on the dashed diagonal are perfect. Biased models are scattered with wrong-sign estimates; OrthoIV hugs the diagonal.")
picture(s, PLOTS / "02_elasticity_est_vs_true.png", 0.6, 1.5, 8.6, 5.3)
bullets(s, 9.5, 1.7, 3.3, 5, [
    ("Biased GBDTs:", f"{EL['Biased XGBoost']['wrong_sign_pct']:.0f}% of sessions get a positive elasticity."),
    ("DML family:", "tight cloud but shifted upward by the hidden shock."),
    ("OrthoIV / DeepIV:", "on the diagonal across the whole elasticity range."),
], size=14)

# 15 --- by lead time
s = new_slide("Stage 3 · Heterogeneity: elasticity by lead time and segment", "2 · End-to-end flow",
              notes_text="Business last-minute is the least elastic (about -0.5); leisure far-in-advance is the most elastic (about -1.7).")
picture(s, PLOTS / "04_elasticity_by_lead_time.png", 0.6, 1.5, 8.4, 4.0)
bullets(s, 9.3, 1.6, 3.5, 4.5, [
    ("Business, <3 days:", "ε* ≈ −0.55: inelastic; raise price."),
    ("Leisure, >45 days:", "ε* ≈ −1.7: elastic; protect volume."),
    ("OrthoIV", "tracks both curves; the biased model is flat and shifted."),
], size=14)
callout(s, 0.6, 5.7, 12.1, 1.1, "Why it matters", "A single price elasticity for the whole hotel would under-price business last-minute demand and over-price early leisure demand. Heterogeneous estimates are what make segment pricing possible.", size=13)

# 16 --- promo
s = new_slide("Stage 3 · Promo CATE: meta-learners vs causal forest", "2 · End-to-end flow",
              subtitle="Discrete rate-fence discount, ~12% treated, evaluated on held-out sessions against the true CATE τ*",
              notes_text="X-Learner is best, as expected for imbalanced treatment; T-Learner suffers from the small treated sample.")
po = ["S-Learner", "T-Learner", "X-Learner", "R-Learner", "PromoCausalForest"]
bar_chart(s, 0.6, 1.8, 6.4, 4.6, po, {"RMSE": [PROMO[m]["rmse"] for m in po]}, [TEAL], title="CATE RMSE (lower is better)", point_colors=[SLATE, RED, TEAL, SLATE, AMBER], fmt_="0.000")
rows = [["Learner", "RMSE", "MAE", "Corr", "Mean τ̂"]] + [[m, fmt(PROMO[m]["rmse"]), fmt(PROMO[m]["mae"]), fmt(PROMO[m]["corr"], 2), fmt(PROMO[m]["mean_tau_hat"])] for m in po]
table(s, 7.3, 1.9, 5.4, rows, col_w=[2.4, 1, 1, 1, 1.1], size=13, row_h=0.5, fills={(3, c): GOOD for c in range(1, 5)} | {(2, c): BAD for c in range(1, 5)})
text(s, 7.3, 5.0, 5.4, 1.3, f"True mean τ* = {PROMO['X-Learner']['mean_tau_true']:.3f}. X-Learner wins (RMSE {PROMO['X-Learner']['rmse']:.3f}, corr {PROMO['X-Learner']['corr']:.2f}); T-Learner is worst because it fits the outcome on only ≈12% treated sessions.", 13, INK)

# 17 --- refutation + ERUPT
s = new_slide("Stage 4 · Refute: can we trust the estimates?", "2 · End-to-end flow",
              notes_text="Placebo should be near zero; random common cause and subset should not move the estimate.")
rows = [["Model", "Test", "Result", "p-value", "Passed"]]
fills = {}
i = 1
for mname in ("LinearDML", "OrthoIV"):
    r = REF[mname]
    for k, lab, key in (("placebo", "Placebo treatment", "placebo_mean_eps"), ("random_common_cause", "Random common cause", "mean_shift"), ("subset", "Subset (80%)", "mean_shift")):
        v = r[k][key]
        rows.append([mname, lab, f"{'mean ε̂' if k == 'placebo' else 'shift'} {v:+.3f}", fmt(r[k]["p_value"]), "yes" if r[k]["passed"] else "NO"])
        fills[(i, 4)] = GOOD
        i += 1
table(s, 0.6, 1.6, 6.5, rows, col_w=[1.5, 2.4, 1.6, 1, 0.8], size=12, row_h=0.45, fills=fills)
text(s, 0.6, 5.0, 6.5, 1.3, "Placebo: permute the price and re-fit; the effect must collapse to ≈0. Random common cause: add noise as a confounder; estimate must not move. Subset: re-fit on 80% samples; estimate must be stable.", 13, INK)
eo = ["Historical RMS (m=1.00)", "Biased XGBoost", "LinearDML", "NonParamDML", "CausalForestDML", "OrthoIV", "DeepIV", "Oracle (true elasticity)"]
bar_chart(s, 7.3, 1.45, 5.5, 4.9, [e.replace(" (m=1.00)", "").replace(" (true elasticity)", "") for e in eo], {"ERUPT lift %": [ER[e]["erupt_lift_pct"] for e in eo]}, [TEAL],
          title="ERUPT revenue lift vs historical (%)", horizontal=True, point_colors=[GREY, RED, AMBER, AMBER, AMBER, TEAL, SLATE, NAVY], fmt_="+0.0;-0.0", size=10, min_v=-4, max_v=6)
text(s, 7.3, 6.4, 5.5, 0.5, f"ERUPT: revenue of the policy on randomised price-test sessions; s.e. ≈ {ER['OrthoIV']['erupt_se']:.1f} on ≈{ER['OrthoIV']['erupt_revenue']:.0f} per session.", 11, GREY, italic=True)

# 18 --- optimiser formulation
s = new_slide("Stage 5 · Optimise: constrained revenue and profit solver", "2 · End-to-end flow",
              notes_text="An exact dynamic programme over a fine log-price grid handles the tier-ordering chain; SLSQP polishes it continuously.")
text(s, 0.6, 1.55, 12.1, 0.7, "max over P_t:  Σ_cells ( P_t·(1 − commission) − housekeeping_t ) · D0 · (P_t / P0_t)^ε̂", 20, NAVY, True, HEAD, align=PP_ALIGN.CENTER)
cons = [("Inventory capacity", "Σ demand per tier ≤ rooms remaining. If even the price ceiling cannot clear demand, price at the ceiling and flag it."),
        ("Rate fences", "P_min ≤ P_t ≤ P_max, banded around competitor rates (±35%)."),
        ("Tier ordering", "Standard < Deluxe < Suite < Presidential with a $15 minimum gap."),
        ("Channel economics", "Commission: OTA 16%, Corporate GDS 7%, Direct 2.5%, plus tier housekeeping cost."),
        ("Inelastic cells", "ε̂ ≥ −1 pushes price to the ceiling; the solver bounds it and reports the binding tiers.")]
for i, (h, b) in enumerate(cons):
    cx, cy = 0.6 + (i % 3) * 4.1, 2.5 + (i // 3) * 2.15
    callout(s, cx, cy, 3.9, 1.95, h, b, size=12)
callout(s, 8.8, 4.65, 3.9, 1.95, "Counterfactual scoring", "Each policy's prices are scored under ground-truth demand: Historical RMS, Biased ML, Causal ML, Oracle.", fill=GOOD, size=12)

# 19 --- pricing results
s = new_slide("Stage 5 · Pricing counterfactual: Historical vs Biased vs Causal", "2 · End-to-end flow",
              subtitle="Network-wide scenario, all policies scored under the true demand curve",
              notes_text="Biased pricing hits the price ceiling in every tier because it believes demand is inelastic.")
pp = ["Historical RMS", "Biased ML Pricing (XGBoost)", "DML Pricing - no IV (CausalForestDML)", "Causal ML Pricing (DeepIV)", "Causal ML Pricing (OrthoIV)", "Oracle (true elasticity)"]
lab = ["Historical", "Biased XGB", "DML (no IV)", "DeepIV", "OrthoIV", "Oracle"]
bar_chart(s, 0.6, 1.8, 6.1, 4.2, lab, {"RevPAR": [SIM[p]["revpar"] for p in pp]}, [TEAL], title="RevPAR ($)", point_colors=[GREY, RED, AMBER, SLATE, TEAL, NAVY], fmt_="0.0", min_v=100)
rows = [["Policy", "RevPAR", "Occ.", "Margin", "Profit lift"]]
fl = {}
for i, p in enumerate(pp, 1):
    r = SIM[p]
    rows.append([lab[i - 1], f"${r['revpar']:.1f}", f"{100 * r['occupancy']:.0f}%", f"{100 * r['net_margin']:.1f}%", f"{r['profit_lift_pct']:+.1f}%"])
    if p.startswith("Biased") or p.startswith("DML"):
        fl[(i, 4)] = BAD
    if "OrthoIV" in p or "DeepIV" in p:
        fl[(i, 4)] = GOOD
table(s, 6.95, 1.9, 5.8, rows, col_w=[1.7, 1, 0.9, 1, 1.2], size=13, row_h=0.5, fills=fl)
text(s, 6.95, 5.5, 5.8, 1.4, f"Biased XGBoost raises ADR to ${SIM[pp[1]]['adr']:.0f} (+{100 * (SIM[pp[1]]['adr'] / SIM['Historical RMS']['adr'] - 1):.0f}%) but occupancy falls to {100 * SIM[pp[1]]['occupancy']:.0f}%: RevPAR {SIM[pp[1]]['revpar_lift_pct']:+.1f}%. Causal pricing cuts rates to fill rooms: RevPAR {SIM[pp[4]]['revpar_lift_pct']:+.1f}%, within 0.1 pp of the oracle.", 13, INK)

# 20 --- Serving + GPU
s = new_slide("Stage 6 · Serve: API, UI and runtime profile", "2 · End-to-end flow",
              notes_text="XGBoost on 11 features is faster on CPU: launch overhead dominates. The GPU pays off for PyTorch workloads.")
sv = F["serving"]
rows = [["Endpoint", "Example", "Latency (ms)"]] + [[x["endpoint"].replace("POST /api/v1/", "POST …/"), x["example"], f"{x['ms']:.1f}"] for x in sv]
table(s, 0.6, 1.55, 7.4, rows, col_w=[2.0, 4.4, 1.0], size=11, row_h=0.45, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER])
rows = [["Workload", "CPU", "CUDA", "Speed-up"],
        ["PyTorch matmul 4096² ×10", f"{BENCH['torch_matmul_4096x10_cpu_s']:.2f} s", f"{BENCH['torch_matmul_4096x10_cuda_s']:.3f} s", f"{BENCH['matmul_speedup_x']:.0f}×"],
        ["DeepIV fit (2+2 epochs)", f"{BENCH['deepiv_fit_cpu_s']:.2f} s", f"{BENCH['deepiv_fit_cuda_s']:.2f} s", f"{BENCH['deepiv_speedup_x']:.1f}×"],
        ["XGBoost 400 trees, 11 features", f"{BENCH['xgboost_400_trees_cpu_s']:.2f} s", f"{BENCH['xgboost_400_trees_cuda_s']:.2f} s", f"{BENCH['xgboost_speedup_x']:.2f}×"]]
table(s, 8.2, 1.55, 4.55, rows, col_w=[2.2, 0.9, 0.9, 0.9], size=11, row_h=0.55, fills={(3, 3): BAD, (1, 3): GOOD, (2, 3): GOOD})
text(s, 8.2, 3.9, 4.55, 1.6, f"{OV['gpu']}, 24 GB. Full pipeline fit time {OV['total_train_seconds']:.0f} s. Small tabular XGBoost is launch-bound; LightGBM runs on CPU because the Windows wheel has no GPU support (automatic fallback).", 12, GREY)
callout(s, 0.6, 5.0, 7.4, 1.7, "Serving design", "Validated JSON in, structured 400 errors out; lazy model loading; JSONL telemetry; Swagger at /apidocs; the Streamlit playground calls the live endpoints.", size=12)

# ---- Section: model comparison across flow
# 21 --- Cross-flow matrix
s = new_slide("Model comparison across the whole flow", "3 · Model comparison",
              subtitle="Every model, every stage: estimation → validation → policy → worked examples → cost",
              notes_text="Only the instrument-based models are good at every stage. A dash means the model was not evaluated at that stage.")
def ex_err(m):
    v = [next(x for x in e["models"] if x["model"] == m)["abs_error"] for e in F["pricing"]]
    return sum(v) / len(v)
def ex_reg(m):
    v = [next(x for x in e["models"] if x["model"] == m)["profit_regret_pct"] for e in F["pricing"]]
    return sum(v) / len(v)
pricing_for = {"Biased XGBoost": "Biased ML Pricing (XGBoost)", "CausalForestDML": "DML Pricing - no IV (CausalForestDML)", "OrthoIV": "Causal ML Pricing (OrthoIV)", "DeepIV": "Causal ML Pricing (DeepIV)"}
rows = [["Model", "S3 RMSE", "S3 bias %", "S4 CI cover", "S4 refute", "S4 ERUPT lift", "S5 RevPAR lift", "Flow 1 |err|", "Flow 1 regret", "Fit (s)"]]
fills = {}
for i, m in enumerate(order, 1):
    r = EL[m]
    ref = "pass" if m in REF and all(REF[m][k]["passed"] for k in ("placebo", "random_common_cause", "subset")) else "-"
    rows.append([m, fmt(r["rmse"]), f"{r['bias_pct']:+.0f}%", "-" if r["ci_coverage_95"] is None else f"{100 * r['ci_coverage_95']:.0f}%", ref,
                 f"{ER[m]['erupt_lift_pct']:+.1f}%", f"{SIM[pricing_for[m]]['revpar_lift_pct']:+.1f}%" if m in pricing_for else "-",
                 fmt(ex_err(m)) if m != "Biased LightGBM" and m != "NonParamDML" else "-", f"{ex_reg(m):.1f}%" if m not in ("Biased LightGBM", "NonParamDML") else "-", f"{ft[m]:.1f}"])
    good = m in ("OrthoIV", "DeepIV")
    for c in (1, 2, 5, 6, 7, 8):
        fills[(i, c)] = GOOD if good else (BAD if m.startswith("Biased") else None)
table(s, 0.6, 1.8, 12.1, rows, col_w=[2.2, 1, 1, 1.1, 1, 1.2, 1.3, 1.1, 1.2, 0.8], size=12, row_h=0.5, fills=fills)
text(s, 0.6, 6.3, 12.1, 0.6, "S3 = estimation, S4 = validation, S5 = optimisation. Flow 1 columns average the two worked examples; regret = profit lost vs the true-optimal price. '-' = not evaluated at that stage.", 11, GREY, italic=True)

# 22 --- Radar-like summary: where each family wins
s = new_slide("Which model for which job?", "3 · Model comparison", notes_text="Decision guide: recommendations by use case.")
rows = [["Use case", "Recommended", "Evidence", "Avoid"],
        ["Segment elasticity for pricing", "OrthoIV (primary), DeepIV (non-linear check)", f"RMSE {EL['OrthoIV']['rmse']:.3f} / {EL['DeepIV']['rmse']:.3f}; RevPAR {SIM[pricing_for['OrthoIV']]['revpar_lift_pct']:+.1f}% / {SIM[pricing_for['DeepIV']]['revpar_lift_pct']:+.1f}%", "Biased GBDTs; DML without an instrument"],
        ["Elasticity when no instrument exists", "CausalForestDML with sensitivity analysis", f"bias {EL['CausalForestDML']['bias_pct']:+.0f}% remains; treat as upper bound", "Treating its CI as exact"],
        ["Promo / rate-fence targeting", "X-Learner (+ causal forest for CI)", f"RMSE {PROMO['X-Learner']['rmse']:.3f} vs T-Learner {PROMO['T-Learner']['rmse']:.3f}", "T-Learner on imbalanced treatment"],
        ["Confidence intervals", "OrthoIV", f"{100 * EL['OrthoIV']['ci_coverage_95']:.0f}% coverage at nominal 95%", "DeepIV ensemble band (35% coverage)"],
        ["Fast what-if inference", "OrthoIV via the API", "≈2 ms per elasticity request", "Re-fitting at request time"]]
table(s, 0.6, 1.55, 12.1, rows, col_w=[2.4, 3, 4, 2.7], size=12, row_h=0.8, aligns=[PP_ALIGN.LEFT] * 4)

# ---- Section: metrics roll-up
# 23 --- Overall metrics
s = new_slide("Overall metrics", "4 · Metrics roll-up", notes_text="The headline numbers behind every claim in this deck.")
cards = [("Elasticity RMSE", f"{OV['rmse_biased']:.2f} → {OV['rmse_orthoiv']:.3f}", f"Biased → OrthoIV, −{OV['rmse_reduction_pct']:.0f}%"),
         ("Bias", f"{OV['bias_biased_pct']:+.0f}% → {OV['bias_orthoiv_pct']:+.1f}%", "Biased → OrthoIV"),
         ("OrthoIV CI coverage", f"{100 * OV['ci_coverage_orthoiv']:.0f}%", "nominal 95%"),
         ("Refutations", OV["refutations_passed"].replace(" models", ""), "placebo, common cause, subset"),
         ("RevPAR lift (causal)", f"{OV['revpar_lift_causal_pct']:+.1f}%", f"biased pricing {OV['revpar_lift_biased_pct']:+.1f}%"),
         ("Net profit lift (causal)", f"{OV['profit_lift_causal_pct']:+.1f}%", "network-wide, vs historical"),
         ("Promo X-Learner RMSE", f"{OV['xlearner_rmse']:.3f}", "mean τ* = 0.317"),
         ("Promo decisions correct", OV["promo_decisions_correct"], "vs ground truth"),
         ("Example |error|", f"{OV['mean_example_abs_error_orthoiv']:.3f}", f"biased {OV['mean_example_abs_error_biased']:.3f}"),
         ("Example profit regret", f"{OV['mean_example_regret_causal_pct']:.1f}%", f"biased {OV['mean_example_regret_biased_pct']:.1f}%"),
         ("Property scenarios profit", " / ".join(f"{x:+.0f}%" for x in OV["property_profit_lift_pct"]), "peak / soft night (causal)"),
         ("Pipeline fit time", f"{OV['total_train_seconds']:.0f} s", OV["gpu"].replace("NVIDIA GeForce ", ""))]
for i, (a, b, c) in enumerate(cards):
    card(s, 0.6 + (i % 4) * 3.07, 1.55 + (i // 4) * 1.8, 2.9, 1.6, a, b, c, vsize=26)

# 24 --- Flow-level metrics
s = new_slide("Flow-level metrics", "4 · Metrics roll-up", subtitle="Four flows, two worked examples each; causal vs biased",
              notes_text="Flow 2 scenario A is an honest caveat: when rooms are scarce every model prices at the ceiling.")
pa, pb = F["property"]
def pol(sc, key): return next(p for p in sc["policies"] if key in p["policy"])
rows = [["Flow", "Examples", "Primary metric", "Causal (OrthoIV)", "Biased baseline", "Verdict"],
        ["1  Session → elasticity → price", "Leisure OTA 60d; Business GDS 2d", "mean |error| · profit regret", f"{OV['mean_example_abs_error_orthoiv']:.3f} · {OV['mean_example_regret_causal_pct']:.1f}%", f"{OV['mean_example_abs_error_biased']:.3f} · {OV['mean_example_regret_biased_pct']:.1f}%", "Causal recovers truth"],
        ["2  Property scenario → optimiser", "Peak weekday; soft night + costly OTA", "RevPAR lift · profit lift", f"A {pol(pa, 'OrthoIV')['revpar_lift_pct']:+.1f}% · {pol(pa, 'OrthoIV')['profit_lift_pct']:+.1f}%\nB {pol(pb, 'OrthoIV')['revpar_lift_pct']:+.1f}% · {pol(pb, 'OrthoIV')['profit_lift_pct']:+.1f}%", f"A {pol(pa, 'Biased')['revpar_lift_pct']:+.1f}% · {pol(pa, 'Biased')['profit_lift_pct']:+.1f}%\nB {pol(pb, 'Biased')['revpar_lift_pct']:+.1f}% · {pol(pb, 'Biased')['profit_lift_pct']:+.1f}%", "Tie when scarce; causal wins when soft"],
        ["3  Promo targeting", "Leisure OTA 60d; Business GDS 2d", "CATE error · decision", f"X-Learner |err| {abs(F['promo'][0]['tau_xlearner'] - F['promo'][0]['tau_true']):.3f}, {abs(F['promo'][1]['tau_xlearner'] - F['promo'][1]['tau_true']):.3f}", "-", f"{OV['promo_decisions_correct']} correct"],
        ["4  Serving", "6 API calls", "latency", f"{min(x['ms'] for x in F['serving']):.0f}–{max(x['ms'] for x in F['serving']):.0f} ms", "-", "Real-time capable"]]
table(s, 0.6, 1.8, 12.1, rows, col_w=[2.4, 2.4, 2, 2, 2, 1.8], size=12, row_h=0.95, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
      fills={(1, 3): GOOD, (1, 4): BAD, (2, 3): GOOD, (3, 3): GOOD, (4, 3): GOOD})

# 25 --- Stage-level metrics
s = new_slide("Stage-level metrics", "4 · Metrics roll-up", notes_text="One row per stage of the end-to-end flow.")
rows = [["Stage", "Key metrics", "Value", "Read as"],
        ["1  Data", "sessions · randomised share · generation time", f"{DG['n_sessions']:,} · {100 * DG['n_experiment'] / DG['n_sessions']:.0f}% · {TIM['data_generation']:.2f} s", "Ground truth available"],
        ["2  Diagnose", "Cov(ln P, U) · raw slope · IV partial F", f"{DG['cov_lnP_U']:+.3f} · {DG['raw_slope_obs']:+.2f} · {DG['instrument_strength']['partial_F']:,.0f}", "Confounded but identifiable"],
        ["3  Estimate", "RMSE biased / OrthoIV / DeepIV · bias % OrthoIV", f"{OV['rmse_biased']:.2f} / {OV['rmse_orthoiv']:.3f} / {OV['rmse_deepiv']:.3f} · {OV['bias_orthoiv_pct']:+.1f}%", "IV methods remove bias"],
        ["3  Estimate (promo)", "X-Learner RMSE · T-Learner RMSE", f"{PROMO['X-Learner']['rmse']:.3f} · {PROMO['T-Learner']['rmse']:.3f}", "X-Learner best"],
        ["4  Refute", "placebo mean ε̂ (OrthoIV) · CI coverage · tests passed", f"{REF['OrthoIV']['placebo']['placebo_mean_eps']:+.2f} · {100 * OV['ci_coverage_orthoiv']:.0f}% · {OV['refutations_passed']}", "Trustworthy"],
        ["4  Policy test", "ERUPT lift: OrthoIV / DeepIV / Biased XGB", f"{ER['OrthoIV']['erupt_lift_pct']:+.1f}% / {ER['DeepIV']['erupt_lift_pct']:+.1f}% / {ER['Biased XGBoost']['erupt_lift_pct']:+.1f}%", "Noisy (s.e. ±1.8)"],
        ["5  Optimise", "RevPAR lift causal / biased · profit lift causal", f"{OV['revpar_lift_causal_pct']:+.1f}% / {OV['revpar_lift_biased_pct']:+.1f}% · {OV['profit_lift_causal_pct']:+.1f}%", "Causal ≈ oracle"],
        ["6  Serve", "API latency range · tests · e2e checks", f"{min(x['ms'] for x in F['serving']):.0f}–{max(x['ms'] for x in F['serving']):.0f} ms · 13 · 42/42", "Production-ready"]]
table(s, 0.6, 1.55, 12.1, rows, col_w=[1.9, 4.6, 3.3, 2.3], size=12, row_h=0.56, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT])

# ---- Section: story
s = new_slide("Scenario story told through the Streamlit app", dark=True, notes_text="Ten scenes, each a real screenshot from the live app.")
text(s, 0.8, 2.3, 11.5, 1.2, "Scenario story:\na revenue manager's week", 44, WHITE, True, HEAD, name="title")
text(s, 0.8, 4.3, 11, 1.0, "Ten scenes from the live Streamlit app: why last quarter's data lied, two guests, two property nights, a promo decision, and the API behind it all", 18, MIST)
SLIDES[-1]["section"] = "5 · Scenario story"


def main_crop(path: Path) -> Path:
    """Drop the Streamlit sidebar so the content is legible at slide scale."""
    dst = ASSETS / ("main_" + path.name)
    im = Image.open(path)
    im.crop((372, 0, min(im.width, 1385), im.height)).save(dst)
    return dst


def scene(n, title, shot: Path, narrative, metrics, caption, narrow=False, sowhat=""):
    s = new_slide(f"Scene {n}: {title}", "5 · Scenario story", notes_text=caption)
    if not narrow:
        shot = main_crop(shot)
    picture(s, shot, 0.6, 1.5, 4.3 if narrow else 6.3, 5.4)
    tx = 5.2 if narrow else 7.2
    tw = 7.6 if narrow else 5.6
    text(s, tx, 1.5, tw, 1.5, narrative, 16, INK)
    cw = (tw - 0.2) / 2
    for i, (a, b, c) in enumerate(metrics):
        card(s, tx + i * (cw + 0.2), 3.4, cw, 1.75, a, b, c, vsize=26)
    if sowhat:
        callout(s, tx, 5.4, tw, 1.45, "So what", sowhat, fill=GOOD, size=14)
    return s


A, B = F["pricing"]
ea = lambda ex, m: next(x for x in ex["models"] if x["model"] == m)
scene(1, "Monday morning: one screen, six stages", SHOTS / "streamlit_1_end_to_end_flow_01_overview_overall_metrics.png",
      "The manager opens the End-to-End Flow tab. The banner shows all six stages and the overall metrics before any detail.",
      [("Elasticity RMSE", f"{OV['rmse_biased']:.2f} → {OV['rmse_orthoiv']:.3f}", "Biased → OrthoIV"), ("RevPAR vs historical", f"{OV['revpar_lift_causal_pct']:+.1f}%", f"biased {OV['revpar_lift_biased_pct']:+.1f}%")],
      "Scene 1 of 10.", sowhat="One screen answers: is the data trustworthy, which model to use, what it earns, and whether the PMS can call it.")
scene(2, "Why last quarter's data lied", SHOTS / "streamlit_1_end_to_end_flow_02_stage1_2_data_diagnostics.png",
      "Raw logs show higher prices with higher demand. Only the randomised experiment reveals the true downward slope.",
      [("Raw slope", f"{DG['raw_slope_obs']:+.2f}", "the trap"), ("Randomised slope", f"{DG['relative_slope_experiment']:+.2f}", f"truth {DG['mean_true_elasticity']:+.2f}")],
      "Scene 2 of 10.", sowhat="Never train on raw price logs: the slope has the wrong sign. A randomised price test is the benchmark.")
scene(3, "A leisure guest books 60 days ahead via OTA", ASSETS / "scene_exA.png",
      "Deluxe room, 60-day lead. This guest is price-sensitive: true elasticity is −1.74. The biased model says −0.73 and would triple-check a higher price.",
      [("OrthoIV |error|", f"{ea(A, 'OrthoIV')['abs_error']:.3f}", f"estimate {ea(A, 'OrthoIV')['eps']:.2f} vs truth {A['true_eps']:.2f}"), ("Biased regret", f"{ea(A, 'Biased XGBoost')['profit_regret_pct']:.0f}%", f"chooses ${ea(A, 'Biased XGBoost')['chosen_price']:.0f}; best is ${A['best_price_true']:.0f}")],
      "Scene 3 of 10.", narrow=True, sowhat="For price-sensitive guests the biased view keeps the rate high and forfeits a third of attainable profit.")
scene(4, "A business traveller books 2 days out via GDS", ASSETS / "scene_exB.png",
      "Executive Suite, 2-day lead, loyal. Demand is inelastic (−0.81), so the optimum sits at the upper fence. The biased model's +0.14 is the wrong sign altogether.",
      [("OrthoIV estimate", f"{ea(B, 'OrthoIV')['eps']:.2f}", f"|err| {ea(B, 'OrthoIV')['abs_error']:.3f}; truth {B['true_eps']:.2f}"), ("Biased estimate", f"{ea(B, 'Biased XGBoost')['eps']:+.2f}", f"wrong sign; |err| {ea(B, 'Biased XGBoost')['abs_error']:.2f}")],
      "Scene 4 of 10.", narrow=True, sowhat="Inelastic segments get high rates from every model, but only the causal estimate has the right sign and size, which matters for discount decisions.")
scene(5, "Can we trust it? Validation and policy tests", SHOTS / "streamlit_1_end_to_end_flow_05_stage4_validation.png",
      "Before acting, the manager checks error and bias by model, refutation tests and ERUPT. The estimates survive placebo, common-cause and subset tests.",
      [("CI coverage", f"{100 * OV['ci_coverage_orthoiv']:.0f}%", "OrthoIV, nominal 95%"), ("Refutations", OV["refutations_passed"].replace(" models", ""), "all tests pass")],
      "Scene 5 of 10.", sowhat="Estimates pass the stress tests. DML without an instrument still passes refutation yet fails accuracy: refutation alone is not enough.")
scene(6, "Friday peak: rooms are scarce", ASSETS / "scene_scA.png",
      "Demand ×1.3, competitors +10%, few rooms left. Every model prices at the ceiling, so biased and causal pricing nearly tie.",
      [("Causal profit lift", f"{pol(pa, 'OrthoIV')['profit_lift_pct']:+.1f}%", f"RevPAR {pol(pa, 'OrthoIV')['revpar_lift_pct']:+.1f}%"), ("Biased profit lift", f"{pol(pa, 'Biased')['profit_lift_pct']:+.1f}%", "scarcity hides the bias")],
      "Scene 6 of 10.", narrow=True, sowhat="With tight inventory every model sells out at the ceiling, so the causal edge is small. Honest result.")
scene(7, "Soft Tuesday with a costly OTA mix", ASSETS / "scene_scB.png",
      "Demand ×0.8, competitors −10%, OTA commission 20%. Here the elasticity matters: causal pricing cuts rates to fill rooms; biased pricing loses money.",
      [("Causal profit lift", f"{pol(pb, 'OrthoIV')['profit_lift_pct']:+.1f}%", f"RevPAR {pol(pb, 'OrthoIV')['revpar_lift_pct']:+.1f}%"), ("Biased profit lift", f"{pol(pb, 'Biased')['profit_lift_pct']:+.1f}%", f"RevPAR {pol(pb, 'Biased')['revpar_lift_pct']:+.1f}%")],
      "Scene 7 of 10.", narrow=True, sowhat="When demand is soft, elasticity decides the price: causal pricing earns +4.5% profit, biased pricing loses 2.3%.")
p0, p1 = F["promo"]
scene(8, "Should we offer a 10% promo?", SHOTS / "streamlit_1_end_to_end_flow_08_flow3_promo_decisions.png",
      "The X-Learner and causal forest estimate uplift and compare it to the break-even. Leisure OTA: TARGET. Business GDS: REVIEW (CI crosses break-even).",
      [("Example A", f"{p0['decision']}", f"CATE {p0['tau_xlearner']:.2f} vs break-even {p0['breakeven']:.2f}"), ("Example B", f"{p1['decision']}", f"CATE {p1['tau_xlearner']:.2f} vs break-even {p1['breakeven']:.2f}")],
      "Scene 8 of 10.", sowhat="Target only where uplift beats the margin given up; both decisions matched the ground truth.")
scene(9, "Playing with the optimiser live", SHOTS / "streamlit_5_pricing_simulator_top.png",
      "In the simulator the manager drags remaining-room, competitor-ADR and OTA-commission sliders; the constrained solver answers in about 12 ms.",
      [("Solve time", "≈12 ms", "DP + SLSQP"), ("RevPAR lift", "+4.9%", "at +8% competitor ADR, OTA 19%")],
      "Scene 9 of 10.", sowhat="Managers can test competitor moves and commission changes in real time before pushing rates.")
scene(10, "The same engine behind the API", SHOTS / "streamlit_6_api_playground_optimize.png",
      "The Live API Playground sends the optimise payload to Flask and shows status, round-trip time and the JSON the PMS would receive.",
      [("Endpoints", "5", "health, metrics, predict, optimize, promo"), ("API logic latency", f"{min(x['ms'] for x in F['serving']):.0f}–{max(x['ms'] for x in F['serving']):.0f} ms", "in-process, 6 calls")],
      "Scene 10 of 10.", sowhat="PMS integration is one JSON call; the API uses the same service layer and numbers as the UI.")

# ---- Conclusions
s = new_slide("Conclusions and next steps", "6 · Conclusions", notes_text="Close on the one-line message: use instruments, validate, then optimise.")
callout(s, 0.6, 1.6, 5.9, 2.2, "What we proved", f"Correlation-based pricing over-prices and loses RevPAR ({OV['revpar_lift_biased_pct']:+.1f}%). Instrument-based causal estimates reach RMSE {OV['rmse_orthoiv']:.3f} and, through the constrained optimiser, lift RevPAR {OV['revpar_lift_causal_pct']:+.1f}%.", fill=GOOD, size=16)
callout(s, 6.8, 1.6, 5.9, 2.2, "What to remember", "DML and causal forests are not enough when the confounder is hidden. Always pair estimation with refutation tests and a randomised price experiment.", size=16)
bullets(s, 0.6, 4.2, 12.1, 2.7, [
    ("Next 1:", "replace the simulator with real PMS data and run a small live randomised-price test to validate instruments."),
    ("Next 2:", "extend the optimiser to multi-night stays, overbooking and dynamic competitor response."),
    ("Next 3:", "add formal intervals for DeepIV (bootstrap or conformal) and sensitivity analysis for the DML models."),
    ("Next 4:", "wire /api/v1/pricing/optimize into the property's rate-push workflow with human approval."),
], size=17, gap=10)

# ---- Appendix
s = new_slide("Appendix", dark=True)
text(s, 0.8, 2.3, 11.5, 1.2, "Appendix", 54, WHITE, True, HEAD, name="title")
text(s, 0.8, 3.7, 11.5, 2.5, ["A  Worked-example detail tables", "B  Additional diagnostics and runtime", "C  Model and DGP configuration, limitations", "D  Streamlit tab gallery", "E  Glossary (domain, then technical terms)", "F  Abbreviations"], 18, MIST, spacing=6)
SLIDES[-1]["section"] = "Appendix"

# A1 flow1 detail
s = new_slide("A1 · Flow 1 detail: all five models on both examples", "Appendix A")
for k, ex in enumerate(F["pricing"]):
    x0 = 0.6 + k * 6.15
    text(s, x0, 1.45, 6.0, 0.35, ex["name"], 13, NAVY, True)
    rows = [["Model", "ε̂", "|err|", "Price $", "Regret"]] + [[m["model"], f"{m['eps']:.2f}", f"{m['abs_error']:.3f}", f"{m['chosen_price']:.0f}", f"{m['profit_regret_pct']:.1f}%"] for m in ex["models"]]
    fl = {(i, c): (GOOD if rows[i][0] in ("OrthoIV", "DeepIV") else BAD if rows[i][0].startswith("Biased") else None) for i in range(1, 6) for c in (2, 4)}
    table(s, x0, 1.85, 5.95, rows, col_w=[2.2, 0.9, 0.9, 0.9, 1.0], size=12, row_h=0.45, fills=fl)
    text(s, x0, 4.7, 5.95, 0.9, f"True ε* = {ex['true_eps']:.2f}; reference price ${ex['reference_price']:.0f}; true-best price ${ex['best_price_true']:.0f}.", 12, GREY)
callout(s, 0.6, 5.3, 12.1, 1.4, "Note", "Regret = % of the maximum attainable profit lost by choosing the price implied by that model's elasticity, evaluated under the true demand curve. Inelastic cases (ε > −1) push the price to the +40% fence for every model, so regret is zero.", size=12)

# A2 flow2 detail
s = new_slide("A2 · Flow 2 detail: property scenarios and rate cards", "Appendix A")
for k, sc in enumerate(F["property"]):
    x0 = 0.6 + k * 6.15
    p = sc["scenario"]
    text(s, x0, 1.45, 6.0, 0.55, f"{sc['name']}\nrooms {list(p['inventory'].values())}, comp ×{p['comp_mult']}, demand ×{p['demand_mult']}, OTA {p['ota']:.0%}", 12, NAVY, True)
    rows = [["Policy", "RevPAR", "Occ.", "Profit lift"]] + [[q["policy"].replace(" Pricing", "").replace(" (true elasticity)", ""), f"${q['revpar']:.1f}", f"{100 * q['occupancy']:.0f}%", f"{q['profit_lift_pct']:+.1f}%"] for q in sc["policies"]]
    table(s, x0, 2.1, 5.95, rows, col_w=[2.6, 1, 0.8, 1.2], size=12, row_h=0.4)
    rows = [["Tier", "Current $", "Optimal $", "Rooms sold"]] + [[t["room_tier"], f"{t['current_adr']:.0f}", f"{t['optimal_adr']:.0f}", f"{t['expected_rooms_sold']:.0f}"] for t in sc["tiers"]]
    table(s, x0, 4.4, 5.95, rows, col_w=[2.2, 1.2, 1.2, 1.3], size=12, row_h=0.4)
    text(s, x0, 6.5, 5.95, 0.4, f"Solver: {sc['status']} in {sc['solve_ms']:.0f} ms", 11, GREY, italic=True)

# A3 flow3 detail
s = new_slide("A3 · Flow 3 detail: promo targeting decisions", "Appendix A")
rows = [["Example", "True CATE", "X-Learner", "Forest (CI)", "Break-even", "Decision", "True $/booking", "Correct"]]
for e in F["promo"]:
    rows.append([e["name"][:38], f"{e['tau_true']:.3f}", f"{e['tau_xlearner']:.3f}", f"{e['tau_forest']:.3f} [{e['forest_ci95'][0]:.2f}, {e['forest_ci95'][1]:.2f}]", f"{e['breakeven']:.3f}", e["decision"], f"{e['true_margin_gain_per_booking']:+.2f}", "yes" if e["decision_correct"] else "NO"])
table(s, 0.6, 1.6, 12.1, rows, col_w=[3, 1, 1, 2, 1.1, 1.1, 1.3, 0.9], size=12, row_h=0.8, aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 7)
callout(s, 0.6, 4.5, 12.1, 1.7, "Decision rule", "Break-even CATE = ln(current margin ÷ discounted margin): the demand uplift needed to offset the margin given up by a 10% discount. TARGET if both learners exceed it; REVIEW if only one does; DO NOT TARGET otherwise. 'Confident' additionally requires the forest CI lower bound above break-even.", size=13)

# A4 refutation + timings
s = new_slide("A4 · Runtime by stage and refutation numbers", "Appendix B")
stg = [(k, v) for k, v in TIM.items()]
bar_chart(s, 0.6, 1.5, 7.0, 5.3, [k.replace("refutation_", "refute ").replace("_", " ") for k, _ in stg], {"seconds": [v for _, v in stg]}, [TEAL], title="Wall-clock seconds per pipeline stage (RTX 3090)", horizontal=True, fmt_="0.0", size=10, gap=40)
rows = [["Metric", "LinearDML", "OrthoIV"], ["Original mean ε̂", fmt(REF["LinearDML"]["original_mean_eps"], 3), fmt(REF["OrthoIV"]["original_mean_eps"], 3)],
        ["Placebo mean ε̂", fmt(REF["LinearDML"]["placebo"]["placebo_mean_eps"], 3, True), fmt(REF["OrthoIV"]["placebo"]["placebo_mean_eps"], 3, True)],
        ["Placebo p-value", fmt(REF["LinearDML"]["placebo"]["p_value"]), fmt(REF["OrthoIV"]["placebo"]["p_value"])],
        ["Random-cause shift", fmt(REF["LinearDML"]["random_common_cause"]["mean_shift"], 3, True), fmt(REF["OrthoIV"]["random_common_cause"]["mean_shift"], 3, True)],
        ["Subset shift", fmt(REF["LinearDML"]["subset"]["mean_shift"], 3, True), fmt(REF["OrthoIV"]["subset"]["mean_shift"], 3, True)]]
table(s, 7.9, 1.6, 4.85, rows, col_w=[2.2, 1.3, 1.3], size=12, row_h=0.5)
text(s, 7.9, 4.8, 4.85, 1.8, "Refutation is the slowest stage (re-fits 5 placebo + 5 subset + 5 common-cause models per estimator), and is run only for LinearDML and OrthoIV.", 12, GREY)

# A5 config / DGP params
s = new_slide("A5 · Configuration and data-generating parameters", "Appendix C")
rows = [["Parameter", "Value", "Meaning"],
        ["seed", "42", "Reproducibility for torch, numpy, XGBoost, CatBoost, EconML"],
        ["n_sessions · randomised share · promo rate", "150,000 · 20% · 12%", "Dataset size and treatment imbalance"],
        ["γ_U · γ_Z · η_sd", "0.07 · 0.15 · 0.10", "Hidden-shock loading, instrument relevance, price noise"],
        ["δ_U · outcome noise", "0.45 · 0.25", "Demand loading on the hidden shock, outcome noise"],
        ["DML folds · forest trees", "3 · 400", "Cross-fitting folds; honest forest size (60k-row subsample)"],
        ["DeepIV", "K=5 MDN, 128 hidden, 25+30 epochs, 16 MC samples, ensemble 3", "Stage 1 / stage 2 architecture and training"],
        ["Optimiser", "tier gap $15; ε̂ clip [−6, −1.02]; fence ±35% of competitor", "Constraint parameters"],
        ["Commissions", "OTA 16%, Corporate GDS 7%, Direct 2.5%", "Channel marginal cost"],
        ["Capacity per tier", "Standard 120, Deluxe 80, Suite 30, Presidential 6", "Remaining rooms (adjustable in UI)"]]
table(s, 0.6, 1.5, 12.1, rows, col_w=[3.8, 4.6, 3.7], size=12, row_h=0.52, aligns=[PP_ALIGN.LEFT] * 3)

# A6 limitations
s = new_slide("A6 · Limitations and honest caveats", "Appendix C")
bullets(s, 0.6, 1.6, 12.1, 5.2, [
    ("Simulation, not production data.", "Results prove the method under a known DGP; real validation needs an instrument audit and a live randomised price test."),
    ("DML and causal forests keep the hidden-shock bias", f"(about {EL['CausalForestDML']['bias_pct']:+.0f}%): they only adjust for observed confounders."),
    ("DeepIV intervals are ensemble spreads,", f"not formal CIs: coverage {100 * EL['DeepIV']['ci_coverage_95']:.0f}% at nominal 95%."),
    ("ERUPT is noisy", f"(s.e. ≈ {ER['OrthoIV']['erupt_se']:.1f} per session); use the structural expected revenue for noise-free comparison."),
    ("Scarcity hides bias:", "in the peak scenario every model prices at the ceiling, so biased and causal pricing tie."),
    ("GPU speed-up depends on workload:", "small tabular XGBoost is faster on CPU; LightGBM has no GPU build on this Windows environment."),
    ("Constant-elasticity demand", "is used inside the optimiser; very large price moves outside the ±40% window are extrapolation."),
], size=15)

# A7 gallery
s = new_slide("A7 · Streamlit tab gallery", "Appendix D")
gal = [("2 · Data & Endogeneity", "streamlit_2_data_endogeneity_top.png"), ("3 · Benchmarks & Refutation", "streamlit_3_benchmarks_refutation_top.png"),
       ("4 · Elasticity Explorer", "streamlit_4_elasticity_explorer_top.png"), ("5 · Pricing Simulator", "streamlit_5_pricing_simulator_scroll.png")]
for i, (t, f) in enumerate(gal):
    x, y = 0.6 + (i % 2) * 6.15, 1.5 + (i // 2) * 2.75
    picture(s, SHOTS / f, x, y, 5.95, 2.4)
    text(s, x, y + 2.42, 5.95, 0.3, t, 11, GREY, True)

# A8 API screenshots
s = new_slide("A8 · Flask API responses", "Appendix D")
gal = [("POST /elasticity/predict", "api_elasticity_predict.png"), ("POST /pricing/optimize", "api_pricing_optimize.png"),
       ("POST /promo/cate", "api_promo_cate.png"), ("Validation error (400)", "api_validation_error.png")]
for i, (t, f) in enumerate(gal):
    x, y = 0.6 + (i % 2) * 6.15, 1.5 + (i // 2) * 2.75
    picture(s, SHOTS / f, x, y, 5.95, 2.4)
    text(s, x, y + 2.42, 5.95, 0.3, t, 11, GREY, True)

# ---- Glossary
DOMAIN = [("ADR (Average Daily Rate)", "Room revenue divided by rooms sold. The average price actually earned per occupied room."),
          ("RevPAR", "Revenue per available room = ADR × occupancy. Captures price and fill in one number; the headline hotel KPI."),
          ("Occupancy", "Rooms sold ÷ rooms available. Occupancy on books is the point-in-time snapshot at quote."),
          ("RMS (Revenue Management System)", "Software that sets room rates from forecasts and rules. Here: the 'legacy' pricer that reacts to demand shocks."),
          ("PMS (Property Management System)", "The hotel's operational system of record; source of booking logs and search sessions."),
          ("OTA (Online Travel Agency)", "Third-party booking site (e.g., Booking.com). Charges a high commission (16% here)."),
          ("GDS (Global Distribution System)", "Corporate booking network used mainly by business travel; moderate commission (7% here)."),
          ("Direct web channel", "The hotel's own website: lowest acquisition cost (2.5% here)."),
          ("Room tier", "Class of room: Standard, Deluxe, Executive Suite, Presidential; higher tiers cost and sell less."),
          ("Rate fence", "A rule that limits who can access a price (booking window, channel, loyalty); also the min/max price band."),
          ("Rate parity", "Policy of quoting the same public rate across channels; why one price per tier is optimised."),
          ("Lead time", "Days between booking and arrival. Short lead is typical of business travel; long lead of leisure."),
          ("Length of stay (LOS)", "Number of nights booked."),
          ("Competitor ADR (comp set)", "Rates of competing hotels: a key demand driver and a fence for the price band."),
          ("Marginal cost / net margin", "Cost of selling one more room (housekeeping + commission) and revenue left after it."),
          ("Segment", "Leisure vs Business traveller; the main driver of price sensitivity."),
          ("Loyalty tier", "0–3 membership level; more loyal guests are slightly less price-sensitive."),
          ("Demand shock", "Unplanned demand surge (convention, weather, flight disruption) that the RMS sees but the data does not log."),
          ("Inventory / capacity", "Rooms remaining to sell for a night; a hard constraint on how many bookings a price can serve."),
          ("Promo / rate-fence discount", "A targeted % discount (10% here) offered to selected sessions to win bookings.")]
TECH = [("Price elasticity (ε)", "% change in demand for a 1% price change. −1.5: price up 1% → bookings down ≈1.5%. Between −1 and 0 demand is inelastic."),
        ("Heterogeneous elasticity", "Elasticity that differs by segment, channel, lead time and loyalty; ε*(X) is the ground-truth function."),
        ("Endogeneity", "When a regressor (price) is correlated with the unobserved error (demand shock), so regression is biased."),
        ("Confounder", "A variable that affects both treatment and outcome. Observed ones (X) can be adjusted for; hidden ones (U) cannot."),
        ("Instrumental variable (IV)", "A variable that shifts price but affects demand only through price (exclusion). Labour surge and competitor outage here."),
        ("Ground truth", "The known simulator values (ε*, τ*), used to score every model directly."),
        ("Counterfactual", "'What would have happened at a different price?' Evaluated against true demand to score pricing policies."),
        ("ATE / CATE", "Average / Conditional Average Treatment Effect: causal effect overall / for a given type of guest."),
        ("Double Machine Learning (DML)", "Fit ML models for outcome and treatment from X, then regress residuals on residuals to get the causal effect, with cross-fitting."),
        ("Causal forest", "Forest of honest trees that estimates how a causal effect varies with X, with confidence intervals."),
        ("Meta-learner (S/T/X/R)", "Recipes that turn ordinary ML models into CATE estimators; X-Learner suits imbalanced treatment."),
        ("OrthoIV", "DML-style instrumental-variable estimator; removes hidden-shock bias using Z."),
        ("DeepIV", "Neural IV: a mixture-density network models price given (X, Z); a second network learns demand averaged over those draws."),
        ("Mixture density network (MDN)", "Neural network that outputs a mixture of Gaussians, so it can model a full price distribution."),
        ("Propensity score e(X)", "Probability of receiving treatment given X; used to balance rare promo assignment."),
        ("Refutation test", "Stress test of a causal estimate: placebo treatment, random common cause, data subset."),
        ("Placebo test", "Replace the real treatment by a shuffled one; a valid estimator must report ≈0 effect."),
        ("ERUPT", "Expected Revenue Under Proposed Treatment: policy value estimated on a randomised experiment by matching."),
        ("RMSE / MAE / bias", "Root-mean-square error, mean absolute error and mean signed error of an estimate versus truth."),
        ("CI coverage", "Share of true values inside the 95% confidence interval; should be ≈95%."),
        ("Regret", "Profit lost by acting on an estimate instead of on the truth."),
        ("DP + SLSQP", "Dynamic programming over a price grid then a gradient-based polish; used for the constrained price optimiser.")]
ABBR = [("ADR", "Average Daily Rate"), ("API", "Application Programming Interface"), ("ATE", "Average Treatment Effect"), ("CATE", "Conditional Average Treatment Effect"),
        ("CI", "Confidence Interval"), ("CPU", "Central Processing Unit"), ("CUDA", "NVIDIA GPU compute platform"), ("DGP", "Data-Generating Process"),
        ("DML", "Double Machine Learning"), ("DP", "Dynamic Programming"), ("ERUPT", "Expected Revenue Under Proposed Treatment"), ("GBDT", "Gradient-Boosted Decision Trees"),
        ("GDS", "Global Distribution System"), ("GPU", "Graphics Processing Unit"), ("IV", "Instrumental Variable"), ("JSONL", "JSON Lines (one JSON per line)"),
        ("KPI", "Key Performance Indicator"), ("LGBM", "LightGBM"), ("LOS", "Length of Stay"), ("MAE", "Mean Absolute Error"),
        ("MDN", "Mixture Density Network"), ("OTA", "Online Travel Agency"), ("PMS", "Property Management System"), ("REST", "Representational State Transfer"),
        ("RevPAR", "Revenue Per Available Room"), ("RMS", "Revenue Management System"), ("RMSE", "Root Mean Squared Error"), ("SLSQP", "Sequential Least Squares Programming"),
        ("UI", "User Interface"), ("VRAM", "Video RAM (GPU memory)"), ("XGB", "XGBoost"), ("ε* / τ*", "True elasticity / true promo CATE")]


def glossary_slides(title, items, per, tag):
    for k in range(0, len(items), per):
        part = items[k:k + per]
        s = new_slide(f"{title} ({k // per + 1}/{(len(items) + per - 1) // per})", tag)
        rows = [["Term", "Meaning"]] + [[a, b] for a, b in part]
        table(s, 0.6, 1.5, 12.1, rows, col_w=[3.3, 8.8], size=12, row_h=0.47, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])


glossary_slides("E · Glossary: hospitality and revenue-management terms", DOMAIN, 10, "Appendix E · Glossary")
glossary_slides("E · Glossary: causal ML and evaluation terms", TECH, 11, "Appendix E · Glossary")
for k in range(0, len(ABBR), 16):
    part = ABBR[k:k + 16]
    s = new_slide(f"F · Abbreviations ({k // 16 + 1}/{(len(ABBR) + 15) // 16})", "Appendix F")
    half = 8
    for j in range(2):
        rows = [["Abbrev.", "Meaning"]] + [[a, b] for a, b in part[j * half:(j + 1) * half]]
        table(s, 0.6 + j * 6.15, 1.5, 5.95, rows, col_w=[1.3, 4.6], size=12, row_h=0.52, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])

# ---- TOC fill
sections = []
for sl in SLIDES:
    key = sl["section"]
    if key.startswith("Appendix") and not key.startswith("Appendix E") and key != "Appendix F":
        key = "Appendix"
    if key.startswith("Appendix E"):
        key = "Appendix E · Glossary"
    if key and key not in [k for k, _ in sections]:
        sections.append((key, sl["n"]))
toc = [x for x in sections if x[0] not in ("Navigation",)]
nice = {"Overview": "Overview: executive summary and key terms", "1 · Context & approach": "1 · Context & approach: problem, architecture, documentation",
        "2 · End-to-end flow": "2 · End-to-end flow, stage by stage", "3 · Model comparison": "3 · Model comparison across the flow",
        "4 · Metrics roll-up": "4 · Metrics: overall, flow-level, stage-level", "5 · Scenario story": "5 · Scenario story with Streamlit screenshots",
        "6 · Conclusions": "6 · Conclusions and next steps", "Appendix": "Appendix: A worked examples, B runtime, C config & limits, D gallery",
        "Appendix E · Glossary": "Glossary: hospitality terms, then causal-ML terms", "Appendix F": "Abbreviations"}
s = TOC_BOX["slide"]
last_page = len(prs.slides)
rows = [["Section", "Starts on slide"]] + [[nice.get(n_, n_), str(p)] for n_, p in toc]
table(s, 0.6, 1.55, 12.1, rows, col_w=[10.2, 1.9], size=15, row_h=0.47, aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER])
text(s, 0.6, 6.72, 12.1, 0.3, f"{last_page} slides in total. Every statistic is read from output/metrics/*.json at build time.", 12, GREY, italic=True)

prs.save(OUT)
print("saved", OUT, last_page, "slides")
