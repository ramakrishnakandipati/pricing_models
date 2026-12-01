"""Slide-building helpers (python-pptx) with an automatic text-fit checker."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

W, H = 13.333, 7.5
NAVY, TEAL, AMBER, RED, SLATE, BLUE = "0F2A3D", "1B9E77", "E07B00", "D1495B", "3D5A80", "2A6FDB"
LIGHT, GREY, INK, WHITE, MIST, PURPLE = "F4F7F9", "5F6B78", "1B1B1B", "FFFFFF", "DCE6EC", "7B5EA7"
GOOD, BAD, WARN = "E1F3F0", "FBE3E7", "FFF1DC"
HEAD, BODY = "Cambria", "Calibri"
FOOT = "Two-Stage Demand & Elasticity Pricing System"
MODEL_COL = {"glm": BLUE, "xgboost": AMBER, "lightgbm": TEAL, "pytorch_nn": PURPLE, "xgboost_unconstrained": RED}

FONT_DIR = Path("C:/Windows/Fonts")
_FONTS = {}
FITS: list = []          # (slide_no, label, needed_h, avail_h)
CUR = {"n": 0}


def rgb(h):
    return RGBColor.from_string(h)


def _font(name, bold, size):
    key = (name, bold, size)
    if key not in _FONTS:
        f = {("Calibri", False): "calibri.ttf", ("Calibri", True): "calibrib.ttf",
             ("Cambria", False): "cambria.ttc", ("Cambria", True): "cambriab.ttf"}[(name, bool(bold))]
        _FONTS[key] = ImageFont.truetype(str(FONT_DIR / f), max(1, int(round(size * 10))))
    return _FONTS[key]


def text_width_pt(text, name, bold, size):
    return _font(name, bold, size).getlength(text) / 10.0


def wrap_lines(text, width_pt, name, bold, size):
    lines = 0
    for para in str(text).split("\n"):
        words, cur, n = para.split(" "), "", 1
        for wd in words:
            t = (cur + " " + wd).strip()
            if text_width_pt(t, name, bold, size) <= width_pt or not cur:
                cur = t
            else:
                n += 1
                cur = wd
        lines += n
    return lines


# ------------------------------------------------------------------ deck
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.sections: list = []   # (title, slide_no)

    def blank(self):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        CUR["n"] = len(self.prs.slides)
        return s

    def save(self, path):
        self.prs.save(str(path))


def _norm(paras, bullets):
    if isinstance(paras, str):
        paras = [paras]
    out = []
    for p in paras:
        runs = p if isinstance(p, list) else [p]
        norm = [r if isinstance(r, tuple) else (r, {}) for r in runs]
        popts = norm[0][1] if norm else {}
        out.append((norm, bool(popts.get("bullet", bullets))))
    return out


def _need(items, size, bold, font, avail_w, delta, space_after, line_h):
    need = 0.06 * 72
    for norm, is_b in items:
        psize = max(o.get("size", size) for _, o in norm) + delta
        text_all = "".join(t for t, _ in norm)
        any_bold = any(o.get("bold", bold) for _, o in norm)
        fname = norm[0][1].get("font", font) if norm else font
        wpt = avail_w - (0.2 * 72 if is_b else 0)
        nl = wrap_lines(text_all, wpt, fname if fname in ("Calibri", "Cambria") else "Calibri", any_bold, psize)
        need += nl * psize * line_h + space_after + delta * 0.3
    return need


def tb(slide, x, y, w, h, paras, size=12, bold=False, color=INK, align="l", anchor="t", font=BODY,
       fill=None, line=None, inset=0.05, label="", space_after=2, bullets=False, shape=None, line_h=1.2, grow=None):
    """paras: str | list of (str | (str, opts) | [runs]); opts = dict(bold,color,size,font,bullet,italic).
    Body text boxes auto-grow their font (up to +3.5 pt) to fill the box when `grow` is None/True."""
    if shape is None:
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    else:
        box = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        box.shadow.inherit = False
    if fill:
        box.fill.solid()
        box.fill.fore_color.rgb = rgb(fill)
    elif shape is not None:
        box.fill.background()
    if line:
        box.line.color.rgb = rgb(line)
        box.line.width = Pt(0.75)
    elif shape is not None:
        box.line.fill.background()
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(inset)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    items = _norm(paras, bullets)
    avail_w = (w - 2 * inset) * 72
    excluded = label.startswith(("TITLE", "SUB", "kpi", "cover", "footer", "pageno", "arrow", "cap ", "stage big", "stage small", "tk h"))
    auto = (grow is None and h >= 1.0 and w >= 2.5 and not excluded) or bool(grow)
    delta = 0.0
    if auto:
        d = 3.5
        while d > 0 and _need(items, size, bold, font, avail_w, d, space_after, line_h) / 72.0 > h - 0.08:
            d -= 0.5
        delta = max(d, 0.0)
    for k, (norm, is_b) in enumerate(items):
        para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        para.space_after = Pt(space_after + delta * 0.3)
        if is_b:
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.2))))
            pPr.set("indent", str(-int(Inches(0.2))))
            bu = etree.SubElement(pPr, qn("a:buChar"))
            bu.set("char", "•")
        for txt, o in norm:
            run = para.add_run()
            run.text = txt
            f = run.font
            f.size = Pt(o.get("size", size) + delta)
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.name = o.get("font", font)
            f.color.rgb = rgb(o.get("color", color))
    need = _need(items, size, bold, font, avail_w, delta, space_after, line_h)
    FITS.append((CUR["n"], label or "text", need / 72.0, h))
    return box


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(0.75)
    else:
        s.line.fill.background()
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def new_slide(deck, title, subtitle=None, notes=None, dark=False):
    s = deck.blank()
    if dark:
        rect(s, 0, 0, W, H, NAVY)
    else:
        tb(s, 0.5, 0.28, 12.3, 0.62, title, size=26, bold=True, color=NAVY, font=HEAD, label="TITLE " + title[:30], anchor="m")
        if subtitle:
            tb(s, 0.5, 0.88, 12.3, 0.4, subtitle, size=13, color=GREY, label="SUB " + title[:20])
        rect(s, 0.5, 1.3, 1.2, 0.05, TEAL)
        tb(s, 0.5, 7.08, 9, 0.3, FOOT, size=9, color=GREY, label="footer")
        tb(s, 11.8, 7.08, 1.03, 0.3, str(CUR["n"]), size=9, color=GREY, align="r", label="pageno")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def kpi(slide, x, y, w, h, value, label, sub="", color=TEAL, vsize=26, lsize=11):
    rect(slide, x, y, w, h, LIGHT)
    rect(slide, x, y, 0.07, h, color)
    tb(slide, x + 0.15, y + 0.06, w - 0.2, h * 0.48, value, size=vsize, bold=True, color=color, font=HEAD, anchor="m", label="kpi " + label)
    tb(slide, x + 0.15, y + h * 0.5, w - 0.2, h * 0.46, label, size=lsize, bold=True, color=INK, label="kpil " + label)
    if sub:
        tb(slide, x + 0.15, y + h * 0.73, w - 0.2, h * 0.25, sub, size=9.5, color=GREY, label="kpis " + label)


def pic_fit(slide, path, x, y, w, h, border=True):
    im = Image.open(path)
    ar = im.width / im.height
    if w / h > ar:
        ph, pw = h, h * ar
    else:
        pw, ph = w, w / ar
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if border:
        pic.line.color.rgb = rgb(MIST)
        pic.line.width = Pt(0.75)
    return pic, (px, py, pw, ph)


def table(slide, x, y, w, header, rows, col_w, size=11, hdr_fill=NAVY, max_h=None, fills=None, bolds=None,
          align=None, row_min=0.28, hdr_size=None, label="table", zebra=True, grow=True):
    """rows: list of lists of str. fills: dict {(r,c): hex}. col_w: list of inches (scaled to w)."""
    nr, nc = len(rows) + 1, len(header)
    tot = sum(col_w)
    cw = [c * w / tot for c in col_w]

    def total_for(delta):
        t = 0.0
        for r in range(nr):
            vals = header if r == 0 else rows[r - 1]
            rn = row_min + delta * 0.02
            for c in range(nc):
                bold = r == 0 or bool(bolds and bolds.get((r - 1, c)))
                fs = (hdr_size or size) + delta if r == 0 else size + delta
                nl = wrap_lines(str(vals[c]), (cw[c] - 0.12) * 72, BODY, bold, fs)
                rn = max(rn, (nl * fs * 1.2 + 4) / 72.0 + 0.02)
            t += rn
        return t

    delta = 0.0
    if max_h and grow:
        d = 4.0
        while d > 0 and total_for(d) > max_h - 0.05:
            d -= 0.5
        delta = max(d, 0.0)
    size, hdr_size = size + delta, (hdr_size or size) + delta
    row_min = row_min + delta * 0.02
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_min * nr))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for a in ("bandRow", "firstRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # "No Style, No Grid"
    for i, c in enumerate(cw):
        tbl.columns[i].width = Inches(c)
    total_h = 0.0
    for r in range(nr):
        vals = header if r == 0 else rows[r - 1]
        row_need = row_min
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            txt = str(vals[c])
            fs = hdr_size if r == 0 else size
            bold = r == 0 or bool(bolds and bolds.get((r - 1, c)))
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = txt
            run.font.size = Pt(fs)
            run.font.bold = bold
            run.font.name = BODY
            run.font.color.rgb = rgb(WHITE if r == 0 else INK)
            a = (align[c] if align else "l")
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[a]
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(hdr_fill)
            elif fills and (r - 1, c) in fills:
                cell.fill.fore_color.rgb = rgb(fills[(r - 1, c)])
            else:
                cell.fill.fore_color.rgb = rgb(LIGHT if (zebra and r % 2 == 0) else WHITE)
            nl = wrap_lines(txt, (cw[c] - 0.12) * 72, BODY, bold, fs)
            row_need = max(row_need, (nl * fs * 1.2 + 4) / 72.0 + 0.02)
        tbl.rows[r].height = Inches(row_need)
        total_h += row_need
    FITS.append((CUR["n"], label, total_h, max_h if max_h else total_h))
    return shape, total_h


def style_chart(chart, title=None, legend=True, size=10):
    chart.font.size = Pt(size)
    chart.font.name = BODY
    chart.has_title = bool(title)
    if title:
        chart.chart_title.text_frame.text = title
        r = chart.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(size + 2)
        r.font.bold = True
        r.font.name = BODY
        r.font.color.rgb = rgb(NAVY)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)


def bar_chart(slide, x, y, w, h, cats, series, title=None, fmt="0.00", colors=None, point_colors=None,
              horizontal=False, legend=None, vmin=None, vmax=None, size=10, labels=True, gap=60):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series.items():
        cd.add_series(name, [None if v is None else float(v) for v in vals])
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, title, legend if legend is not None else len(series) > 1, size)
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = -10 if len(series) > 1 else 0
    plot.vary_by_categories = False
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = fmt
        dl.number_format_is_linked = False
        dl.font.size = Pt(size)
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(MIST)
    va.tick_labels.font.size = Pt(size - 1)
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    va.format.line.fill.background()
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ch.category_axis.tick_labels.font.size = Pt(size - 1)
    ch.category_axis.format.line.color.rgb = rgb(MIST)
    for k, s in enumerate(plot.series):
        col = (colors or [BLUE, AMBER, TEAL, PURPLE, RED])[k % 5]
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(col)
        s.invert_if_negative = False
        if point_colors and len(series) == 1:
            for i, pc in enumerate(point_colors):
                pt = s.points[i]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = rgb(pc)
    return ch


def report_fit(limit=0.0):
    bad = [(n, lab, need, avail) for n, lab, need, avail in FITS if need > avail + limit]
    return bad
