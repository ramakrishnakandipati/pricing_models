"""Rough layout preview of the generated PPTX (no PowerPoint needed): draws shapes, text, pictures, tables, charts."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
PX = 110  # pixels per inch
FD = Path("C:/Windows/Fonts")


def font(name, bold, pt):
    f = {("Calibri", 0): "calibri.ttf", ("Calibri", 1): "calibrib.ttf", ("Cambria", 0): "cambria.ttc", ("Cambria", 1): "cambriab.ttf", ("Consolas", 0): "consola.ttf", ("Consolas", 1): "consolab.ttf"}.get((name if name in ("Calibri", "Cambria", "Consolas") else "Calibri", int(bool(bold))), "calibri.ttf")
    return ImageFont.truetype(str(FD / f), max(6, int(pt * PX / 72)))


def hexrgb(c):
    try:
        return "#" + str(c)
    except Exception:
        return None


def draw_text(d, tf, x, y, w, h):
    cy = y + 3
    for p in tf.paragraphs:
        runs = [(r.text, r.font) for r in p.runs]
        if not runs:
            continue
        txt = "".join(t for t, _ in runs)
        f0 = runs[0][1]
        size = max((f.size.pt if f.size else 12) for _, f in runs)
        bold = any(f.bold for _, f in runs)
        fn = font(f0.name or "Calibri", bold, size)
        color = "#1B1B1B"
        try:
            color = "#" + str(f0.color.rgb)
        except Exception:
            pass
        pPr = p._p.pPr
        indent = 0.2 * PX if (pPr is not None and pPr.get("marL")) else 0
        maxw = w - 6 - indent
        words, lines, cur = txt.split(" "), [], ""
        for wd in words:
            t = (cur + " " + wd).strip()
            if fn.getlength(t) <= maxw or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = wd
        lines.append(cur)
        al = p.alignment
        for i, ln in enumerate(lines):
            lx = x + 3 + indent
            if al is not None and int(al) == 2:
                lx = x + (w - fn.getlength(ln)) / 2
            elif al is not None and int(al) == 3:
                lx = x + w - 3 - fn.getlength(ln)
            if i == 0 and indent:
                d.text((x + 3, cy), "•", font=fn, fill=color)
            d.text((lx, cy), ln, font=fn, fill=color)
            cy += int(size * 1.2 * PX / 72)
        cy += 2
    return cy


def render(prs, idx, out):
    sl = prs.slides[idx]
    im = Image.new("RGB", (int(13.333 * PX), int(7.5 * PX)), "white")
    d = ImageDraw.Draw(im)
    for sh in sl.shapes:
        x, y, w, h = [int(Emu(v).inches * PX) for v in (sh.left, sh.top, sh.width, sh.height)]
        if sh.shape_type == 13:  # picture
            p = sh.image.blob
            import io
            pim = Image.open(io.BytesIO(p)).convert("RGB").resize((max(w, 1), max(h, 1)))
            im.paste(pim, (x, y))
            continue
        if sh.has_chart:
            d.rectangle([x, y, x + w, y + h], outline="#9AA5B1", fill="#F7F9FB")
            ch = sh.chart
            t = ch.chart_title.text_frame.text if ch.has_title else "chart"
            d.text((x + 6, y + 4), "[chart] " + t, font=font("Calibri", 1, 10), fill="#0F2A3D")
            try:
                n = len(list(ch.plots[0].categories))
                vals = list(ch.plots[0].series[0].values)
                mx = max(v for v in vals if v is not None)
                mn = min(0, min(v for v in vals if v is not None))
                bw = w / (n + 1)
                for i, v in enumerate(vals):
                    if v is None:
                        continue
                    bh = (v - mn) / ((mx - mn) or 1) * (h - 60)
                    d.rectangle([x + bw * (i + .3), y + h - 30 - bh, x + bw * (i + .8), y + h - 30], fill="#2A6FDB")
            except Exception:
                pass
            continue
        if sh.has_table:
            tbl = sh.table
            cy = y
            for r in tbl.rows:
                rh = int(Emu(r.height).inches * PX)
                cx = x
                for ci, c in enumerate(r.cells):
                    cw = int(Emu(tbl.columns[ci].width).inches * PX)
                    try:
                        fill = "#" + str(c.fill.fore_color.rgb)
                    except Exception:
                        fill = "#FFFFFF"
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=fill, outline="#DCE6EC")
                    draw_text(d, c.text_frame, cx, cy, cw, rh)
                    cx += cw
                cy += rh
            d.rectangle([x, y, x + w, cy], outline="#FF00FF")  # real table extent
            continue
        fill = None
        try:
            if sh.fill.type == 1:
                fill = "#" + str(sh.fill.fore_color.rgb)
        except Exception:
            pass
        if fill:
            d.rectangle([x, y, x + w, y + h], fill=fill)
        if sh.has_text_frame and sh.text_frame.text.strip():
            end = draw_text(d, sh.text_frame, x, y, w, h)
            if end > y + h + 4:
                d.rectangle([x, y, x + w, y + h], outline="#FF0000")  # overflow
    im.save(out)


if __name__ == "__main__":
    prs = Presentation(str(HERE / "Two_Stage_Pricing_System.pptx"))
    idxs = [int(a) for a in sys.argv[1:]] or [0]
    tiles = []
    for i in idxs:
        o = HERE / "assets" / f"_prev_{i}.png"
        render(prs, i - 1, o)
        tiles.append(Image.open(o))
    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (tw * cols, th * rows), "#888")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * tw, (k // cols) * th))
    sheet.save(HERE / "assets" / "_sheet.png")
    print(sheet.size)
