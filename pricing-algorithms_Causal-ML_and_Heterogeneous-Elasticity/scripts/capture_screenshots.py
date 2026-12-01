"""Headless Playwright capture of every Streamlit tab and the Flask API responses (1440x900 PNGs).

    python scripts/capture_screenshots.py            # servers must already be running
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import requests  # noqa: E402
from playwright.sync_api import Page, sync_playwright  # noqa: E402

from _servers import API_URL, UI_URL  # noqa: E402

SHOTS = ROOT / "output" / "screenshots"
VIEWPORT = {"width": 1440, "height": 900}
TAB_PREFIXES = ["1", "2", "3", "4", "5", "6"]
TAB_SLUGS = ["end_to_end_flow", "data_endogeneity", "benchmarks_refutation", "elasticity_explorer", "pricing_simulator", "api_playground"]
# (slug, heading text, extra scroll offset in px) - aligned to section headings so every shot starts at a clean boundary
FLOW_SHOTS = [("overview_overall_metrics", None, 0), ("stage1_2_data_diagnostics", "Stage 1-2", 0), ("flow1_examples_curves", "Flow 1", 0),
              ("flow1_model_tables", "Flow 1", 640), ("stage4_validation", "Stage 4", 0), ("flow2_scenarios", "Flow 2", 0),
              ("flow2_ratecards", "Flow 2", 660), ("flow3_promo_decisions", "Flow 3", 0), ("flow4_serving", "Flow 4", 0)]


def settle(page: Page, extra: float = 2.5) -> None:
    page.wait_for_timeout(500)
    try:
        page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000)
    except Exception:
        pass
    page.wait_for_timeout(int(extra * 1000))


def scroll_main(page: Page, y: int) -> None:
    page.evaluate("(y) => { const m = document.querySelector('[data-testid=\"stMain\"]') || "
                  "document.querySelector('section.main'); if (m) m.scrollTo(0, y); }", y)
    page.wait_for_timeout(1200)


def scroll_to_heading(page: Page, text: str | None, offset: int) -> None:
    for _ in range(2):  # second pass corrects for layout shifts from charts that finished rendering
        _scroll_once(page, text, offset)
        page.wait_for_timeout(1100)


def _scroll_once(page: Page, text: str | None, offset: int) -> None:
    page.evaluate("""([t, off]) => {
        const m = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
        if (!m) return;
        if (!t) { m.scrollTo(0, off); return; }
        const h = [...m.querySelectorAll('h3')].find(e => e.innerText.trim().startsWith(t));
        if (h) m.scrollTo(0, m.scrollTop + h.getBoundingClientRect().top - m.getBoundingClientRect().top - 90 + off);
    }""", [text, offset])


def shot(page: Page, name: str) -> Path:
    p = SHOTS / name
    page.screenshot(path=str(p), full_page=False)
    print(f"  saved {p.relative_to(ROOT)}")
    return p


def click_tab(page: Page, idx: int) -> None:
    page.get_by_role("tab", name=re.compile(rf"^{TAB_PREFIXES[idx]} -")).click()
    settle(page)


def capture_streamlit(page: Page) -> list[Path]:
    out: list[Path] = []
    page.goto(UI_URL, wait_until="domcontentloaded")
    page.wait_for_selector("[role=tab]", timeout=120000)
    settle(page, 4)
    for i, slug in enumerate(TAB_SLUGS):
        click_tab(page, i)
        if i == 4:  # interactive optimiser: nudge competitor-ADR slider, set OTA commission, then run
            for label, key, n in (("Competitor ADR shift", "ArrowRight", 8), ("OTA commission", "ArrowRight", 6)):
                sl = page.get_by_role("slider", name=re.compile(re.escape(label))).first
                sl.focus()
                for _ in range(n):
                    page.keyboard.press(key)
                page.wait_for_timeout(400)
            page.get_by_role("button", name="Run constrained optimiser").click()
            settle(page, 4)
        if i == 5:  # live API calls from inside the UI
            page.get_by_role("button", name="Send request").click()
            settle(page, 2)
        if i == 0:  # long end-to-end page: one shot per section heading
            for k, (name, heading, off) in enumerate(FLOW_SHOTS, 1):
                scroll_to_heading(page, heading, off)
                out.append(shot(page, f"streamlit_1_{slug}_{k:02d}_{name}.png"))
            continue
        scroll_main(page, 0)
        out.append(shot(page, f"streamlit_{i + 1}_{slug}_top.png"))
        scroll_main(page, 820)
        out.append(shot(page, f"streamlit_{i + 1}_{slug}_scroll.png"))
        if i == 5:  # second request type: optimiser
            scroll_main(page, 0)
            page.locator("[data-testid=stSelectbox]").filter(has_text="Endpoint").click()
            page.get_by_role("option", name="POST /api/v1/pricing/optimize").click()
            settle(page, 1.5)
            page.get_by_role("button", name="Send request").click()
            settle(page, 3)
            out.append(shot(page, "streamlit_6_api_playground_optimize.png"))
    return out


def api_card(method: str, path: str, status: int, ms: str, req: object, resp: object) -> str:
    def block(o: object, limit: int = 2600) -> str:
        s = json.dumps(o, indent=2) if not isinstance(o, str) else o
        if len(s) > limit:
            s = s[:limit] + "\n  ... (truncated)"
        return html.escape(s)

    ok = "#2a9d8f" if status < 300 else "#d1495b"
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
body{{font-family:Inter,Segoe UI,system-ui,sans-serif;background:#f5f6f8;margin:0;padding:24px;color:#1b1b1b}}
.h{{display:flex;gap:12px;align-items:center;margin-bottom:14px}}
.m{{background:#3d5a80;color:#fff;border-radius:6px;padding:4px 10px;font-weight:700}}
.s{{background:{ok};color:#fff;border-radius:6px;padding:4px 10px;font-weight:700}}
.p{{font-family:Consolas,monospace;font-size:18px;font-weight:600}} .t{{margin-left:auto;color:#555}}
.c{{display:grid;grid-template-columns:{'1fr 1.6fr' if req else '1fr'};gap:16px}}
pre{{background:#101820;color:#d7e3ee;border-radius:8px;padding:14px;font-size:12.5px;line-height:1.35;margin:0;overflow:hidden;max-height:700px}}
h4{{margin:0 0 6px;color:#555;font-weight:600}}
</style></head><body><div class="h"><span class="m">{method}</span><span class="p">{html.escape(path)}</span>
<span class="s">{status}</span><span class="t">server latency {html.escape(ms)} ms</span></div>
<div class="c">{f'<div><h4>Request body</h4><pre>{block(req)}</pre></div>' if req else ''}
<div><h4>Response</h4><pre>{block(resp)}</pre></div></div></body></html>"""


API_CALLS = [
    ("health", "GET", "/health", None),
    ("metrics", "GET", "/api/v1/models/metrics", None),
    ("elasticity_predict", "POST", "/api/v1/elasticity/predict", {
        "model": "OrthoIV", "n_grid": 7,
        "sessions": [{"room_tier": "Deluxe", "channel": "OTA", "lead_time_days": 45, "is_business": 0, "loyalty_tier": 1,
                      "competitor_adr": 230, "occupancy_on_books": 0.72}]}),
    ("pricing_optimize", "POST", "/api/v1/pricing/optimize", {
        "model": "OrthoIV", "remaining_inventory": {"Standard": 70, "Deluxe": 45, "Executive Suite": 18, "Presidential": 3},
        "competitor_rates": {"Standard": 175, "Deluxe": 240, "Executive Suite": 370, "Presidential": 840},
        "channel_commission": {"OTA": 0.16}, "occupancy_on_books": 0.75}),
    ("promo_cate", "POST", "/api/v1/promo/cate", {
        "discount_pct": 10, "sessions": [{"room_tier": "Standard", "channel": "OTA", "lead_time_days": 60, "is_business": 0,
                                          "loyalty_tier": 0, "occupancy_on_books": 0.45}]}),
    ("validation_error", "POST", "/api/v1/elasticity/predict", {"sessions": [{"room_tier": "Penthouse", "channel": "OTA",
                                                                              "lead_time_days": -3, "is_business": 5}]}),
]


def capture_api(browser) -> list[Path]:
    out: list[Path] = []
    ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=1)
    page = ctx.new_page()
    for slug, method, path, body in API_CALLS:
        t0 = time.perf_counter()
        r = requests.request(method, API_URL + path, json=body, timeout=180)
        ms = r.headers.get("X-Latency-ms", f"{(time.perf_counter() - t0) * 1000:.0f}")
        page.set_content(api_card(method, path, r.status_code, ms, body, r.json()))
        out.append(shot(page, f"api_{slug}.png"))
    page.goto(API_URL + "/apidocs/", wait_until="networkidle")
    page.wait_for_timeout(1500)
    out.append(shot(page, "api_swagger_ui.png"))
    ctx.close()
    return out


def main() -> list[Path]:
    SHOTS.mkdir(parents=True, exist_ok=True)
    for old in SHOTS.glob("*.png"):
        old.unlink()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=1)
        page = ctx.new_page()
        print("Capturing Streamlit tabs ...")
        shots = capture_streamlit(page)
        ctx.close()
        print("Capturing Flask API responses ...")
        shots += capture_api(browser)
        browser.close()
    return shots


if __name__ == "__main__":
    main()
