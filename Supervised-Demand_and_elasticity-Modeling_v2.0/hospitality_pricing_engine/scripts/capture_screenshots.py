"""Capture the Streamlit tabs and flow views into outputs/screenshots/.

Needs `pip install playwright` and `playwright install chromium`, and the app running:
    streamlit run frontend/streamlit_app.py
    python scripts/capture_screenshots.py [--url http://localhost:8501]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "outputs" / "screenshots"
WIDTH = 1500
TABS = ["01_pipeline_stage1", "02_elasticity_audit", "03_price_studio", "04_portfolio", "05_scorecard"]
FLOWS = [("06a_flow_single_quote", "Single-quote pricing"), ("06b_flow_portfolio", "Portfolio with shared inventory"),
         ("06c_flow_guardrails_parity", "Guardrail conflicts and rate parity"), ("06d_flow_overall_metrics", "Overall metrics")]


def settle(page) -> None:
    page.wait_for_timeout(1500)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120_000)
    page.wait_for_timeout(2500)


def shoot(page, name: str) -> None:
    # Streamlit scrolls an inner container, so grow the window to the content height before capturing.
    page.set_viewport_size({"width": WIDTH, "height": 900})
    page.wait_for_timeout(500)
    height = page.evaluate("() => document.querySelector('[data-testid=\"stMainBlockContainer\"]').scrollHeight")
    page.set_viewport_size({"width": WIDTH, "height": int(height) + 80})
    page.wait_for_timeout(2500)
    page.screenshot(path=str(OUT / f"{name}.png"))
    print(name, int(height))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    url = parser.parse_args().url
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": 900})
        page.goto(url)
        page.wait_for_selector("[role=tab]", timeout=120_000)
        settle(page)
        tabs = page.get_by_role("tab")
        for i, name in enumerate(TABS):
            tabs.nth(i).click()
            settle(page)
            shoot(page, name)
        tabs.nth(len(TABS)).click()
        settle(page)
        for name, label in FLOWS:
            page.get_by_role("radiogroup").last.get_by_text(label, exact=True).click()
            settle(page)
            shoot(page, name)
        errors = page.locator("[data-testid=stException]").count()
        browser.close()
    if errors:
        raise SystemExit(f"{errors} exception(s) shown in the app")


if __name__ == "__main__":
    main()
