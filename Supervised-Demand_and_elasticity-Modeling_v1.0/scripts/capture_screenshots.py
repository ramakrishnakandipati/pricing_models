"""Capture full-page screenshots of every Streamlit tab into outputs/screenshots/.

Starts the Flask API and Streamlit on free ports, drives headless Chrome (Playwright) and saves PNGs.
Requires:  pip install playwright   (uses the system Chrome/Edge; or run `playwright install chromium`)

Usage: python scripts/capture_screenshots.py
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "screenshots"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=1).status_code == 200:
                return True
        except requests.RequestException:
            time.sleep(1)
    return False


def settle(page, extra=2500):
    page.wait_for_timeout(800)
    for _ in range(120):  # wait until Streamlit is no longer running
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(extra)  # plotly render


def shoot(page, name, width=1700):
    page.set_viewport_size({"width": width, "height": 900})
    page.wait_for_timeout(1200)
    h = page.evaluate("""() => {
        const els = [document.querySelector('[data-testid="stMain"]'), document.querySelector('section.main'),
                     document.querySelector('[data-testid="stAppViewContainer"]')].filter(Boolean);
        return Math.max(...els.map(e => e.scrollHeight), document.body.scrollHeight);
    }""")
    page.set_viewport_size({"width": width, "height": int(min(max(h + 40, 900), 12000))})
    page.wait_for_timeout(1500)
    path = OUT / name
    page.screenshot(path=str(path))
    print("saved", path.relative_to(ROOT))


def flow_layout(page):
    """Page-y positions of each stage header / overall section, used to crop story slides."""
    return page.evaluate("""() => {
        const top = e => Math.round(e.getBoundingClientRect().top + window.scrollY);
        const h3 = [...document.querySelectorAll('h3')].find(e => e.innerText.includes('Overall metrics'));
        const pipe = document.querySelector('.pipe');
        const bm = [...document.querySelectorAll('h5')].find(e => e.innerText.includes('benchmark'));
        return {stage_tops: [...document.querySelectorAll('.stg')].map(top), overall_top: h3 ? top(h3) : null,
                pipe_top: pipe ? top(pipe) : null, pipe_bottom: pipe ? Math.round(pipe.getBoundingClientRect().bottom + window.scrollY) : null,
                benchmark_top: bm ? top(bm) : null};
    }""")


def main():
    import json
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    api_port, ui_port = free_port(), free_port()
    env = {**os.environ, "PRICING_API_PORT": str(api_port), "PRICING_API_URL": f"http://127.0.0.1:{api_port}",
           "PYTHONIOENCODING": "utf-8"}
    api = subprocess.Popen([sys.executable, str(ROOT / "api" / "app.py")], env=env, cwd=str(ROOT),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "streamlit_app.py"),
                           "--server.headless", "true", "--server.port", str(ui_port),
                           "--browser.gatherUsageStats", "false"], env=env, cwd=str(ROOT),
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert wait_http(f"http://127.0.0.1:{api_port}/api/v1/health"), "API did not start"
        assert wait_http(f"http://127.0.0.1:{ui_port}/_stcore/health"), "Streamlit did not start"
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(channel="chrome", headless=True)
            except Exception:
                browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1700, "height": 1000}, device_scale_factor=1)
            page.goto(f"http://127.0.0.1:{ui_port}", wait_until="networkidle")
            page.wait_for_selector("text=Hospitality Dynamic Pricing Workbench", timeout=60000)
            settle(page, 4000)
            names = ["01_live_dynamic_pricer", "02_multi_room_capacity", "03_elasticity_explorer",
                     "04_model_benchmark_audit", "05_api_playground_telemetry", "06_end_to_end_flow"]
            layout = {}
            tabs = page.get_by_role("tab")
            for k, nm in enumerate(names):
                tabs.nth(k).click()
                settle(page, 3000)
                if k == 1:  # run the capacity sweep so the shadow-pricing chart is visible
                    page.get_by_role("button", name="Run capacity sweep (takes a few seconds)").click()
                    settle(page, 6000)
                if k == 4:
                    page.get_by_role("button", name="Send request").click()
                    settle(page, 2000)
                if k == 5:
                    settle(page, 8000)  # first load runs all flows
                    shoot(page, "06a_flow_single_quote.png")
                    layout["06a"] = flow_layout(page)
                    for lab, fn in (("B | Capacity-constrained portfolio", "06b_flow_capacity_portfolio.png"),
                                    ("C | Monotonicity guard: constrained vs unconstrained", "06c_flow_monotonicity_guard.png")):
                        page.get_by_text(lab, exact=True).click()
                        settle(page, 3500)
                        shoot(page, fn)
                        layout[fn[:3]] = flow_layout(page)
                    (OUT / "flow_layout.json").write_text(json.dumps(layout, indent=1))
                    continue
                shoot(page, nm + ".png")
            browser.close()
    finally:
        for pr in (ui, api):
            pr.terminate()
            try:
                pr.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pr.kill()


if __name__ == "__main__":
    main()
