"""End-to-end verification: boots Flask + Streamlit in subprocesses, drives them with Playwright, saves screenshots.

    python verification/verify_e2e.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "outputs" / "screenshots"
API_PORT = int(os.environ.get("PRICING_API_PORT", "5055"))
UI_PORT = int(os.environ.get("PRICING_UI_PORT", "8505"))
API = f"http://127.0.0.1:{API_PORT}"
UI = f"http://127.0.0.1:{UI_PORT}"
TABS = ["1 · Live Session Pricing", "2 · Bayesian Optimization", "3 · Bandit Policy & Regret",
        "4 · Segment Elasticity & Arms", "5 · API Playground & Architecture", "6 · End-to-End Flow"]
SLUGS = ["tab1_live_session_pricing", "tab2_bayesian_optimization", "tab3_bandit_regret", "tab4_segment_arms", "tab5_api_playground", "tab6_end_to_end_flow"]


def wait_for(url: str, timeout: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code < 500:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"{url} not ready after {timeout}s")


def kill_tree(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        p.terminate()


def settle(page, extra_ms: int = 1500) -> None:
    """Wait until Streamlit finishes its script run."""
    page.wait_for_timeout(500)
    try:
        page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=180_000)
    except Exception:
        pass
    page.wait_for_timeout(extra_ms)


def trim_blank_bottom(path: Path, pad: int = 40) -> None:
    """Crop the empty tail of a tall screenshot (the viewport is sized from scrollHeight, which includes padding)."""
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("RGB")
    a = np.asarray(im)[:, 320:, :]                       # ignore the sidebar
    rows = np.where((a < 245).any(axis=(1, 2)))[0]
    if len(rows):
        im.crop((0, 0, im.width, min(im.height, int(rows[-1]) + pad))).save(path)


FLOW_SECTIONS = [("Overall metrics", "overall"), ("Stage 1-2", "stage1_2"), ("Flow A", "flowA"), ("Flow B", "flowB"),
                 ("Flow C", "flowC"), ("Flow D", "flowD")]


def save_flow_sections(page, full_png: Path) -> None:
    """Slice the tall tab-6 screenshot at its section headings (used by the presentation story slides)."""
    from PIL import Image
    im = Image.open(full_png)
    ys = []
    for name, _ in FLOW_SECTIONS:
        bb = page.locator("h3", has_text=name).first.bounding_box()
        ys.append(int(bb["y"] + page.evaluate("0")) - 8)
    ys.append(im.height)
    out = SHOTS / "tab6_sections"
    out.mkdir(exist_ok=True)
    for (_, slug), y0, y1 in zip(FLOW_SECTIONS, ys, ys[1:]):
        im.crop((300, max(y0, 0), im.width, min(y1, im.height))).save(out / f"{slug}.png")
    # banner + title region
    im.crop((300, 0, im.width, max(ys[0], 200))).save(out / "header.png")


def main() -> None:
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PRICING_API_PORT": str(API_PORT), "PRICING_API_URL": API, "PRICING_PERSIST": "0", "PYTHONUTF8": "1"}
    logs = [open(ROOT / "outputs" / f"{n}.log", "w", encoding="utf-8") for n in ("api", "ui")]
    procs = [
        subprocess.Popen([sys.executable, str(ROOT / "api" / "app.py")], cwd=ROOT, env=env, stdout=logs[0], stderr=subprocess.STDOUT),
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "streamlit_app.py"), "--server.port", str(UI_PORT),
                          "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env, stdout=logs[1],
                         stderr=subprocess.STDOUT)]
    results, errors = {}, []
    try:
        wait_for(f"{API}/api/v1/health")
        wait_for(f"{UI}/_stcore/health")
        print("servers up")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1600, "height": 1500})
            page.on("pageerror", lambda e: errors.append(str(e)))

            # --- Flask API
            page.goto(f"{API}/docs", wait_until="load")
            page.locator(".swagger-ui .opblock").first.wait_for(timeout=30_000)
            page.wait_for_selector("text=Hospitality Online Pricing Engine", timeout=30_000)
            page.screenshot(path=str(SHOTS / "api_docs.png"), full_page=True)
            page.goto(f"{API}/api/v1/health", wait_until="load")
            health = requests.get(f"{API}/api/v1/health").json()
            assert health["status"] == "ok" and "device_name" in health["gpu"], health
            page.screenshot(path=str(SHOTS / "api_health.png"), full_page=True)
            results["health"] = f"{health['status']} on {health['gpu']['device_name']}"
            rec = requests.post(f"{API}/api/v1/price/bandit/recommend", json={"context": {}, "algorithm": "linucb"}).json()
            fb = requests.post(f"{API}/api/v1/price/bandit/feedback", json={"decision_id": rec["decision_id"], "booked": True}).json()
            assert fb["updated"], fb
            results["api_roundtrip"] = f"${rec['price']} {rec['tier_label']} -> reward {fb['reward']:.2f}"

            # --- Streamlit
            page.goto(UI, wait_until="domcontentloaded")
            page.wait_for_selector('[data-testid="stTabs"]', timeout=180_000)
            settle(page, 2500)
            for i, (name, slug) in enumerate(zip(TABS, SLUGS)):
                page.get_by_role("tab", name=name).click()
                settle(page)
                if i == 0:
                    page.get_by_role("button", name="Get price recommendation").click()
                    settle(page)
                    page.get_by_role("button", name="Simulate booking outcome").click()
                    settle(page)
                    assert page.get_by_text("posterior updated online").count() > 0, "outcome banner missing"
                if i == 5:
                    page.get_by_text("Flow D").first.wait_for(timeout=240_000)
                    settle(page, 3000)
                    assert page.get_by_text("Flow A").count() > 0
                    # Streamlit scrolls an inner container, so grow the viewport to capture the whole tab
                    page.set_viewport_size({"width": 1600, "height": 6000})
                    settle(page, 3000)
                    height = page.evaluate("document.querySelector('[data-testid=stMain]').scrollHeight")
                    page.set_viewport_size({"width": 1600, "height": int(height) + 40})
                    settle(page, 2000)
                if i == 4:
                    page.get_by_role("button", name="Send request").click()
                    settle(page)
                page.screenshot(path=str(SHOTS / f"{slug}.png"), full_page=True)
                if i == 5:
                    trim_blank_bottom(SHOTS / f"{slug}.png")
                    save_flow_sections(page, SHOTS / f"{slug}.png")
                results[slug] = "ok"
                print(f"captured {slug}")
            exc = page.locator('[data-testid="stException"]').count()
            assert exc == 0, f"{exc} Streamlit exception block(s) rendered"
            browser.close()
        print("\nVERIFICATION PASSED")
        for k, v in results.items():
            print(f"  {k}: {v}")
        if errors:
            print("page errors:", errors)
    finally:
        for p in procs:
            kill_tree(p)
        for f in logs:
            f.close()


if __name__ == "__main__":
    main()
