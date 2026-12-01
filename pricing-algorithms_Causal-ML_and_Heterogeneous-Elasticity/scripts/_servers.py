"""Background Flask + Streamlit process management shared by run_all.py and verify_e2e.py."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.gpu_utils import load_config  # noqa: E402

CFG = load_config()
API_URL = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
UI_URL = f"http://127.0.0.1:{CFG['ui']['port']}"
LOGS = ROOT / "output" / "logs"


def _kill_tree(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        p.terminate()
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()


def _wait(url: str, timeout: float, ok=lambda r: r.status_code == 200) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if ok(requests.get(url, timeout=3)):
                return True
        except requests.RequestException:
            pass
        time.sleep(1.0)
    return False


def _alive(url: str) -> bool:
    try:
        return requests.get(url, timeout=2).status_code == 200
    except requests.RequestException:
        return False


@contextlib.contextmanager
def running_servers(timeout: float = 120.0) -> Iterator[dict[str, str]]:
    """Start Flask API and Streamlit UI in the background (unless already up); always terminate what we started."""
    LOGS.mkdir(parents=True, exist_ok=True)
    started: list[subprocess.Popen] = []
    handles = []
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(ROOT)}
    try:
        if not _alive(f"{API_URL}/health"):
            fh = open(LOGS / "flask_server.log", "w", encoding="utf-8")
            handles.append(fh)
            started.append(subprocess.Popen([sys.executable, str(ROOT / "api" / "app.py")], cwd=ROOT, stdout=fh,
                                            stderr=subprocess.STDOUT, env=env, creationflags=flags))
        if not _alive(f"{UI_URL}/_stcore/health"):
            fh = open(LOGS / "streamlit_server.log", "w", encoding="utf-8")
            handles.append(fh)
            started.append(subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "streamlit_app.py"), "--server.port",
                 str(CFG["ui"]["port"]), "--server.headless", "true", "--browser.gatherUsageStats", "false",
                 "--server.address", "127.0.0.1"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env,
                creationflags=flags))
        if not _wait(f"{API_URL}/health", timeout):
            raise RuntimeError(f"Flask API did not become healthy; see {LOGS / 'flask_server.log'}")
        if not _wait(f"{UI_URL}/_stcore/health", timeout):
            raise RuntimeError(f"Streamlit did not become healthy; see {LOGS / 'streamlit_server.log'}")
        yield {"api": API_URL, "ui": UI_URL}
    finally:
        for p in started:
            _kill_tree(p)
        for fh in handles:
            fh.close()
