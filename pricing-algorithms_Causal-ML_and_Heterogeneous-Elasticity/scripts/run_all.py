"""Master pipeline: Data -> Train -> Evaluate -> Charts -> Servers -> Screenshots -> README -> Verify -> Shutdown.

    python scripts/run_all.py [--quick] [--skip-train] [--skip-refutation] [--skip-screenshots]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _servers import running_servers  # noqa: E402
from src.utils.logger import get_logger, log_event  # noqa: E402

log = get_logger("run_all", "run_all.jsonl")


def step(n: int, total: int, title: str) -> float:
    log_event(log, f"[{n}/{total}] {title}", step=n, title=title)
    return time.perf_counter()


def done(t0: float, title: str) -> None:
    log_event(log, f"    done: {title} ({time.perf_counter() - t0:.1f}s)", seconds=round(time.perf_counter() - t0, 1))


def run_py(*args: str) -> None:
    r = subprocess.run([sys.executable, *args], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(args)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="20k-session smoke run")
    ap.add_argument("--skip-train", action="store_true", help="reuse existing output/models and output/metrics")
    ap.add_argument("--skip-refutation", action="store_true")
    ap.add_argument("--skip-screenshots", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    total = 6
    t_all = time.perf_counter()

    if not a.skip_train:
        t = step(1, total, "Generate data, train + evaluate all models, refute, optimise, plot")
        cmd = ["-m", "src.pipeline.train_evaluate"] + (["--quick"] if a.quick else []) + (["--skip-refutation"] if a.skip_refutation else [])
        run_py(*cmd)
        done(t, "training pipeline")
    else:
        log_event(log, "[1/6] skipped training (using existing artifacts)")

    if not a.skip_screenshots:
        t = step(2, total, "Launch Flask API + Streamlit UI in background subprocesses")
        with running_servers() as urls:
            done(t, f"servers up: {urls}")
            t = step(3, total, "Capture Streamlit tabs + Flask API screenshots (Playwright, 1440x900)")
            run_py("scripts/capture_screenshots.py")
            done(t, "screenshots")
            t = step(4, total, "Update README.md")
            run_py("scripts/update_readme.py")
            done(t, "README")
            if not a.no_verify:
                t = step(5, total, "End-to-end verification")
                run_py("scripts/verify_e2e.py", "--no-capture")
                done(t, "verification")
        log_event(log, "[6/6] background servers terminated")
    else:
        run_py("scripts/update_readme.py")
    log_event(log, f"ALL DONE in {time.perf_counter() - t_all:.0f}s")


if __name__ == "__main__":
    main()
