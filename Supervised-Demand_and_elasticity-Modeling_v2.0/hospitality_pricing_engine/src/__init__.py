"""Hospitality two-stage pricing engine. Holds the shared config loader."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def _deep_update(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, quick: bool = False) -> dict:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if quick:
        _deep_update(cfg, copy.deepcopy(cfg.get("quick", {})))
    return cfg


def output_dir(cfg: dict) -> Path:
    raw = os.environ.get("PRICING_OUTPUT_DIR") or cfg["paths"]["output_dir"]
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    for sub in ("models", "plots", "evaluations", "logs"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path
