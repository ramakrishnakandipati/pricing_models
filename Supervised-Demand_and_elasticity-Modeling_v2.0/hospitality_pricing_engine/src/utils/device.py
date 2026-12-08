"""CUDA detection with CPU fallback, and structured JSON logging."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class DeviceInfo:
    cuda: bool
    torch_device: str
    xgboost_device: str
    gpu_name: str | None
    vram_gb: float | None
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=4)
def _detect(use_gpu: bool, forced_cpu: bool) -> DeviceInfo:
    cpu = ("cpu", "cpu", None, None)
    if forced_cpu:
        return DeviceInfo(False, *cpu, reason="PRICING_FORCE_CPU is set")
    if not use_gpu:
        return DeviceInfo(False, *cpu, reason="compute.use_gpu is false")
    try:
        import torch

        if not torch.cuda.is_available():
            return DeviceInfo(False, *cpu, reason="torch.cuda.is_available() is False")
        props = torch.cuda.get_device_properties(0)
        return DeviceInfo(True, "cuda", "cuda", props.name, round(props.total_memory / 1024**3, 2), "CUDA available")
    except Exception as exc:  # a broken driver must not stop the pipeline
        return DeviceInfo(False, *cpu, reason=f"CUDA probe failed: {exc}")


def get_device_info(cfg: dict | None = None) -> DeviceInfo:
    use_gpu = True if cfg is None else bool(cfg.get("compute", {}).get("use_gpu", True))
    forced = os.environ.get("PRICING_FORCE_CPU", "").strip().lower() in {"1", "true", "yes"}
    return _detect(use_gpu, forced)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure the 'pricing' logger: readable console output plus a JSON-lines file."""
    logger = logging.getLogger("pricing")
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(JsonFormatter())
        logger.addHandler(file_handler)
    return logger


def log_event(message: str, **fields) -> None:
    logging.getLogger("pricing").info(message, extra={"extra_fields": fields})
