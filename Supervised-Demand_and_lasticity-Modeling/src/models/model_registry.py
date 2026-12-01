"""Save / load all model artifacts, the feature encoder and metadata."""
from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.models.constrained_glm import ConstrainedGLM
from src.models.monotonic_gbdt import MonotonicLightGBM, MonotonicXGBoost, UnconstrainedXGBoost
from src.models.monotonic_nn import PyTorchMonotonicNN
from src.utils.device import load_config, resolve
from src.utils.metrics import to_jsonable

MODEL_CLASSES = {
    "glm": ConstrainedGLM,
    "xgboost": MonotonicXGBoost,
    "lightgbm": MonotonicLightGBM,
    "pytorch_nn": PyTorchMonotonicNN,
    "xgboost_unconstrained": UnconstrainedXGBoost,
}
STAGE2_MODELS = ["glm", "xgboost", "lightgbm", "pytorch_nn"]  # monotonic models exposed for optimization


def models_dir(cfg=None) -> Path:
    cfg = cfg or load_config()
    return resolve(cfg["paths"]["models_dir"])


def save_all(models: dict, encoder, metadata: dict, directory) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoder, d / "encoder.pkl")
    for m in models.values():
        m.save(d)
    (d / "metadata.json").write_text(json.dumps(to_jsonable(metadata), indent=2))


def load_metadata(directory=None) -> dict:
    d = Path(directory) if directory else models_dir()
    f = d / "metadata.json"
    return json.loads(f.read_text()) if f.exists() else {}


def load_all(directory=None) -> dict:
    """Returns {key: DemandModel}. Missing artifacts are skipped."""
    d = Path(directory) if directory else models_dir()
    enc_file = d / "encoder.pkl"
    if not enc_file.exists():
        raise FileNotFoundError(f"No trained artifacts in {d}. Run: python src/pipeline/train_and_evaluate.py")
    encoder = joblib.load(enc_file)
    out = {}
    for key, cls in MODEL_CLASSES.items():
        try:
            out[key] = cls.load(d, encoder)
        except (FileNotFoundError, OSError):
            continue
    return out
