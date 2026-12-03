"""Carga `artifacts/model.joblib` y predice pares `(reference, input)`.

Cada resultado trae `probability`, `is_copy` (según el umbral guardado) y `threshold`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "artifacts" / "model.joblib"


@lru_cache(maxsize=2)
def load_model(path: str | Path = DEFAULT_MODEL) -> dict:
    """El joblib con `featurizer`, `ensemble` y `embedder`. Cachea hasta dos rutas."""
    return joblib.load(path)


def predict_batch(references: list[str], inputs: list[str], model_path: str | Path = DEFAULT_MODEL) -> list[dict]:
    """Una predicción por par, en el mismo orden. `references` son las originales."""
    bundle = load_model(str(model_path))
    feats = bundle["featurizer"].transform(list(references), list(inputs))
    ens = bundle["ensemble"]
    proba = ens.predict_proba(feats)
    return [
        {"probability": round(float(p), 4), "is_copy": bool(p >= ens.threshold), "threshold": round(ens.threshold, 4)}
        for p in proba
    ]


def predict(reference: str, input: str, model_path: str | Path = DEFAULT_MODEL) -> dict:  # noqa: A002
    """Un par: `reference` es la original e `input` la sospechosa."""
    return predict_batch([reference], [input], model_path)[0]
