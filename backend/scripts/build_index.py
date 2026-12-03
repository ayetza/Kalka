"""Construye el índice del corpus que usa la API en `POST /api/search`.

Lee la columna `reference` de `train.csv`, `val.csv` y `test.csv`, y guarda las
oraciones únicas (sin vacías) junto con su embedding L2-normalizado en un `.npz`.
El embedder sale del modelo ya entrenado, así que el índice y `model.joblib`
quedan en el mismo espacio. Hay que volver a construirlo si cambia el embedder
o el corpus.

Las rutas se resuelven desde `backend/`, no desde el directorio de trabajo:

    python scripts/build_index.py --data-dir data/real
    python scripts/build_index.py --data-dir data/dummy --model artifacts/model.joblib --out artifacts/corpus_index.npz
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plagio.data import load_all  # noqa: E402
from plagio.search import build_index  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Índice de oraciones originales para la búsqueda en el corpus.")
    ap.add_argument("--data-dir", default="data/dummy", help="Directorio con train.csv, val.csv y test.csv, relativo a backend/.")
    ap.add_argument("--model", default="artifacts/model.joblib", help="Modelo del que se toma el embedder, relativo a backend/.")
    ap.add_argument("--out", default="artifacts/corpus_index.npz", help="Ruta del .npz de salida, relativa a backend/.")
    args = ap.parse_args()

    t0 = time.time()
    splits = load_all(ROOT / args.data_dir)
    sentences = pd.concat([df["reference"] for df in splits.values()]).tolist()
    embedder = joblib.load(ROOT / args.model)["featurizer"].embedder
    out = build_index(sentences, embedder, ROOT / args.out)
    n = len(set(sentences))
    print(f"Índice con {n:,} oraciones en {out} ({out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
