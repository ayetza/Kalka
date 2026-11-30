"""Construye el índice del corpus con las oraciones originales.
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/dummy")
    ap.add_argument("--model", default="artifacts/model.joblib")
    ap.add_argument("--out", default="artifacts/corpus_index.npz")
    args = ap.parse_args()

    t0 = time.time()
    splits = load_all(ROOT / args.data_dir)
    sentences = pd.concat([df["reference"] for df in splits.values()]).tolist()
    embedder = joblib.load(ROOT / args.model)["featurizer"].embedder
    out = build_index(sentences, embedder, ROOT / args.out)
    n = len(set(sentences))
    print(f"Índice con {n:,} oraciones en {out} ({out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
