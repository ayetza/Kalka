"""Embeddings de oraciones.

- "sbert:<modelo>"  -> Sentence-BERT real (p. ej. sbert:all-mpnet-base-v2). Necesita
  descargar el modelo de Hugging Face; en CPU es lento con el dataset completo,
  por eso los embeddings se guardan en caché en disco.
- "lsa"             -> sustituto ligero sin internet (TF-IDF + SVD). Solo para
  probar el pipeline con datos dummy.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


class LSAEmbedder:
    """TF-IDF + SVD, sin internet. Hay que llamar a `fit` antes de `encode`."""

    name = "lsa"

    def __init__(self, dim: int = 128, seed: int = 42):
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
            TruncatedSVD(n_components=dim, random_state=seed),
            Normalizer(),
        )
        self.fitted = False

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        n_terms = len(TfidfVectorizer(ngram_range=(1, 2)).fit(texts).vocabulary_)
        svd = self.pipe.named_steps["truncatedsvd"]
        svd.n_components = min(svd.n_components, max(2, n_terms - 1))
        self.pipe.fit(texts)
        self.fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.pipe.transform(texts).astype(np.float32)


class SBERTEmbedder:
    """Sentence-BERT. Los lotes de más de 1000 oraciones se cachean en `artifacts/emb_cache`.
    El modelo no se guarda en el joblib: se vuelve a cargar al usarlo."""

    def __init__(self, model_name: str, cache_dir: str | Path = "artifacts/emb_cache", batch_size: int = 128):
        self.model_name = model_name
        self.name = f"sbert:{model_name}"
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self._model = None
        self.fitted = True  # preentrenado: no se ajusta

    def __getstate__(self):  # no guardar el modelo dentro del joblib
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: list[str]) -> "SBERTEmbedder":
        return self

    def _cache_path(self, texts: list[str]) -> Path:
        h = hashlib.md5(("\n".join(texts) + self.model_name).encode()).hexdigest()
        return self.cache_dir / f"{h}.npy"

    def encode(self, texts: list[str]) -> np.ndarray:
        use_cache = len(texts) > 1000  # solo cachear lotes grandes (entrenamiento)
        path = self._cache_path(texts) if use_cache else None
        if path is not None and path.exists():
            return np.load(path)
        # En SNLI cada reference se repite ~3 veces: codificar cada oración una sola vez.
        unique, inverse = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
        emb = self.model.encode(
            unique.tolist(), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=use_cache
        ).astype(np.float32)[inverse]
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        return emb


def make_embedder(spec: str):
    """`lsa` o `sbert:<modelo>` (por ejemplo `sbert:all-mpnet-base-v2`)."""
    if spec == "lsa":
        return LSAEmbedder()
    if spec.startswith("sbert:"):
        return SBERTEmbedder(spec.split(":", 1)[1])
    raise ValueError(f"Embedder desconocido: {spec}")
