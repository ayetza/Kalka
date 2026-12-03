"""Features de pares de oraciones.

Familias (cada una alimenta sus propios clasificadores en el ensamble):
- tfidf : A-B y A*B de TF-IDF de palabras y de n-gramas de caracteres
          (reducidos con SVD) + similitudes léxicas.
- emb   : A-B y A*B de embeddings + similitud coseno.
- syntax: similitudes escalares + features sintácticas.

Frente al paper: conservamos su resta con signo (A-B), que captura la dirección
de la relación, y agregamos A*B y similitudes escalares (coseno, Jaccard).
Nota: con |A-B| el modelo perdía ~1 punto de F1 en datos reales.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .embeddings import make_embedder
from .syntax_features import SYNTAX_KEYS, extract_syntax_features

FAMILIES = ("tfidf", "emb", "syntax")
SCALAR_NAMES = ["cos_word", "cos_char", "jacc_tok", "jacc_char3", "len_ratio", "cos_emb"]
_TOKEN = re.compile(r"[a-z0-9']+")


def _rowwise_cos(a, b) -> np.ndarray:
    a = normalize(a)
    b = normalize(b)
    if hasattr(a, "multiply"):
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return (a * b).sum(axis=1)


def _jaccard(x: set, y: set) -> float:
    return len(x & y) / len(x | y) if (x or y) else 0.0


def _char3(s: str) -> set:
    s = s.lower()
    return {s[i : i + 3] for i in range(max(0, len(s) - 2))}


def _lexical(refs: list[str], inps: list[str]) -> np.ndarray:
    out = np.zeros((len(refs), 3), dtype=np.float32)
    for i, (r, p) in enumerate(zip(refs, inps)):
        tr, tp = set(_TOKEN.findall(r.lower())), set(_TOKEN.findall(p.lower()))
        out[i, 0] = _jaccard(tr, tp)
        out[i, 1] = _jaccard(_char3(r), _char3(p))
        lr, lp = len(r), len(p)
        out[i, 2] = min(lr, lp) / max(lr, lp) if max(lr, lp) else 1.0
    return out


class PairFeaturizer:
    """Vectoriza pares `(reference, input)` en las familias `tfidf`, `emb` y `syntax`."""

    def __init__(self, embedder: str = "lsa", svd_dim: int = 128, seed: int = 42):
        self.embedder_spec = embedder
        self.svd_dim = svd_dim
        self.seed = seed
        self.word_vec = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=50_000
        )
        self.char_vec = TfidfVectorizer(
            lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=100_000
        )
        self.word_svd = None
        self.char_svd = None
        self.embedder = make_embedder(embedder)

    # ajuste (solo con train)
    def fit(self, df: pd.DataFrame) -> "PairFeaturizer":
        """Ajusta TF-IDF, las SVD y, si es LSA, el embedder. Solo con train."""
        texts = pd.concat([df["reference"], df["input"]]).tolist()
        Xw = self.word_vec.fit_transform(texts)
        Xc = self.char_vec.fit_transform(texts)
        self.word_svd = TruncatedSVD(min(self.svd_dim, Xw.shape[1] - 1), random_state=self.seed).fit(Xw)
        self.char_svd = TruncatedSVD(min(self.svd_dim, Xc.shape[1] - 1), random_state=self.seed).fit(Xc)
        if not self.embedder.fitted:
            self.embedder.fit(texts)
        return self

    # transformación
    def transform(self, refs: list[str], inps: list[str]) -> dict[str, np.ndarray]:
        """Una matriz por familia, con `refs[i]` emparejado a `inps[i]`."""
        n = len(refs)
        Wr, Wi = self.word_vec.transform(refs), self.word_vec.transform(inps)
        Cr, Ci = self.char_vec.transform(refs), self.char_vec.transform(inps)
        cos_word = _rowwise_cos(Wr, Wi)
        cos_char = _rowwise_cos(Cr, Ci)

        wr, wi = normalize(self.word_svd.transform(Wr)), normalize(self.word_svd.transform(Wi))
        cr, ci = normalize(self.char_svd.transform(Cr)), normalize(self.char_svd.transform(Ci))

        Er, Ei = self.embedder.encode(refs), self.embedder.encode(inps)
        cos_emb = _rowwise_cos(Er, Ei)

        lex = _lexical(refs, inps)
        scalars = np.column_stack([cos_word, cos_char, lex, cos_emb]).astype(np.float32)

        syn = np.array(
            [[extract_syntax_features(r, p)[k] for k in SYNTAX_KEYS] for r, p in zip(refs, inps)],
            dtype=np.float32,
        ).reshape(n, len(SYNTAX_KEYS))

        # A-B CON signo (como el paper): en SNLI "copia" = la referencia implica al input,
        # una relación con dirección que |A-B| pierde. A*B agrega la interacción.
        return {
            "tfidf": np.hstack([wr - wi, wr * wi, cr - ci, cr * ci, scalars[:, :5]]).astype(np.float32),
            "emb": np.hstack([Er - Ei, Er * Ei, cos_emb[:, None]]).astype(np.float32),
            "syntax": np.hstack([scalars, syn]).astype(np.float32),
        }

    def transform_df(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """`transform` leyendo las columnas `reference` e `input`."""
        return self.transform(df["reference"].tolist(), df["input"].tolist())

    @staticmethod
    def syntax_feature_names() -> list[str]:
        """Nombres de las columnas de la familia `syntax`, en el orden de la matriz."""
        return SCALAR_NAMES + SYNTAX_KEYS
