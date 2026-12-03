"""Réplica del sistema del paper (Mutsaddi y Choudhary, LoResLM 2025).

- Preprocesamiento: minúsculas, sin puntuación ni stopwords.
- TF-IDF con 400 dimensiones y embeddings (768 con mpnet).
- Representación del par: resta elemento a elemento (reference - input).
- TF-IDF: regresión logística (0.1) + LightGBM (0.9).
- BERT:   XGBoost (0.7) + SVC (0.3).
- Ensamble final: 0.6 BERT + 0.4 TF-IDF, umbral fijo 0.5.

Nota: el SVC con kernel RBF no escala al dataset completo; se entrena con una
submuestra (svc_max_samples).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .embeddings import make_embedder

_PUNCT = re.compile(r"[^\w\s]")


def preprocess(text: str) -> str:
    """Minúsculas, sin puntuación ni stopwords."""
    words = _PUNCT.sub(" ", text.lower()).split()
    return " ".join(w for w in words if w not in ENGLISH_STOP_WORDS)


class PaperBaseline:
    """Ensamble del paper con umbral fijo en 0.5. El SVC solo ve `svc_max_samples` filas."""

    W_BERT = 0.6
    W_TFIDF = 0.4
    TFIDF_MEMBERS = {"logreg": 0.1, "lgbm": 0.9}
    BERT_MEMBERS = {"xgb": 0.7, "svc": 0.3}

    def __init__(self, embedder: str = "lsa", svc_max_samples: int = 20_000, seed: int = 42):
        self.seed = seed
        self.svc_max_samples = svc_max_samples
        self.tfidf = TfidfVectorizer(max_features=400)
        self.embedder = make_embedder(embedder)
        self.tfidf_models = {
            "logreg": LogisticRegression(max_iter=3000),
            "lgbm": LGBMClassifier(random_state=seed, verbose=-1),
        }
        self.bert_models = {
            "xgb": XGBClassifier(eval_metric="logloss", tree_method="hist", random_state=seed, n_jobs=-1),
            "svc": SVC(probability=True, random_state=seed),
        }

    def _vectors(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        r = [preprocess(t) for t in df["reference"]]
        i = [preprocess(t) for t in df["input"]]
        Xt = (self.tfidf.transform(r) - self.tfidf.transform(i)).toarray().astype(np.float32)
        Xb = self.embedder.encode(df["reference"].tolist()) - self.embedder.encode(df["input"].tolist())
        return Xt, Xb

    def fit(self, df: pd.DataFrame) -> "PaperBaseline":
        """Ajusta el TF-IDF, el embedder si es LSA, y los cuatro clasificadores."""
        texts = [preprocess(t) for t in pd.concat([df["reference"], df["input"]])]
        self.tfidf.fit(texts)
        if not self.embedder.fitted:
            self.embedder.fit(pd.concat([df["reference"], df["input"]]).tolist())
        Xt, Xb = self._vectors(df)
        y = df["label"].to_numpy()
        for m in self.tfidf_models.values():
            m.fit(Xt, y)
        self.bert_models["xgb"].fit(Xb, y)
        rng = np.random.default_rng(self.seed)
        sub = rng.choice(len(y), size=min(self.svc_max_samples, len(y)), replace=False)
        self.bert_models["svc"].fit(Xb[sub], y[sub])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilidad de copia por par: 0.6 embeddings + 0.4 TF-IDF."""
        Xt, Xb = self._vectors(df)
        p_t = sum(w * self.tfidf_models[k].predict_proba(Xt)[:, 1] for k, w in self.TFIDF_MEMBERS.items())
        p_b = sum(w * self.bert_models[k].predict_proba(Xb)[:, 1] for k, w in self.BERT_MEMBERS.items())
        return self.W_BERT * p_b + self.W_TFIDF * p_t

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """1 si la probabilidad supera 0.5."""
        return (self.predict_proba(df) > 0.5).astype(int)
