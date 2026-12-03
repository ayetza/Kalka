"""Búsqueda de un texto contra un corpus de oraciones originales.

Para cada oración del texto:
  1. Etapa 1 (rápida): coseno de embeddings contra el corpus -> top_k candidatas.
  2. Etapa 2 (modelo): el ensamble evalúa cada par (candidata, oración); se queda la de mayor
     probabilidad de copia.
Filtro: si ninguna candidata supera min_cosine, la oración cuenta como 0 %. En SNLI los pares
"no copia" siempre describen la misma escena, así que el clasificador nunca vio oraciones sin
relación y con ellas puede dar probabilidades altas.

Probabilidad global = promedio de las probabilidades por oración, ponderado por palabras.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_SENT = re.compile(r"[^.!?\n]+[.!?]*")
_WORD = re.compile(r"[A-Za-z0-9']+")


def split_sentences(text: str, max_sentences: int = 60) -> list[str]:
    """Corta por punto, signo de pregunta, admiración o salto de línea. Descarta las de una palabra."""
    parts = [m.group(0).strip() for m in _SENT.finditer(text or "")]
    return [s for s in parts if len(_WORD.findall(s)) >= 2][:max_sentences]


def _tokens(s: str) -> list[tuple[str, int, int]]:
    return [(m.group(0).lower(), m.start(), m.end()) for m in _WORD.finditer(s)]


def copied_spans(a: str, b: str, min_words: int = 2) -> tuple[list[list[int]], list[list[int]]]:
    """Fragmentos de palabras consecutivas que aparecen en ambas oraciones (offsets de caracteres).
    Se ignoran fragmentos formados solo por stopwords ("in a", "of the")."""
    ta, tb = _tokens(a), _tokens(b)
    sm = SequenceMatcher(None, [t[0] for t in ta], [t[0] for t in tb], autojunk=False)
    spans_a, spans_b = [], []
    for blk in sm.get_matching_blocks():
        if blk.size < min_words:
            continue
        words = [t[0] for t in ta[blk.a : blk.a + blk.size]]
        if all(w in ENGLISH_STOP_WORDS for w in words):
            continue
        spans_a.append([ta[blk.a][1], ta[blk.a + blk.size - 1][2]])
        spans_b.append([tb[blk.b][1], tb[blk.b + blk.size - 1][2]])
    return spans_a, spans_b


def build_index(sentences: list[str], embedder, out_path: str | Path, batch: int = 4096) -> Path:
    """Oraciones únicas y sus embeddings normalizados, comprimidos en float16."""
    sentences = sorted(set(s.strip() for s in sentences if isinstance(s, str) and s.strip()))
    chunks = [embedder.encode(sentences[i : i + batch]) for i in range(0, len(sentences), batch)]
    emb = np.vstack(chunks).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, sentences=np.array(sentences, dtype=object), emb=emb.astype(np.float16))
    return out


class Searcher:
    """Modelo entrenado más el índice del corpus."""

    def __init__(self, model_path: str | Path, index_path: str | Path, min_cosine: float | None = None,
                 corpus_label: str = "MIT Plagiarism Detection Dataset"):
        bundle = joblib.load(model_path)
        self.featurizer = bundle["featurizer"]
        self.ensemble = bundle["ensemble"]
        self.embedder_name = str(bundle.get("embedder", "?"))
        idx = np.load(index_path, allow_pickle=True)
        self.corpus = idx["sentences"]
        self.emb = idx["emb"].astype(np.float32)
        if min_cosine is None:  # 0.5 con Sentence-BERT; LSA (solo pruebas) sin filtro
            min_cosine = 0.5 if self.embedder_name.startswith("sbert") else 0.0
        self.min_cosine = float(min_cosine)
        self.corpus_label = corpus_label

    @property
    def threshold(self) -> float:
        return float(self.ensemble.threshold)

    def _encode(self, texts: list[str]) -> np.ndarray:
        q = self.featurizer.embedder.encode(texts).astype(np.float32)
        return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)

    def _score(self, sentences: list[str], corpus, corpus_emb: np.ndarray, top_k: int) -> list[dict]:
        k = max(1, min(top_k, len(corpus)))
        sims = self._encode(sentences) @ corpus_emb.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        refs, inps, owner, cos = [], [], [], []
        for i, s in enumerate(sentences):
            for j in top[i]:
                refs.append(str(corpus[j]))
                inps.append(s)
                owner.append(i)
                cos.append(float(sims[i, j]))
        proba = self.ensemble.predict_proba(self.featurizer.transform(refs, inps))
        owner, cos = np.array(owner), np.array(cos)
        effective = np.where(cos >= self.min_cosine, proba, 0.0)

        out = []
        for i, s in enumerate(sentences):
            rows = np.where(owner == i)[0]
            has_match = bool(np.any(cos[rows] >= self.min_cosine))
            best = rows[np.argmax(effective[rows])] if has_match else rows[np.argmax(cos[rows])]
            p = float(effective[best])
            out.append({"sentence": s, "source": refs[best], "probability": round(p, 4),
                        "cosine": round(float(cos[best]), 4), "has_match": has_match,
                        "is_copy": p >= self.threshold, "words": len(_WORD.findall(s))})
        return out

    def _to_result(self, scored: list[dict], label: str, min_show: float) -> dict:
        """Formato que espera el front (frontend/lib/types.ts)."""
        if not scored:
            return {"probability": 0.0, "total_sentences": 0, "matches": [], "threshold": round(self.threshold, 4)}
        w = np.array([r["words"] for r in scored], dtype=float)
        overall = float(np.sum(w * np.array([r["probability"] for r in scored])) / w.sum())
        matches = []
        for r in scored:
            if not r["has_match"] or r["probability"] < min_show:
                continue
            spans, source_spans = copied_spans(r["sentence"], r["source"])
            matches.append({"sentence": r["sentence"], "source": r["source"], "source_label": label,
                            "probability": r["probability"], "spans": spans, "source_spans": source_spans,
                            "is_copy": r["is_copy"]})
        matches.sort(key=lambda m: -m["probability"])
        return {"probability": round(overall, 4), "total_sentences": len(scored), "matches": matches,
                "copied_sentences": int(sum(r["is_copy"] for r in scored)), "threshold": round(self.threshold, 4)}

    def search(self, text: str, top_k: int = 10, min_show: float = 0.4) -> dict:
        """Texto del usuario contra el corpus completo."""
        sentences = split_sentences(text)
        scored = self._score(sentences, self.corpus, self.emb, top_k) if sentences else []
        return self._to_result(scored, self.corpus_label, min_show)

    def compare(self, text_a: str, text_b: str, top_k: int = 10, min_show: float = 0.4) -> dict:
        """text_a (sospechoso) contra text_b (original): las oraciones de B son el corpus."""
        sa, sb = split_sentences(text_a), split_sentences(text_b)
        if not sa or not sb:
            return self._to_result([], "Original text", min_show)
        return self._to_result(self._score(sa, np.array(sb, dtype=object), self._encode(sb), top_k),
                               "Original text", min_show)
