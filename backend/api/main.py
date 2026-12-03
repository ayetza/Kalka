"""API HTTP de Kalka.

Carga el modelo y el índice del corpus al arrancar y expone `plagio.search.Searcher`.
El texto se parte en oraciones; cada una se compara primero por coseno de embeddings
y después con el ensamble. La probabilidad global es el promedio por oración,
ponderado por número de palabras.

Endpoints:
  GET  /api/health
  POST /api/search   {"text": "..."}                     texto contra el corpus
  POST /api/compare  {"text_a": "...", "text_b": "..."}  sospechoso contra un original

Respuesta de search y compare (la que espera `frontend/lib/types.ts`, más
`copied_sentences`, `threshold` y `server_ms`):
  probability        promedio ponderado por palabras, en [0, 1]
  total_sentences    oraciones analizadas (mínimo 2 palabras)
  copied_sentences   oraciones con probabilidad >= umbral; se omite si el texto no tiene oraciones analizables
  threshold          umbral del ensamble
  server_ms          milisegundos de la petición
  matches            oraciones con coincidencia y probabilidad >= MIN_SHOW, de mayor a menor:
                       sentence, source, source_label, probability, is_copy,
                       spans y source_spans (offsets [inicio, fin) de los fragmentos copiados)

Un texto de más de MAX_CHARS caracteres responde 413.

Si `STATIC_DIR/index.html` existe, el front se sirve en `/`. El montaje va al
final para no tapar `/api`.

Variables de entorno (opcionales; entre paréntesis, el valor por defecto):
  MODEL_PATH   modelo joblib                 (artifacts/model.joblib)
  INDEX_PATH   índice npz del corpus         (artifacts/corpus_index.npz)
  STATIC_DIR   directorio del front          (static/)
  MAX_CHARS    largo máximo de cada texto    (5000)
  MIN_COSINE   coseno mínimo de la etapa 1   (lo elige Searcher: 0.5 con SBERT, 0.0 con LSA)
  MIN_SHOW     probabilidad mínima a listar  (0.4)

Local:
  cd backend && uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plagio.search import Searcher  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "artifacts" / "model.joblib"))
INDEX_PATH = Path(os.getenv("INDEX_PATH", ROOT / "artifacts" / "corpus_index.npz"))
STATIC_DIR = Path(os.getenv("STATIC_DIR", ROOT / "static"))
MAX_CHARS = int(os.getenv("MAX_CHARS", "5000"))
MIN_COSINE = float(os.environ["MIN_COSINE"]) if os.getenv("MIN_COSINE") else None
MIN_SHOW = float(os.getenv("MIN_SHOW", "0.4"))  # probabilidad mínima para listar una oración

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el buscador una vez y lo deja en `state` mientras vive el proceso.

    La primera búsqueda de calentamiento paga la carga del embedder, para que
    la primera petición real no incluya ese costo. Al apagar se vacía `state`.
    """
    t0 = time.time()
    state["searcher"] = Searcher(MODEL_PATH, INDEX_PATH, MIN_COSINE)
    state["searcher"].search("A man is riding a bike in the park.")  # calentamiento
    state["load_seconds"] = round(time.time() - t0, 1)
    yield
    state.clear()


app = FastAPI(title="Kalka API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class SearchIn(BaseModel):
    """Cuerpo de `POST /api/search`: un texto contra el corpus indexado."""

    text: str = Field(..., min_length=1, description="Texto a revisar. Máximo MAX_CHARS caracteres.")


class CompareIn(BaseModel):
    """Cuerpo de `POST /api/compare`: el sospechoso contra un original concreto."""

    text_a: str = Field(..., min_length=1, description="Texto sospechoso. Máximo MAX_CHARS caracteres.")
    text_b: str = Field(..., min_length=1, description="Texto original; sus oraciones reemplazan al corpus.")


def _check(*texts: str) -> None:
    """Rechaza con 413 cualquier texto que supere `MAX_CHARS`."""
    if any(len(t) > MAX_CHARS for t in texts):
        raise HTTPException(413, f"Text is longer than {MAX_CHARS} characters.")


@app.get("/api/health")
def health():
    """Estado del proceso: modelo cargado, tamaño del corpus y umbral activo.

    Returns:
        status: siempre ``"ok"`` si el proceso respondió.
        embedder: nombre del embedder guardado en el modelo (por ejemplo ``sbert:...``).
        corpus_size: oraciones del índice.
        threshold: umbral de probabilidad del ensamble.
        min_cosine: coseno mínimo de la etapa 1.
        load_seconds: segundos que tardó la carga y el calentamiento.
    """
    s: Searcher = state["searcher"]
    return {"status": "ok", "embedder": s.embedder_name, "corpus_size": int(len(s.corpus)),
            "threshold": round(s.threshold, 4), "min_cosine": s.min_cosine, "load_seconds": state["load_seconds"]}


@app.post("/api/search")
def search(body: SearchIn):
    """Compara el texto contra el corpus completo.

    Cada oración se empareja con sus candidatas del índice. En `matches`,
    `source_label` es la etiqueta del corpus (MIT Plagiarism Detection Dataset).

    Raises:
        HTTPException: 413 si el texto supera `MAX_CHARS`; 422 si `text` viene vacío.
    """
    _check(body.text)
    t0 = time.time()
    out = state["searcher"].search(body.text, min_show=MIN_SHOW)
    out["server_ms"] = round(1000 * (time.time() - t0))
    return out


@app.post("/api/compare")
def compare(body: CompareIn):
    """Compara el texto sospechoso (`text_a`) contra un original (`text_b`).

    Las oraciones de `text_b` sustituyen al corpus. En `matches`, `source_label`
    es ``"Original text"``. Si alguno de los dos no tiene oraciones utilizables,
    la probabilidad es 0 y `matches` queda vacío.

    Raises:
        HTTPException: 413 si algún texto supera `MAX_CHARS`; 422 si un campo viene vacío.
    """
    _check(body.text_a, body.text_b)
    t0 = time.time()
    out = state["searcher"].compare(body.text_a, body.text_b, min_show=MIN_SHOW)
    out["server_ms"] = round(1000 * (time.time() - t0))
    return out


# El front se monta al final para no tapar /api
if STATIC_DIR.is_dir() and (STATIC_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
