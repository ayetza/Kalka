"""API de Kalka

Endpoints (formato de frontend/lib/types.ts):
  GET  /api/health
  POST /api/search   {"text": "..."}                       texto contra el corpus
  POST /api/compare  {"text_a": "...", "text_b": "..."}    texto sospechoso contra un original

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
    t0 = time.time()
    state["searcher"] = Searcher(MODEL_PATH, INDEX_PATH, MIN_COSINE)
    state["searcher"].search("A man is riding a bike in the park.")  # calentamiento
    state["load_seconds"] = round(time.time() - t0, 1)
    yield
    state.clear()


app = FastAPI(title="Kalka API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class SearchIn(BaseModel):
    text: str = Field(..., min_length=1)


class CompareIn(BaseModel):
    text_a: str = Field(..., min_length=1)
    text_b: str = Field(..., min_length=1)


def _check(*texts: str) -> None:
    if any(len(t) > MAX_CHARS for t in texts):
        raise HTTPException(413, f"Text is longer than {MAX_CHARS} characters.")


@app.get("/api/health")
def health():
    s: Searcher = state["searcher"]
    return {"status": "ok", "embedder": s.embedder_name, "corpus_size": int(len(s.corpus)),
            "threshold": round(s.threshold, 4), "min_cosine": s.min_cosine, "load_seconds": state["load_seconds"]}


@app.post("/api/search")
def search(body: SearchIn):
    _check(body.text)
    t0 = time.time()
    out = state["searcher"].search(body.text, min_show=MIN_SHOW)
    out["server_ms"] = round(1000 * (time.time() - t0))
    return out


@app.post("/api/compare")
def compare(body: CompareIn):
    _check(body.text_a, body.text_b)
    t0 = time.time()
    out = state["searcher"].compare(body.text_a, body.text_b, min_show=MIN_SHOW)
    out["server_ms"] = round(1000 * (time.time() - t0))
    return out


# El front se monta al final para no tapar /api
if STATIC_DIR.is_dir() and (STATIC_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
