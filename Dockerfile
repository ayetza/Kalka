# Kalka: front (Next.js exportado) + API (FastAPI) + modelo, en una sola imagen.
#   docker build -t kalka .
#   docker run -p 7860:7860 kalka          ->  http://localhost:7860
# Antes del build deben existir backend/artifacts/model.joblib y backend/artifacts/corpus_index.npz.

# 1. Front: build estático
FROM node:20-alpine AS front
WORKDIR /front
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# Mismo servidor que la API: el front llama a /api/search y /api/compare
ENV NEXT_PUBLIC_API_URL=/api NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# 2. Backend
FROM python:3.12-slim

# libgomp1: OpenMP que necesitan LightGBM y XGBoost en Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache PORT=7860

WORKDIR /app

# PyTorch solo CPU (~200 MB en vez de ~2 GB) y el modelo de embeddings descargado en el build,
# para que el contenedor arranque sin depender de internet.
ARG SBERT_MODEL=all-mpnet-base-v2
COPY backend/requirements-api.txt .
RUN pip install -r requirements-api.txt \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install "sentence-transformers>=3.0" \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('$SBERT_MODEL')"

COPY backend/src/ src/
COPY backend/api/ api/
COPY backend/artifacts/model.joblib backend/artifacts/corpus_index.npz artifacts/
COPY --from=front /front/out/ static/

# Hugging Face Spaces corre como usuario 1000
RUN useradd -m -u 1000 app && chown -R app /app
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health')"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
