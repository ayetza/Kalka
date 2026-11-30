# Kalka: detector de infracciones de derechos de autor en texto

El usuario pega un texto y Kalka le dice qué porcentaje parece copiado, qué oraciones y de dónde.

## Cómo funciona

1. El texto se divide en oraciones.
2. Cada oración se compara contra las ~150 mil oraciones originales del corpus (MIT Plagiarism
   Detection Dataset) con similitud coseno de embeddings de Sentence-BERT → 10 candidatas.
3. El ensamble (regresión logística, SVC, XGBoost, LightGBM) da la probabilidad calibrada de
   copia de cada par y se queda la más alta.
4. Si ninguna candidata supera el coseno mínimo (0.5), la oración cuenta como 0 %.
5. Porcentaje global = promedio de las oraciones ponderado por número de palabras. Los
   fragmentos copiados se resaltan en ambas oraciones.

## Pasos (en este orden)

```bash
cd backend
source .venv/bin/activate
# 1. Entrenar (obligatorio si cambió src/plagio/features.py)
python scripts/train.py --data-dir data/real --embedder sbert:all-mpnet-base-v2
# 2. Índice del corpus
python scripts/build_index.py --data-dir data/real
# 3. Fijar versiones: copiar en backend/requirements-api.txt lo que salga de
pip freeze | grep -iE "^(numpy|scipy|pandas|scikit-learn|lightgbm|xgboost|joblib)=="
```

### Probar local sin Docker (dos terminales)

```bash
# Terminal 1: API
cd backend && pip install fastapi "uvicorn[standard]" && uvicorn api.main:app --reload --port 8000
# Terminal 2: front
cd frontend && npm install && NEXT_PUBLIC_API_URL=http://localhost:8000/api npm run dev   # http://localhost:3000
```

### Docker

```bash
docker build -t kalka .
docker run -p 7860:7860 kalka        # http://localhost:7860
```

## API

| Método | Ruta | Entrada | Salida |
| --- | --- | --- | --- |
| GET | `/api/health` | — | modelo, tamaño del corpus, umbral |
| POST | `/api/search` | `{"text"}` | `probability`, `total_sentences`, `matches[]` (formato de `frontend/lib/types.ts`) |
| POST | `/api/compare` | `{"text_a", "text_b"}` | igual; las oraciones de `text_b` son el corpus |

Variables de entorno opcionales: `MIN_COSINE` (0.5), `MIN_SHOW` (0.4: probabilidad mínima para
listar una oración), `MAX_CHARS` (5000).

## Desplegar en Hugging Face Spaces (gratis)

1. Crear un Space de tipo **Docker** (CPU básico).
2. Subir este repo. Los archivos grandes van con Git LFS:
   `git lfs install && git lfs track "backend/artifacts/*.joblib" "backend/artifacts/*.npz"`.
3. Agregar al inicio de este README el encabezado que pide Spaces:
   ```
   ---
   title: Kalka
   sdk: docker
   app_port: 7860
   ---
   ```
4. Spaces construye la imagen solo; la app queda en `https://huggingface.co/spaces/<usuario>/kalka`.

## Limitaciones

- El corpus son descripciones cortas de fotos en inglés (SNLI). Con ese tipo de oraciones el
  modelo funciona bien; con textos técnicos o literarios es menos confiable.
- El coseno mínimo de 0.5 es un valor inicial: conviene revisarlo con ejemplos reales.
