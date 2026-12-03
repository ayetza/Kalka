# Backend de Kalka

Clasifica pares de oraciones (`reference`, `input`) como copia o no copia y devuelve una
probabilidad calibrada. Con el modelo entrenado y el índice del corpus, la API compara un
texto contra el corpus o contra otro texto.

La app completa (front, Docker y el despliegue) está en el README de la raíz.

## Estructura

```
src/plagio/
  data.py             carga y valida train.csv, val.csv y test.csv
  dummy.py            datos de prueba con el mismo formato
  syntax_features.py  DUMMY: aquí va la función real de sintaxis
  embeddings.py       Sentence-BERT (con caché) o el sustituto lsa
  features.py         features de pares: A-B, A*B, coseno, Jaccard, sintaxis
  baseline.py         réplica del sistema del paper
  models.py           clasificadores, ensamble ponderado, calibración y umbral
  evaluation.py       métricas, bootstrap y McNemar
  predict.py          predict(reference, input) para un par
  search.py           texto contra el corpus: candidatas, probabilidad y fragmentos
scripts/
  make_dummy_data.py  genera data/dummy/
  train.py            entrena, evalúa en test y escribe el reporte
  build_index.py      índice del corpus para la búsqueda
api/main.py           FastAPI
```

## Instalación

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-api.txt   # solo si se va a levantar la API
```

`requirements.txt` fija mínimos para entrenar. `requirements-api.txt` fija las versiones
con las que se sirvió el modelo.

## Entrenar

Hay que ejecutarlo desde `backend/`. `train.py` y `build_index.py` resuelven las rutas
desde esta carpeta. `make_dummy_data.py` escribe donde se le indique, relativo al
directorio de trabajo.

```bash
# Prueba de que el pipeline corre (sin internet, ~1 min). Los números no significan nada.
python scripts/make_dummy_data.py
python scripts/train.py --data-dir data/dummy --embedder lsa
python scripts/build_index.py --data-dir data/dummy

# Datos reales
python scripts/train.py --data-dir data/real --embedder sbert:all-mpnet-base-v2
python scripts/build_index.py --data-dir data/real
```

Hay que volver a entrenar si cambia `features.py`, y volver a construir el índice si cambia
el embedder o el corpus. El índice usa el embedder guardado en el modelo.

Opciones útiles de `train.py`: `--threshold youden|f1`, `--skip-baseline` y `--n-boot`
(remuestras del intervalo de confianza; por defecto 1000).

## Salidas

- `artifacts/model.joblib`: featurizador, ensamble y nombre del embedder. El modelo guardado
  es el de TF-IDF + embeddings + sintaxis.
- `artifacts/corpus_index.npz`: oraciones `reference` únicas y sus embeddings.
- `reports/results.md` y `reports/results.json`: tabla de ablación en test, IC 95 % y
  McNemar contra la réplica del paper.

El test solo se mide al final. De la validación, una mitad aprende los pesos del ensamble
y la otra calibra la probabilidad y elige el umbral.

## API

```bash
uvicorn api.main:app --reload --port 8000
```

| Método | Ruta | Entrada | Salida |
| --- | --- | --- | --- |
| GET | `/api/health` | — | embedder, tamaño del corpus, umbral, coseno mínimo |
| POST | `/api/search` | `{"text"}` | probabilidad global y `matches[]` contra el corpus |
| POST | `/api/compare` | `{"text_a", "text_b"}` | igual; las oraciones de `text_b` reemplazan al corpus |

Un texto de más de 5000 caracteres responde 413. Variables de entorno opcionales:
`MODEL_PATH`, `INDEX_PATH`, `STATIC_DIR`, `MAX_CHARS` (5000), `MIN_COSINE` (0.5 con
Sentence-BERT, 0 con LSA) y `MIN_SHOW` (0.4, probabilidad mínima para listar una oración).

## Predecir un par

```bash
PYTHONPATH=src python -c "
from plagio.predict import predict
print(predict('A boy is skateboarding.', 'A kid rides a skateboard.'))
"
# {'probability': ..., 'is_copy': True o False, 'threshold': ...}
```

Con `sbert:` hace falta `sentence-transformers`. La primera vez descarga el modelo.

## Datos y sintaxis externos

1. Copiar `train.csv`, `val.csv` y `test.csv` a `data/real/`. Columnas: `id`, `reference`,
   `input`, `label` (1 = copia, 0 = no copia), en UTF-8 y con encabezado. Si algo no coincide,
   `data.py` dice qué está mal.
2. Reemplazar `src/plagio/syntax_features.py`. Tiene que conservar
   `extract_syntax_features(reference, input) -> dict[str, float]` y la lista `SYNTAX_KEYS`.

## Notas

- Sentence-BERT en CPU es lento con el dataset completo (~367 mil pares). Conviene la primera
  pasada en GPU; los embeddings quedan en `artifacts/emb_cache/`.
- El SVC con kernel RBF de la réplica del paper no escala: se entrena con 20 mil pares.
  El ensamble propio usa LinearSVC calibrado.
- El corpus real son descripciones cortas de fotos en inglés. Fuera de ese tipo de oración
  el modelo es menos confiable, y el coseno mínimo de 0.5 es un valor inicial.
