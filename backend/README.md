# Bloque de ML: detector de infracciones de derechos de autor en texto

Responsable: Alberto. Clasifica pares de oraciones (`reference`, `input`) como copia (1) o no copia (0)
y devuelve una probabilidad calibrada.

## Estructura

```
src/plagio/
  data.py             carga y valida el formato acordado con Sergio
  dummy.py            datos de prueba con el mismo formato
  syntax_features.py  DUMMY: aquí va la función real de Sergio
  embeddings.py       Sentence-BERT (con caché) o sustituto "lsa" sin internet
  features.py         features de pares: |A-B|, A*B, coseno, Jaccard, sintaxis
  baseline.py         réplica del sistema del paper
  models.py           clasificadores, ensamble ponderado, calibración y umbral
  evaluation.py       métricas, bootstrap y McNemar
  predict.py          predict(reference, input) para un par de oraciones
  search.py           texto contra el corpus: candidatas, probabilidad y fragmentos
scripts/
  make_dummy_data.py  genera data/dummy/
  train.py            pipeline completo + reporte
  build_index.py      índice del corpus para la búsqueda
```

## Uso

```bash
pip install -r requirements.txt

# 1. Prueba con datos dummy (sin internet, ~1 min)
python scripts/make_dummy_data.py
python scripts/train.py --data-dir data/dummy --embedder lsa

# 2. Con los datos reales de Sergio (ponerlos en data/real/)
python scripts/train.py --data-dir data/real --embedder sbert:all-mpnet-base-v2
```

Salidas: `artifacts/model.joblib` (modelo final) y `reports/results.md` / `results.json`
(tabla de ablación, IC 95 %, McNemar contra el paper).

## Cuando lleguen las cosas de Sergio

1. **Datos:** copiar `train.csv`, `val.csv` y `test.csv` a `data/real/`. Si el formato no
   coincide, `data.py` dice exactamente qué está mal.
2. **Features sintácticas:** reemplazar `src/plagio/syntax_features.py` por su archivo. Solo
   debe respetar `extract_syntax_features(reference, input) -> dict[str, float]` y la lista
   `SYNTAX_KEYS` con sus llaves.

## Para Ayetza

```python
from plagio.predict import predict
predict("A boy is skateboarding on a bridge.", "A kid rides a skateboard on a bridge.")
# {'probability': 0.99, 'is_copy': True, 'threshold': 0.88}
```

Con `sbert:` el servidor necesita `sentence-transformers` y descarga el modelo la primera vez.

## App completa

La búsqueda en el corpus (`src/plagio/search.py`), la API (`api/main.py`) y el Docker se
explican en el README de la raíz del repo.

## Notas importantes

- **Los resultados con datos dummy no significan nada**: solo prueban que todo corre.
- **Sentence-BERT en CPU es lento** con ~367 mil pares (~734 mil oraciones). Correr la primera
  vez en Colab con GPU; los embeddings quedan en `artifacts/emb_cache/`.
- **SVC del baseline**: el SVC con kernel RBF no escala al dataset completo, así que se entrena
  con una submuestra de 20 mil pares (`svc_max_samples`). En nuestro ensamble usamos
  LinearSVC calibrado. Mencionarlo en el reporte.
- **Validación**: la mitad A aprende los pesos del ensamble y la mitad B calibra la probabilidad
  y elige el umbral (ROC/Youden). El test solo se usa al final.

## Pendientes (con datos reales)

- [ ] Ajustar hiperparámetros (`model_zoo` en `models.py`), por ejemplo con `RandomizedSearchCV`.
- [ ] Comparar `--threshold youden` contra `--threshold f1`.
- [ ] Ablación de cada feature sintáctica por separado (sintaxis vs. sinónimos).
- [ ] Gráficas para el reporte: curva ROC y curva de calibración.
