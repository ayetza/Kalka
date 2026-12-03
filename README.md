# Kalka

El usuario pega un texto y Kalka le dice qué porcentaje parece copiado, qué oraciones y de dónde.

El modelo vive en `backend/`. Esta página es la app completa: el front, cómo levantarla en local y cómo meterla en una imagen.

## Cómo funciona

1. El texto se divide en oraciones.
2. Cada oración se compara contra el corpus (MIT Plagiarism Detection Dataset) por similitud coseno de embeddings y se queda con 10 candidatas.
3. El ensamble da la probabilidad calibrada de copia de cada par y se elige la más alta.
4. Si ninguna candidata supera el coseno mínimo (0.5 con Sentence-BERT), la oración cuenta como 0 %.
5. El porcentaje global es el promedio de las oraciones, ponderado por número de palabras. Los fragmentos copiados se resaltan en las dos.

El detalle del entrenamiento, los datos y la API está en [`backend/README.md`](backend/README.md).

## Estructura

```
frontend/     Next.js. Se exporta a un sitio estático; la página corre en el navegador.
backend/      entrenamiento, índice del corpus y FastAPI
Dockerfile    front + API + modelo en una sola imagen, puerto 7860
```

Sin `NEXT_PUBLIC_API_URL` el front no llama al modelo: usa datos de demo (`frontend/lib/mock.ts`) y lo avisa en pantalla.

## Probar solo el front

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000, en modo demo
```

## Correr con el modelo

Hacen falta `backend/artifacts/model.joblib` y `backend/artifacts/corpus_index.npz`. Cómo generarlos, en el README del backend. El orden es entrenar, construir el índice y después fijar en `backend/requirements-api.txt` las versiones con las que se guardó el modelo:

```bash
pip freeze | grep -iE "^(numpy|scipy|pandas|scikit-learn|lightgbm|xgboost|joblib)=="
```

Dos terminales:

```bash
# API
cd backend && source .venv/bin/activate
pip install -r requirements-api.txt
uvicorn api.main:app --reload --port 8000

# Front
cd frontend
# en .env.local, copiado de .env.example:
#   NEXT_PUBLIC_API_URL=http://localhost:8000/api
npm run dev          # http://localhost:3000
```

| Método | Ruta | Entrada |
| --- | --- | --- |
| GET | `/api/health` | — |
| POST | `/api/search` | `{"text"}` contra el corpus |
| POST | `/api/compare` | `{"text_a", "text_b"}`; las oraciones de `text_b` reemplazan al corpus |

## Docker

Antes del build tienen que existir los dos artefactos. La imagen exporta el front, lo sirve junto con la API y descarga `all-mpnet-base-v2` durante la construcción, con PyTorch de CPU.

```bash
docker build -t kalka .
docker run -p 7860:7860 kalka        # http://localhost:7860
```

Dentro del contenedor el front llama a `/api` en el mismo servidor.

`model.joblib` y `corpus_index.npz` son grandes. `.gitattributes` ya los marca para Git LFS. `backend/artifacts/` está en `.gitignore`, así que Docker los lee del disco; para subirlos al remoto hay que dejar de ignorar esos dos archivos.

## Hugging Face Spaces

1. Crear un Space de tipo Docker, CPU básico.
2. Subir el repo con los dos artefactos en Git LFS.
3. Al inicio de este README, el encabezado que pide Spaces:

```yaml
---
title: Kalka
sdk: docker
app_port: 7860
---
```

Spaces construye la imagen solo. La app queda en `https://huggingface.co/spaces/<usuario>/kalka`.

## Limitaciones

- El corpus son descripciones cortas de fotos en inglés. Con textos técnicos o literarios el modelo es menos confiable.
- El coseno mínimo de 0.5 es un punto de partida: conviene revisarlo con ejemplos reales.
- Los números que salen de `data/dummy` solo comprueban que el pipeline corre.
