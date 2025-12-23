# OCR Tester (FastAPI + PaddleOCR) — Deploy a Cloud Run (Free Tier)

Este bundle contiene:
- app.py (FastAPI) + index.html (UI)
- Dockerfile (Cloud Run)
- requirements.txt

## 1) Prerrequisitos
- Tener un proyecto en Google Cloud y una cuenta de facturación asociada (para acceder al Free Tier).
- Tener instalado `gcloud` (o usar Cloud Shell).

## 2) Deploy rápido (recomendado)
Desde la carpeta del proyecto (donde está el Dockerfile):

```bash
gcloud auth login
gcloud config set project PROJECT_ID

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy ocr-tester \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --cpu 1 \
  --memory 2Gi \
  --concurrency 1 \
  --max-instances 1
```

Al terminar, `gcloud` imprimirá la URL pública del servicio.

## 3) Probar
- Abrir la URL en el navegador (sirve index.html desde `/`).
- Ver health: `/health`
- API: `POST /api/ocr` con `multipart/form-data` (file, lang, enhance, max_side)

## 4) Notas
- PaddleOCR descargará modelos la primera vez (cold start más lento).
- Si el primer arranque falla por timeout, re-deploy con CPU boost y más memoria:

```bash
gcloud run deploy ocr-tester \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --cpu 2 \
  --memory 4Gi \
  --concurrency 1 \
  --max-instances 1 \
  --cpu-boost
```

Luego puedes volver a bajar a 1 CPU / 2Gi si ya cacheó modelos (depende de la revisión).
