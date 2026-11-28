#!/usr/bin/env bash
# One-command Cloud Run GPU deploy. Requires gcloud auth + APIs enabled.
#
# Usage:
#   ./deploy.sh                          # uses defaults below
#   PROJECT_ID=... REGION=... ./deploy.sh
#
# On first run, also creates the GCS bucket used to cache preprocessed
# templates across pod instances.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-asia-south1}"                # Mumbai — closest to India users
SERVICE="${SERVICE:-face-swap}"
IMAGE="${IMAGE:-${REGION}-docker.pkg.dev/${PROJECT_ID}/face-swap/${SERVICE}:latest}"
BUCKET="${BUCKET:-${PROJECT_ID}-face-swap-templates}"
REPO="${REPO:-face-swap}"

if [ -z "${PROJECT_ID}" ]; then
  echo "PROJECT_ID not set and no default gcloud project"; exit 1
fi

echo "[1/6] Enabling APIs..."
gcloud services enable \
    run.googleapis.com \
    artifactregistry.googleapis.com \
    storage.googleapis.com \
    cloudbuild.googleapis.com \
    --project "${PROJECT_ID}"

echo "[2/6] Ensuring Artifact Registry repo ${REPO} in ${REGION}..."
gcloud artifacts repositories describe "${REPO}" \
    --location="${REGION}" --project="${PROJECT_ID}" 2>/dev/null \
  || gcloud artifacts repositories create "${REPO}" \
      --repository-format=docker --location="${REGION}" \
      --description="face-swap Cloud Run images" \
      --project="${PROJECT_ID}"

echo "[3/6] Ensuring GCS bucket ${BUCKET}..."
gcloud storage buckets describe "gs://${BUCKET}" --project="${PROJECT_ID}" 2>/dev/null \
  || gcloud storage buckets create "gs://${BUCKET}" \
      --location="${REGION}" --project="${PROJECT_ID}"

echo "[4/6] Building image (Cloud Build, linux/amd64)..."
gcloud builds submit \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --tag "${IMAGE}" \
    --timeout=1800s

echo "[5/6] Deploying to Cloud Run..."
# Cloud Run GPU flags:
#   --gpu 1  --gpu-type nvidia-l4
#   --no-cpu-throttling (Cloud Run GPU requires always-on CPU)
#   --concurrency 1 so each container serves one request at a time
#   --min-instances 0 for scale-to-zero (change to >=1 for zero cold start)
gcloud run deploy "${SERVICE}" \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --image="${IMAGE}" \
    --gpu=1 \
    --gpu-type=nvidia-l4 \
    --no-gpu-zonal-redundancy \
    --no-cpu-throttling \
    --cpu=8 \
    --memory=16Gi \
    --concurrency=1 \
    --min-instances=0 \
    --max-instances=20 \
    --timeout=900 \
    --port=8080 \
    --set-env-vars="GCS_BUCKET=${BUCKET}" \
    --allow-unauthenticated

echo "[6/6] Done."
gcloud run services describe "${SERVICE}" --region="${REGION}" --project="${PROJECT_ID}" \
    --format='value(status.url)'
