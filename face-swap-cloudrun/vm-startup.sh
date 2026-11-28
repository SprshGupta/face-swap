#!/bin/bash
# Startup script for a GPU-enabled VM in asia-south1.
# Pulls the face-swap container image and runs it on port 8080.
set -e
exec > /var/log/startup.log 2>&1

echo "[$(date)] configuring docker auth for Artifact Registry..."
gcloud auth configure-docker asia-southeast1-docker.pkg.dev --quiet

echo "[$(date)] pulling image..."
docker pull asia-southeast1-docker.pkg.dev/whilter-production/face-swap/face-swap:latest

echo "[$(date)] starting container..."
docker run -d --gpus all -p 8080:8080 \
  -e GCS_BUCKET=whilter-production-face-swap-templates \
  -e PYTHONUNBUFFERED=1 \
  --restart=unless-stopped \
  --name face-swap \
  asia-southeast1-docker.pkg.dev/whilter-production/face-swap/face-swap:latest

echo "[$(date)] startup complete."
