#!/usr/bin/env bash
# Example: preprocess a template video against the deployed Cloud Run service.
#
# Usage:
#   ./preprocess.sh <service_url> <template_id> <video_url> <target_face_url>
#
# Example:
#   ./preprocess.sh https://face-swap-xxx-uc.a.run.app \
#        dinein_m \
#        https://cdn.example/dinein.mp4 \
#        https://cdn.example/dinein_face_ref.jpg

set -euo pipefail
SERVICE_URL="$1"
TEMPLATE_ID="$2"
VIDEO_URL="$3"
TARGET_FACE_URL="$4"

curl -X POST "${SERVICE_URL%/}/preprocess" \
    -H 'Content-Type: application/json' \
    -d "{
      \"template_id\": \"${TEMPLATE_ID}\",
      \"video_url\": \"${VIDEO_URL}\",
      \"target_face_url\": \"${TARGET_FACE_URL}\"
    }"
