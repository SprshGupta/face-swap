#!/usr/bin/env bash
# Example: run one cached swap against the deployed Cloud Run service.
#
# Usage:
#   ./invoke.sh <service_url> <template_id> <source_face_url> [output.mp4]
#
# With segments:
#   ./invoke.sh <service_url> dinein_m https://cdn.example/user.png out.mp4 \
#       '[{"start":2.0,"end":5.0},{"start":7.0,"end":12.0}]'

set -euo pipefail
SERVICE_URL="$1"
TEMPLATE_ID="$2"
SOURCE_FACE_URL="$3"
OUT="${4:-out.mp4}"
SEGMENTS="${5:-null}"

curl -X POST "${SERVICE_URL%/}/swap-cached" \
    -H 'Content-Type: application/json' \
    -d "{
      \"template_id\": \"${TEMPLATE_ID}\",
      \"source_face_url\": \"${SOURCE_FACE_URL}\",
      \"enhance\": false,
      \"segments\": ${SEGMENTS}
    }" \
    --output "${OUT}" \
    --dump-header /dev/stderr

echo
echo "wrote ${OUT}"
