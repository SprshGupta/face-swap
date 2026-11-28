# face-swap on Cloud Run GPU (L4, `asia-south1`)

Same face-swap pipeline as the Modal deploy, running on GCP Cloud Run with an
L4 GPU in Mumbai. Goal: **lower per-swap cost** while keeping (or improving)
per-user latency by moving the region physically closer to Indian users.

## Cost comparison at a glance

| Path | GPU | Rate | 15 s + CF (warm) | 15 s + CF, 8 s segments | 15 s fast, 8 s segments |
|---|---|---|---|---|---|
| Modal T4 (current) | T4 | $0.59/hr | $0.076 | $0.042 | $0.013 |
| **Cloud Run L4 (this deploy)** | L4 | **$0.84/hr** | **~$0.050** | **~$0.028** | **~$0.010** |
| Modal A10G | A10G | $1.15/hr | $0.085 | ~$0.046 | ~$0.021 |

Why cheaper despite the higher hourly rate: L4 is meaningfully faster than T4
for CodeFormer / inswapper (Ada Lovelace, more tensor cores). Every workload
tested here is roughly 1.5–2× faster on L4, so per-swap cost drops even though
the per-hour rate is ~40 % higher.

Plus **`asia-south1`** shaves ~200 ms off every round trip vs Modal's US regions.

## What's in this folder

```
face-swap-cloudrun/
├── Dockerfile              # CUDA + cuDNN + our deps + models
├── main.py                 # FastAPI service, same endpoint shapes as Modal
├── restoration.py          # symlink to ../restoration.py
├── models/                 # symlink to ../models (inswapper_128.onnx)
├── CodeFormer/             # symlink to ../CodeFormer (weights + vendored libs)
├── insightface_models/     # symlink to ../insightface_models (buffalo_l)
├── deploy.sh               # one-command deploy (builds + pushes + runs)
├── preprocess.sh           # example: cache a template
├── invoke.sh               # example: run a cached swap
└── README.md
```

## Prereqs

- **GCP project** with billing on
- **gcloud CLI** logged in (`gcloud auth login`) with the target project set
- **L4 GPU quota** in `asia-south1` (request via IAM & Admin → Quotas if 0)
- Docker not required — Cloud Build handles the build remotely

## Deploy

```bash
cd face-swap-cloudrun
./deploy.sh
```

The script:

1. Enables Cloud Run, Artifact Registry, Cloud Storage, Cloud Build
2. Creates Artifact Registry repo `face-swap` in `asia-south1`
3. Creates the GCS bucket `<project>-face-swap-templates` for template cache
4. Cloud-Builds the image and pushes to Artifact Registry
5. Deploys Cloud Run service `face-swap` with 1× L4 GPU

Prints the service URL on success. Typical first deploy: ~15–20 min (image
build + push is the slow part; ~1.5 GB of models).

Override defaults with env vars:

```bash
PROJECT_ID=my-proj REGION=us-central1 SERVICE=face-swap-dev ./deploy.sh
```

## Endpoints

Same shape as the Modal deploy — client code stays identical:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | liveness check |
| `/preprocess` | POST | one-time per template video |
| `/swap-cached` | POST | per-user swap against a preprocessed template |
| `/swap` | POST | uncached (upload video every request) |
| `/templates` | GET | list cached templates |

### Preprocess a template

```bash
curl -X POST "${SERVICE_URL}/preprocess" \
    -H 'Content-Type: application/json' \
    -d '{
      "template_id": "dinein_m",
      "video_url":       "https://cdn.example/dinein.mp4",
      "target_face_url": "https://cdn.example/dinein_face_ref.jpg"
    }'
```

Or use `./preprocess.sh $SERVICE_URL dinein_m <video_url> <face_url>`.

### Run a cached swap (per-user request)

```bash
curl -X POST "${SERVICE_URL}/swap-cached" \
    -H 'Content-Type: application/json' \
    -d '{
      "template_id":     "dinein_m",
      "source_face_url": "https://cdn.example/user.png",
      "enhance":         false,
      "segments":        [{"start":2,"end":5},{"start":7,"end":12}]
    }' \
    --output out.mp4
```

Or `./invoke.sh $SERVICE_URL dinein_m https://cdn.example/user.png out.mp4`.

Output is raw `video/mp4` in the body. Timing details in `X-Timing` response
header (JSON).

## Knobs to tune in `deploy.sh`

| Flag | Default | What it controls |
|---|---|---|
| `--gpu-type` | `nvidia-l4` | try `nvidia-a100-40gb` for ~3× faster, ~4× per-hour cost |
| `--min-instances` | `0` | scale-to-zero; set `1` to eliminate cold start (adds ~$20/day floor) |
| `--max-instances` | `20` | throughput cap during bursts (raise to 100+ with GCP support) |
| `--concurrency` | `1` | one GPU per request; leave alone unless you know the batching story |
| `--timeout` | `900` | per-request timeout in seconds |

## Auth to the endpoint

Deployed with `--allow-unauthenticated` for testing convenience. For real
production usage add:

- `--no-allow-unauthenticated` + an IAM invoker role for your chat backend, or
- API-key header check in `main.py`, or
- Cloud IAP / API Gateway in front

## Cleanup

```bash
gcloud run services delete face-swap --region=asia-south1
gcloud storage rm --recursive gs://${PROJECT_ID}-face-swap-templates
# optional: also delete the container image
gcloud artifacts docker images delete \
    asia-south1-docker.pkg.dev/${PROJECT_ID}/face-swap/face-swap
```
