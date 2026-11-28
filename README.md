# Face Swap: Video Face and Head Swap Pipeline

Swap faces in videos, keeping the identity, matching the skin tone and leaving hands and objects in front of the face untouched. Runs as a local CLI, as serverless GPU endpoints on Modal, or as a Cloud Run GPU service.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-GPU-005CED)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Modal](https://img.shields.io/badge/Deploy-Modal-black)
![Cloud Run](https://img.shields.io/badge/Deploy-GCP%20Cloud%20Run-4285F4?logo=googlecloud&logoColor=white)

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Tech Stack](#tech-stack)
4. [Architecture](#architecture)
5. [Directory Structure](#directory-structure)
6. [File Reference](#file-reference)
7. [Getting Started](#getting-started)
8. [How to Run](#how-to-run)
9. [Usage / API Reference](#usage--api-reference)
10. [Configuration](#configuration)
11. [Deployment](#deployment)
12. [Troubleshooting / Notes](#troubleshooting--notes)
13. [Credits / License](#credits--license)

---

## Overview

The pipeline takes a **template video**, a **reference photo of the person to replace**, and a **photo of the new identity**. It finds the matching face in every frame by ArcFace cosine similarity, swaps it, restores it, blends it back in and re-encodes the video with the original audio.

It was built for personalised marketing videos, where one template video is rendered many times with different end-user faces. That use case explains the **template caching** design: face detection for a template runs once, and each user request only does the swap.

The repository holds several deployment variants of the same core:

| Variant | Folder | Runtime |
|---|---|---|
| Local CLI (inswapper + CodeFormer) | repository root | CPU or CUDA, Docker optional |
| Production serverless API (hyperswap / inswapper, XSeg, GPEN / CodeFormer) | `face-swap-modal/` | Modal (L4 GPU) |
| Cloud Run GPU service | `face-swap-cloudrun/` | GCP Cloud Run (L4, `asia-south1`) |
| Minimal "image swap in a frame loop" script | `face-swap-video-frames/` | Local CPU / CUDA / CoreML |
| FaceFusion-based async job API + ComfyUI FLUX.2 Klein nodes | `face-swap/` (nested git repo) | Modal / ComfyUI |

## Key Features

- **Identity-matched swapping:** only the face that matches a reference embedding (cosine similarity above `match_threshold`) is replaced, so other people in the frame are left alone.
- **Time-segmented swaps:** `swaps:` entries in the config swap different identities in different time windows (`start`/`end` seconds).
- **Two swapper back-ends:** `inswapper_128` (strong identity transfer) and `hyperswap_1a_256` (256 px native, more photoreal), chosen per request with `pipeline`.
- **Realism layers (Modal API):**
  - pixel-boost: polyphase tiling at 512 px through the 256 px model
  - temporal landmark stabilisation, which removes face "swimming"
  - LAB Reinhard colour transfer, which hides the pasted-patch look
- **Occlusion-aware blending:** an XSeg soft mask keeps hands, food, cups and mics in front of the face.
- **Face restoration:** CodeFormer (vendored `basicsr`/`facelib`) or GPEN-BFR-512, with adjustable fidelity.
- **Head-swap mode** (`head_swap.py`): a full-crop soft mask that removes inswapper's ~12–15 px edge erosion, so more of the forehead and jaw gets swapped.
- **Template cache:** `/preprocess` stores per-frame detections once, on a Modal Volume or in GCS, and `/swap-cached` reuses them for every user.
- **Audio preserved:** ffmpeg re-muxes the original audio track into the output.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 / 3.12 (`requires-python >=3.11,<3.13`) |
| Face detection / embedding | InsightFace `buffalo_l` (SCRFD + ArcFace) |
| Face swapping | `inswapper_128.onnx`, `hyperswap_1a_256.onnx` (FaceFusion assets) via ONNX Runtime (CPU / CUDA) |
| Occlusion mask | XSeg (`xseg_3.onnx`) |
| Restoration | CodeFormer (PyTorch, vendored `basicsr`/`facelib`), GPEN-BFR-512 (ONNX), optional Real-ESRGAN |
| Video I/O | ffmpeg / ffprobe, OpenCV, `imageio-ffmpeg` |
| API | FastAPI (Modal `fastapi_endpoint` / `asgi_app`, Cloud Run) |
| Serverless GPU | Modal (L4 / A10G), GCP Cloud Run with L4, Cloud Build, Artifact Registry, GCS |
| Packaging | `uv` (`pyproject.toml` + `uv.lock`), Docker (CPU and CUDA images) |
| Diffusion tooling (sub-project) | ComfyUI custom nodes for FLUX.2 Klein |

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        V[Template video]
        T[Reference face<br/>person to replace]
        S[Source face<br/>new identity]
    end
    V --> X[ffmpeg: extract frames + audio]
    T --> E1[buffalo_l embedding]
    S --> E2[buffalo_l source face]
    X --> D[Per-frame detection<br/>SCRFD + ArcFace]
    D -->|cosine sim >= threshold| M[Matched face]
    E1 --> M
    M --> SW[Swap<br/>inswapper_128 or hyperswap_1a_256]
    E2 --> SW
    SW --> C[LAB colour transfer<br/>+ landmark stabilisation]
    C --> R[Restore<br/>CodeFormer / GPEN]
    R --> O[XSeg occluder blend]
    O --> ENC[ffmpeg encode + original audio]
    ENC --> OUT[(Output MP4)]
    D -. cached per template .-> CACHE[(Modal Volume / GCS)]
```

**How it works.**
1. The video is split into PNG frames with ffmpeg and the audio is extracted.
2. For every frame inside an active swap segment, `buffalo_l` detects faces. The face whose embedding best matches the reference face (above `match_threshold`) is selected.
3. The swapper paints the source identity onto that face's aligned crop, which is pasted back with an inverse affine transform and a feathered mask.
4. Optional colour transfer, restoration and XSeg occlusion blending run next.
5. The frames are re-encoded with the original audio.

In the API variants, steps 1–2 are cached per template (`/preprocess`), so each user request only runs steps 3–5.

## Directory Structure

```text
face-swap/
├── README.md                     # this file
├── .gitignore                    # excludes models, media, outputs, secrets, local configs
├── .dockerignore                 # keeps renders / test media / scratch configs out of images
├── pyproject.toml                # uv project: insightface, onnxruntime, opencv, torch, CodeFormer deps
├── uv.lock                       # locked dependency set for `uv sync --frozen`
├── face_swap.py                  # ▶ CLI: config-driven video face swap (inswapper_128 + CodeFormer)
├── head_swap.py                  # ▶ CLI: same flow with a full-crop "head" paste-back mask
├── restoration.py                # CodeFormer / Real-ESRGAN wrapper (adapted from haofanwang/inswapper)
├── Dockerfile                    # CPU benchmark image (python:3.12-slim + uv); expects local models/ + test media
├── Dockerfile.gpu                # CUDA 12.4 / cuDNN 9 image with onnxruntime-gpu; expects local models/ + test media
├── bench.sh                      # ▶ in-container benchmark: runs face_swap.py on bench configs, prints timings
├── table.md                      # pipeline evolution notes (branch-by-branch technique summary)
├── table.html                    # HTML rendering of table.md
│
├── face-swap-modal/              # production serverless API on Modal (L4)
│   ├── README.md                 # deploy / test / bench instructions and cost knobs
│   ├── modal_app.py              # ▶ Modal app: FaceSwap class + HTTP endpoints + `test`/`bench` entrypoints
│   ├── batch.py                  # ▶ fires N swap jobs in parallel against the Modal class and times them
│   └── face-swap.postman_collection.json  # Postman collection for the HTTP endpoints ({{workspace}} variable)
│
├── face-swap-cloudrun/           # same API on GCP Cloud Run with an L4 GPU
│   ├── README.md                 # cost comparison, deploy and endpoint docs
│   ├── Dockerfile                # CUDA image with models baked in
│   ├── main.py                   # ▶ FastAPI service: /health /preprocess /swap-cached /swap /templates
│   ├── deploy.sh                 # ▶ enables APIs, creates AR repo + GCS bucket, Cloud Build, deploys
│   ├── preprocess.sh             # ▶ example: cache a template on the deployed service
│   ├── invoke.sh                 # ▶ example: run a cached swap (optionally with time segments)
│   ├── vm-startup.sh             # startup script for a plain GPU VM alternative (runs the image on :8080)
│   └── .dockerignore
│
├── face-swap-video-frames/       # minimal reference implementation, no batching / caching / HTTP
│   ├── README.md                 # explains the "image swap in a for-loop" design
│   ├── swap_video.py             # ▶ CLI: --enhance (CodeFormer) and --occlusion (XSeg) per frame
│   └── .gitignore
│
└── face-swap/                    # NESTED GIT REPO (own remote and branches), see "Sub-projects"
    ├── README.md                 # ComfyUI FLUX.2 Klein node documentation
    ├── LICENSE                   # MIT (upstream ComfyUI-Flux2Klein-Enhancer)
    ├── pyproject.toml            # Comfy Registry metadata for the node pack
    ├── __init__.py               # registers the ComfyUI nodes
    ├── identity_feature_transfer.py, identity_guidance.py, multi_reference_latent.py,
    │   flux2_klein_*.py, flux2_sectioned_encoder.py, Flux2klein_Ksampler_exp.py
    │                             # FLUX.2 Klein conditioning / reference-latent / sampler nodes
    ├── example_workflow/         # ComfyUI workflow JSONs + a pipeline diagram PNG
    ├── faceswap_api/             # FaceFusion 3.3.2 video face-swap API on Modal (async jobs)
    │   ├── README.md
    │   ├── modal_app.py          # ▶ Modal ASGI app: /preprocess /swap /jobs/{id} ...
    │   ├── engine.py             # FaceFusion-driven preprocessing + swap engine
    │   └── utils.py              # download / helper utilities
    └── tests/
        ├── pytest.ini
        └── test_faceswap_engine.py   # ▶ unit tests for faceswap_api.engine
```

Runtime assets are **not** in the folder. Create them yourself (see [Getting Started](#getting-started)); they are git-ignored:
`models/` (ONNX weights), `CodeFormer/CodeFormer/` (vendored CodeFormer code + weights), `insightface_models/` (buffalo_l), and your own videos and face images.

## File Reference

▶ marks an entry point.

| File | Purpose | How / when to run |
|---|---|---|
| ▶ `face_swap.py` | Config-driven video face swap: inswapper_128 + optional CodeFormer | `uv run python face_swap.py -c config.yaml [--keep-workdir]` |
| ▶ `head_swap.py` | Same pipeline with a wider full-crop paste mask | `uv run python head_swap.py -c config.head.yaml` |
| `restoration.py` | CodeFormer restoration helpers. Auto-downloads weights into `CodeFormer/CodeFormer/weights/` | Imported by the CLIs and the Modal / Cloud Run apps |
| ▶ `bench.sh` | Benchmark inside the CPU Docker image | `docker run ... bash bench.sh` |
| `Dockerfile` / `Dockerfile.gpu` | CPU / CUDA images for benchmarking | `docker build -f Dockerfile.gpu -t face-swap:gpu .` |
| ▶ `face-swap-modal/modal_app.py` | Production Modal app (HTTP endpoints, template cache, hyperswap pipeline) | `modal deploy modal_app.py` / `modal run modal_app.py::test ...` |
| ▶ `face-swap-modal/batch.py` | Parallel batch runner and timer | `modal run batch.py` (edit `JOBS` first) |
| ▶ `face-swap-cloudrun/main.py` | FastAPI service for Cloud Run | Built and deployed by `deploy.sh`. Locally: `python main.py` (port `$PORT`, default 8080) |
| ▶ `face-swap-cloudrun/deploy.sh` | One-command GCP deploy | `PROJECT_ID=... ./deploy.sh` |
| ▶ `face-swap-cloudrun/preprocess.sh` / `invoke.sh` | curl examples against the deployed service | `./preprocess.sh <url> <template_id> <video_url> <target_face_url>` |
| ▶ `face-swap-video-frames/swap_video.py` | Minimal per-frame swap CLI | `python swap_video.py --input in.mp4 --output out.mp4 --src-face me.png` |
| ▶ `face-swap/faceswap_api/modal_app.py` | FaceFusion async-job API | `modal deploy faceswap_api/modal_app.py` (from `face-swap/face-swap/`) |
| ▶ `face-swap/tests/test_faceswap_engine.py` | Unit tests for the FaceFusion engine | `python -m pytest -c tests/pytest.ini --rootdir tests tests` |
| `table.md` / `table.html` | Technique evolution notes | Read only |

## Getting Started

### Prerequisites

| Requirement | Version / notes |
|---|---|
| Python | 3.11 or 3.12 |
| [uv](https://docs.astral.sh/uv/) | Any recent version (used by `pyproject.toml` / `uv.lock`) |
| ffmpeg + ffprobe | On `PATH` |
| GPU (optional) | NVIDIA + CUDA 12.x for `USE_GPU=1`. CodeFormer falls back to CPU (MPS is intentionally disabled) |
| Modal CLI | `pip install modal && modal token new` (Modal variants only) |
| gcloud CLI | Logged in, with L4 quota in the target region (Cloud Run variant only) |

### Install

```bash
git clone <your-fork-url> face-swap
cd face-swap
uv sync                      # creates .venv from pyproject.toml / uv.lock
```

### Models and vendored code

```bash
mkdir -p models
# inswapper_128 (InsightFace swapper) - obtain inswapper_128.onnx and place it in models/
# hyperswap + GPEN + XSeg (used by face-swap-modal and swap_video.py --occlusion)
curl -L -o models/hyperswap_1a_256.onnx \
  https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx
curl -L -o models/gpen_bfr_512.onnx \
  https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gpen_bfr_512.onnx
# xseg_3.onnx - from the FaceFusion assets releases, into models/

# CodeFormer code (restoration.py imports basicsr/facelib from here);
# weights are downloaded automatically on first use by restoration.check_ckpts()
mkdir -p CodeFormer && git clone https://github.com/sczhou/CodeFormer CodeFormer/CodeFormer
```

`buffalo_l` is downloaded by InsightFace on first use, into `~/.insightface/models`. The Docker images and the Modal app instead copy a local `insightface_models/` folder into that location, so populate `insightface_models/buffalo_l/` before building them.

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `USE_GPU` | No | `1` uses `CUDAExecutionProvider` for ONNX Runtime (default `0` = CPU) |
| `USE_COREML` | No | `1` uses CoreML on Apple Silicon (`swap_video.py` only) |
| `GCS_BUCKET` | Cloud Run: yes | Bucket for the template cache. Without it `/preprocess` and `/swap-cached` fail |
| `MODEL_ROOT` | No | Root that contains `models/` (Cloud Run, default `/app`) |
| `PORT` | No | Cloud Run listen port (default `8080`) |
| `PROJECT_ID`, `REGION`, `SERVICE`, `IMAGE`, `BUCKET` | `deploy.sh` | GCP deploy overrides. Defaults: gcloud project, `asia-south1`, `face-swap`, Artifact Registry path, `<project>-face-swap-templates` |

## How to Run

### 1. Local CLI (`face_swap.py`)

Create a `config.yaml` (it is git-ignored). See [Configuration](#configuration) for the schema. Then run:

```bash
uv run python face_swap.py -c config.yaml
USE_GPU=1 uv run python face_swap.py -c config.yaml --keep-workdir   # GPU, keep extracted frames
```

### 2. Head-swap mode (`head_swap.py`)

```bash
uv run python head_swap.py -c config.head.yaml
```

### 3. Minimal frame-loop script (`face-swap-video-frames/swap_video.py`)

```bash
cd face-swap-video-frames
python swap_video.py --input in.mp4 --output out.mp4 --src-face new_identity.png \
    --target-face person_to_replace.jpg --enhance --occlusion --threshold 0.25
```

Other flags: `--codeformer-fidelity`, `--full-face-mask`, `--mask-feather`, `--det-size`, `--det-thresh`, `--rescue-thresh`, `--carryover`, `--coreml`, `--keep-workdir`.

### 4. Docker benchmark images

`Dockerfile` and `Dockerfile.gpu` `COPY` local test media and model folders, so edit the `COPY` lines to point at your own files before building.

```bash
docker build -t face-swap:cpu .
docker run --rm -it face-swap:cpu bash bench.sh

docker build -f Dockerfile.gpu -t face-swap:gpu .
docker run --rm -it --gpus all face-swap:gpu bash
```

### 5. Modal API (`face-swap-modal/modal_app.py`)

```bash
cd face-swap-modal
modal deploy modal_app.py                                   # deploy all endpoints
modal run modal_app.py::test --video in.mp4 --source-face new.png --target-face ref.jpg --out modal_out.mp4 [--enhance]
modal run modal_app.py::bench --video in.mp4 --source-face new.png --target-face ref.jpg --n 3
modal run batch.py                                          # parallel batch (edit JOBS first)
modal app stop face-swap                                    # stop billing
```

### 6. Cloud Run (`face-swap-cloudrun/`)

```bash
cd face-swap-cloudrun
PROJECT_ID=my-proj ./deploy.sh
./preprocess.sh <service_url> <template_id> <video_url> <target_face_url>
./invoke.sh <service_url> <template_id> <source_face_url> out.mp4 '[{"start":2.0,"end":5.0}]'
```

### 7. FaceFusion async API + tests (`face-swap/`, nested repo)

```bash
cd face-swap                      # the nested repo
modal deploy faceswap_api/modal_app.py
python -m pytest -c tests/pytest.ini --rootdir tests tests
```

## Usage / API Reference

### Modal endpoints (`face-swap-modal/modal_app.py`)

Each endpoint has its own Modal URL of the form `https://<workspace>--<label>.modal.run`.

| Method | Label (path) | Description |
|---|---|---|
| GET | `health` | Liveness check |
| POST | `preprocess` | Build a template from `video_url` + `target_face_url` (stored on the `face-swap-templates` Volume) |
| POST | `preprocess-upload` | Same, with multipart file uploads |
| POST | `swap-cached` | Swap a user face into a cached template, returns `video/mp4` |
| POST | `swap-cached-parallel` | Cached swap fanned out across containers |
| POST | `swap-cached-upload` | Cached swap with multipart upload of the user face |
| POST | `swap` / `swap-upload` | Uncached swap: video + faces sent per request |
| GET | `templates` | List cached templates |

Example request to `swap-cached`:

```json
{
  "template_id": "my_template",
  "source_face_url": "https://example.com/user.png",
  "pipeline": "hyperswap",
  "pixel_boost": 512,
  "stabilize": true,
  "enhance": false,
  "preserve_occlusions": true,
  "match_threshold": 0.25,
  "segments": [{"start": 2.0, "end": 5.0}]
}
```

You can send `source_face_b64` instead of `source_face_url`. The response is the raw MP4 (`Content-Type: video/mp4`) with an `X-Timing` header.

### Cloud Run endpoints (`face-swap-cloudrun/main.py`)

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/preprocess` | Build and cache a template in GCS |
| POST | `/swap-cached` | Cached-template swap (optional `segments`) |
| POST | `/swap` | Uncached swap |
| GET | `/templates` | List cached templates |

### FaceFusion async API (`face-swap/faceswap_api/modal_app.py`)

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/preprocess` | `{video_url, target_face_url, template_id?}` → 202, builds a template |
| GET | `/templates/{template_id}` | Template status / metadata |
| GET | `/templates/{template_id}/reference_frame` | Reference frame image |
| POST | `/swap` | `{template_id, source_face_url, enhance, quality, swapper_model, ...}` → 202 + job id |
| GET | `/jobs/{job_id}` | Job status |
| GET | `/jobs/{job_id}/result` | Download the result |

## Configuration

`config.yaml` for `face_swap.py` / `head_swap.py` (keys read in `load_config` / `run`):

```yaml
input: input.mp4                 # required: template video
output: out/output.mp4           # required: output path
model: models/inswapper_128.onnx # required: swapper model
match_threshold: 0.25            # cosine-sim threshold to accept a face as "the person to replace"
fps: source                      # "source" or a number
det_size: 640                    # detector input size
enhance:
  enabled: true                  # CodeFormer restoration on swapped frames
  codeformer_fidelity: 0.7       # 0 = more restoration, 1 = more faithful to input
swaps:                           # required: one or more time segments
  - start: 0.0
    end: 6.0
    from: new_identity.png       # face to paint on
    to: person_to_replace.jpg    # reference face used for identity matching
```

Modal tuning knobs live in the `@app.cls(...)` decorator in `face-swap-modal/modal_app.py`: `gpu`, `scaledown_window`, `min_containers` and `max_containers`.

## Deployment

- **Modal:** run `modal deploy face-swap-modal/modal_app.py`. The image is built on Modal from `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` and mounts the local `models/`, `CodeFormer/` and `insightface_models/` folders. Templates persist on the Modal Volume `face-swap-templates`.
- **GCP Cloud Run:** run `face-swap-cloudrun/deploy.sh`. It uses Cloud Build to push to Artifact Registry and deploys with an L4 GPU. Templates go to a GCS bucket.
- **Plain GPU VM:** `face-swap-cloudrun/vm-startup.sh` pulls and runs the same image on port 8080.

## Troubleshooting / Notes

- **"inswapper model not found":** `face_swap.py` exits if `model:` does not exist. Put `inswapper_128.onnx` in `models/`.
- **`ModuleNotFoundError: basicsr` / `facelib`:** `restoration.py` imports these from `CodeFormer/CodeFormer/`. Clone CodeFormer there.
- **CodeFormer on Apple Silicon** runs on CPU on purpose (a facexlib device mismatch on MPS), so it is slow.
- **Frame size drift:** CodeFormer upsamples frames whose short side is under 512 px. `face_swap.py` resizes back to the original resolution.
- **Swap region limits:** only the aligned face crop is generated. Hair, ears, head silhouette and headwear always come from the original footage, even in `head_swap.py`.
- **Missed detections** on heavily blurred shots are a `det_thresh` / `match_threshold` trade-off.
- **No authentication** on any of the HTTP endpoints. Anyone with the URL can start GPU jobs, so keep them private or put them behind your own backend.
- **Docker images** reference local test media in `COPY` lines. Update them before building.

## Credits / License

This top-level folder has no LICENSE file of its own. Third-party components and their upstream licences:

- [InsightFace](https://github.com/deepinsight/insightface): `buffalo_l` and `inswapper_128` (check InsightFace's model licence before commercial use)
- [FaceFusion](https://github.com/facefusion/facefusion): hyperswap, GPEN and XSeg model assets, and the inference reference ported in `face-swap-modal/modal_app.py`
- [CodeFormer](https://github.com/sczhou/CodeFormer) (S-Lab License 1.0, non-commercial) and [haofanwang/inswapper](https://github.com/haofanwang/inswapper): basis of `restoration.py`
- `face-swap/` nested repo: based on [capitan01R/ComfyUI-Flux2Klein-Enhancer](https://github.com/capitan01R/ComfyUI-Flux2Klein-Enhancer), MIT License (see `face-swap/LICENSE`)

Maintainer: Sparsh Gupta ([@SprshGupta](https://github.com/SprshGupta))
