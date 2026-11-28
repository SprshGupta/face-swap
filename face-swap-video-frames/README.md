# face-swap-video-frames

Minimum-viable video face-swap: **image-swap primitive, in a for-loop over frames**.

No batching, no XSeg, no volumes, no HTTP. Just:

```
ffmpeg extract PNGs
  ↓
for each frame:
    faces = analyzer.get(frame)
    best  = argmax cosine_similarity(faces, target_embedding)
    frame = swapper.get(frame, best, src_face, paste_back=True)
    ↓
ffmpeg encode PNGs + audio → out.mp4
```

The single line that does the swap is:

```python
out = swapper.get(frame, target_face, src_face, paste_back=True)
```

That's the "image face swap code" — this script just wraps it in a
frame-extract → per-frame-call → re-encode loop so it operates on video.

## Optional per-image post-processing (still frame-by-frame)

Two flags add quality steps that run on **each image independently** — no
video-level state, no batching:

- `--enhance` → CodeFormer 512×512 restoration on the swapped face crop.
  Fixes the softness inherent to inswapper's 128×128 output.
- `--occlusion` → XSeg soft mask that labels burgers / hands / cups /
  mics / glasses as non-face. Blends the swap over the original frame
  through the mask so occluders come through untouched.

Each flag adds one image-level operation to the per-frame loop:

```
for each frame:
    swap  = swapper.get(frame, target, src, paste_back=True)
    swap  = codeformer(swap)          # if --enhance
    mask  = xseg(frame, kps)          # if --occlusion
    frame = mask * swap + (1-mask) * frame
```

## What this does NOT do

- Batched inference (each swap is a single GPU call)
- Face-detection caching across frames
- HTTP / cloud deploy

For production speed with the same quality, see the `FastFusionV3`
branch (`face-swap-modal/`).

## Requirements

Uses the parent repo's models + insightface cache:

- `../models/inswapper_128.onnx`
- `../insightface_models/buffalo_l/`
- ffmpeg on PATH
- Python deps already installed at repo root (`pyproject.toml`)

Optional: set `USE_GPU=1` to prefer CUDAExecutionProvider (needs
`onnxruntime-gpu` and a CUDA GPU — CPU is fine on macOS).

## Usage

```bash
python swap_video.py \
    --input  ../burger-king-templates/DInein_M1.mp4 \
    --output dinein_m1__male_5.mp4 \
    --src-face "../burger_king/Local face/Male/5.png"
```

Optional flags:

| Flag | Default | Purpose |
|---|---|---|
| `--target-face path` | *biggest face in frame 0* | Which identity in the video to replace |
| `--enhance` | off | Per-image CodeFormer restoration (sharpens face) |
| `--occlusion` | off | Per-image XSeg mask (protects burger/hands/mics over face) |
| `--codeformer-fidelity 0.7` | 0.7 | 0..1, higher = closer to raw swap, lower = more restoration |
| `--threshold 0.25` | 0.25 | Cosine-similarity floor — raise to be stricter, lower to be looser |
| `--det-size 640` | 640 | RetinaFace input size — larger = better small-face detection, slower |
| `--keep-workdir` | off | Preserve extracted PNGs for debugging |

## Comparison to production pipeline

| | This script | FastFusionV3 (Modal, L4) |
|---|---|---|
| Face-detection per frame | ✅ each frame | ⚡ cached from preprocess step |
| CodeFormer restore | ✗ | ✅ batched (batch=8) |
| XSeg occlusion | ✗ | ✅ |
| GPU acceleration | optional (env `USE_GPU=1`) | ✅ built-in |
| Time on dinein_m1 (15 s / 381 f) | CPU ≈ 4–8 min, GPU ≈ 60–90 s | 116 s |
| Cost | free (your laptop) | ~$0.026/swap |

## Output layout

Output mp4 lands wherever you pointed `--output`. Nothing else is left on
disk (workdir is cleaned up unless `--keep-workdir` is passed).
