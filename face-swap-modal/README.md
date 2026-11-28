# face-swap on Modal

Serverless L4 GPU deploy of the face-swap pipeline. One Python file, per-second billing, scales to zero when idle.

## Prereqs

```bash
pip install modal
modal token new     # one-time browser auth
```

That's it. No Docker, no cluster, no image push.

## Deploy the service (once)

```bash
cd face-swap-modal
modal deploy modal_app.py
```

This builds the container image on Modal's side and registers the endpoint. First deploy: ~3–8 min. Redeploys after code changes: ~30 s (cache hits).

## Run a single swap (times the round-trip)

```bash
modal run modal_app.py::test \
    --video ../input-2.mp4 \
    --source-face ../pankaj_arora.png \
    --target-face ../football.png \
    --out modal_out.mp4
```

Add `--enhance` to turn on CodeFormer restoration (5× slower, cleaner face).

## Bench cold vs warm (fire N in a row)

```bash
modal run modal_app.py::bench --video ../input-2.mp4 \
    --source-face ../pankaj_arora.png --target-face ../football.png --n 4
```

The first call pays the cold-start (~30–60 s the very first time, ~2–5 s after Modal has snapshotted the loaded models). Calls 2..N inside the 5-min idle window are instant (already-warm container).

## Cost knobs to tune in `modal_app.py`

- `gpu="L4"` — try `"T4"` if L4 quota tight (~30% cheaper, ~30% slower)
- `scaledown_window=300` — seconds of idle before container shuts down. Longer = warmer for burst campaigns, but more idle burn
- `min_containers=0` — bump to `1` for zero-cold-start at a fixed `$0.80/hr = $605/mo` floor
- `max_containers=8` — raise for higher burst throughput (each container = 1 GPU)

## Cleanup

```bash
modal app stop face-swap
```

Stops the service, no more billing. To fully remove: `modal app delete face-swap`.

## What the endpoint expects

Called as `FaceSwap().swap.remote(video_bytes, source_face_bytes, target_face_bytes, enhance=False)`. Returns `{"output": mp4_bytes, "timing": {...}}`.

For a real HTTP endpoint (POST from your chat backend), you'd add a `@modal.fastapi_endpoint` wrapper. See the commented example at the bottom of `modal_app.py` — trivial to add once basic swap timings are measured.

## Expected timings on L4

| Video | With CodeFormer | Without |
|---|---|---|
| input-2.mp4 (6 s, 480×848, 32 face-frames) | ~4–8 s | ~1–2 s |
| si-1.mp4 (15 s, 1080×1920, ~230 face-frames) | ~25–40 s | ~5–10 s |

+ cold-start on first call: ~30–60 s (once), then ~2–5 s with memory snapshot, then ~0 s while warm.

## Notes

- `modal_app.py` references files one directory up (`../models`, `../CodeFormer`, `../face_swap.py`, etc.). Run `modal deploy` and `modal run` from **inside** `face-swap-modal/` so the relative paths resolve.
- If you move / rename the parent dir, edit the `REPO = Path(__file__).parent.parent.resolve()` line at the top of `modal_app.py`.
- Modal transfers the model directories (~1.5 GB) into the container image on first build. That upload happens once; the built image is cached and reused across deploys.
