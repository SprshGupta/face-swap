# Face-swap pipeline evolution (v1 → snype-v1)

Branch lineage:

```
v1 → FaceFusion → FaceFusionV2 → FastFusionV3 → FrameVision → current → snype-v1  ← HERE
```

## Approach per branch

| Branch | Focus | What changed (tech) | Swapper / Mask / Enhancer | Tech keywords to drop in conversation |
|---|---|---|---|---|
| **v1** | Baseline | First working per-frame swap + Modal/Cloud Run deploy | inswapper_128 · **BiSeNet** parse mask · per-frame CodeFormer | `inswapper_128`, `BiSeNet face-parsing`, `arcface embedding`, `per-frame restore`, `RetinaFace det` |
| **FaceFusion** | Occlusion | Replaced parse mask so hands/burger/mic stay original | inswapper_128 · **XSeg** occluder mask · CodeFormer | `XSeg occluder mask`, `occlusion-aware blend`, `xseg_3.onnx`, `foreground preservation` |
| **FaceFusionV2** | Throughput | Batched restore + dropped duplicate detection passes | inswapper_128 · XSeg · **batched CodeFormer** | `batched CodeFormer`, `single-pass GPU inference`, `dedup RetinaFace`, `throughput/latency` |
| **FastFusionV3** | Cost | GPU tier swap, quality-neutral | same · **L4 GPU** | `T4→L4`, `1.5x faster`, `quality-identical`, `cost/swap`, `GPU utilization` |
| **FrameVision** | Production | Reusable templates, upload API, tuned thresholds | inswapper_128 · XSeg · CodeFormer @ **fidelity 0.9** | `template preprocessing`, `cached per-frame detections`, `multipart upload`, `det_thresh 0.3`, `codeformer_fidelity 0.9`, `identity match_threshold` |
| **snype-v1** | Realism + identity | 256px native swap, color/temporal polish, multi-shot matching, model-by-measurement | **hyperswap_1a_256** · XSeg + model-mask + soft-box · **GPEN-512** / CodeFormer | `hyperswap_1a_256`, `256px native swap`, `pixel-boost (polyphase tiling)`, `LAB Reinhard color-transfer`, `temporal landmark stabilization`, `multi-reference identity matching (max cos-sim)`, `GPEN-BFR-512`, `normed arcface (no emap)` |

## Cross-cutting keywords (apply to any branch)

`face crop -> arcface_128 / ffhq_512 template align`, `estimateAffinePartial2D + inverse warp paste-back`, `soft-mask feather blend`, `cosine similarity`, `L2-normalized embedding`, `Modal serverless GPU`, `ffmpeg re-mux (keep original audio)`.

## snype-v1's newest lever — identity vs realism

| Model | Strength | Measured cos-sim to target person | Use when |
|---|---|---|---|
| `hyperswap_1a_256` | Photoreal detail, weak identity transfer | ~0.59 | Anonymous / stock faces, "make it look real" |
| `inswapper_128` + enhance | Strong identity, softer core (128px) restored by enhancer | ~0.91 | Output must resemble a **specific person** |

Rule of thumb: **pick the swapper by measured identity cos-sim, not by which looks sharpest.**

## One-liner framing (for pitching)

- **v1** -> *"make it swap"*
- **FaceFusion** -> *"respect occlusions"*
- **FaceFusionV2** -> *"make it fast"*
- **FastFusionV3** -> *"make it cheap"*
- **FrameVision** -> *"make it a product"*
- **snype-v1** -> *"make it real and make it him"*
