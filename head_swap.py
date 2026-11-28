"""Head-swap pipeline.

Same end-to-end flow as face_swap.py (config -> frames -> swap -> restore ->
encode) but the paste-back step uses a custom soft mask that fills the entire
128x128 aligned face crop, instead of inswapper's default mask which erodes
~12-15px off every side. The default erosion visibly trims forehead and jaw;
removing it pushes the swap roughly 30% wider in linear dimensions.

Limitation: inswapper only generates pixels inside its 128x128 aligned face
crop (eyebrows-to-chin, ear-to-ear). Hair, the head silhouette beyond the
crop, ears, and the neck always come from the original frame. True hair
replacement requires a different model class (diffusion + IP-Adapter, IDM-VTON,
or a dedicated head-swap network) which we do not have a CPU path for.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface import model_zoo
from tqdm import tqdm

import restoration
from face_swap import (
    active_segments,
    biggest_face,
    build_segments,
    encode_video,
    extract_audio,
    load_config,
    normalize,
    probe_video,
)


def build_head_mask(size: int = 128, feather: int = 14) -> np.ndarray:
    """Soft-edged full-coverage mask for the 128x128 inswapper output.

    Solid 1.0 in the interior, fades to 0 across the outer `feather` pixels on
    every side. Compared to inswapper's default (erode by ~12-15px, then blur),
    this leaves the corners alone so the warped paste covers forehead and jaw
    fully. The Gaussian blur keeps edges feather-soft so the join doesn't show.
    """
    mask = np.ones((size, size), dtype=np.float32)
    f = feather
    mask[:f, :] = 0
    mask[-f:, :] = 0
    mask[:, :f] = 0
    mask[:, -f:] = 0
    k = f * 2 + 1
    return cv2.GaussianBlur(mask, (k, k), 0)


def head_paste(frame: np.ndarray, bgr_fake_128: np.ndarray, M: np.ndarray,
               mask_template: np.ndarray) -> np.ndarray:
    """Warp the 128x128 swap and our mask back onto the full frame, then blend."""
    h, w = frame.shape[:2]
    IM = cv2.invertAffineTransform(M)
    warped_swap = cv2.warpAffine(bgr_fake_128, IM, (w, h), borderValue=0.0)
    warped_mask = cv2.warpAffine(mask_template, IM, (w, h), borderValue=0.0)
    m = warped_mask[..., None]
    blended = m * warped_swap.astype(np.float32) + (1.0 - m) * frame.astype(np.float32)
    return blended.astype(np.uint8)


def process_frame_head(frame, t, segments, analyzer, swapper, threshold,
                       mask_template) -> tuple[np.ndarray, bool, list]:
    """Returns (frame, swapped, swapped_bboxes) — bboxes of faces actually swapped."""
    active = active_segments(segments, t)
    if not active:
        return frame, False, []
    faces = analyzer.get(frame)
    if not faces:
        return frame, False, []

    available = list(range(len(faces)))
    out = frame
    swapped = False
    swapped_bboxes: list = []
    for seg in active:
        if not available:
            break
        best_idx = -1
        best_sim = -1.0
        for idx in available:
            sim = float(np.dot(normalize(faces[idx].normed_embedding), seg.ref_embedding))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx == -1 or best_sim < threshold:
            continue
        bgr_fake, M = swapper.get(out, faces[best_idx], seg.src_face, paste_back=False)
        out = head_paste(out, bgr_fake, M, mask_template)
        swapped_bboxes.append(faces[best_idx].bbox)
        available.remove(best_idx)
        swapped = True
    return out, swapped, swapped_bboxes


def run(config_path: Path, keep_workdir: bool = False) -> None:
    cfg = load_config(config_path)
    input_path = Path(cfg["input"]).resolve()
    output_path = Path(cfg["output"]).resolve()
    model_path = Path(cfg["model"]).resolve()
    threshold = float(cfg.get("match_threshold", 0.25))
    det_size = int(cfg.get("det_size", 640))
    feather = int(cfg.get("mask_feather", 14))
    remove_hair_on = bool(cfg.get("remove_hair", False))

    enhance_cfg = cfg.get("enhance", {}) or {}
    enhance_on = bool(enhance_cfg.get("enabled", True))
    codeformer_fidelity = float(enhance_cfg.get("codeformer_fidelity", 0.7))

    if not input_path.exists():
        sys.exit(f"input video not found: {input_path}")
    if not model_path.exists():
        sys.exit(f"inswapper model not found: {model_path}")

    src_fps, duration = probe_video(input_path)
    fps_cfg = cfg.get("fps", "source")
    fps = src_fps if fps_cfg == "source" else float(fps_cfg)

    print(f"[info] HEAD-SWAP mode (extended paste mask, feather={feather})")
    print(f"[info] input: {input_path.name}  fps={src_fps:.3f}  dur={duration:.2f}s")
    print(f"[info] threshold={threshold}  det_size={det_size}")
    print(f"[info] enhance={enhance_on}  codeformer_fidelity={codeformer_fidelity}")
    print(f"[info] remove_hair={remove_hair_on}")

    print("[info] loading face analyzer (buffalo_l)...")
    analyzer = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    analyzer.prepare(ctx_id=0, det_size=(det_size, det_size))

    print(f"[info] loading inswapper from {model_path}")
    swapper = model_zoo.get_model(str(model_path), providers=["CPUExecutionProvider"])

    codeformer_net = None
    cf_device = None
    if enhance_on:
        print("[info] loading CodeFormer restoration model...")
        restoration.check_ckpts()
        cf_device = restoration.pick_device()
        codeformer_net = restoration.load_codeformer(cf_device)
        print(f"[info] CodeFormer device: {cf_device}")

    # Hair removal uses bbox + brightness heuristic (no model load needed).
    # Why not face-parse: the bundled BiSeNet/ParseNet confuses athletic-shot
    # jersey areas with "hair" and completely misses the actual hair on top of
    # the head. The bbox heuristic is narrower but reliable.

    print(f"[info] preparing {len(cfg['swaps'])} swap segment(s)...")
    segments = build_segments(cfg, analyzer)
    for s in segments:
        print(f"  - [{s.start:6.2f}s .. {s.end:6.2f}s] {s.label}")

    mask_template = build_head_mask(size=128, feather=feather)

    workdir = Path(tempfile.mkdtemp(prefix="headswap_"))
    frames_in = workdir / "frames_in"
    frames_out = workdir / "frames_out"
    frames_in.mkdir()
    frames_out.mkdir()

    try:
        print(f"[info] extracting frames -> {frames_in}")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(input_path),
                "-vsync", "0", "-q:v", "1",
                str(frames_in / "frame_%08d.png"),
            ],
            check=True, capture_output=True,
        )

        frame_files = sorted(frames_in.glob("frame_*.png"))
        print(f"[info] {len(frame_files)} frames extracted")

        for i, frame_path in enumerate(tqdm(frame_files, desc="head-swap", unit="frame")):
            t = i / fps
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            out, swapped, swapped_bboxes = process_frame_head(
                frame, t, segments, analyzer, swapper, threshold, mask_template,
            )
            # Remove hair BEFORE CodeFormer: CodeFormer's face restoration only
            # touches pixels in its aligned face crop. Hair pixels are outside
            # that crop, so order doesn't affect the face; doing inpaint first
            # gives CodeFormer a cleaner reference to enhance the face against.
            if swapped and remove_hair_on:
                for bbox in swapped_bboxes:
                    out = restoration.paint_bald_scalp(out, bbox)
            if swapped and codeformer_net is not None:
                h, w = out.shape[:2]
                out = restoration.face_restoration(
                    out,
                    background_enhance=False,
                    face_upsample=False,
                    upscale=1,
                    codeformer_fidelity=codeformer_fidelity,
                    upsampler=None,
                    codeformer_net=codeformer_net,
                    device=cf_device,
                )
                if out.shape[:2] != (h, w):
                    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)
            cv2.imwrite(str(frames_out / frame_path.name), out)

        audio_path = workdir / "audio.m4a"
        audio = extract_audio(input_path, audio_path)
        print(f"[info] audio: {'preserved' if audio else 'none'}")

        print(f"[info] encoding -> {output_path}")
        encode_video(frames_out, fps, audio, output_path)
        print(f"[done] wrote {output_path}")
    finally:
        if keep_workdir:
            print(f"[info] workdir kept at {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", "-c", type=Path, default=Path("config.head.yaml"))
    p.add_argument("--keep-workdir", action="store_true")
    args = p.parse_args()
    run(args.config, keep_workdir=args.keep_workdir)


if __name__ == "__main__":
    main()
