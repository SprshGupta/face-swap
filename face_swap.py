"""Video face-swap pipeline driven by config.yaml.

Pipeline:
    1. Load config.yaml (input/output, model path, swap segments).
    2. Probe the input video for fps + duration.
    3. Pre-compute per-segment source face (from inswapper) + reference embedding (to).
    4. Extract frames with ffmpeg into a temp dir.
    5. For each frame inside an active segment: detect faces, identity-match
       against each segment's `to` embedding, swap the matched face with `from`.
    6. Re-encode frames + original audio into the output video.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from insightface.app import FaceAnalysis
from insightface import model_zoo
from tqdm import tqdm

import restoration  # local module — wraps CodeFormer face restoration


@dataclass
class Segment:
    start: float
    end: float
    src_face: object        # insightface Face from the `from` image (identity to paint on)
    ref_embedding: np.ndarray  # normalized embedding from the `to` image (who to replace)
    label: str


def load_config(path: Path) -> dict:
    with path.open("r") as fh:
        cfg = yaml.safe_load(fh)
    for key in ("input", "output", "model", "swaps"):
        if key not in cfg:
            raise ValueError(f"config missing required key: {key}")
    return cfg


def probe_video(path: Path) -> tuple[float, float]:
    """Return (fps, duration_seconds)."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()
    num, den = out[0].split("/")
    fps = float(num) / float(den)
    duration = float(out[1])
    return fps, duration


def has_audio_stream(path: Path) -> bool:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() == "audio"


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def biggest_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def build_segments(cfg: dict, analyzer: FaceAnalysis) -> list[Segment]:
    segments: list[Segment] = []
    for i, raw in enumerate(cfg["swaps"]):
        for k in ("start", "end", "from", "to"):
            if k not in raw:
                raise ValueError(f"swap #{i} missing key: {k}")

        from_path = Path(raw["from"])
        to_path = Path(raw["to"])
        if not from_path.exists():
            raise FileNotFoundError(f"swap #{i} `from` image not found: {from_path}")
        if not to_path.exists():
            raise FileNotFoundError(f"swap #{i} `to` image not found: {to_path}")

        from_img = cv2.imread(str(from_path))
        if from_img is None:
            raise ValueError(f"could not decode {from_path}")
        from_faces = analyzer.get(from_img)
        from_face = biggest_face(from_faces)
        if from_face is None:
            raise ValueError(f"no face detected in `from` image: {from_path}")

        to_img = cv2.imread(str(to_path))
        if to_img is None:
            raise ValueError(f"could not decode {to_path}")
        to_faces = analyzer.get(to_img)
        to_face = biggest_face(to_faces)
        if to_face is None:
            raise ValueError(f"no face detected in `to` image: {to_path}")

        segments.append(Segment(
            start=float(raw["start"]),
            end=float(raw["end"]),
            src_face=from_face,
            ref_embedding=normalize(to_face.normed_embedding),
            label=f"{from_path.name} -> {to_path.name}",
        ))
    return segments


def active_segments(segments: list[Segment], t: float) -> list[Segment]:
    return [s for s in segments if s.start <= t < s.end]


def process_frame(
    frame: np.ndarray,
    t: float,
    segments: list[Segment],
    analyzer: FaceAnalysis,
    swapper,
    threshold: float,
) -> tuple[np.ndarray, bool]:
    """Return (frame, swapped) — swapped=True if at least one swap was applied."""
    active = active_segments(segments, t)
    if not active:
        return frame, False

    faces = analyzer.get(frame)
    if not faces:
        return frame, False

    # Greedy match: each segment claims the highest-similarity unmatched face
    # above threshold. Prevents two segments from swapping the same face.
    available = list(range(len(faces)))
    out = frame
    swapped = False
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
        out = swapper.get(out, faces[best_idx], seg.src_face, paste_back=True)
        available.remove(best_idx)
        swapped = True
        # Skip re-detection for perf; embeddings of remaining faces remain
        # valid because we only modified the matched one.

    return out, swapped


def extract_audio(video: Path, dest: Path) -> Optional[Path]:
    if not has_audio_stream(video):
        return None
    cmd = ["ffmpeg", "-y", "-i", str(video), "-vn", "-acodec", "copy", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True)
    return dest


def encode_video(frames_dir: Path, fps: float, audio: Optional[Path], output: Path) -> None:
    pattern = str(frames_dir / "frame_%08d.png")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", f"{fps}",
        "-i", pattern,
    ]
    if audio is not None:
        cmd += ["-i", str(audio)]
    cmd += [
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
    ]
    if audio is not None:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [str(output)]
    subprocess.run(cmd, check=True)


def run(config_path: Path, keep_workdir: bool = False) -> None:
    cfg = load_config(config_path)
    input_path = Path(cfg["input"]).resolve()
    output_path = Path(cfg["output"]).resolve()
    model_path = Path(cfg["model"]).resolve()
    threshold = float(cfg.get("match_threshold", 0.25))

    enhance_cfg = cfg.get("enhance", {}) or {}
    enhance_on = bool(enhance_cfg.get("enabled", True))
    codeformer_fidelity = float(enhance_cfg.get("codeformer_fidelity", 0.7))
    det_size = int(cfg.get("det_size", 640))

    if not input_path.exists():
        sys.exit(f"input video not found: {input_path}")
    if not model_path.exists():
        sys.exit(f"inswapper model not found: {model_path}")

    src_fps, duration = probe_video(input_path)
    fps_cfg = cfg.get("fps", "source")
    fps = src_fps if fps_cfg == "source" else float(fps_cfg)

    print(f"[info] input: {input_path.name}  fps={src_fps:.3f}  dur={duration:.2f}s")
    print(f"[info] target fps={fps:.3f}  threshold={threshold}  det_size={det_size}")
    print(f"[info] enhance={enhance_on}  codeformer_fidelity={codeformer_fidelity}")

    use_gpu = os.environ.get("USE_GPU", "0") == "1"
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu
        else ["CPUExecutionProvider"]
    )
    print(f"[info] onnxruntime providers: {providers}")

    print("[info] loading face analyzer (buffalo_l)...")
    analyzer = FaceAnalysis(name="buffalo_l", providers=providers)
    analyzer.prepare(ctx_id=0, det_size=(det_size, det_size))

    print(f"[info] loading inswapper from {model_path}")
    swapper = model_zoo.get_model(str(model_path), providers=providers)

    codeformer_net = None
    cf_device = None
    if enhance_on:
        print("[info] loading CodeFormer restoration model...")
        restoration.check_ckpts()
        cf_device = restoration.pick_device()
        codeformer_net = restoration.load_codeformer(cf_device)
        print(f"[info] CodeFormer device: {cf_device}")

    print(f"[info] preparing {len(cfg['swaps'])} swap segment(s)...")
    segments = build_segments(cfg, analyzer)
    for s in segments:
        print(f"  - [{s.start:6.2f}s .. {s.end:6.2f}s] {s.label}")

    workdir = Path(tempfile.mkdtemp(prefix="faceswap_"))
    frames_in = workdir / "frames_in"
    frames_out = workdir / "frames_out"
    frames_in.mkdir()
    frames_out.mkdir()

    try:
        print(f"[info] extracting frames -> {frames_in}")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(input_path),
                "-vsync", "0",
                "-q:v", "1",
                str(frames_in / "frame_%08d.png"),
            ],
            check=True, capture_output=True,
        )

        frame_files = sorted(frames_in.glob("frame_*.png"))
        print(f"[info] {len(frame_files)} frames extracted")

        for i, frame_path in enumerate(tqdm(frame_files, desc="swap", unit="frame")):
            t = i / fps
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            out, swapped = process_frame(frame, t, segments, analyzer, swapper, threshold)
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
                # CodeFormer's FaceRestoreHelper upscales frames whose shorter
                # side is below face_size (512). Force back to original dims so
                # every frame in the sequence has identical resolution.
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
    p.add_argument("--config", "-c", type=Path, default=Path("config.yaml"))
    p.add_argument("--keep-workdir", action="store_true",
                   help="Keep extracted frames + audio after rendering (debug).")
    args = p.parse_args()
    run(args.config, keep_workdir=args.keep_workdir)


if __name__ == "__main__":
    main()
