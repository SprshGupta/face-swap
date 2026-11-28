"""Frame-by-frame video face swap — pure image-swap primitive in a for-loop.

The core operation is insightface's per-image swap:
    swapper.get(frame, target_face, src_face, paste_back=True)

Every additional step is also a **per-image** operation applied on the same
frame in isolation — no batching, no cross-frame state, no video-level tricks:

  swap (inswapper)  →  restore (CodeFormer)  →  mask over occluders (XSeg)

If you want production speed with the same per-image quality, see the
Modal deploy in ../face-swap-modal/.

Usage:
    python swap_video.py \\
        --input  video.mp4 \\
        --output out.mp4 \\
        --src-face src.png \\
        [--target-face person_to_replace.jpg]
        [--enhance]          # per-image CodeFormer restoration (sharpens face)
        [--occlusion]        # per-image XSeg mask (protects burger/hands over face)
        [--codeformer-fidelity 0.7]
        [--threshold 0.25]

`--enhance` and `--occlusion` still run per frame — they're image-level
post-processing on the swapped frame, one image at a time.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface import model_zoo
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent.parent
INSWAPPER = REPO_ROOT / "models" / "inswapper_128.onnx"
XSEG_MODEL = REPO_ROOT / "models" / "xseg_3.onnx"
INSIGHTFACE_ROOT = REPO_ROOT / "insightface_models"


def build_full_face_mask(size: int = 128, feather: int = 10) -> np.ndarray:
    """Full-coverage 128×128 mask with a small soft border. Inswapper's default
    paste-back erodes ~15px on every side (visible seam at forehead/jaw); this
    keeps almost all of the swap's actual pixels so face attributes — moles,
    lines, sideburn edges, jaw shape — survive intact.
    """
    m = np.ones((size, size), dtype=np.float32)
    f = feather
    m[:f, :] = 0
    m[-f:, :] = 0
    m[:, :f] = 0
    m[:, -f:] = 0
    k = f * 2 + 1
    return cv2.GaussianBlur(m, (k, k), 0)


def paste_full_face(frame: np.ndarray, bgr_fake_128: np.ndarray,
                    M: np.ndarray, mask_template: np.ndarray) -> np.ndarray:
    """Warp the raw 128×128 swap output + our custom mask back onto the frame."""
    h, w = frame.shape[:2]
    IM = cv2.invertAffineTransform(M)
    warped_swap = cv2.warpAffine(bgr_fake_128, IM, (w, h), borderValue=0.0)
    warped_mask = cv2.warpAffine(mask_template, IM, (w, h), borderValue=0.0)
    m = warped_mask[..., None]
    return (m * warped_swap.astype(np.float32) +
            (1.0 - m) * frame.astype(np.float32)).astype(np.uint8)

# Parent repo's restoration.py hosts the CodeFormer wrapper — reuse it so
# quality behavior matches ../face_swap.py and the Modal pipeline.
sys.path.insert(0, str(REPO_ROOT))


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def biggest_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def probe_fps(video: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video),
    ], text=True).strip()
    num, den = out.split("/")
    return float(num) / float(den)


def has_audio(video: Path) -> bool:
    out = subprocess.run([
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video),
    ], capture_output=True, text=True).stdout.strip()
    return out == "audio"


def extract_frames(video: Path, out_dir: Path) -> int:
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video),
        "-vsync", "0", "-q:v", "1",
        str(out_dir / "frame_%08d.png"),
    ], check=True, capture_output=True)
    return len(list(out_dir.glob("frame_*.png")))


def extract_audio(video: Path, dest: Path) -> Optional[Path]:
    if not has_audio(video):
        return None
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video),
        "-vn", "-acodec", "copy", str(dest),
    ], check=True, capture_output=True)
    return dest


def encode(frames_dir: Path, fps: float, audio: Optional[Path], output: Path) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-framerate", f"{fps}",
        "-i", str(frames_dir / "frame_%08d.png"),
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


def pick_providers(use_gpu: bool, use_coreml: bool) -> list[str]:
    """CUDA (if set) > CoreML (if set) > CPU. CoreML runs on Apple Neural
    Engine + GPU on M-series macs — big speedup for inswapper's 128×128
    forward, no code changes needed elsewhere.
    """
    if use_gpu:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if use_coreml:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_pipeline(det_size: int, det_thresh: float, use_gpu: bool, use_coreml: bool):
    providers = pick_providers(use_gpu, use_coreml)
    print(f"[info] onnxruntime providers: {providers}")

    # SCRFD (buffalo_l's detector) compiles for a fixed anchor grid derived
    # from the tensor's compile-time shape. CoreML precomputes at 640×640;
    # any other det_size mismatches the anchor grid at runtime → CoreML
    # error. Force the analyzer onto CPU when det_size != 640.
    analyzer_providers = providers
    if use_coreml and det_size != 640:
        analyzer_providers = ["CPUExecutionProvider"]
        print(f"[info] det_size={det_size}≠640 → forcing analyzer to CPU (CoreML doesn't support this shape)")

    print("[info] loading buffalo_l face analyzer…")
    analyzer = FaceAnalysis(
        name="buffalo_l",
        root=str(INSIGHTFACE_ROOT),
        providers=analyzer_providers,
    )
    # det_thresh: lower → RetinaFace accepts partially-covered faces (e.g. eating
    # burger, hand across mouth). Default 0.5 skips a lot of eating-scene frames.
    analyzer.prepare(ctx_id=0, det_size=(det_size, det_size), det_thresh=det_thresh)

    print(f"[info] loading inswapper from {INSWAPPER}")
    swapper = model_zoo.get_model(str(INSWAPPER), providers=providers)
    return analyzer, swapper


def load_codeformer():
    """Returns (net, device, face_helper) — all reusable across per-image calls."""
    import restoration
    restoration.check_ckpts()
    device = restoration.pick_device()
    net = restoration.load_codeformer(device)
    helper = restoration.make_face_restore_helper(device, upscale=1)
    print(f"[info] CodeFormer loaded on device={device}")
    return net, device, helper


def load_xseg():
    """Returns (session, input_name) — used to run per-image occluder masks."""
    import onnxruntime as ort
    sess = ort.InferenceSession(
        str(XSEG_MODEL),
        providers=["CPUExecutionProvider"],
    )
    inp = sess.get_inputs()[0].name
    print(f"[info] XSeg loaded from {XSEG_MODEL}")
    return sess, inp


def xseg_mask(sess, inp_name: str, frame: np.ndarray, kps) -> np.ndarray:
    """Per-image occluder mask (same HxW as frame). Soft [0..1], 1 = face,
    0 = anything covering the face (burger, hand, glass, mic).
    """
    from insightface.utils import face_align
    aligned, M = face_align.norm_crop2(frame, np.asarray(kps), 256)
    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = rgb[np.newaxis, ...]  # (1, 256, 256, 3) NHWC
    out = sess.run(None, {inp_name: inp})[0]
    mask_256 = out[0, :, :, 0]
    h, w = frame.shape[:2]
    IM = cv2.invertAffineTransform(M)
    mask = cv2.warpAffine(mask_256, IM, (w, h))
    return cv2.GaussianBlur(mask, (11, 11), 0)


def restore_frame(frame, cf_net, cf_device, cf_helper, fidelity: float):
    """Per-image CodeFormer restoration."""
    import restoration
    h, w = frame.shape[:2]
    out = restoration.face_restoration(
        frame,
        background_enhance=False,
        face_upsample=False,
        upscale=1,
        codeformer_fidelity=fidelity,
        upsampler=None,
        codeformer_net=cf_net,
        device=cf_device,
        face_helper=cf_helper,
    )
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return out


def get_src_face(analyzer, path: Path):
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"could not decode src-face: {path}")
    face = biggest_face(analyzer.get(img))
    if face is None:
        sys.exit(f"no face detected in src-face: {path}")
    return face


def get_target_embedding(analyzer, target_path: Optional[Path], first_frame: np.ndarray) -> np.ndarray:
    if target_path is not None:
        img = cv2.imread(str(target_path))
        if img is None:
            sys.exit(f"could not decode target-face: {target_path}")
        face = biggest_face(analyzer.get(img))
        if face is None:
            sys.exit(f"no face detected in target-face: {target_path}")
        return normalize(face.normed_embedding)
    face = biggest_face(analyzer.get(first_frame))
    if face is None:
        sys.exit("no target-face given and no face detected in frame 0")
    return normalize(face.normed_embedding)


def _detect_and_match(analyzer, frame, target_embedding, threshold):
    """One detect pass. Returns matched Face or None."""
    faces = analyzer.get(frame)
    if not faces:
        return None
    best_idx, best_sim = -1, -1.0
    for i, f in enumerate(faces):
        sim = float(np.dot(normalize(f.normed_embedding), target_embedding))
        if sim > best_sim:
            best_sim, best_idx = sim, i
    if best_idx == -1 or best_sim < threshold:
        return None
    return faces[best_idx]


def process_frame(
    frame: np.ndarray,
    analyzer,
    swapper,
    src_face,
    target_embedding: np.ndarray,
    threshold: float,
    cf_bundle,          # (net, device, helper) or None
    xseg_bundle,        # (sess, input_name) or None
    fidelity: float,
    prev_face,          # last successfully-matched Face (or None)
    rescue_thresh: float,  # lower threshold used on the retry pass; 0 disables
    full_face_mask,     # cached 128×128 mask template, or None for default paste
) -> tuple[np.ndarray, bool, object]:
    """One image → detect → swap → (optional) restore → (optional) mask blend.

    Two fallbacks when the first detect pass misses (typical during burger
    eating, hand over mouth, etc.):
      1. Rerun detection with a very loose threshold (rescue_thresh).
      2. Still nothing? Reuse the previous frame's Face — same kps and
         embedding — and swap at that location. This kills the "flicker"
         where 1-3 frame drops in detection show the original identity.

    Returns (frame_out, swapped, last_face_used).
    """
    matched = _detect_and_match(analyzer, frame, target_embedding, threshold)

    # Fallback 1: loosen the identity floor.
    if matched is None and rescue_thresh > 0 and rescue_thresh < threshold:
        matched = _detect_and_match(analyzer, frame, target_embedding, rescue_thresh)

    # Fallback 2: carry the previous face forward (visual continuity through
    # short occlusion). Only kicks in when the last frame HAD a swap.
    used_prev = False
    if matched is None and prev_face is not None:
        matched = prev_face
        used_prev = True

    if matched is None:
        return frame, False, prev_face

    if full_face_mask is not None:
        # Extended paste: get raw 128 output + affine, warp back through our mask
        bgr_fake, M = swapper.get(frame, matched, src_face, paste_back=False)
        swap_out = paste_full_face(frame, bgr_fake, M, full_face_mask)
    else:
        swap_out = swapper.get(frame, matched, src_face, paste_back=True)

    # Per-image CodeFormer restore (still one image at a time).
    if cf_bundle is not None:
        swap_out = restore_frame(swap_out, *cf_bundle, fidelity=fidelity)

    # Per-image XSeg blend: bring occluders back from the original frame.
    if xseg_bundle is not None:
        mask = xseg_mask(*xseg_bundle, frame=frame, kps=matched.kps)
        m = mask[..., None].astype(np.float32)
        swap_out = (m * swap_out.astype(np.float32) +
                    (1.0 - m) * frame.astype(np.float32)).astype(np.uint8)

    # If we used the prev face as a stand-in, don't update `last_face`: it may
    # already be stale (drift). Only advance the anchor on a real detection.
    last_face = matched if not used_prev else prev_face
    return swap_out, True, last_face


def run(args) -> None:
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    src_face_path = Path(args.src_face).resolve()
    target_face_path = Path(args.target_face).resolve() if args.target_face else None

    if not input_path.exists():
        sys.exit(f"input not found: {input_path}")
    if not src_face_path.exists():
        sys.exit(f"src-face not found: {src_face_path}")
    if not INSWAPPER.exists():
        sys.exit(f"inswapper model not found: {INSWAPPER}")

    fps = probe_fps(input_path)
    print(f"[info] input={input_path.name}  fps={fps:.3f}")
    print(f"[info] src-face={src_face_path.name}  "
          f"target-face={target_face_path.name if target_face_path else '(biggest-in-frame-0)'}")
    print(f"[info] enhance={args.enhance}  occlusion={args.occlusion}  "
          f"threshold={args.threshold}")

    use_gpu = os.environ.get("USE_GPU", "0") == "1"
    use_coreml = os.environ.get("USE_COREML", "0") == "1" or args.coreml
    analyzer, swapper = load_pipeline(
        det_size=args.det_size,
        det_thresh=args.det_thresh,
        use_gpu=use_gpu,
        use_coreml=use_coreml,
    )

    cf_bundle = None
    if args.enhance:
        cf_bundle = load_codeformer()

    xseg_bundle = None
    if args.occlusion:
        if not XSEG_MODEL.exists():
            sys.exit(f"XSeg model not found: {XSEG_MODEL}")
        xseg_bundle = load_xseg()

    print("[info] embedding src face…")
    src_face = get_src_face(analyzer, src_face_path)

    workdir = Path(tempfile.mkdtemp(prefix="framesswap_"))
    frames_in = workdir / "in"
    frames_out = workdir / "out"
    frames_in.mkdir()
    frames_out.mkdir()
    print(f"[info] workdir: {workdir}")

    t0 = time.time()
    try:
        print("[info] extracting frames…")
        n = extract_frames(input_path, frames_in)
        t_extract = time.time() - t0
        print(f"[info] {n} frames extracted in {t_extract:.1f}s")

        frame_files = sorted(frames_in.glob("frame_*.png"))
        first_frame = cv2.imread(str(frame_files[0]))
        target_embedding = get_target_embedding(analyzer, target_face_path, first_frame)

        print("[info] swapping per frame…")
        t_swap_start = time.time()
        swapped_count = 0
        prev_face = None
        carryover_budget = 0          # frames left where we may reuse prev_face
        # Prebuild the extended paste mask once (or None to keep inswapper default).
        full_face_mask = (
            build_full_face_mask(size=128, feather=args.mask_feather)
            if args.full_face_mask else None
        )
        if full_face_mask is not None:
            print(f"[info] extended paste mask ON  feather={args.mask_feather}px "
                  f"→ forehead/jaw pixels come from swap, not original")
        for f in tqdm(frame_files, desc="swap", unit="frame"):
            frame = cv2.imread(str(f))
            if frame is None:
                continue
            # Only allow carryover if we recently had a real detection AND we
            # haven't been carrying for too long (avoid painting a face into
            # frames long after the subject actually left).
            use_prev = prev_face if carryover_budget > 0 else None
            out, swapped, new_prev = process_frame(
                frame, analyzer, swapper, src_face, target_embedding,
                args.threshold, cf_bundle, xseg_bundle,
                fidelity=args.codeformer_fidelity,
                prev_face=use_prev,
                rescue_thresh=args.rescue_thresh,
                full_face_mask=full_face_mask,
            )
            if swapped:
                swapped_count += 1
                if new_prev is not use_prev:
                    # Fresh detection this frame → refresh carryover.
                    prev_face = new_prev
                    carryover_budget = args.carryover
                else:
                    # Used the carried face → decrement budget.
                    carryover_budget = max(0, carryover_budget - 1)
            else:
                carryover_budget = 0
                prev_face = None
            cv2.imwrite(str(frames_out / f.name), out)
        t_swap = time.time() - t_swap_start
        print(f"[info] swapped {swapped_count}/{n} frames in {t_swap:.1f}s "
              f"({swapped_count/max(t_swap,1e-9):.2f} fps)")

        print("[info] extracting audio…")
        audio = extract_audio(input_path, workdir / "audio.m4a")
        print(f"[info] audio: {'preserved' if audio else 'none'}")

        print(f"[info] encoding -> {output_path}")
        t_enc_start = time.time()
        encode(frames_out, fps, audio, output_path)
        t_enc = time.time() - t_enc_start

        total = time.time() - t0
        size_mb = output_path.stat().st_size / 1e6
        print(
            f"\n[done] wrote {output_path}\n"
            f"       size={size_mb:.1f} MB   frames={n}   swapped={swapped_count}\n"
            f"       extract={t_extract:.1f}s  swap={t_swap:.1f}s  encode={t_enc:.1f}s\n"
            f"       total={total:.1f}s"
        )
    finally:
        if args.keep_workdir:
            print(f"[info] workdir kept at {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Frame-by-frame video face swap.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--src-face", required=True,
                   help="PNG/JPG of the identity to paint on")
    p.add_argument("--target-face", default=None,
                   help="PNG/JPG of the person to replace (default: biggest face in frame 0)")
    p.add_argument("--enhance", action="store_true",
                   help="Per-image CodeFormer restoration (sharpens the swapped face).")
    p.add_argument("--occlusion", action="store_true",
                   help="Per-image XSeg mask (protects burger/hands/mics over face).")
    p.add_argument("--codeformer-fidelity", type=float, default=0.7,
                   help="0..1. Higher = closer to raw swap (preserves swap identity: "
                        "moles, wrinkles, beard texture). Lower = more restoration "
                        "(smoother skin but drifts from src identity). 0.9 is a good "
                        "identity-preserving default when using --full-face-mask.")
    p.add_argument("--full-face-mask", action="store_true",
                   help="Paste the raw 128×128 swap crop through a full-coverage "
                        "mask instead of inswapper's default eroded ellipse. Forehead, "
                        "jaw, and sideburn area become swap pixels — attributes there "
                        "come from the source face, not the original person.")
    p.add_argument("--mask-feather", type=int, default=10,
                   help="Feather width (px) on the 128×128 full-face mask edge. "
                        "Smaller = harder edge / more attribute coverage. Larger = "
                        "softer transition. 10 is a good default.")
    p.add_argument("--threshold", type=float, default=0.25,
                   help="Cosine-similarity floor for identity match.")
    p.add_argument("--det-size", type=int, default=640,
                   help="RetinaFace input square (larger = better on small/partial faces).")
    p.add_argument("--det-thresh", type=float, default=0.5,
                   help="RetinaFace confidence floor. Lower to catch partial/occluded "
                        "faces during eating scenes (try 0.3).")
    p.add_argument("--rescue-thresh", type=float, default=0.0,
                   help="If the primary detect+match misses, retry with this looser "
                        "cosine-similarity floor (try 0.10). 0 disables.")
    p.add_argument("--carryover", type=int, default=0,
                   help="If detect still misses, reuse the previous frame's face for "
                        "up to N following frames (0 disables). Try 6 for eating "
                        "scenes — kills the burger-flicker.")
    p.add_argument("--coreml", action="store_true",
                   help="Use CoreMLExecutionProvider (Apple Neural Engine + GPU on Mac).")
    p.add_argument("--keep-workdir", action="store_true")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
