"""FastAPI face-swap service for GCP Cloud Run + L4 GPU.

Same endpoint shape as the Modal deploy for drop-in swap:
    POST /preprocess    build a template cache
    POST /swap-cached   run a cached-template swap (with optional segments)
    POST /swap          uncached (video + faces uploaded per request)
    GET  /templates     list what's cached
    GET  /health        cheap liveness check

Template cache is persisted to GCS so it survives cold starts. Each pod also
keeps an in-memory copy for the current template to skip the ~2 s GCS pull on
warm hits.
"""

from __future__ import annotations

import base64
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from google.cloud import storage
from insightface import model_zoo
from insightface.app import FaceAnalysis
from insightface.app.common import Face

import restoration


# --- Config from env -------------------------------------------------------

GCS_BUCKET = os.environ.get("GCS_BUCKET", "")
if not GCS_BUCKET:
    print("[warn] GCS_BUCKET not set — /preprocess and /swap-cached will fail")

MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", "/app"))
INSWAPPER_PATH = MODEL_ROOT / "models" / "inswapper_128.onnx"

LOCAL_CACHE = Path("/tmp/fs_cache")
LOCAL_CACHE.mkdir(parents=True, exist_ok=True)


# --- One-time model load at process startup --------------------------------
# Cloud Run keeps the container alive across requests (per instance), so this
# runs once per cold start; warm requests reuse the loaded models.

print("[init] loading buffalo_l + inswapper + CodeFormer...")
_load_t0 = time.time()

_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
_analyzer = FaceAnalysis(name="buffalo_l", providers=_providers)
_analyzer.prepare(ctx_id=0, det_size=(640, 640))
_swapper = model_zoo.get_model(str(INSWAPPER_PATH), providers=_providers)

restoration.check_ckpts()
_cf_device = restoration.pick_device()
_codeformer_net = restoration.load_codeformer(_cf_device)
_face_restore_helper = restoration.make_face_restore_helper(_cf_device, upscale=1)

print(f"[init] models loaded in {time.time() - _load_t0:.1f} s"
      f"  (codeformer_device={_cf_device})")

_gcs = storage.Client() if GCS_BUCKET else None
_bucket = _gcs.bucket(GCS_BUCKET) if _gcs else None

# In-process cache: template_id → loaded (meta, per_frame_faces, target_face)
_mem_cache: dict[str, dict] = {}
_mem_cache_lock = threading.Lock()


app = FastAPI(title="face-swap")


# --- Helpers ---------------------------------------------------------------

def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _biggest(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def _resolve(payload: dict, key: str) -> bytes:
    """Payload can supply `<key>_b64` or `<key>_url`. Fetch and return bytes."""
    b64 = payload.get(f"{key}_b64")
    if b64:
        try:
            return base64.b64decode(b64)
        except Exception as e:
            raise HTTPException(400, f"{key}_b64 invalid: {e}")
    url = payload.get(f"{key}_url")
    if url:
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        except Exception as e:
            raise HTTPException(400, f"failed to fetch {key}_url: {e}")
    raise HTTPException(400, f"missing {key}_url or {key}_b64")


def _serialize_face(f) -> dict:
    return {
        "bbox": np.asarray(f.bbox, dtype=np.float32),
        "kps": np.asarray(f.kps, dtype=np.float32),
        "det_score": float(f.det_score),
        "normed_embedding": np.asarray(f.normed_embedding, dtype=np.float32),
        "embedding": np.asarray(f.embedding, dtype=np.float32),
    }


def _gcs_blob(template_id: str, name: str):
    if not _bucket:
        raise HTTPException(500, "GCS_BUCKET not configured")
    return _bucket.blob(f"templates/{template_id}/{name}")


def _template_local(template_id: str) -> Path:
    d = LOCAL_CACHE / template_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_template_local(template_id: str) -> Path:
    """Download the cached template bundle from GCS if not already on this pod."""
    local = _template_local(template_id)
    if (local / "meta.json").exists() and (local / "video.mp4").exists():
        return local
    if not _bucket:
        raise HTTPException(500, "GCS_BUCKET not configured — cannot fetch template")
    for name in ("meta.json", "frame_faces.pkl", "target_face.pkl",
                 "video.mp4", "audio.m4a"):
        blob = _gcs_blob(template_id, name)
        if not blob.exists():
            if name == "audio.m4a":
                continue  # audio is optional
            raise HTTPException(404, f"template {template_id} missing artifact {name}")
        blob.download_to_filename(str(local / name))
    return local


def _load_template(template_id: str) -> dict:
    with _mem_cache_lock:
        if template_id in _mem_cache:
            return _mem_cache[template_id]

    local = _ensure_template_local(template_id)
    with open(local / "meta.json") as f:
        meta = json.load(f)
    with open(local / "frame_faces.pkl", "rb") as f:
        per_frame_faces = pickle.load(f)
    with open(local / "target_face.pkl", "rb") as f:
        target_face_data = pickle.load(f)

    entry = {
        "meta": meta,
        "per_frame_faces": per_frame_faces,
        "target_face": target_face_data,
        "video_path": str(local / "video.mp4"),
        "audio_path": str(local / "audio.m4a"),
    }
    with _mem_cache_lock:
        _mem_cache[template_id] = entry
    return entry


# --- Endpoints -------------------------------------------------------------

@app.get("/health")
def health():
    return {"ok": True, "service": "face-swap-cloudrun", "device": str(_cf_device)}


@app.post("/preprocess")
def preprocess(payload: dict):
    """POST /preprocess — one-time per campaign video.

    Body: {"template_id", "video_url"|"video_b64", "target_face_url"|"target_face_b64"}
    """
    if not _bucket:
        raise HTTPException(500, "GCS_BUCKET not configured on this deploy")

    template_id = payload.get("template_id")
    if not template_id:
        raise HTTPException(400, "template_id is required")

    t0 = time.time()

    video_bytes = _resolve(payload, "video")
    tgt_bytes = _resolve(payload, "target_face")

    local = _template_local(template_id)
    for p in local.iterdir():
        p.unlink()

    video_path = local / "video.mp4"
    video_path.write_bytes(video_bytes)

    audio_path = local / "audio.m4a"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path),
         "-vn", "-acodec", "copy", str(audio_path)],
        capture_output=True,
    )
    if not audio_path.exists() or audio_path.stat().st_size == 0:
        audio_path.unlink(missing_ok=True)

    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,duration,width,height",
         "-of", "json", str(video_path)], text=True))["streams"][0]
    rfr = probe.get("r_frame_rate", "25/1")
    if "/" in rfr:
        n, d = rfr.split("/")
        fps = float(n) / float(d or "1")
    else:
        fps = float(rfr)

    # Target face detection
    tgt_img = cv2.imdecode(np.frombuffer(tgt_bytes, np.uint8), cv2.IMREAD_COLOR)
    tgt_faces = _analyzer.get(tgt_img)
    if not tgt_faces:
        raise HTTPException(400, "no face detected in target_face image")
    target_face = _biggest(tgt_faces)

    # Per-frame face detection
    cap = cv2.VideoCapture(str(video_path))
    per_frame_faces = []
    face_frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        faces = _analyzer.get(frame)
        serialized = [_serialize_face(f) for f in faces]
        per_frame_faces.append(serialized)
        if serialized:
            face_frame_count += 1
    cap.release()

    with open(local / "frame_faces.pkl", "wb") as f:
        pickle.dump(per_frame_faces, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(local / "target_face.pkl", "wb") as f:
        pickle.dump(_serialize_face(target_face), f, protocol=pickle.HIGHEST_PROTOCOL)

    meta = {
        "template_id": template_id,
        "fps": round(fps, 3),
        "duration": float(probe.get("duration") or 0.0),
        "width": int(probe.get("width") or 0),
        "height": int(probe.get("height") or 0),
        "num_frames": len(per_frame_faces),
        "num_face_frames": face_frame_count,
        "has_audio": audio_path.exists(),
        "preprocess_wall_s": round(time.time() - t0, 2),
    }
    with open(local / "meta.json", "w") as f:
        json.dump(meta, f)

    # Upload to GCS for cross-instance sharing
    for name in ("meta.json", "frame_faces.pkl", "target_face.pkl", "video.mp4"):
        _gcs_blob(template_id, name).upload_from_filename(str(local / name))
    if audio_path.exists():
        _gcs_blob(template_id, "audio.m4a").upload_from_filename(str(audio_path))

    with _mem_cache_lock:
        _mem_cache.pop(template_id, None)

    meta["endpoint_wall_s"] = round(time.time() - t0, 2)
    return meta


@app.post("/swap-cached")
def swap_cached(payload: dict):
    """POST /swap-cached — per-user swap against a preprocessed template.

    Body: {"template_id", "source_face_url"|"source_face_b64",
           "enhance"?, "codeformer_fidelity"?, "match_threshold"?,
           "segments"?: [{"start","end"}, ...]}
    """
    template_id = payload.get("template_id")
    if not template_id:
        raise HTTPException(400, "template_id is required")

    src_bytes = _resolve(payload, "source_face")
    enhance = bool(payload.get("enhance", False))
    codeformer_fidelity = float(payload.get("codeformer_fidelity", 0.7))
    match_threshold = float(payload.get("match_threshold", 0.25))
    segments = payload.get("segments")

    t0 = time.time()
    tpl = _load_template(template_id)
    meta = tpl["meta"]
    per_frame_faces = tpl["per_frame_faces"]
    tgt_emb = _norm(tpl["target_face"]["normed_embedding"])
    fps = float(meta["fps"] or 25.0)

    src_img = cv2.imdecode(np.frombuffer(src_bytes, np.uint8), cv2.IMREAD_COLOR)
    src_faces = _analyzer.get(src_img)
    if not src_faces:
        raise HTTPException(400, "no face detected in source_face image")
    src_face = _biggest(src_faces)
    t_src = time.time() - t0

    def _in_any(t: float) -> bool:
        if not segments:
            return True
        for s in segments:
            if float(s["start"]) <= t < float(s["end"]):
                return True
        return False

    workdir = Path(tempfile.mkdtemp(prefix="fscr_"))
    frames_out = workdir / "frames_out"
    frames_out.mkdir()

    t_swap0 = time.time()
    cap = cv2.VideoCapture(tpl["video_path"])
    swapped = 0
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t_frame = idx / fps
        faces = per_frame_faces[idx] if idx < len(per_frame_faces) else []
        out = frame

        if faces and _in_any(t_frame):
            best_i, best_sim = -1, -1.0
            for i, fd in enumerate(faces):
                sim = float(np.dot(_norm(fd["normed_embedding"]), tgt_emb))
                if sim > best_sim:
                    best_sim, best_i = sim, i

            if best_i >= 0 and best_sim >= match_threshold:
                fd = faces[best_i]
                target_face_obj = Face(
                    bbox=fd["bbox"], kps=fd["kps"],
                    det_score=fd["det_score"], embedding=fd["embedding"],
                )
                out = _swapper.get(frame, target_face_obj, src_face, paste_back=True)
                if enhance:
                    h, w = out.shape[:2]
                    out = restoration.face_restoration(
                        out,
                        background_enhance=False, face_upsample=False,
                        upscale=1, codeformer_fidelity=codeformer_fidelity,
                        upsampler=None, codeformer_net=_codeformer_net,
                        device=_cf_device, face_helper=_face_restore_helper,
                    )
                    if out.shape[:2] != (h, w):
                        out = cv2.resize(out, (w, h),
                                         interpolation=cv2.INTER_LANCZOS4)
                swapped += 1

        cv2.imwrite(str(frames_out / f"frame_{idx+1:08d}.png"), out)
        idx += 1
    cap.release()
    t_swap = time.time() - t_swap0

    audio_path = tpl["audio_path"]
    has_audio = os.path.exists(audio_path) and os.path.getsize(audio_path) > 0

    t_enc0 = time.time()
    out_path = workdir / "out.mp4"
    enc = ["ffmpeg", "-y", "-framerate", f"{fps}",
           "-i", str(frames_out / "frame_%08d.png")]
    if has_audio:
        enc += ["-i", audio_path]
    enc += ["-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-preset", "faster"]
    if has_audio:
        enc += ["-c:a", "aac", "-shortest"]
    enc += [str(out_path)]
    subprocess.run(enc, check=True, capture_output=True)
    t_enc = time.time() - t_enc0

    output = out_path.read_bytes()
    shutil.rmtree(workdir, ignore_errors=True)

    timing = {
        "total_s": round(time.time() - t0, 2),
        "src_embed_s": round(t_src, 2),
        "swap_s": round(t_swap, 2),
        "encode_s": round(t_enc, 2),
        "frames": idx,
        "swapped_frames": swapped,
        "fps_input": fps,
    }
    return Response(
        content=output,
        media_type="video/mp4",
        headers={"X-Timing": json.dumps(timing),
                 "X-Output-Size": str(len(output))},
    )


@app.post("/swap")
def swap_uncached(payload: dict):
    """POST /swap — one-off swap, no template cache. Slower than /swap-cached
    because face detection runs per-frame."""
    video = _resolve(payload, "video")
    src = _resolve(payload, "source_face")
    tgt = _resolve(payload, "target_face")
    enhance = bool(payload.get("enhance", False))
    codeformer_fidelity = float(payload.get("codeformer_fidelity", 0.7))
    match_threshold = float(payload.get("match_threshold", 0.25))

    t0 = time.time()
    workdir = Path(tempfile.mkdtemp(prefix="fscr_"))
    video_path = workdir / "in.mp4"
    video_path.write_bytes(video)

    src_img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    tgt_img = cv2.imdecode(np.frombuffer(tgt, np.uint8), cv2.IMREAD_COLOR)
    src_faces = _analyzer.get(src_img)
    tgt_faces = _analyzer.get(tgt_img)
    if not src_faces:
        raise HTTPException(400, "no face detected in source_face")
    if not tgt_faces:
        raise HTTPException(400, "no face detected in target_face")
    src_face = _biggest(src_faces)
    tgt_face = _biggest(tgt_faces)
    tgt_emb = _norm(tgt_face.normed_embedding)

    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "json", str(video_path)],
        text=True))["streams"][0]
    rfr = probe.get("r_frame_rate", "25/1")
    if "/" in rfr:
        n, d = rfr.split("/")
        fps = float(n) / float(d or "1")
    else:
        fps = float(rfr)

    frames_out = workdir / "frames_out"
    frames_out.mkdir()

    t_swap0 = time.time()
    cap = cv2.VideoCapture(str(video_path))
    swapped = 0
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        faces = _analyzer.get(frame)
        out = frame
        if faces:
            best = max(
                faces,
                key=lambda f: float(np.dot(_norm(f.normed_embedding), tgt_emb)),
            )
            if float(np.dot(_norm(best.normed_embedding), tgt_emb)) >= match_threshold:
                out = _swapper.get(frame, best, src_face, paste_back=True)
                if enhance:
                    h, w = out.shape[:2]
                    out = restoration.face_restoration(
                        out, background_enhance=False, face_upsample=False,
                        upscale=1, codeformer_fidelity=codeformer_fidelity,
                        upsampler=None, codeformer_net=_codeformer_net,
                        device=_cf_device, face_helper=_face_restore_helper,
                    )
                    if out.shape[:2] != (h, w):
                        out = cv2.resize(out, (w, h),
                                         interpolation=cv2.INTER_LANCZOS4)
                swapped += 1
        cv2.imwrite(str(frames_out / f"frame_{idx+1:08d}.png"), out)
        idx += 1
    cap.release()
    t_swap = time.time() - t_swap0

    audio_path = workdir / "audio.m4a"
    has_audio = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path),
         "-vn", "-acodec", "copy", str(audio_path)],
        capture_output=True,
    ).returncode == 0 and audio_path.exists()

    t_enc0 = time.time()
    out_path = workdir / "out.mp4"
    enc = ["ffmpeg", "-y", "-framerate", f"{fps}",
           "-i", str(frames_out / "frame_%08d.png")]
    if has_audio:
        enc += ["-i", str(audio_path)]
    enc += ["-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-preset", "faster"]
    if has_audio:
        enc += ["-c:a", "aac", "-shortest"]
    enc += [str(out_path)]
    subprocess.run(enc, check=True, capture_output=True)
    t_enc = time.time() - t_enc0

    output = out_path.read_bytes()
    shutil.rmtree(workdir, ignore_errors=True)

    timing = {
        "total_s": round(time.time() - t0, 2),
        "swap_s": round(t_swap, 2),
        "encode_s": round(t_enc, 2),
        "frames": idx,
        "swapped_frames": swapped,
        "fps_input": fps,
    }
    return Response(
        content=output,
        media_type="video/mp4",
        headers={"X-Timing": json.dumps(timing),
                 "X-Output-Size": str(len(output))},
    )


@app.get("/templates")
def list_templates():
    if not _bucket:
        return {"templates": []}
    out = []
    for blob in _bucket.list_blobs(prefix="templates/"):
        if blob.name.endswith("/meta.json"):
            data = json.loads(blob.download_as_bytes())
            out.append(data)
    return {"templates": out}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
