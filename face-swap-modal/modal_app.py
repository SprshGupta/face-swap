"""Modal deploy for the face-swap pipeline.

One file → one HTTP endpoint. Zero cluster to run. Per-second billing on L4.

Deploy:
    cd face-swap-modal
    modal deploy modal_app.py

Test locally (still runs on Modal GPUs, driven from your machine):
    modal run modal_app.py::test --video ../input-2.mp4 \\
        --source-face ../pankaj_arora.png --target-face ../football.png

Test with restoration (~5x slower, cleaner face):
    modal run modal_app.py::test --video ../input-2.mp4 \\
        --source-face ../pankaj_arora.png --target-face ../football.png --enhance

Bench cold vs warm:
    modal run modal_app.py::bench --video ../input-2.mp4 \\
        --source-face ../pankaj_arora.png --target-face ../football.png --n 3
"""

from __future__ import annotations

import time
from pathlib import Path

import modal
# FastAPI File/Form/UploadFile must be real objects at decoration time (module
# import, i.e. container build) for the multipart upload endpoints below —
# fastapi_endpoint registers the route (and inspects the signature) as soon
# as the decorator runs, unlike the JSON endpoints which just take `dict`.
from fastapi import File as _File
from fastapi import Form as _Form
from fastapi import UploadFile as _UploadFile

# All model + code assets live one dir up. Modal transfers these to the
# container at build time via add_local_file / add_local_dir.
REPO = Path(__file__).parent.parent.resolve()


image = (
    # Start from PyTorch + CUDA 12.4 base so we get a working CUDA runtime.
    # nvidia-cudnn-cu12 + nvidia-cuda-nvrtc-cu12 patch the two shared libs
    # onnxruntime-gpu 1.20 needs but the base image is missing.
    modal.Image.from_registry(
        "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
        add_python="3.11",
    )
    .apt_install(
        "ffmpeg",
        "libgl1",
        "libglib2.0-0",
        "ca-certificates",
    )
    .pip_install(
        # Core inference stack
        "insightface==1.0.1",
        "onnxruntime-gpu==1.20.1",
        "opencv-python==4.11.0.86",
        "numpy==1.26.4",
        # Video / config
        "pyyaml>=6.0",
        "tqdm>=4.66",
        "requests>=2.31",
        "imageio-ffmpeg>=0.4.9",
        # CodeFormer deps
        "addict",
        "future",
        "lmdb",
        "yapf",
        "lpips",
        # CUDA userland libs missing from the pytorch base
        "nvidia-cudnn-cu12==9.5.1.17",
        "nvidia-cuda-nvrtc-cu12",
        # HTTP endpoint layer
        "fastapi[standard]>=0.115",
    )
    .env(
        {
            "USE_GPU": "1",
            "PYTHONUNBUFFERED": "1",
            # Prepend the pip-installed CUDA libs so the dynamic loader finds
            # libcudnn_adv.so.9 + libnvrtc.so.12 before the (incomplete) system
            # ones. This is the exact fix for the two errors we hit on EKS.
            "LD_LIBRARY_PATH": (
                "/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:"
                "/opt/conda/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib"
            ),
        }
    )
    # Application code (small, changes often — kept in a late layer)
    .add_local_file(str(REPO / "face_swap.py"), "/app/face_swap.py")
    .add_local_file(str(REPO / "restoration.py"), "/app/restoration.py")
    # Vendored basicsr/facelib for CodeFormer + its four weight files
    .add_local_dir(str(REPO / "CodeFormer"), "/app/CodeFormer")
    # inswapper_128.onnx
    .add_local_dir(str(REPO / "models"), "/app/models")
    # buffalo_l face detector/recognizer models (usually in ~/.insightface)
    .add_local_dir(
        str(REPO / "insightface_models"),
        "/root/.insightface/models",
    )
)


app = modal.App("face-swap", image=image)

# Persistent volume for pre-processed template assets: original video,
# extracted audio, per-frame face detection results, target-face reference.
# One "template" = one campaign video.
templates_vol = modal.Volume.from_name(
    "face-swap-templates", create_if_missing=True,
)


@app.cls(
    gpu="L4",
    volumes={"/templates": templates_vol},
    # 5 min of idle after each request before container shuts down.
    # Chat traffic that clusters within 5 min of last message stays warm.
    scaledown_window=300,
    # Per-invocation timeout. CodeFormer on ~200 face-frames of 1080p takes
    # 3-6 min on L4; default 300s is too tight. 900s covers full-quality on
    # a 15s @ 1080p clip with headroom.
    timeout=900,
    # Memory snapshot is DISABLED here — CUDA state doesn't survive Modal's
    # snapshot/restore cleanly (we saw "no CUDA-capable device detected" on
    # restores). Cold starts are ~30-60 s without it; subsequent requests
    # within scaledown_window are instant regardless.
    enable_memory_snapshot=False,
    min_containers=0,   # scale to zero when idle → $0 idle cost
    max_containers=16,  # cap for cost control during bursts
    cpu=4.0,
    memory=16384,
)
class FaceSwap:
    @modal.enter()
    def load(self):
        """Runs once per container. Only the always-needed, cheap pieces load
        here (face analyzer + templates). The heavy per-pipeline models
        (inswapper, CodeFormer/RetinaFace/BiSeNet, XSeg, hyperswap, GPEN) are
        loaded lazily on first use via _ensure_models() — so an inswapper
        request no longer pays to load hyperswap + GPEN (and vice-versa),
        roughly halving cold start for a single pipeline."""
        import os
        import sys

        sys.path.insert(0, "/app")
        os.chdir("/app")

        from insightface.app import FaceAnalysis

        import onnxruntime as ort

        import restoration

        self._ort = ort
        self.restoration = restoration
        self._providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.analyzer = FaceAnalysis(name="buffalo_l", providers=self._providers)
        # det_thresh lowered from insightface's default 0.5 — ad footage often
        # cuts to a blurred/small-scale background reaction shot of the same
        # subject (e.g. a cheering crowd shot behind a hero product shot).
        # 0.5 misses that face entirely, leaving it unswapped. match_threshold
        # (identity-similarity gate, unchanged) still filters out wrong-person
        # matches, so this only recovers coverage — it doesn't loosen identity.
        self.analyzer.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.3)

        # Lazily-populated heavy models (see _ensure_models).
        self.swapper = None
        self.codeformer_net = None
        self.face_restore_helper = None
        self.cf_device = None
        self.xseg_session = None
        self._xseg_input_name = None
        self.hyperswap_session = None
        self._hyperswap_in = None
        self.gpen_session = None
        self._gpen_in = None

        import numpy as _np
        # arcface_128 5-point alignment template (normalized 0..1), used by
        # hyperswap. ffhq_512 template used by GPEN.
        self._TPL_ARCFACE_128 = _np.array([
            [0.36167656, 0.40387734], [0.63696719, 0.40235469],
            [0.50019687, 0.56044219], [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ], dtype=_np.float32)
        self._TPL_FFHQ_512 = _np.array([
            [0.37691676, 0.46864664], [0.62285697, 0.46912813],
            [0.50123859, 0.61331904], [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ], dtype=_np.float32)

    def _ensure_models(self, pipeline, enhance, preserve_occlusions):
        """Load exactly the models this request needs, once per container.

        Cached on self, so the first request of a given pipeline pays the load
        and subsequent (warm) requests are instant. Cuts cold start by skipping
        the other pipeline's large ONNX graphs entirely.
        """
        if pipeline == "hyperswap":
            # hyperswap_1a_256 (FaceFusion 2025) — 256px native swapper, uses
            # the L2-normalized arcface embedding directly (no emap). Emits its
            # own soft face mask as a 2nd output.
            if self.hyperswap_session is None:
                self.hyperswap_session = self._ort.InferenceSession(
                    "/app/models/hyperswap_1a_256.onnx", providers=self._providers,
                )
                self._hyperswap_in = [
                    i.name for i in self.hyperswap_session.get_inputs()
                ]
            # gpen_bfr_512 blind-face-restoration enhancer (natural skin,
            # invents no identity-distinguishing features).
            if enhance and self.gpen_session is None:
                self.gpen_session = self._ort.InferenceSession(
                    "/app/models/gpen_bfr_512.onnx", providers=self._providers,
                )
                self._gpen_in = self.gpen_session.get_inputs()[0].name
        else:
            if self.swapper is None:
                from insightface import model_zoo
                self.swapper = model_zoo.get_model(
                    "/app/models/inswapper_128.onnx", providers=self._providers,
                )
            # CodeFormer (+ its RetinaFace + BiSeNet helper) is the heaviest
            # load — only pay it for inswapper+enhance.
            if enhance and self.codeformer_net is None:
                self.restoration.check_ckpts()
                self.cf_device = self.restoration.pick_device()
                self.codeformer_net = self.restoration.load_codeformer(self.cf_device)
                self.face_restore_helper = self.restoration.make_face_restore_helper(
                    self.cf_device, upscale=1,
                )

        # XSeg occluder mask (FaceFusion's xseg_3.onnx) — used by both pipelines
        # when preserving occlusions (hands/food/mic over the face).
        if preserve_occlusions and self.xseg_session is None:
            self.xseg_session = self._ort.InferenceSession(
                "/app/models/xseg_3.onnx", providers=self._providers,
            )
            self._xseg_input_name = self.xseg_session.get_inputs()[0].name

    # ---------- snype-v1 SOTA swap helpers ----------
    def _warp_to_template(self, frame, kps, template, size):
        """Align a face crop to a normalized 5-point template at `size`.
        Returns (crop, affine_matrix). Mirrors FaceFusion's warp."""
        import cv2
        import numpy as np
        tpl = template * float(size)
        M = cv2.estimateAffinePartial2D(
            np.asarray(kps, dtype=np.float32), tpl,
            method=cv2.RANSAC, ransacReprojThreshold=100,
        )[0]
        crop = cv2.warpAffine(
            frame, M, (size, size),
            borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA,
        )
        return crop, M

    def _paste_back_affine(self, base, crop, crop_mask, M):
        """Inverse-warp a crop back onto the base frame via a soft mask."""
        import cv2
        import numpy as np
        h, w = base.shape[:2]
        inv = cv2.invertAffineTransform(M)
        inv_mask = cv2.warpAffine(crop_mask, inv, (w, h)).clip(0, 1)
        inv_mask = inv_mask[..., None]
        inv_crop = cv2.warpAffine(crop, inv, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out = base.astype(np.float32) * (1 - inv_mask) + inv_crop.astype(np.float32) * inv_mask
        return out.astype(np.uint8)

    def _soft_box_mask(self, size, blur=0.25):
        """Feathered square mask (1 interior → 0 edges) for seamless paste."""
        import cv2
        import numpy as np
        m = np.ones((size, size), np.float32)
        b = max(int(size * blur), 1)
        m[:b, :] = 0; m[-b:, :] = 0; m[:, :b] = 0; m[:, -b:] = 0
        k = b * 2 + 1
        return cv2.GaussianBlur(m, (k, k), 0)

    def _color_transfer_lab(self, src_crop, ref_crop):
        """Reinhard LAB transfer — push swapped-crop color stats toward the
        original face crop so the paste tone matches the surrounding skin."""
        import cv2
        import numpy as np
        s = cv2.cvtColor(src_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        r = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        for c in range(3):
            sm, ss = s[..., c].mean(), s[..., c].std() + 1e-6
            rm, rs = r[..., c].mean(), r[..., c].std() + 1e-6
            s[..., c] = (s[..., c] - sm) * (rs / ss) + rm
        return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    def _hyperswap(self, frame, kps, src_normed_emb, pixel_boost=512, color_match=True):
        """Full-frame hyperswap with FaceFusion-style pixel-boost.

        pixel_boost (>=256, multiple of 256): extract the aligned crop at this
        resolution, polyphase-decompose into (pixel_boost/256)^2 phase tiles,
        run the 256 model on each, and reinterleave — yielding ~pixel_boost
        effective detail from a 256 model. 512 = 4 tiles (2x detail, ~4x the
        forwards). 256 = off (1 tile).
        Then LAB color-match to the original crop tone, paste back through the
        reassembled model mask ∧ feathered box.
        """
        import cv2
        import numpy as np
        MODEL = 256
        pb = max(int(pixel_boost) // MODEL * MODEL, MODEL)
        total = pb // MODEL
        crop, M = self._warp_to_template(frame, kps, self._TPL_ARCFACE_128, pb)
        orig_crop = crop

        if total > 1:
            tiles = (crop.reshape(MODEL, total, MODEL, total, 3)
                     .transpose(1, 3, 0, 2, 4)
                     .reshape(total * total, MODEL, MODEL, 3))
        else:
            tiles = crop[None, ...]

        out_tiles = []
        mask_tiles = []
        for tile in tiles:
            blob = tile[:, :, ::-1].astype(np.float32) / 255.0
            blob = (blob - 0.5) / 0.5
            blob = np.expand_dims(blob.transpose(2, 0, 1), 0).astype(np.float32)
            o = self.hyperswap_session.run(
                None, {"source": src_normed_emb, "target": blob},
            )
            img = o[0][0].transpose(1, 2, 0)
            img = np.clip(img * 0.5 + 0.5, 0, 1)[:, :, ::-1] * 255.0
            out_tiles.append(img.astype(np.uint8))
            mask_tiles.append(np.clip(o[1][0][0], 0, 1))

        if total > 1:
            swapped = (np.stack(out_tiles)
                       .reshape(total, total, MODEL, MODEL, 3)
                       .transpose(2, 0, 3, 1, 4)
                       .reshape(pb, pb, 3))
            model_mask = (np.stack(mask_tiles)
                          .reshape(total, total, MODEL, MODEL)
                          .transpose(2, 0, 3, 1)
                          .reshape(pb, pb))
        else:
            swapped = out_tiles[0]
            model_mask = mask_tiles[0]

        if color_match:
            swapped = self._color_transfer_lab(swapped, orig_crop)
        model_mask = cv2.GaussianBlur(model_mask, (11, 11), 0)
        crop_mask = np.minimum(self._soft_box_mask(pb, 0.25), model_mask)
        return self._paste_back_affine(frame, swapped, crop_mask, M)

    @staticmethod
    def _match_target(faces, tgt_embs, match_threshold):
        """Return (best_idx, best_sim) of the face matching the target identity.

        tgt_embs is a LIST of normalized reference embeddings — the same
        subject can appear as different-looking face renders across shots
        (common in AI-generated ads: a close-up + a wide shot render the
        protagonist differently). A face is scored by its MAX similarity to
        any reference, so all of the subject's appearances match while
        bystanders (dissimilar to every reference) stay below threshold.
        """
        import numpy as np
        if not isinstance(tgt_embs, (list, tuple)):
            tgt_embs = [tgt_embs]
        best_idx, best_sim = -1, -1.0
        for i, fd in enumerate(faces):
            e = np.asarray(fd["normed_embedding"], dtype=np.float32)
            n = np.linalg.norm(e)
            e = e / n if n > 0 else e
            sim = max(float(np.dot(e, te)) for te in tgt_embs)
            if sim > best_sim:
                best_sim, best_idx = sim, i
        return best_idx, best_sim

    def _smooth_kps_sequence(self, kps_list, win=5, cut_ratio=8.0):
        """Temporal smoothing of the target's 5-point landmarks across frames
        to kill per-frame detector jitter (the main 'swimming' tell in video).
        Gap-aware (skips frames with no match) and cut-aware (won't smooth
        across a hard scene cut, detected via a large inter-frame centroid
        jump relative to eye distance)."""
        import numpy as np
        n = len(kps_list)
        out = [None] * n
        i = 0
        while i < n:
            if kps_list[i] is None:
                i += 1
                continue
            run = [i]
            j = i
            while j + 1 < n and kps_list[j + 1] is not None:
                prev, cur = kps_list[j], kps_list[j + 1]
                scale = np.linalg.norm(prev[0] - prev[1]) + 1e-6  # eye distance
                move = np.linalg.norm(cur.mean(0) - prev.mean(0))
                if move > cut_ratio * scale:
                    break
                run.append(j + 1)
                j += 1
            arr = np.stack([kps_list[k] for k in run])  # (R,5,2)
            R = len(run)
            half = win // 2
            for r in range(R):
                lo, hi = max(0, r - half), min(R, r + half + 1)
                out[run[r]] = arr[lo:hi].mean(axis=0).astype(np.float32)
            i = j + 1
        return out

    def _gpen_enhance(self, frame, kps, blend=0.8):
        """GPEN-512 face restoration on the given face, blended back."""
        import cv2
        import numpy as np
        crop, M = self._warp_to_template(frame, kps, self._TPL_FFHQ_512, 512)
        blob = crop[:, :, ::-1].astype(np.float32) / 255.0
        blob = (blob - 0.5) / 0.5
        blob = np.expand_dims(blob.transpose(2, 0, 1), 0).astype(np.float32)
        enh = self.gpen_session.run(None, {self._gpen_in: blob})[0][0]
        enh = np.clip(enh, -1, 1)
        enh = ((enh + 1) / 2).transpose(1, 2, 0)
        enh = (enh * 255.0).round().astype(np.uint8)[:, :, ::-1]
        pasted = self._paste_back_affine(frame, enh, self._soft_box_mask(512, 0.25), M)
        return cv2.addWeighted(pasted, blend, frame, 1 - blend, 0)

    def _analyze_padded(self, img, pad=0.5):
        """analyzer.get() but pad-and-retry when nothing is found. Tight,
        edge-to-edge face crops (head/chin cut off, no margin) — common for
        supplied target/source images — defeat the detector, which expects
        some context around the face. A replicate-border pad restores it.
        Only for single-image target/source/ref detection, never the per-frame
        video pass (those bboxes/kps must stay in true frame coords)."""
        import cv2
        faces = self.analyzer.get(img)
        if faces:
            return faces
        h, w = img.shape[:2]
        for p in (pad, pad * 2):
            py, px = int(h * p), int(w * p)
            padded = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE)
            faces = self.analyzer.get(padded)
            if faces:
                return faces
        return []

    def _align_face_512(self, img, kps):
        """Align face crop to 512x512 for CodeFormer, returning (crop, M)."""
        import numpy as np
        from insightface.utils import face_align
        return face_align.norm_crop2(img, np.asarray(kps), 512)

    def _batch_codeformer(self, cropped_512_list, fidelity: float):
        """Batched CodeFormer forward. Bypasses face_helper (which would
        re-run RetinaFace per frame). Input/output: list of 512x512 BGR uint8.
        """
        import torch
        from basicsr.utils import img2tensor, tensor2img
        from torchvision.transforms.functional import normalize

        ts = []
        for face in cropped_512_list:
            t = img2tensor(face / 255.0, bgr2rgb=True, float32=True)
            normalize(t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            ts.append(t)
        batch = torch.stack(ts).to(self.cf_device)  # (B, 3, 512, 512)
        with torch.no_grad():
            try:
                out = self.codeformer_net(batch, w=fidelity, adain=True)[0]
            except RuntimeError as e:
                # OOM fallback → per-frame
                print(f"[cf-batch] batch of {len(cropped_512_list)} OOM'd: {e}. "
                      f"Falling back to per-frame forward.")
                out_list = []
                for t in ts:
                    with torch.no_grad():
                        out_list.append(
                            self.codeformer_net(t.unsqueeze(0).to(self.cf_device),
                                                w=fidelity, adain=True)[0].squeeze(0)
                        )
                out = torch.stack(out_list)
        return [
            tensor2img(out[i], rgb2bgr=True, min_max=(-1, 1)).astype("uint8")
            for i in range(out.shape[0])
        ]

    def _paste_restored_back(self, base_img, restored_512, M_align,
                             inner_face_only=True):
        """Warp a restored 512x512 crop back onto the base frame with a
        feathered edge. Same soft-edge behavior as face_helper does, but no
        model calls involved.

        inner_face_only: taper the paste mask to 0 over the top hairline strip
        of the aligned 512 face, so CodeFormer's sharpening is applied to the
        inner face (brows/eyes/nose/mouth/cheeks) but NOT the hairline. The
        hairline keeps the soft base swap, so the boundary where the swapped
        face meets the actor's original hair doesn't get sharpened into odd
        stray hairs.
        """
        import cv2
        import numpy as np

        h, w = base_img.shape[:2]
        IM = cv2.invertAffineTransform(M_align)
        warped = cv2.warpAffine(restored_512, IM, (w, h))

        # Soft face-region mask in the aligned 512 space.
        mask_512 = np.ones((512, 512), dtype=np.float32)
        if inner_face_only:
            # In the arcface-aligned 512 crop the eyes sit ~y=200; the hairline
            # is the top strip. Fade the mask to 0 above ~0.14H so the top
            # hairline reverts to the (soft) base swap; keep full weight below
            # ~0.30H so the forehead skin + inner face stay CodeFormer-sharp.
            yy = np.arange(512, dtype=np.float32)[:, None]
            y_zero = 512 * 0.14   # above this: 0 (hairline kept soft)
            y_full = 512 * 0.30   # below this: 1 (inner face enhanced)
            vgrad = np.clip((yy - y_zero) / (y_full - y_zero), 0.0, 1.0)
            mask_512 = mask_512 * vgrad
        mask = cv2.warpAffine(mask_512, IM, (w, h))
        mask = cv2.erode(mask, np.ones((15, 15), np.uint8), iterations=1)
        mask = cv2.GaussianBlur(mask, (17, 17), 0)
        m3 = mask[..., None]

        return (
            warped.astype(np.float32) * m3
            + base_img.astype(np.float32) * (1.0 - m3)
        ).astype(np.uint8)

    def _face_only_mask(self, frame, kps, forehead_trim=0.0):
        """Soft [0..1] float mask (same HxW as `frame`), ~1 where XSeg
        classifies 'face' and ~0 where it sees an occluder.

        XSeg was trained on face-swap-in-the-wild data specifically to
        identify occluding objects (hands, food, microphones, hair
        strands) that should NOT be overwritten by the swap output.
        Correctly preserves the burger during eating frames.

        forehead_trim > 0 additionally tapers the mask to 0 above the
        forehead so the swap doesn't paste the *source's* hairline onto a
        target with a higher/receding hairline (which shows up as odd extra
        hair on the forehead). The value is how far above the eye line, in
        eye-distance units, to keep full weight before fading out; ~0.6-0.8
        keeps the eyebrows/brow but drops the hairline zone.
        """
        import cv2
        import numpy as np
        from insightface.utils import face_align

        # Align to 256x256 — XSeg's native input size.
        aligned, M = face_align.norm_crop2(frame, np.asarray(kps), 256)

        # Preprocess: BGR→RGB, [0..1], NHWC (channels-last — XSeg comes from
        # DeepFaceLab which uses TF layout).
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = rgb[np.newaxis, ...]  # (1, 256, 256, 3)

        out = self.xseg_session.run(None, {self._xseg_input_name: inp})[0]
        mask_256 = out[0, :, :, 0]  # (256, 256), soft [0..1], 1 = face

        # Warp back to frame coords + soft edge
        h, w = frame.shape[:2]
        IM = cv2.invertAffineTransform(M)
        mask_frame = cv2.warpAffine(mask_256, IM, (w, h))
        mask_frame = cv2.GaussianBlur(mask_frame, (11, 11), 0)

        if forehead_trim and forehead_trim > 0:
            k = np.asarray(kps, dtype=np.float32)
            eyes = k[:2]                       # right eye, left eye
            eye_y = float(eyes[:, 1].mean())
            eye_dx = float(np.linalg.norm(eyes[0] - eyes[1])) + 1e-6
            fade = 0.5                         # fade band width, eye-dist units
            top_full = eye_y - forehead_trim * eye_dx           # full weight at/below
            top_zero = eye_y - (forehead_trim + fade) * eye_dx  # zero at/above
            yy = np.arange(h, dtype=np.float32)[:, None]
            vgrad = np.clip((yy - top_zero) / (top_full - top_zero + 1e-6), 0.0, 1.0)
            mask_frame = mask_frame * vgrad
        return mask_frame

    @modal.method()
    def swap(
        self,
        video_bytes: bytes,
        source_face_bytes: bytes,
        target_face_bytes: bytes,
        enhance: bool = False,
        codeformer_fidelity: float = 0.9,
        match_threshold: float = 0.25,
    ) -> dict:
        """One face-swap. Returns dict with output mp4 bytes + timing breakdown.

        Args:
            video_bytes: source video (mp4/mov)
            source_face_bytes: image bytes of the NEW identity (from-face)
            target_face_bytes: image bytes of the face IN THE VIDEO to swap
            enhance: run CodeFormer face restoration (slower, cleaner)
            codeformer_fidelity: 0..1, higher = closer to raw swap
            match_threshold: min cosine similarity to consider a match

        Returns:
            {"output": bytes, "timing": {...}}
        """
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        import cv2
        import numpy as np

        wall0 = time.time()

        workdir = Path(tempfile.mkdtemp(prefix="fsm_"))
        video_path = workdir / "in.mp4"
        video_path.write_bytes(video_bytes)

        src_img = cv2.imdecode(np.frombuffer(source_face_bytes, np.uint8),
                               cv2.IMREAD_COLOR)
        tgt_img = cv2.imdecode(np.frombuffer(target_face_bytes, np.uint8),
                               cv2.IMREAD_COLOR)

        # Get face embeddings from the reference images
        src_faces = self._analyze_padded(src_img)
        tgt_faces = self._analyze_padded(tgt_img)
        if not src_faces:
            raise ValueError("no face detected in source_face image")
        if not tgt_faces:
            raise ValueError("no face detected in target_face image")

        def _biggest(faces):
            return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                                            * (f.bbox[3] - f.bbox[1]))

        src_face = _biggest(src_faces)
        tgt_face = _biggest(tgt_faces)

        def _norm(v):
            n = np.linalg.norm(v)
            return v / n if n > 0 else v

        tgt_emb = _norm(tgt_face.normed_embedding)

        frames_in = workdir / "frames_in"
        frames_out = workdir / "frames_out"
        frames_in.mkdir()
        frames_out.mkdir()

        t_extract0 = time.time()
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-vsync", "0", "-q:v", "1",
             str(frames_in / "frame_%08d.png")],
            check=True, capture_output=True,
        )

        probe = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate,duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            text=True,
        ).splitlines()
        num, den = probe[0].split("/")
        fps = float(num) / float(den)

        frame_files = sorted(frames_in.glob("frame_*.png"))
        t_extract1 = time.time()

        t_swap0 = time.time()
        swapped_count = 0
        for frame_path in frame_files:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue

            faces = self.analyzer.get(frame)
            out = frame
            if faces:
                best = max(faces, key=lambda f: float(
                    np.dot(_norm(f.normed_embedding), tgt_emb)))
                best_sim = float(np.dot(_norm(best.normed_embedding), tgt_emb))
                if best_sim >= match_threshold:
                    out = self.swapper.get(frame, best, src_face, paste_back=True)
                    if enhance and self.codeformer_net is not None:
                        h, w = out.shape[:2]
                        out = self.restoration.face_restoration(
                            out,
                            background_enhance=False,
                            face_upsample=False,
                            upscale=1,
                            codeformer_fidelity=codeformer_fidelity,
                            upsampler=None,
                            codeformer_net=self.codeformer_net,
                            device=self.cf_device,
                            face_helper=self.face_restore_helper,
                        )
                        if out.shape[:2] != (h, w):
                            out = cv2.resize(out, (w, h),
                                             interpolation=cv2.INTER_LANCZOS4)
                    swapped_count += 1

            cv2.imwrite(str(frames_out / frame_path.name), out)
        t_swap1 = time.time()

        # Encode back to mp4, preserve audio if present
        audio_path = workdir / "audio.m4a"
        has_audio = subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path),
             "-vn", "-acodec", "copy", str(audio_path)],
            capture_output=True,
        ).returncode == 0 and audio_path.exists()

        output_path = workdir / "out.mp4"
        enc = ["ffmpeg", "-y", "-framerate", f"{fps}",
               "-i", str(frames_out / "frame_%08d.png")]
        if has_audio:
            enc += ["-i", str(audio_path)]
        enc += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-preset", "medium"]
        if has_audio:
            enc += ["-c:a", "aac", "-shortest"]
        enc += [str(output_path)]
        subprocess.run(enc, check=True, capture_output=True)

        wall1 = time.time()
        output = output_path.read_bytes()
        shutil.rmtree(workdir, ignore_errors=True)

        return {
            "output": output,
            "timing": {
                "total_s": round(wall1 - wall0, 2),
                "extract_s": round(t_extract1 - t_extract0, 2),
                "swap_s": round(t_swap1 - t_swap0, 2),
                "encode_s": round(wall1 - t_swap1, 2),
                "frames": len(frame_files),
                "swapped_frames": swapped_count,
                "fps_input": round(fps, 2),
            },
        }


    @modal.method()
    def preprocess(self, template_id: str, video_bytes: bytes,
                   target_face_bytes: bytes) -> dict:
        """One-time per template. Extract audio, detect faces on every frame,
        save everything to the shared Volume under /templates/<id>/.

        Cached artifacts:
          video.mp4        original video (used later to decode frames on demand)
          audio.m4a        extracted audio track for later re-mux
          meta.json        {fps, duration, width, height, num_frames, num_face_frames}
          frame_faces.pkl  list[list[dict]] — per-frame detected face dicts
          target_face.pkl  dict — reference face for identity matching
        """
        import json
        import pickle
        import shutil
        import subprocess
        import tempfile
        import time
        from pathlib import Path

        import cv2
        import numpy as np

        t0 = time.time()
        template_dir = Path(f"/templates/{template_id}")
        if template_dir.exists():
            shutil.rmtree(template_dir)
        template_dir.mkdir(parents=True, exist_ok=True)

        # Save the original video into the volume for later decoding
        video_path = template_dir / "video.mp4"
        video_path.write_bytes(video_bytes)

        # Extract audio (best-effort; not every template has audio)
        audio_path = template_dir / "audio.m4a"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path),
             "-vn", "-acodec", "copy", str(audio_path)],
            capture_output=True,
        )
        if not audio_path.exists() or audio_path.stat().st_size == 0:
            audio_path.unlink(missing_ok=True)

        # Probe metadata — JSON to avoid brittle line-order parsing.
        probe_json = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries",
             "stream=r_frame_rate,avg_frame_rate,nb_frames,duration,width,height",
             "-of", "json", str(video_path)],
            text=True,
        )
        stream0 = json.loads(probe_json)["streams"][0]

        def _rate(val):
            if not val or val in ("0/0", "N/A"):
                return None
            if "/" in str(val):
                num, den = str(val).split("/")
                den = float(den or "1")
                return float(num) / den if den else None
            return float(val)

        duration = float(stream0.get("duration") or 0.0)
        width = int(stream0.get("width") or 0)
        height = int(stream0.get("height") or 0)

        # Reassemble at the *real playback* rate, not r_frame_rate.
        # r_frame_rate is a nominal/base rate (e.g. the timebase tick rate)
        # and for VFR or mislabeled sources can be 2x the true rate — using it
        # to re-encode compresses the output (e.g. a 36s/24fps clip tagged
        # 48fps came out 18s, desyncing audio). Prefer nb_frames/duration
        # (exact realized rate), then avg_frame_rate, then r_frame_rate.
        nb_frames = None
        try:
            nb_frames = int(stream0.get("nb_frames"))
        except (TypeError, ValueError):
            nb_frames = None

        fps = None
        if nb_frames and duration > 0:
            fps = nb_frames / duration
        if not fps:
            fps = _rate(stream0.get("avg_frame_rate"))
        if not fps:
            fps = _rate(stream0.get("r_frame_rate"))
        if not fps:
            fps = 25.0

        # Detect target reference face
        tgt_arr = np.frombuffer(target_face_bytes, np.uint8)
        tgt_img = cv2.imdecode(tgt_arr, cv2.IMREAD_COLOR)
        tgt_faces = self._analyze_padded(tgt_img)
        if not tgt_faces:
            raise ValueError("no face detected in target_face image")
        tgt_face = max(
            tgt_faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

        # Iterate frames via VideoCapture (no PNG extraction — saves ~1 GB
        # per template and ~4 s of disk IO per preprocess).
        cap = cv2.VideoCapture(str(video_path))
        per_frame_faces = []
        face_frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            faces = self.analyzer.get(frame)
            serialized = []
            for f in faces:
                serialized.append({
                    "bbox": np.asarray(f.bbox, dtype=np.float32),
                    "kps": np.asarray(f.kps, dtype=np.float32),
                    "det_score": float(f.det_score),
                    "normed_embedding": np.asarray(f.normed_embedding, dtype=np.float32),
                    "embedding": np.asarray(f.embedding, dtype=np.float32),
                })
            per_frame_faces.append(serialized)
            if serialized:
                face_frame_count += 1
        cap.release()

        with open(template_dir / "frame_faces.pkl", "wb") as fh:
            pickle.dump(per_frame_faces, fh, protocol=pickle.HIGHEST_PROTOCOL)

        with open(template_dir / "target_face.pkl", "wb") as fh:
            pickle.dump({
                "bbox": np.asarray(tgt_face.bbox, dtype=np.float32),
                "kps": np.asarray(tgt_face.kps, dtype=np.float32),
                "normed_embedding": np.asarray(tgt_face.normed_embedding, dtype=np.float32),
                "embedding": np.asarray(tgt_face.embedding, dtype=np.float32),
            }, fh, protocol=pickle.HIGHEST_PROTOCOL)

        meta = {
            "template_id": template_id,
            "fps": round(fps, 3),
            "duration": duration,
            "width": width,
            "height": height,
            "num_frames": len(per_frame_faces),
            "num_face_frames": face_frame_count,
            "has_audio": audio_path.exists(),
            "preprocess_wall_s": round(time.time() - t0, 2),
        }
        with open(template_dir / "meta.json", "w") as fh:
            json.dump(meta, fh)

        # Make the changes visible to other containers
        templates_vol.commit()
        return meta

    @modal.method()
    def swap_cached(
        self,
        template_id: str,
        source_face_bytes: bytes,
        enhance: bool = False,
        codeformer_fidelity: float = 0.9,
        match_threshold: float = 0.25,
        segments: list | None = None,
        preserve_occlusions: bool = True,
        pipeline: str = "hyperswap",
        pixel_boost: int = 512,
        stabilize: bool = True,
        extra_ref_faces_bytes: list | None = None,
        frame_start: int = 0,
        frame_end: int | None = None,
        mux_audio: bool = True,
        min_match_run: int = 3,
        exclude_ref_faces_bytes: list | None = None,
        exclude_margin: float = 0.05,
        forehead_trim: float = 0.0,
    ) -> dict:
        """Per-user request. Uses cached per-frame face detections — skips the
        expensive detection pass over the video (~50 s → ~0 s on 15s @ 1080p).

        pipeline:
          "hyperswap" (default, snype-v1) — hyperswap_1a_256 (256px native) +
              LAB color-transfer, optional GPEN-512 enhancer. Photorealistic.
          "inswapper" — legacy inswapper_128 + optional batched CodeFormer.
              Kept for A/B comparison.

        frame_start / frame_end / mux_audio: for parallel chunked rendering.
          Process only frames [frame_start, frame_end) and, when mux_audio is
          False, return a *video-only* segment (no audio) so an orchestrator can
          concat several chunk segments and mux the audio once. Defaults render
          the whole clip with audio (unchanged single-shot behaviour). The
          temporal-stabilization pre-pass still runs over the full sequence in
          every chunk, so smoothed landmarks are identical across chunk
          boundaries (no seam).
        """
        import json
        import pickle
        import shutil
        import subprocess
        import tempfile
        import time
        from pathlib import Path

        import cv2
        import numpy as np
        from insightface.app.common import Face

        # Pick up any templates added since this container started
        templates_vol.reload()

        template_dir = Path(f"/templates/{template_id}")
        if not template_dir.exists():
            raise ValueError(f"template not found: {template_id}")

        with open(template_dir / "meta.json") as f:
            meta = json.load(f)
        with open(template_dir / "frame_faces.pkl", "rb") as f:
            per_frame_faces = pickle.load(f)
        with open(template_dir / "target_face.pkl", "rb") as f:
            tgt_face_data = pickle.load(f)

        # Load only the models this pipeline/options need (lazy, cached).
        self._ensure_models(pipeline, enhance, preserve_occlusions)

        def _norm(v):
            n = np.linalg.norm(v)
            return v / n if n > 0 else v

        tgt_emb = _norm(tgt_face_data["normed_embedding"])
        # Multi-reference target set: the template's stored face plus any extra
        # reference images (other shots where the subject renders differently).
        tgt_embs = [tgt_emb]
        for ref_bytes in (extra_ref_faces_bytes or []):
            ref_img = cv2.imdecode(
                np.frombuffer(ref_bytes, np.uint8), cv2.IMREAD_COLOR,
            )
            ref_faces = self._analyze_padded(ref_img)
            if ref_faces:
                rf = max(
                    ref_faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
                tgt_embs.append(_norm(np.asarray(rf.normed_embedding, dtype=np.float32)))

        # Exclusion refs: identities we must NEVER swap (e.g. a look-alike who
        # sits next to the target and whose small-scale cos-sim grazes the
        # match threshold). A face is swapped only if it is more similar to the
        # target than to any exclusion identity — so an exact exclusion match
        # (~1.0 to its own ref) is rejected regardless of its target sim.
        exclude_embs = []
        for ref_bytes in (exclude_ref_faces_bytes or []):
            ex_img = cv2.imdecode(np.frombuffer(ref_bytes, np.uint8), cv2.IMREAD_COLOR)
            ex_faces = self._analyze_padded(ex_img)
            if ex_faces:
                ef = max(ex_faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                exclude_embs.append(_norm(np.asarray(ef.normed_embedding, dtype=np.float32)))

        t0 = time.time()

        # Compute source-face embedding (user's uploaded face). Only inference
        # step needed on the analyzer per request.
        src_img = cv2.imdecode(
            np.frombuffer(source_face_bytes, np.uint8), cv2.IMREAD_COLOR,
        )
        src_faces = self._analyze_padded(src_img)
        if not src_faces:
            raise ValueError("no face detected in source_face image")
        src_face = max(
            src_faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        # hyperswap consumes the L2-normalized arcface embedding directly.
        src_normed_emb = _norm(
            np.asarray(src_face.normed_embedding, dtype=np.float32)
        ).reshape(1, -1).astype(np.float32)
        t_src = time.time() - t0

        workdir = Path(tempfile.mkdtemp(prefix="fscache_"))
        output_path = workdir / "out.mp4"

        # Normalize segments: list of {start, end} in seconds. If unset, treat
        # as "swap everywhere". Frames outside any active segment are copied
        # through untouched — no inswapper + no CodeFormer work → huge win.
        def _in_any_segment(t: float) -> bool:
            if not segments:
                return True
            for s in segments:
                if float(s["start"]) <= t < float(s["end"]):
                    return True
            return False

        fps = float(meta["fps"] or 25.0)
        W = int(meta.get("width") or 0)
        H = int(meta.get("height") or 0)

        audio_path = template_dir / "audio.m4a"
        has_audio = audio_path.exists() and audio_path.stat().st_size > 0
        want_audio = mux_audio and has_audio

        # Raw-frame pipe: stream BGR frames straight into ffmpeg's stdin and let
        # it encode concurrently, instead of writing 850+ 1080p PNGs to disk and
        # re-reading them. Writing/re-reading the PNG sequence was the dominant
        # cost of the loop (h264 decode is ~6 ms/frame; a 1080p PNG write is
        # ~90 ms). Encoding now overlaps the swap loop, so there's no separate
        # encode pass.
        enc = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-"]
        if want_audio:
            enc += ["-i", str(audio_path)]
        # 'medium' (not 'veryfast'): at a fixed CRF the faster presets spend
        # far fewer bits on fine spatial detail, which visibly softened the
        # swapped face vs the earlier PNG-sequence path (which used medium).
        # Encoding overlaps the swap loop via the pipe, so the extra encode
        # cost is largely hidden.
        enc += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-preset", "medium"]
        if not mux_audio:
            # concat-friendly segment: closed GOP, keyframe at frame 0.
            enc += ["-x264-params", "scenecut=0:open_gop=0"]
        if want_audio:
            enc += ["-c:a", "aac", "-shortest", "-map", "0:v:0", "-map", "1:a:0"]
        enc += [str(output_path)]
        _enc_proc = subprocess.Popen(
            enc, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

        # V2 optimizations:
        # (1) Batch CodeFormer forward passes to amortize GPU launch overhead.
        # (2) Bypass face_restore_helper entirely, which was re-running its
        #     internal RetinaFace on every frame despite us having cached kps.
        # Together these cut per-frame CF time by roughly 3-4x.
        CF_BATCH = 8

        # Frames must reach the pipe in strict order, but the batched CodeFormer
        # path produces swapped frames out of order (flushed in batches, with
        # pass-through frames interleaved). Buffer results and drain the
        # contiguous prefix — holds at most ~CF_BATCH frames, not the whole clip.
        _ready = {}
        _next_write = [frame_start]

        def _emit(global_idx_, img_):
            _ready[global_idx_] = np.ascontiguousarray(img_)
            nw = _next_write[0]
            while nw in _ready:
                _enc_proc.stdin.write(_ready.pop(nw).tobytes())
                nw += 1
            _next_write[0] = nw

        def _write_frame(global_idx_, img_):
            _emit(global_idx_, img_)

        def _apply_xseg_and_write(idx_, orig_, frame_with_cf_, kps_):
            """Final compose step: XSeg-mask blend + write PNG."""
            if preserve_occlusions:
                mask = self._face_only_mask(orig_, kps_, forehead_trim=forehead_trim)
                mask3 = mask[..., None]
                out_ = (
                    frame_with_cf_.astype(np.float32) * mask3
                    + orig_.astype(np.float32) * (1.0 - mask3)
                ).astype(np.uint8)
            else:
                out_ = frame_with_cf_
            _write_frame(idx_, out_)

        # Buffer of pending face-frames awaiting batch CF. Each entry:
        # (idx, orig_frame, swap_frame, kps, aligned_512, M_align)
        pending = []

        def _flush_pending():
            if not pending:
                return
            crops = [p[4] for p in pending]
            restored = self._batch_codeformer(crops, codeformer_fidelity)
            for (i_, orig_, sw_, kps_, _, M_), r512 in zip(pending, restored):
                sw_cf = self._paste_restored_back(sw_, r512, M_)
                _apply_xseg_and_write(i_, orig_, sw_cf, kps_)
            pending.clear()

        # ---- Unified identity-match pre-pass (both pipelines) ----
        # Match the target once per frame over the whole clip, then require a
        # matched face to persist for a minimum RUN of consecutive frames
        # before we swap it. A genuine subject is on screen for many frames;
        # a borderline look-alike (e.g. another mustached man at ~64px whose
        # identity cos-sim grazes match_threshold) or a detector fluke shows up
        # as isolated 1–2 frame hits. Dropping short runs removes those false
        # positives without touching sustained appearances. Runs are merged
        # across gaps of <= _GAP frames so a single missed detection mid-run
        # doesn't split it.
        def _emb_of(fd):
            e = np.asarray(fd["normed_embedding"], dtype=np.float32)
            n = np.linalg.norm(e)
            return e / n if n > 0 else e

        _match_best = {}     # idx -> best_idx (which detected face matched)
        matched_flags = [False] * len(per_frame_faces)
        for i, faces in enumerate(per_frame_faces):
            if not faces or not _in_any_segment(i / fps):
                continue
            bi, bs = self._match_target(faces, tgt_embs, match_threshold)
            if bi < 0 or bs < match_threshold:
                continue
            # Reject if the matched face is at least as similar to an excluded
            # identity as it is to the target (the look-alike guard).
            if exclude_embs:
                e = _emb_of(faces[bi])
                ex_sim = max(float(np.dot(e, xe)) for xe in exclude_embs)
                if ex_sim + exclude_margin >= bs:
                    continue
            matched_flags[i] = True
            _match_best[i] = bi

        _GAP = 2
        allowed_frames = set()
        run_start = None
        last_hit = None
        for i, m in enumerate(matched_flags + [False]):  # sentinel closes last run
            if m:
                if run_start is None:
                    run_start = i
                last_hit = i
            else:
                if run_start is not None and (i - last_hit) > _GAP:
                    if last_hit - run_start + 1 >= max(1, int(min_match_run)):
                        allowed_frames.update(range(run_start, last_hit + 1))
                    run_start = None
        allowed_frames &= set(_match_best.keys())

        # Temporal stabilization pre-pass (hyperswap only): smooth the matched
        # target's landmarks so the swapped face doesn't shimmer/swim.
        stab_kps = {}
        if pipeline == "hyperswap" and stabilize:
            raw_kps = [None] * len(per_frame_faces)
            for i in allowed_frames:
                raw_kps[i] = np.asarray(
                    per_frame_faces[i][_match_best[i]]["kps"], dtype=np.float32,
                )
            smoothed = self._smooth_kps_sequence(raw_kps)
            stab_kps = {i: k for i, k in enumerate(smoothed) if k is not None}

        t_swap0 = time.time()
        cap = cv2.VideoCapture(str(template_dir / "video.mp4"))
        total_frames = len(per_frame_faces)
        stop_at = total_frames if frame_end is None else min(frame_end, total_frames)
        # Frame-accurate skip to the chunk start (grab() advances the decoder
        # one frame without the pixel copy/colour-convert of read()).
        for _ in range(frame_start):
            if not cap.grab():
                break
        swapped_count = 0
        idx = frame_start
        while idx < stop_at:
            ret, frame = cap.read()
            if not ret:
                break
            t_frame = idx / fps
            faces = per_frame_faces[idx] if idx < len(per_frame_faces) else []
            handled = False

            if faces and _in_any_segment(t_frame):
                # Swap only frames that survived the min-run identity filter.
                if idx in allowed_frames:
                    fd = faces[_match_best[idx]]
                    if pipeline == "hyperswap":
                        # SOTA path: pixel-boosted 256px hyperswap + LAB
                        # color-match + temporal-smoothed landmarks, optional
                        # GPEN-512 enhance, then XSeg occluder blend.
                        kps_use = stab_kps.get(idx, fd["kps"])
                        sw = self._hyperswap(
                            frame, kps_use, src_normed_emb, pixel_boost=pixel_boost,
                        )
                        if enhance:
                            sw = self._gpen_enhance(sw, kps_use)
                        # XSeg occluder mask uses the true (unsmoothed) kps so
                        # occluder localization stays accurate.
                        _apply_xseg_and_write(idx, frame, sw, fd["kps"])
                    else:
                        # Legacy inswapper_128 + optional batched CodeFormer.
                        target_face_obj = Face(
                            bbox=fd["bbox"], kps=fd["kps"],
                            det_score=fd["det_score"], embedding=fd["embedding"],
                        )
                        sw = self.swapper.get(
                            frame, target_face_obj, src_face, paste_back=True,
                        )
                        if enhance and self.codeformer_net is not None:
                            aligned, M = self._align_face_512(sw, fd["kps"])
                            pending.append((idx, frame, sw, fd["kps"], aligned, M))
                            if len(pending) >= CF_BATCH:
                                _flush_pending()
                        else:
                            _apply_xseg_and_write(idx, frame, sw, fd["kps"])
                    swapped_count += 1
                    handled = True

            if not handled:
                _write_frame(idx, frame)
            idx += 1
        cap.release()

        # Flush any remaining face-frames in the buffer
        _flush_pending()
        t_swap = time.time() - t_swap0

        # Close the pipe and let ffmpeg finish draining/encoding.
        t_enc0 = time.time()
        _enc_proc.stdin.close()
        _stderr = _enc_proc.stderr.read()
        rc = _enc_proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg encode failed (rc={rc}): "
                f"{_stderr.decode('utf-8', 'ignore')[-800:]}"
            )
        t_enc = time.time() - t_enc0

        output = output_path.read_bytes()
        shutil.rmtree(workdir, ignore_errors=True)

        return {
            "output": output,
            "timing": {
                "total_s": round(time.time() - t0, 2),
                "src_embed_s": round(t_src, 2),
                "swap_s": round(t_swap, 2),
                "encode_s": round(t_enc, 2),
                "frames": idx - frame_start,
                "frame_start": frame_start,
                "frame_end": stop_at,
                "swapped_frames": swapped_count,
                "fps_input": meta["fps"],
            },
        }


@app.function(
    image=image,
    # Endpoint is dispatch-only (no GPU) — it downloads inputs and calls the
    # GPU class. Keep it cheap: min_containers=1 to eliminate its cold start
    # so the FIRST request to the API always hits a warm dispatcher (even if
    # the GPU still cold-starts).
    min_containers=0,
    scaledown_window=300,
    cpu=1.0,
    memory=1024,
    timeout=900,
)
@modal.fastapi_endpoint(method="POST", label="swap")
def swap_endpoint(payload: dict):
    """POST /swap — real-time face-swap endpoint.

    Two ways to send inputs — pick per field:
      - As HTTP URL:  {"video_url": "https://..."}
      - As base64:    {"video_b64": "AAAAF..."}

    Full body:
        {
          "video_url" | "video_b64":                    input mp4
          "source_face_url" | "source_face_b64":        NEW identity face image
          "target_face_url" | "target_face_b64":        face-in-video reference
          "enhance":               bool (default false — CodeFormer restore),
          "codeformer_fidelity":   0..1 (default 0.9),
          "match_threshold":       0..1 (default 0.25)
        }

    Returns the mp4 bytes directly (Content-Type: video/mp4) with an
    `X-Timing` response header containing JSON timing breakdown.
    """
    import base64
    import json
    import time

    import requests
    from fastapi import HTTPException
    from fastapi.responses import Response

    def _resolve(key: str) -> bytes:
        b64 = payload.get(f"{key}_b64")
        if b64:
            try:
                return base64.b64decode(b64)
            except Exception as e:
                raise HTTPException(400, f"{key}_b64 is not valid base64: {e}")
        url = payload.get(f"{key}_url")
        if url:
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                return r.content
            except Exception as e:
                raise HTTPException(400, f"failed to fetch {key}_url: {e}")
        raise HTTPException(400, f"missing {key}_url or {key}_b64")

    t0 = time.time()
    video = _resolve("video")
    src = _resolve("source_face")
    tgt = _resolve("target_face")

    try:
        result = FaceSwap().swap.remote(
            video_bytes=video,
            source_face_bytes=src,
            target_face_bytes=tgt,
            enhance=bool(payload.get("enhance", False)),
            codeformer_fidelity=float(payload.get("codeformer_fidelity", 0.9)),
            match_threshold=float(payload.get("match_threshold", 0.25)),
        )
    except Exception as e:
        raise HTTPException(500, f"swap failed: {e}")

    timing = {**result["timing"], "endpoint_wall_s": round(time.time() - t0, 2)}
    return Response(
        content=result["output"],
        media_type="video/mp4",
        headers={
            "X-Timing": json.dumps(timing),
            "X-Output-Size": str(len(result["output"])),
        },
    )


@app.function(
    image=image,
    min_containers=0,
    scaledown_window=300,
    cpu=1.0,
    memory=1024,
    timeout=900,
)
@modal.fastapi_endpoint(method="POST", label="swap-upload")
async def swap_upload_endpoint(
    video: _UploadFile = _File(...),
    source_face: _UploadFile = _File(...),
    target_face: _UploadFile = _File(...),
    enhance: bool = _Form(False),
    codeformer_fidelity: float = _Form(0.9),
    match_threshold: float = _Form(0.25),
):
    """POST /swap-upload — same as /swap, direct file upload (no caching).

    multipart/form-data fields:
      video:                  file, input mp4
      source_face:            file, NEW identity face image
      target_face:            file, face-in-video reference
      enhance:                text "true"/"false" (default false)
      codeformer_fidelity:    text 0..1 (default 0.9)
      match_threshold:        text 0..1 (default 0.25)

    curl example:
        curl -X POST https://<workspace>--swap-upload.modal.run \\
            -F "video=@video.mp4" \\
            -F "source_face=@user_face.png" \\
            -F "target_face=@target_ref.jpg" \\
            -F "enhance=true" \\
            -o out.mp4

    Returns the mp4 bytes directly (Content-Type: video/mp4) with an
    `X-Timing` response header containing JSON timing breakdown.
    """
    import json
    import time

    from fastapi import HTTPException
    from fastapi.responses import Response

    t0 = time.time()
    video_bytes = await video.read()
    src_bytes = await source_face.read()
    tgt_bytes = await target_face.read()

    try:
        result = FaceSwap().swap.remote(
            video_bytes=video_bytes,
            source_face_bytes=src_bytes,
            target_face_bytes=tgt_bytes,
            enhance=enhance,
            codeformer_fidelity=codeformer_fidelity,
            match_threshold=match_threshold,
        )
    except Exception as e:
        raise HTTPException(500, f"swap failed: {e}")

    timing = {**result["timing"], "endpoint_wall_s": round(time.time() - t0, 2)}
    return Response(
        content=result["output"],
        media_type="video/mp4",
        headers={
            "X-Timing": json.dumps(timing),
            "X-Output-Size": str(len(result["output"])),
        },
    )


@app.function(image=image, cpu=0.5, memory=256)
@modal.fastapi_endpoint(method="GET", label="health")
def health():
    """GET /health — cheap CPU dispatcher check. Doesn't touch the GPU."""
    return {"ok": True, "service": "face-swap"}


@app.function(image=image, cpu=1.0, memory=1024, timeout=900)
@modal.fastapi_endpoint(method="POST", label="preprocess-upload")
async def preprocess_upload_endpoint(
    template_id: str = _Form(...),
    video: _UploadFile = _File(...),
    target_face: _UploadFile = _File(...),
):
    """POST /preprocess-upload — same as /preprocess, direct file upload.

    multipart/form-data fields:
      template_id:  text field, unique id (used in /swap-cached)
      video:        file field, source video (mp4)
      target_face:  file field, reference face-in-video image

    curl example:
        curl -X POST https://<workspace>--preprocess-upload.modal.run \\
            -F "template_id=campaign_v1" \\
            -F "video=@video.mp4" \\
            -F "target_face=@target.jpg"
    """
    import time

    from fastapi import HTTPException

    t0 = time.time()
    video_bytes = await video.read()
    target_bytes = await target_face.read()

    try:
        meta = FaceSwap().preprocess.remote(
            template_id=template_id,
            video_bytes=video_bytes,
            target_face_bytes=target_bytes,
        )
    except Exception as e:
        raise HTTPException(500, f"preprocess failed: {e}")

    meta["endpoint_wall_s"] = round(time.time() - t0, 2)
    return meta


@app.function(image=image, cpu=1.0, memory=1024, timeout=900)
@modal.fastapi_endpoint(method="POST", label="preprocess")
def preprocess_endpoint(payload: dict):
    """POST /preprocess — one-time per campaign video.

    Body:
      {
        "template_id":     "campaign_v1",            # unique id (used in /swap-cached)
        "video_url" | "video_b64":                   # source video (mp4)
        "target_face_url" | "target_face_b64":       # reference face in the video
      }

    Runs face detection on every frame of the video and stores the results
    plus the video + audio in a shared Volume. Subsequent /swap-cached calls
    referencing this template_id skip the ~50s detection step.
    """
    import base64
    import time

    import requests
    from fastapi import HTTPException

    def _resolve(key: str) -> bytes:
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

    template_id = payload.get("template_id")
    if not template_id:
        raise HTTPException(400, "template_id is required")

    t0 = time.time()
    video = _resolve("video")
    tgt = _resolve("target_face")

    try:
        meta = FaceSwap().preprocess.remote(
            template_id=template_id,
            video_bytes=video,
            target_face_bytes=tgt,
        )
    except Exception as e:
        raise HTTPException(500, f"preprocess failed: {e}")

    meta["endpoint_wall_s"] = round(time.time() - t0, 2)
    return meta


@app.function(image=image, cpu=1.0, memory=1024, timeout=900)
@modal.fastapi_endpoint(method="POST", label="swap-cached")
def swap_cached_endpoint(payload: dict):
    """POST /swap-cached — per-user request against a pre-processed template.

    Body:
      {
        "template_id":                                # from earlier /preprocess call
        "source_face_url" | "source_face_b64":        # user's face (new identity)
        "enhance":               bool (default false),
        "codeformer_fidelity":   0..1 (default 0.9),
        "match_threshold":       0..1 (default 0.25)
      }

    Returns raw mp4 (Content-Type: video/mp4) + X-Timing header.
    """
    import base64
    import json
    import time

    import requests
    from fastapi import HTTPException
    from fastapi.responses import Response

    template_id = payload.get("template_id")
    if not template_id:
        raise HTTPException(400, "template_id is required")

    src_bytes: bytes | None = None
    b64 = payload.get("source_face_b64")
    if b64:
        try:
            src_bytes = base64.b64decode(b64)
        except Exception as e:
            raise HTTPException(400, f"source_face_b64 invalid: {e}")
    else:
        url = payload.get("source_face_url")
        if not url:
            raise HTTPException(400, "source_face_url or source_face_b64 required")
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            src_bytes = r.content
        except Exception as e:
            raise HTTPException(400, f"failed to fetch source_face_url: {e}")

    def _ref_bytes(key):
        # Accept either <key>_url (list of URLs) or <key>_b64 (list of base64).
        out = []
        for u in payload.get(f"{key}_url", []) or []:
            try:
                rr = requests.get(u, timeout=30)
                rr.raise_for_status()
                out.append(rr.content)
            except Exception as e:
                raise HTTPException(400, f"failed to fetch {key}_url {u}: {e}")
        for b in payload.get(f"{key}_b64", []) or []:
            out.append(base64.b64decode(b))
        return out or None

    t0 = time.time()
    try:
        result = FaceSwap().swap_cached.remote(
            template_id=template_id,
            source_face_bytes=src_bytes,
            enhance=bool(payload.get("enhance", False)),
            codeformer_fidelity=float(payload.get("codeformer_fidelity", 0.9)),
            match_threshold=float(payload.get("match_threshold", 0.25)),
            segments=payload.get("segments"),
            preserve_occlusions=bool(payload.get("preserve_occlusions", True)),
            pipeline=str(payload.get("pipeline", "hyperswap")),
            pixel_boost=int(payload.get("pixel_boost", 512)),
            stabilize=bool(payload.get("stabilize", True)),
            extra_ref_faces_bytes=_ref_bytes("extra_ref_faces"),
            exclude_ref_faces_bytes=_ref_bytes("exclude_ref_faces"),
            min_match_run=int(payload.get("min_match_run", 3)),
            forehead_trim=float(payload.get("forehead_trim", 0.0)),
        )
    except Exception as e:
        raise HTTPException(500, f"swap_cached failed: {e}")

    timing = {**result["timing"], "endpoint_wall_s": round(time.time() - t0, 2)}
    return Response(
        content=result["output"],
        media_type="video/mp4",
        headers={
            "X-Timing": json.dumps(timing),
            "X-Output-Size": str(len(result["output"])),
        },
    )


@app.function(
    image=image, cpu=2.0, memory=4096, timeout=900,
    volumes={"/templates": templates_vol},
)
@modal.fastapi_endpoint(method="POST", label="swap-cached-parallel")
def swap_cached_parallel_endpoint(payload: dict):
    """POST /swap-cached-parallel — same result as /swap-cached, but fans the
    render out across N GPU containers to cut wall-clock time.

    The clip's frames are split into `num_chunks` contiguous ranges; each range
    is rendered concurrently as a video-only segment (identical pipeline/params
    to /swap-cached, temporal stabilization computed over the full sequence in
    every chunk so boundaries are seamless), then the segments are concatenated
    with `-c copy` and the original audio is muxed once.

    Body: same as /swap-cached, plus:
      "num_chunks": int (default 6) — degree of parallelism.

    Wall time ≈ model_cold_start + (single-shot swap_s / num_chunks) + stitch.
    Total GPU-seconds (and $ cost) are ~unchanged vs /swap-cached — it's the
    same work, done in parallel.
    """
    import base64
    import json
    import shutil
    import subprocess
    import tempfile
    import time
    from pathlib import Path

    import requests
    from fastapi import HTTPException
    from fastapi.responses import Response

    template_id = payload.get("template_id")
    if not template_id:
        raise HTTPException(400, "template_id is required")

    # Resolve source face (b64 or url) — same contract as /swap-cached.
    src_bytes: bytes | None = None
    b64 = payload.get("source_face_b64")
    if b64:
        try:
            src_bytes = base64.b64decode(b64)
        except Exception as e:
            raise HTTPException(400, f"source_face_b64 invalid: {e}")
    else:
        url = payload.get("source_face_url")
        if not url:
            raise HTTPException(400, "source_face_url or source_face_b64 required")
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            src_bytes = r.content
        except Exception as e:
            raise HTTPException(400, f"failed to fetch source_face_url: {e}")

    def _ref_bytes(key):
        out = []
        for u in payload.get(f"{key}_url", []) or []:
            try:
                rr = requests.get(u, timeout=30)
                rr.raise_for_status()
                out.append(rr.content)
            except Exception as e:
                raise HTTPException(400, f"failed to fetch {key}_url {u}: {e}")
        for b in payload.get(f"{key}_b64", []) or []:
            out.append(base64.b64decode(b))
        return out or None

    extra = _ref_bytes("extra_ref_faces")
    exclude = _ref_bytes("exclude_ref_faces")

    # Read template metadata to size the chunking.
    templates_vol.reload()
    tdir = Path(f"/templates/{template_id}")
    if not tdir.exists():
        raise HTTPException(404, f"template not found: {template_id}")
    with open(tdir / "meta.json") as f:
        meta = json.load(f)
    n = int(meta.get("num_frames") or 0)
    if n <= 0:
        raise HTTPException(500, "template has no frame count")

    num_chunks = max(1, min(int(payload.get("num_chunks", 6)), n))
    match_threshold = float(payload.get("match_threshold", 0.25))

    # Balanced chunking: the GPU cost is dominated by swapped frames (swap +
    # enhance), which cluster in time — an even frame-count split leaves one
    # chunk doing most of the work. So cut ranges on ~equal *swapped-frame*
    # counts. Approximate the swap set here on CPU (no GPU/insightface) using
    # the cached detections vs the stored target embedding; the actual render
    # still uses the full multi-ref set, so this only needs to be roughly right.
    import pickle as _pickle

    import numpy as _np
    try:
        with open(tdir / "frame_faces.pkl", "rb") as f:
            _pff = _pickle.load(f)
        with open(tdir / "target_face.pkl", "rb") as f:
            _tgt = _pickle.load(f)
        _te = _np.asarray(_tgt["normed_embedding"], dtype=_np.float32)
        _te = _te / (_np.linalg.norm(_te) or 1.0)
        swap_flags = _np.zeros(n, dtype=_np.int32)
        for i in range(min(n, len(_pff))):
            best = 0.0
            for fd in _pff[i]:
                e = _np.asarray(fd["normed_embedding"], dtype=_np.float32)
                e = e / (_np.linalg.norm(e) or 1.0)
                best = max(best, float(_np.dot(e, _te)))
            swap_flags[i] = 1 if best >= match_threshold else 0
    except Exception:
        swap_flags = _np.ones(n, dtype=_np.int32)  # fall back to uniform

    # Per-frame cost weight: every frame costs a unit to decode + write; a
    # swapped frame additionally costs the swap + enhance (~6x a plain frame).
    # Balancing on this weight (not raw swap count) keeps a low-swap-but-long
    # span from dominating one chunk with pure decode/PNG work.
    # At 1080p the per-frame decode + PNG write is a big share of the cost, so
    # a swapped frame is only ~1.5-2x a plain frame (CodeFormer is batched).
    # Weight accordingly (tunable via payload) — over-weighting swaps starves
    # the decode-heavy pass-through chunks and unbalances wall time.
    SWAP_WEIGHT = float(payload.get("swap_weight", 2.0))
    weights = 1.0 + SWAP_WEIGHT * swap_flags
    total_w = int(weights.sum())
    prefix = _np.cumsum(weights)
    ranges = []
    start = 0
    for k in range(1, num_chunks):
        target = k * total_w / num_chunks
        cut = int(_np.searchsorted(prefix, target, side="left")) + 1
        cut = max(start + 1, min(cut, n))
        ranges.append((start, cut))
        start = cut
        if start >= n:
            break
    if start < n:
        ranges.append((start, n))
    ranges = [(s, e) for (s, e) in ranges if e > s]

    shared = dict(
        template_id=template_id,
        source_face_bytes=src_bytes,
        enhance=bool(payload.get("enhance", False)),
        codeformer_fidelity=float(payload.get("codeformer_fidelity", 0.9)),
        match_threshold=float(payload.get("match_threshold", 0.25)),
        segments=payload.get("segments"),
        preserve_occlusions=bool(payload.get("preserve_occlusions", True)),
        pipeline=str(payload.get("pipeline", "hyperswap")),
        pixel_boost=int(payload.get("pixel_boost", 512)),
        stabilize=bool(payload.get("stabilize", True)),
        extra_ref_faces_bytes=extra,
        exclude_ref_faces_bytes=exclude,
        min_match_run=int(payload.get("min_match_run", 3)),
        forehead_trim=float(payload.get("forehead_trim", 0.0)),
        mux_audio=False,
    )

    t0 = time.time()
    # Spawn all chunks first (non-blocking) so they run concurrently, then join.
    try:
        calls = [
            FaceSwap().swap_cached.spawn(frame_start=s, frame_end=e, **shared)
            for (s, e) in ranges
        ]
        results = [c.get() for c in calls]
    except Exception as e:
        raise HTTPException(500, f"parallel swap failed: {e}")
    t_fanout = time.time() - t0

    # Stitch: concat video-only segments (copy), then mux the original audio.
    workdir = Path(tempfile.mkdtemp(prefix="fsparallel_"))
    try:
        list_path = workdir / "list.txt"
        with open(list_path, "w") as lf:
            for i, res in enumerate(results):
                seg = workdir / f"seg_{i:03d}.mp4"
                seg.write_bytes(res["output"])
                lf.write(f"file '{seg}'\n")

        concat_path = workdir / "concat.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(list_path), "-c", "copy", str(concat_path)],
            check=True, capture_output=True,
        )

        audio_path = tdir / "audio.m4a"
        if audio_path.exists() and audio_path.stat().st_size > 0:
            final_path = workdir / "final.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(concat_path), "-i", str(audio_path),
                 "-c:v", "copy", "-c:a", "aac", "-shortest", str(final_path)],
                check=True, capture_output=True,
            )
        else:
            final_path = concat_path

        output = final_path.read_bytes()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    timing = {
        "mode": "parallel",
        "planner": "weight-v2",
        "total_swaps": int(swap_flags.sum()),
        "total_weight": int(total_w),
        "frames_per_chunk": [e - s for (s, e) in ranges],
        "num_chunks": len(ranges),
        "ranges": ranges,
        "fanout_wall_s": round(t_fanout, 2),
        "endpoint_wall_s": round(time.time() - t0, 2),
        "swapped_frames": sum(r["timing"]["swapped_frames"] for r in results),
        "frames": sum(r["timing"]["frames"] for r in results),
        "per_chunk_swap_s": [r["timing"]["swap_s"] for r in results],
        "slowest_chunk_total_s": max(r["timing"]["total_s"] for r in results),
    }
    return Response(
        content=output,
        media_type="video/mp4",
        headers={
            "X-Timing": json.dumps(timing),
            "X-Output-Size": str(len(output)),
        },
    )


@app.function(image=image, cpu=1.0, memory=1024, timeout=900)
@modal.fastapi_endpoint(method="POST", label="swap-cached-upload")
async def swap_cached_upload_endpoint(
    template_id: str = _Form(...),
    source_face: _UploadFile = _File(...),
    enhance: bool = _Form(False),
    codeformer_fidelity: float = _Form(0.9),
    match_threshold: float = _Form(0.25),
    preserve_occlusions: bool = _Form(True),
    segments: str = _Form(None),
    pipeline: str = _Form("hyperswap"),
    pixel_boost: int = _Form(512),
    stabilize: bool = _Form(True),
):
    """POST /swap-cached-upload — same as /swap-cached, direct file upload.

    multipart/form-data fields:
      template_id:           text, from an earlier /preprocess(-upload) call
      source_face:            file, user's face (new identity)
      enhance:                text "true"/"false" (default false)
      codeformer_fidelity:    text 0..1 (default 0.9)
      match_threshold:        text 0..1 (default 0.25)
      preserve_occlusions:    text "true"/"false" (default true)
      segments:               text, JSON array e.g. '[{"start":2.0,"end":5.0}]'

    curl example:
        curl -X POST https://<workspace>--swap-cached-upload.modal.run \\
            -F "template_id=campaign_v1" \\
            -F "source_face=@user_face.png" \\
            -F "enhance=true" \\
            -o out.mp4

    Returns raw mp4 (Content-Type: video/mp4) + X-Timing header.
    """
    import json
    import time

    from fastapi import HTTPException
    from fastapi.responses import Response

    src_bytes = await source_face.read()
    segments_parsed = json.loads(segments) if segments else None

    t0 = time.time()
    try:
        result = FaceSwap().swap_cached.remote(
            template_id=template_id,
            source_face_bytes=src_bytes,
            enhance=enhance,
            codeformer_fidelity=codeformer_fidelity,
            match_threshold=match_threshold,
            segments=segments_parsed,
            preserve_occlusions=preserve_occlusions,
            pipeline=pipeline,
            pixel_boost=pixel_boost,
            stabilize=stabilize,
        )
    except Exception as e:
        raise HTTPException(500, f"swap_cached failed: {e}")

    timing = {**result["timing"], "endpoint_wall_s": round(time.time() - t0, 2)}
    return Response(
        content=result["output"],
        media_type="video/mp4",
        headers={
            "X-Timing": json.dumps(timing),
            "X-Output-Size": str(len(result["output"])),
        },
    )


@app.function(image=image, cpu=0.25, memory=256, volumes={"/templates": templates_vol})
@modal.fastapi_endpoint(method="GET", label="templates")
def list_templates():
    """GET /templates — list every cached template + its metadata."""
    import json
    from pathlib import Path

    templates_vol.reload()
    root = Path("/templates")
    out = []
    if root.exists():
        for d in sorted(root.iterdir()):
            meta_file = d / "meta.json"
            if meta_file.exists():
                with open(meta_file) as f:
                    out.append(json.load(f))
    return {"templates": out}


@app.local_entrypoint()
def test(
    video: str = "../input-2.mp4",
    source_face: str = "../pankaj_arora.png",
    target_face: str = "../football.png",
    enhance: bool = False,
    out: str = "modal_out.mp4",
):
    """One-shot test: read local files, call Modal, save output. Prints timings."""
    video_bytes = Path(video).read_bytes()
    src_bytes = Path(source_face).read_bytes()
    tgt_bytes = Path(target_face).read_bytes()

    print(f"→ Sending {Path(video).name} ({len(video_bytes)/1e6:.1f} MB) to Modal L4")
    print(f"  source={Path(source_face).name}  target={Path(target_face).name}"
          f"  enhance={enhance}")

    t0 = time.time()
    result = FaceSwap().swap.remote(
        video_bytes=video_bytes,
        source_face_bytes=src_bytes,
        target_face_bytes=tgt_bytes,
        enhance=enhance,
    )
    rt = time.time() - t0

    Path(out).write_bytes(result["output"])
    print(f"← Roundtrip:   {rt:.2f} s")
    print(f"  Modal timings: {result['timing']}")
    print(f"  Output:      {out} ({len(result['output'])/1e6:.1f} MB)")


@app.local_entrypoint()
def bench(
    video: str = "../input-2.mp4",
    source_face: str = "../pankaj_arora.png",
    target_face: str = "../football.png",
    enhance: bool = False,
    n: int = 3,
):
    """Fire N sequential swaps to measure cold vs warm.

    First call = cold container (image pull if any + model load + snapshot).
    Second call within scaledown_window = warm (models already loaded).
    """
    video_bytes = Path(video).read_bytes()
    src_bytes = Path(source_face).read_bytes()
    tgt_bytes = Path(target_face).read_bytes()

    svc = FaceSwap()
    walls = []
    for i in range(n):
        t0 = time.time()
        result = svc.swap.remote(
            video_bytes=video_bytes,
            source_face_bytes=src_bytes,
            target_face_bytes=tgt_bytes,
            enhance=enhance,
        )
        rt = time.time() - t0
        walls.append(rt)
        label = "COLD" if i == 0 else "WARM"
        print(f"[{i+1}/{n}] {label}  roundtrip={rt:.2f}s  modal={result['timing']}")

    print()
    print(f"cold={walls[0]:.2f}s   warm_avg={sum(walls[1:])/max(1,len(walls)-1):.2f}s")
