"""CodeFormer-based face restoration.

Adapted from haofanwang/inswapper's restoration.py. Two intentional
deviations from upstream:

1. The upstream version ends with `cv2.cvtColor(restored_img, COLOR_BGR2RGB)`
   and returns an RGB array. We keep BGR throughout (cv2.imwrite expects BGR).

2. The upstream version returns `(None, None)` on exception, which breaks
   downstream `cv2.imwrite`. We instead return the unmodified input frame so
   the pipeline degrades gracefully.

The basicsr/facelib packages are loaded from the vendored copies inside
./CodeFormer/CodeFormer/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_VENDOR = Path(__file__).resolve().parent / "CodeFormer" / "CodeFormer"
sys.path.insert(0, str(_VENDOR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision.transforms.functional import normalize  # noqa: E402

from basicsr.archs.rrdbnet_arch import RRDBNet  # noqa: E402
from basicsr.utils import img2tensor, tensor2img  # noqa: E402
from basicsr.utils.download_util import load_file_from_url  # noqa: E402
from basicsr.utils.realesrgan_utils import RealESRGANer  # noqa: E402
from basicsr.utils.registry import ARCH_REGISTRY  # noqa: E402
from facelib.utils.face_restoration_helper import FaceRestoreHelper  # noqa: E402
from facelib.utils.misc import is_gray  # noqa: E402


_WEIGHTS = {
    "codeformer": (
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        _VENDOR / "weights" / "CodeFormer",
    ),
    "detection": (
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth",
        _VENDOR / "weights" / "facelib",
    ),
    "parsing": (
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth",
        _VENDOR / "weights" / "facelib",
    ),
    "realesrgan": (
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/RealESRGAN_x2plus.pth",
        _VENDOR / "weights" / "realesrgan",
    ),
}


def check_ckpts() -> None:
    for url, model_dir in _WEIGHTS.values():
        model_dir.mkdir(parents=True, exist_ok=True)
        fname = url.rsplit("/", 1)[-1]
        if not (model_dir / fname).exists():
            load_file_from_url(url=url, model_dir=str(model_dir), progress=True, file_name=None)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS is intentionally NOT used here. The vendored facexlib's FaceRestoreHelper
    # builds its face_parse submodule on CPU regardless of the requested device,
    # which causes "input(cpu) vs weight(mps)" mismatches in the parsing step.
    # Falling back to CPU is slow but correct; switch to cuda if available.
    return torch.device("cpu")


def load_codeformer(device: torch.device):
    net = ARCH_REGISTRY.get("CodeFormer")(
        dim_embd=512,
        codebook_size=1024,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128", "256"],
    ).to(device)
    ckpt_path = _VENDOR / "weights" / "CodeFormer" / "codeformer.pth"
    checkpoint = torch.load(str(ckpt_path), map_location=device, weights_only=True)["params_ema"]
    net.load_state_dict(checkpoint)
    net.eval()
    return net


def set_realesrgan():
    """Build the Real-ESRGAN x2 upsampler used for face/background enhance."""
    half = torch.cuda.is_available()
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2,
    )
    return RealESRGANer(
        scale=2,
        model_path=str(_VENDOR / "weights" / "realesrgan" / "RealESRGAN_x2plus.pth"),
        model=model,
        tile=400,
        tile_pad=40,
        pre_pad=0,
        half=half,
    )


def paint_bald_scalp(
    frame,
    face_bbox,
    scalp_height_factor: float = 0.45,
    scalp_width_factor: float = 1.08,
    above_factor: float = 1.6,
    side_factor: float = 0.45,
    darkness_ratio: float = 0.62,
    dilate_iter: int = 3,
    inpaint_radius: int = 6,
):
    """Remove hair above the face by painting a bald scalp + inpainting above it.

    Why two-pass: a single cv2.inpaint over the hair region averages sky color
    from above with skin color from below the mask, producing a smudgy dark
    band where the bald scalp should be. Splitting fixes that:

      1. Sample the swapped face's median skin tone.
      2. Define a "bald scalp" ellipse extending `scalp_height_factor*face_h`
         above the face, slightly wider than the face.
      3. Detect dark pixels in the search region above the face.
      4. Where (hair AND scalp_ellipse) overlap → fill with skin color softly
         (this is the bald scalp area).
      5. Where (hair AND NOT scalp_ellipse) → inpaint with cv2.INPAINT_NS.
         These pixels border only sky, so no skin/sky averaging artifact.

    Tunables:
      scalp_height_factor: how tall the bald scalp ellipse is (× face height).
        0.45 is a normal head; bump for tall/elongated heads.
      scalp_width_factor: how wide the bald scalp is relative to face width.
      darkness_ratio: pixels darker than median_skin × ratio are treated as hair.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in face_bbox[:4])
    face_w = x2 - x1
    face_h = y2 - y1
    face_cx = (x1 + x2) // 2

    # Skin reference: median over a strip just below the face top (forehead
    # of the already-swapped face — i.e. the new identity's skin tone).
    sk_x1 = max(0, face_cx - face_w // 5)
    sk_x2 = min(w, face_cx + face_w // 5)
    sk_y1 = max(0, y1 + 5)
    sk_y2 = min(h, y1 + 25)
    skin_region = frame[sk_y1:sk_y2, sk_x1:sk_x2]
    if skin_region.size == 0:
        return frame
    skin_color = np.median(skin_region.reshape(-1, 3), axis=0).astype(np.float32)
    skin_brightness = float(np.median(cv2.cvtColor(skin_region, cv2.COLOR_BGR2GRAY)))
    threshold = max(20, int(skin_brightness * darkness_ratio))

    # Hair search region — wide, tall, above the face only.
    hr_x1 = max(0, int(face_cx - face_w * (0.5 + side_factor)))
    hr_x2 = min(w, int(face_cx + face_w * (0.5 + side_factor)))
    hr_y1 = max(0, int(y1 - face_h * above_factor))
    hr_y2 = max(hr_y1, y1)
    if hr_x2 <= hr_x1 or hr_y2 <= hr_y1:
        return frame

    region = frame[hr_y1:hr_y2, hr_x1:hr_x2]
    region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    dark_local = (region_gray < threshold).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    dark_local = cv2.morphologyEx(dark_local, cv2.MORPH_CLOSE, kernel)
    dark_local = cv2.morphologyEx(dark_local, cv2.MORPH_OPEN, kernel)
    if dilate_iter > 0:
        dark_local = cv2.dilate(dark_local, kernel, iterations=dilate_iter)

    hair_mask = np.zeros((h, w), dtype=np.uint8)
    hair_mask[hr_y1:hr_y2, hr_x1:hr_x2] = dark_local
    hair_mask_f = (hair_mask > 0).astype(np.float32)

    # Bald scalp ellipse: upper half of an ellipse centered at face_top,
    # extending up by scalp_height_factor*face_h, width scalp_width_factor*face_w.
    scalp_h = int(face_h * scalp_height_factor)
    scalp_w = int(face_w * scalp_width_factor)
    scalp_mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        scalp_mask, (face_cx, y1), (scalp_w // 2, scalp_h),
        0, 180, 360, 1.0, -1,
    )
    # Soft edges so the scalp blends with the face below + sky above.
    scalp_mask = cv2.GaussianBlur(scalp_mask, (31, 31), 0)

    # Step 1: paint skin color where hair AND scalp_ellipse overlap.
    paint_alpha = hair_mask_f * scalp_mask
    paint_alpha_3 = paint_alpha[..., None]
    skin_layer = np.full(frame.shape, 0, dtype=np.float32)
    skin_layer[..., :] = skin_color
    painted = skin_layer * paint_alpha_3 + frame.astype(np.float32) * (1.0 - paint_alpha_3)
    painted_u8 = painted.astype(np.uint8)

    # Step 2: inpaint the remaining hair pixels (above the scalp ellipse).
    # These border only sky on most sides → cv2.inpaint produces clean fill.
    remaining_f = hair_mask_f * (1.0 - scalp_mask)
    remaining_u8 = (remaining_f > 0.3).astype(np.uint8) * 255
    if remaining_u8.any():
        remaining_u8 = cv2.dilate(remaining_u8, kernel, iterations=2)
        result = cv2.inpaint(painted_u8, remaining_u8, inpaint_radius, cv2.INPAINT_NS)
    else:
        result = painted_u8

    return result


def dark_hair_inpaint(
    frame,
    face_bbox,
    above_factor: float = 1.0,
    side_factor: float = 0.35,
    forehead_factor: float = 0.10,
    darkness_ratio: float = 0.6,
    dilate_iter: int = 2,
    inpaint_radius: int = 5,
):
    """Remove dark hair above the face bbox via threshold + cv2.inpaint.

    Why not face-parsing: the bundled BiSeNet/ParseNet was trained on portrait
    images and confuses athletic-shot jersey areas with hair, while completely
    missing the genuine top-of-head hair. This heuristic is narrower in scope
    but reliable for the bald-swap use case: in a region directly above the
    face bbox, mask any pixel significantly darker than the (already swapped)
    face's median skin tone, then inpaint.

    Arguments:
      face_bbox: (x1, y1, x2, y2[, score]) in frame coordinates.
      above_factor: search region extends this * face_height ABOVE the face.
      side_factor: search region extends this * face_width left/right of face.
      forehead_factor: search region also dips this * face_height INTO the
        face (catches hair that drapes over the forehead).
      darkness_ratio: pixels darker than median_skin * darkness_ratio are
        treated as hair. 0.6 is a good default; lower = stricter / less mask.
      dilate_iter: ensures clean removal at hair edges.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in face_bbox[:4])
    face_w = x2 - x1
    face_h = y2 - y1

    # Reference skin brightness: sample the inner face. With the swap already
    # applied this is the NEW identity's skin tone, which is what we want to
    # measure hair against (we're removing the old hair to reveal new scalp).
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    sk_x1 = max(0, cx - face_w // 6)
    sk_x2 = min(w, cx + face_w // 6)
    sk_y1 = max(0, cy - face_h // 6)
    sk_y2 = min(h, cy + face_h // 6)
    skin_region = frame[sk_y1:sk_y2, sk_x1:sk_x2]
    if skin_region.size == 0:
        return frame
    skin_brightness = float(np.median(cv2.cvtColor(skin_region, cv2.COLOR_BGR2GRAY)))
    threshold = max(20, int(skin_brightness * darkness_ratio))

    # Hair search region: above the face, slightly wider, dipping into top of
    # face to catch fringe.
    hr_x1 = max(0, int(x1 - face_w * side_factor))
    hr_x2 = min(w, int(x2 + face_w * side_factor))
    hr_y1 = max(0, int(y1 - face_h * above_factor))
    hr_y2 = min(h, int(y1 + face_h * forehead_factor))
    if hr_x2 <= hr_x1 or hr_y2 <= hr_y1:
        return frame

    region = frame[hr_y1:hr_y2, hr_x1:hr_x2]
    region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    dark = (region_gray < threshold).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    if dilate_iter > 0:
        dark = cv2.dilate(dark, kernel, iterations=dilate_iter)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[hr_y1:hr_y2, hr_x1:hr_x2] = dark
    return cv2.inpaint(frame, mask, inpaint_radius, cv2.INPAINT_TELEA)


def make_face_parser_helper(device: torch.device, crop_ratio: float = 1.6):
    """A FaceRestoreHelper used only for face-parse segmentation (hair removal).

    The crop_ratio determines how much area around the face landmarks the
    aligned crop covers. Default 1.6 captures hair on top, sides, and a bit of
    neck — far enough that BiSeNet's hair/hat labels reach the actual edges of
    the head. With crop_ratio=1.0, the side hair near the ears is clipped.

    Initializing one of these triggers downloads of detection_Resnet50 and
    parsing_parsenet weights into the vendored CodeFormer weights dir — call
    check_ckpts() first to make sure they're present.
    """
    return FaceRestoreHelper(
        1,  # upscale_factor — not used for parsing-only
        face_size=512,
        crop_ratio=(crop_ratio, crop_ratio),
        det_model="retinaface_resnet50",
        save_ext="png",
        use_parse=True,
        device=device,
    )


def detect_hair_mask(face_helper, frame, dilate_iter: int = 4,
                     head_only: bool = True):
    """Return a uint8 mask of hair (+ hat) pixels in `frame`'s coordinates.

    Pipeline: align faces in the frame to 512x512 via the face_helper, run the
    BiSeNet parsing head, threshold for labels 17 (hair) and 18 (hat), warp the
    aligned-space mask back to frame coordinates, dilate slightly so we
    over-cover the edges (cleaner inpaint).

    Returns None when no face is detected (mask is meaningless without an
    aligned reference).
    """
    h, w = frame.shape[:2]
    face_helper.clean_all()
    face_helper.read_image(frame)
    n = face_helper.get_face_landmarks_5(
        only_center_face=False, resize=640, eye_dist_threshold=5,
    )
    if n == 0:
        return None
    face_helper.align_warp_face()
    # inverse_affine_matrices is only populated by get_inverse_affine(); needed
    # to warp the aligned-space hair mask back to frame coordinates.
    face_helper.get_inverse_affine(None)

    hair_mask = np.zeros((h, w), dtype=np.float32)

    for cropped_face, inv_affine, landmarks_5 in zip(
        face_helper.cropped_faces,
        face_helper.inverse_affine_matrices,
        face_helper.all_landmarks_5,
    ):
        crop_h, crop_w = cropped_face.shape[:2]
        face_input = (
            cropped_face
            if (crop_h, crop_w) == (512, 512)
            else cv2.resize(cropped_face, (512, 512), interpolation=cv2.INTER_LINEAR)
        )

        face_input_t = img2tensor(face_input.astype(np.float32) / 255.0, bgr2rgb=True, float32=True)
        normalize(face_input_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        face_input_t = face_input_t.unsqueeze(0).to(face_helper.device)

        with torch.no_grad():
            out = face_helper.face_parse(face_input_t)[0]
        labels = out.argmax(dim=1).squeeze().cpu().numpy()

        # BiSeNet face-parse labels: 17 = hair, 18 = hat.
        hair_aligned = ((labels == 17) | (labels == 18)).astype(np.float32)
        # Resize label map back to the cropped_face's native size before warp;
        # inverse_affine was computed for that size, not 512x512.
        if (crop_h, crop_w) != (512, 512):
            # INTER_NEAREST preserves the binary structure — INTER_LINEAR blurs
            # the small genuine-hair region so much that it falls below the
            # warp's interpolation threshold, leaving only the large
            # jersey/body false positives.
            hair_aligned = cv2.resize(
                hair_aligned, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST,
            )
        warped = cv2.warpAffine(hair_aligned, inv_affine, (w, h))
        if head_only:
            # Discard anything below the eye line. Wider aligned crops capture
            # body pixels that the parser may mislabel as hair/hat (e.g. dark
            # jersey text reads as "hat"). Hair lives above the eyes for any
            # short/styled hairdo — for long hair this would clip the lower
            # strands, but the bald-swap use case wants aggressive removal.
            eye_y = int(landmarks_5[:2, 1].mean())
            warped[eye_y:, :] = 0
        hair_mask = np.maximum(hair_mask, warped)

    hair_mask_u8 = (hair_mask * 255).astype(np.uint8)
    if dilate_iter > 0:
        kernel = np.ones((5, 5), np.uint8)
        hair_mask_u8 = cv2.dilate(hair_mask_u8, kernel, iterations=dilate_iter)
    return hair_mask_u8


def remove_hair_inpaint(face_helper, frame, inpaint_radius: int = 5,
                        dilate_iter: int = 4):
    """Detect hair in `frame` and fill it via cv2.inpaint (Telea).

    Returns the original frame unchanged when no face is detected.
    """
    mask = detect_hair_mask(face_helper, frame, dilate_iter=dilate_iter)
    if mask is None:
        return frame
    return cv2.inpaint(frame, mask, inpaint_radius, cv2.INPAINT_TELEA)


def make_face_restore_helper(device: torch.device, upscale: int = 1):
    """Build a FaceRestoreHelper once, reuse across many face_restoration() calls.

    Each helper carries its own copies of RetinaFace (detection) + BiSeNet
    (face parsing) — the file-load path costs ~150-300 ms per instantiation
    on a hot GPU, so re-creating it per frame is where most of the CodeFormer
    time was going. Pass this into face_restoration(..., face_helper=helper)
    to cut per-frame overhead.
    """
    return FaceRestoreHelper(
        upscale,
        face_size=512,
        crop_ratio=(1, 1),
        det_model="retinaface_resnet50",
        save_ext="png",
        use_parse=True,
        device=device,
    )


def face_restoration(
    img,
    background_enhance: bool,
    face_upsample: bool,
    upscale: int,
    codeformer_fidelity: float,
    upsampler,
    codeformer_net,
    device: torch.device,
    face_helper=None,
):
    """Restore a single BGR frame. Returns a BGR frame, or the original on failure.

    Pass a pre-built `face_helper` (from make_face_restore_helper) to avoid
    loading RetinaFace + BiSeNet on every call — the loader takes ~150-300 ms
    per call, which dominates when you're restoring 100s of face-frames.
    """
    try:
        has_aligned = False
        only_center_face = False
        draw_box = False
        detection_model = "retinaface_resnet50"

        upscale = int(upscale) if upscale and upscale > 0 else 2
        upscale = min(upscale, 4)
        if upscale > 2 and max(img.shape[:2]) > 1000:
            upscale = 2
        if max(img.shape[:2]) > 1500:
            upscale = 1
            background_enhance = False
            face_upsample = False

        if face_helper is None:
            face_helper = FaceRestoreHelper(
                upscale,
                face_size=512,
                crop_ratio=(1, 1),
                det_model=detection_model,
                save_ext="png",
                use_parse=True,
                device=device,
            )
        else:
            # Reset per-frame state on the cached helper (models stay loaded).
            face_helper.clean_all()
        bg_upsampler = upsampler if background_enhance else None
        face_upsampler = upsampler if face_upsample else None

        if has_aligned:
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)
            face_helper.is_gray = is_gray(img, threshold=5)
            face_helper.cropped_faces = [img]
        else:
            face_helper.read_image(img)
            face_helper.get_face_landmarks_5(
                only_center_face=only_center_face, resize=640, eye_dist_threshold=5,
            )
            face_helper.align_warp_face()

        for cropped_face in face_helper.cropped_faces:
            cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
            normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            cropped_face_t = cropped_face_t.unsqueeze(0).to(device)

            try:
                with torch.no_grad():
                    output = codeformer_net(cropped_face_t, w=codeformer_fidelity, adain=True)[0]
                    restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
                del output
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except RuntimeError as error:
                print(f"[restore] CodeFormer inference failed: {error}")
                restored_face = tensor2img(cropped_face_t, rgb2bgr=True, min_max=(-1, 1))

            face_helper.add_restored_face(restored_face.astype("uint8"))

        if bg_upsampler is not None:
            bg_img = bg_upsampler.enhance(img, outscale=upscale)[0]
        else:
            bg_img = None

        face_helper.get_inverse_affine(None)
        if face_upsample and face_upsampler is not None:
            restored_img = face_helper.paste_faces_to_input_image(
                upsample_img=bg_img, draw_box=draw_box, face_upsampler=face_upsampler,
            )
        else:
            restored_img = face_helper.paste_faces_to_input_image(
                upsample_img=bg_img, draw_box=draw_box,
            )

        # Upstream incorrectly converts BGR->RGB here. We keep BGR for cv2.imwrite.
        return restored_img
    except Exception as error:
        print(f"[restore] global failure, returning original frame: {error}")
        return img
