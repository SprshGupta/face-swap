"""Batch driver — fires N face-swap jobs at Modal in parallel and times each.

Usage:
    modal run batch.py

Change JOBS below to set up different pair matrices.
"""

from __future__ import annotations

import time
from pathlib import Path

from modal_app import FaceSwap, app  # reuse the deployed class + image


MOMEDON = "../burger_king/Burger_King_MOMEDON_2_25072026.mp4"
MEN = "../burger_king/Burger_King_MEN_2_25072026.mp4"
MOMEDON_REF = "../burger_king/refs/momedon25_ref.jpg"
MEN_REF = "../burger_king/refs/men25_ref.jpg"

MALE_DIR = "../burger_king/Local face/Male"
HIJAB_DIR = "../burger_king/Local face/Female (hijab)"


def _job(label, video, src, tgt, enh):
    return (label, video, src, tgt, enh)


JOBS = (
    # MOMEDON_2 × Male/1..11.png (11 swaps)
    [_job(f"momedon25_x_male_{i}", MOMEDON, f"{MALE_DIR}/{i}.png", MOMEDON_REF, True)
     for i in range(1, 12)]
    # MEN_2 × Female (hijab)/1..4.png (4 swaps)
    + [_job(f"men25_x_hijab_{i}", MEN, f"{HIJAB_DIR}/{i}.png", MEN_REF, True)
       for i in range(1, 5)]
)


@app.local_entrypoint()
def main(out_dir: str = "batch_out_25july_a10g"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    prepped = []
    for label, video, src, tgt, enh in JOBS:
        prepped.append({
            "label": label,
            "video": Path(video).read_bytes(),
            "src": Path(src).read_bytes(),
            "tgt": Path(tgt).read_bytes(),
            "enh": enh,
        })

    total_bytes = sum(len(p["video"]) for p in prepped) / 1e6
    print(f"Batch of {len(prepped)} swaps — total video payload {total_bytes:.1f} MB "
          f"(enhance={JOBS[0][4]})")
    print()

    svc = FaceSwap()
    t_start = time.time()
    handles = []
    for p in prepped:
        h = svc.swap.spawn(
            video_bytes=p["video"],
            source_face_bytes=p["src"],
            target_face_bytes=p["tgt"],
            enhance=p["enh"],
        )
        handles.append((p["label"], h))
    t_spawned = time.time()
    print(f"Spawned all {len(handles)} jobs in {t_spawned - t_start:.2f} s")
    print()

    results = []
    for label, h in handles:
        r = h.get()
        finished_at = time.time() - t_start
        out_path = out / f"{label}.mp4"
        out_path.write_bytes(r["output"])
        t = r["timing"]
        print(f"[{finished_at:6.2f}s] {label}"
              f"  modal={t['total_s']}s"
              f" (extract={t['extract_s']}s swap={t['swap_s']}s encode={t['encode_s']}s)"
              f"  frames={t['frames']} swapped={t['swapped_frames']}"
              f"  out={out_path.name} ({len(r['output'])/1e6:.1f} MB)")
        results.append((label, finished_at, t))

    t_end = time.time() - t_start
    total_modal_seconds = sum(r[2]["total_s"] for r in results)

    print()
    print(f"===== batch summary =====")
    print(f"wall time end-to-end     : {t_end:6.2f} s")
    print(f"slowest single swap wall : {max(r[1] for r in results):6.2f} s")
    print(f"sum of modal-side times  : {total_modal_seconds:6.2f} s (billable GPU time)")
    # Adjust rate per gpu: L4=$0.80/hr, A10G=$1.15/hr, A100=$3.10/hr
    hourly = 1.15
    print(f"per-swap cost on A10G    : ~$ {total_modal_seconds * hourly / 3600:.4f}"
          f"  (@ ${hourly:.2f}/GPU-hour)")
