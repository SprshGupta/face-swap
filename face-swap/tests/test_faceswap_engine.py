import sys
import types
from pathlib import Path

import pytest

# engine imports cv2/numpy at module level; skip cleanly if absent
pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from faceswap_api import engine  # noqa: E402


def test_auto_chunks_bounds():
    assert engine.auto_chunks(10, "balanced", False) == 1
    assert engine.auto_chunks(10_000, "fast") == 8  # capped at max_chunks
    assert engine.auto_chunks(500, "balanced", False) == 2
    assert engine.auto_chunks(250, "balanced", enhance=True) == 2  # enhancer halves frames per chunk


def test_template_id_validation():
    assert engine.template_dir("abc-123_x").name == "abc-123_x"
    for bad in ["", "../x", "a/b", "a b"]:
        with pytest.raises(ValueError):
            engine.template_dir(bad)


def test_build_params_defaults_and_clamp():
    p = engine.build_params(quality="best", enhancer_blend=250)
    assert p["pixel_boost"] == "1024x1024" and p["enhancer_blend"] == 100
    d = engine.build_params()  # defaults are the best settings from the BigBoss comparison
    assert (d["enhance"], d["pixel_boost"], d["enhancer_blend"], d["mask_blur"]) == (True, "1024x1024", 60, 0.5)
    assert engine.build_params()["angles"] == ["0"]
    assert engine.build_params(detect_rotated_faces=True)["angles"] == ["0", "90", "270"]
