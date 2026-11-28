# faceswap_api

Video face-swap API on [Modal](https://modal.com) using FaceFusion 3.3.2 (inswapper_128).

    modal deploy faceswap_api/modal_app.py     # run from the repo root

Flow: `POST /preprocess` (build a template from a video + target face) -> `POST /swap` -> poll `GET /jobs/{id}` -> `GET /jobs/{id}/result`.

Defaults are the best settings from side-by-side tests: `quality=best`, `enhance=true`, `enhancer_blend=60`,
`mask_blur=0.5`, `region_mask=true`, `gpu=A10G` (`L4` is cheaper per second). The API has **no authentication**:
anyone with the URL can start GPU jobs, so keep it private or put it behind your own backend.

Tests: `python -m pytest -c tests/pytest.ini --rootdir tests tests`
