FROM --platform=linux/amd64 python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        ca-certificates \
        procps \
        time \
    && rm -rf /var/lib/apt/lists/*

# uv for fast, reproducible installs
RUN pip install --no-cache-dir uv

WORKDIR /app

# Layer 1: dependencies (rarely changes)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# Layer 2: model weights (large, rarely changes)
COPY models/ ./models/
COPY CodeFormer/CodeFormer/weights/ ./CodeFormer/CodeFormer/weights/
COPY CodeFormer/CodeFormer/basicsr/ ./CodeFormer/CodeFormer/basicsr/
COPY CodeFormer/CodeFormer/facelib/ ./CodeFormer/CodeFormer/facelib/
COPY insightface_models/ /root/.insightface/models/

# Layer 3: application code (changes most often)
COPY face_swap.py head_swap.py restoration.py ./

# Layer 4: test data
COPY input-2.mp4 si-1.mp4 ./
COPY pankaj_arora.png fci.png ronaldo.jpg football.png ./

# Configs — generated inline so the image self-contains its test plan.
RUN printf 'input: input-2.mp4\noutput: /out/input-2.mp4\nmodel: models/inswapper_128.onnx\nmatch_threshold: 0.25\nfps: source\ndet_size: 640\nenhance:\n  enabled: true\n  codeformer_fidelity: 0.7\nswaps:\n  - start: 0.0\n    end: 6.1\n    from: pankaj_arora.png\n    to: football.png\n' > /app/bench-input-2.yaml \
 && printf 'input: si-1.mp4\noutput: /out/si-1.mp4\nmodel: models/inswapper_128.onnx\nmatch_threshold: 0.25\nfps: source\ndet_size: 640\nenhance:\n  enabled: true\n  codeformer_fidelity: 0.7\nswaps:\n  - start: 0.0\n    end: 15.1\n    from: ronaldo.jpg\n    to: fci.png\n' > /app/bench-si-1.yaml

RUN mkdir -p /out

# uv-managed venv is at /app/.venv, activate via `uv run`
ENV PATH="/app/.venv/bin:${PATH}"

CMD ["sleep", "infinity"]
