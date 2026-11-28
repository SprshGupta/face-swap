# syntax=docker/dockerfile:1.6
# Base: PyTorch + CUDA 12.4 + cuDNN 9 runtime. Same lineage as the working
# Modal deploy — we add nvidia-cudnn-cu12 + nvidia-cuda-nvrtc-cu12 to plug
# the shared-library gap that onnxruntime-gpu 1.20 needs.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        ca-certificates \
        procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Deps: order matters — install onnxruntime-gpu AFTER insightface so it
# overwrites the CPU-only onnxruntime that insightface pulls by default.
RUN pip install --no-cache-dir \
        numpy==1.26.4 scipy scikit-image pillow \
        opencv-python==4.11.0.86 \
        pyyaml tqdm requests imageio-ffmpeg \
        addict future lmdb yapf lpips \
        "insightface==1.0.1" \
    && pip uninstall -y onnxruntime \
    && pip install --no-cache-dir \
        "onnxruntime-gpu==1.20.1" \
        "nvidia-cudnn-cu12==9.5.1.17" \
        "nvidia-cuda-nvrtc-cu12" \
        "fastapi[standard]>=0.115" \
        "uvicorn[standard]>=0.30" \
        "google-cloud-storage>=2.14"

# Model weights (large layer, cached across code changes)
COPY models/ ./models/
COPY CodeFormer/CodeFormer/weights/ ./CodeFormer/CodeFormer/weights/
COPY CodeFormer/CodeFormer/basicsr/ ./CodeFormer/CodeFormer/basicsr/
COPY CodeFormer/CodeFormer/facelib/ ./CodeFormer/CodeFormer/facelib/
COPY insightface_models/ /root/.insightface/models/

# Application code
COPY restoration.py ./
COPY main.py ./

ENV USE_GPU=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib

EXPOSE 8080

# Cloud Run health-checks the container on PORT; uvicorn serves FastAPI.
# 1 worker × 1 concurrent request per instance keeps the GPU fully owned.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
