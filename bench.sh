#!/bin/bash
# Face-swap benchmark on Fargate.
# Runs each config and prints wall-clock + face-frame counts.

set -e

echo "===== SYSTEM ====="
echo "nproc: $(nproc)"
lscpu | grep -E "Model name|CPU\(s\)|MHz" | head -5 || true
free -h | head -3
df -h /app /out
echo

# Verify the model + code shipped correctly
echo "===== INVENTORY ====="
ls -lh models/inswapper_128.onnx
du -sh CodeFormer/CodeFormer/weights/
du -sh /root/.insightface/models/buffalo_l/
echo

run_bench () {
    local cfg="$1"
    local label="$2"
    echo "===== BENCH: ${label} ====="
    /usr/bin/time -v python face_swap.py -c "$cfg" 2>&1 | \
        grep -E "^\[info\]|^\[done\]|Elapsed|User time|System time|Maximum resident|swap: 100%|restore.*failure|Traceback" | \
        tr '\r' '\n' | tail -30
    echo
    echo "output size:"
    ls -lh /out/ 2>&1
    echo
}

run_bench /app/bench-input-2.yaml "input-2.mp4 (6s, 480x848)"
run_bench /app/bench-si-1.yaml "si-1.mp4 (15s, 1080x1920)"

echo "===== DONE ====="
