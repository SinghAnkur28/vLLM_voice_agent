#!/bin/bash
# Run the full pipeline on one NVIDIA GPU (after scripts/setup_nvidia.sh): vLLM with Qwen3-VL on a
# Unix socket, Kokoro TTS on the GPU, and the app on http://localhost:8000. Open the printed URL
# (it carries the access token) in Chrome; on Windows with WSL2, open it in Chrome on Windows.
#
#   bash scripts/start_nvidia.sh
#   VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct bash scripts/start_nvidia.sh   # 24 GB+ GPU; run setup with the same VLM_MODEL
set -euo pipefail
cd "$(dirname "$0")/.."
total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
# vLLM reserves a fraction of the card at start; keep ~3.5 GB for the speech worker and the desktop
export VLM_GPU_UTIL="${VLM_GPU_UTIL:-$(awk -v t="$total_mib" 'BEGIN { u = (t / 1024 - 3.5) / (t / 1024); if (u > 0.85) u = 0.85; printf "%.2f", u }')}"
# GPUs before compute capability 8.0 (RTX 20-series, T4, V100) have no bfloat16: run the model in float16
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "${cc%%.*}" -lt 8 ]; then export VLM_DTYPE="${VLM_DTYPE:-half}"; fi
# shorter context on small cards: the KV cache must hold one full-length request
if [ "$total_mib" -lt 14000 ]; then export VLM_MAX_LEN="${VLM_MAX_LEN:-8192}"; fi
echo "[nvidia] $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), ${total_mib} MiB; compute ${cc}; vLLM gets ${VLM_GPU_UTIL} of it, dtype ${VLM_DTYPE:-auto}"
echo "[nvidia] first start: vLLM loads and compiles for 1-3 min, then the app prints its URL"
exec bash scripts/run_stack.sh
