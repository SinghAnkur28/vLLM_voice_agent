#!/bin/bash
# One-shot setup on a machine with an NVIDIA GPU: Linux, or Windows through WSL2 (Ubuntu).
#
#   bash scripts/setup_nvidia.sh      # downloads ~12 GB: app env, speech models, vLLM + PyTorch, Qwen3-VL-2B
#   bash scripts/start_nvidia.sh      # then: VLM + GPU TTS + app; open the printed URL in Chrome
#
# Needs git, make, curl and a C compiler (Triton builds a small launcher at run time). Ubuntu/WSL:
#   sudo apt update && sudo apt install -y build-essential git curl
# Everything else goes into this folder (.venv, .venv-vllm, .cache); no root needed.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${VLM_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
step() { echo; echo "== $(date +%H:%M:%S) $*"; }

step "checks"
for c in git make curl gcc; do
  command -v "$c" >/dev/null || { echo "missing: $c  ->  sudo apt update && sudo apt install -y build-essential git curl"; exit 1; }
done
command -v nvidia-smi >/dev/null || {
  echo "nvidia-smi not found. Windows: install the normal NVIDIA driver on Windows (WSL2 uses it); Linux: install the driver."
  exit 1
}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$drv" -lt 580 ]; then
  echo "WARNING: driver $drv. vLLM 0.35 uses PyTorch 2.14 with CUDA 13, which needs driver >= 580."
  echo "         Update the NVIDIA driver (on Windows for WSL2) if the GPU check below fails."
fi

step "app environment (.venv) and speech models"
[ -x .cache/bin/uv ] || bash scripts/install_uv.sh
[ -f .env ] || { cp .env.example .env; chmod 600 .env; echo "created .env"; }
source scripts/env.sh >/dev/null
uv sync
python scripts/fetch_assets.py models
python scripts/fetch_assets.py speech

step "vLLM + PyTorch for CUDA (.venv-vllm)"
uv venv .venv-vllm --python 3.12 --allow-existing -q
uv pip install --python .venv-vllm/bin/python "vllm==${VLLM_VERSION:-0.35.0}"
.venv-vllm/bin/python -c "
import torch
assert torch.cuda.is_available(), 'PyTorch cannot see the GPU (driver too old for this CUDA build?)'
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))"

step "VLM weights: $MODEL"
.venv-vllm/bin/python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$MODEL"

step "setup done. Start everything with:  bash scripts/start_nvidia.sh"
