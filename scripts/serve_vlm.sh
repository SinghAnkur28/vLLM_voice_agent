#!/bin/bash
# Start the VLM as a vLLM OpenAI-compatible server on a Unix socket (no TCP port on the shared
# host; the socket's folder is private to this user). Run it inside a Slurm GPU allocation:
#
#   srun --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=08:00:00 --pty bash scripts/serve_vlm.sh
#   VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct bash scripts/serve_vlm.sh       (inside an allocation)
#
# The app finds it through VLM_BASE_URL (default unix:<repo>/.cache/run/vllm.sock).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh >/dev/null
MODEL="${VLM_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
RUN_DIR="$PWD/.cache/run"
SOCK="${VLM_SOCK:-$RUN_DIR/vllm.sock}"
mkdir -p "$RUN_DIR" && chmod 700 "$RUN_DIR"
rm -f "$SOCK"
export HF_HUB_OFFLINE=1
echo "serving $MODEL on unix:$SOCK (GPU ${ROCR_VISIBLE_DEVICES:-?})"
# --disable-extensible-kv-cache: its GPU virtual-memory probe hangs on this ROCm driver (docs/REPORT.md)
# --mm-processor-cache-gb 0: with requests cancelled mid-way (speculative replies), the front end's
#   image cache and the engine's got out of step ("Multi-modal cache miss" -> internal error, job 7958)
# --gpu-memory-utilization: the 8B model needs ~17 GB of weights; 0.5 of an MI300X leaves room for a second process
exec .venv-vllm/bin/vllm serve "$MODEL" \
  --uds "$SOCK" \
  --served-model-name "$MODEL" \
  --max-model-len "${VLM_MAX_LEN:-16384}" \
  --dtype "${VLM_DTYPE:-auto}" \
  --limit-mm-per-prompt '{"image": 8}' \
  --gpu-memory-utilization "${VLM_GPU_UTIL:-0.5}" \
  --disable-extensible-kv-cache \
  --enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --max-num-seqs 16 \
  --generation-config vllm \
  "$@"
