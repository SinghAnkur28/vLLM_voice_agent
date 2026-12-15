#!/bin/bash
# Run the full local pipeline inside ONE Slurm GPU allocation:
#   vLLM (VLM, Unix socket) + speech worker (Kokoro TTS on the GPU, Unix socket) + the app.
#
#   srun --gres=gpu:1 --cpus-per-task=32 --mem=128G --time=08:00:00 --pty bash scripts/run_stack.sh
#
# The app listens on 127.0.0.1:$APP_PORT (forward it in VS Code) unless APP_UDS is set.
# Stop the dev server first if it holds the same port. Logs: results/raw/stack/.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh >/dev/null
export HF_HUB_OFFLINE=1
LOG=results/raw/stack; mkdir -p "$LOG" .cache/run && chmod 700 .cache/run
# per-run socket names: two jobs (or two sessions) must never share or delete each other's sockets
RUN_ID="${SLURM_JOB_ID:-$$}"
export VLM_SOCK=$PWD/.cache/run/vllm-$RUN_ID.sock; TTS_SOCK=$PWD/.cache/run/tts-$RUN_ID.sock
pids=()
cleanup() {
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
  rm -f "$VLM_SOCK" "$TTS_SOCK" ${APP_UDS:+"$APP_UDS"}   # stale sockets would fool TTS_PROVIDER=auto
}
trap cleanup EXIT INT TERM

echo "[stack] GPU ${ROCR_VISIBLE_DEVICES:-?}; VLM ${VLM_MODEL:-Qwen/Qwen3-VL-2B-Instruct}; logs in $LOG/"
# STACK_TTS=kokoro_gpu (default): Kokoro on the GPU worker; STACK_TTS=kokoro: Kokoro ONNX on CPU in the app
STACK_TTS="${STACK_TTS:-kokoro_gpu}"
bash scripts/serve_vlm.sh > "$LOG/vllm.log" 2>&1 & pids+=($!)
if [ "$STACK_TTS" = kokoro_gpu ]; then
  .venv-vllm/bin/python scripts/speech_worker.py --socket "$TTS_SOCK" > "$LOG/speech_worker.log" 2>&1 & pids+=($!)
fi

# wait for both (vLLM takes 1-2 min: weights, compile, CUDA graphs)
for i in $(seq 1 600); do
  if { [ "$STACK_TTS" != kokoro_gpu ] || [ -S "$TTS_SOCK" ]; } && curl -sf --unix-socket "$VLM_SOCK" http://vllm/v1/models >/dev/null 2>&1; then break; fi
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { echo "[stack] a backend died:"; tail -20 "$LOG/vllm.log" "$LOG/speech_worker.log"; exit 1; }; done
  sleep 1
done
curl -sf --unix-socket "$VLM_SOCK" http://vllm/v1/models >/dev/null 2>&1 || { echo "[stack] VLM not ready after ${i}s:"; tail -20 "$LOG/vllm.log"; exit 1; }
echo "[stack] VLM ready (TTS: $STACK_TTS) after ${i}s"
export VLM_BASE_URL="unix:$VLM_SOCK" VLM_MODEL="${VLM_MODEL:-Qwen/Qwen3-VL-2B-Instruct}" TTS_PROVIDER="$STACK_TTS" TTS_SOCKET="$TTS_SOCK"
if [ -n "${STACK_CMD:-}" ]; then       # batch mode: start the app in the background, run a command, exit
  python -m server > "$LOG/app.log" 2>&1 & pids+=($!)
  # wait for THIS app's health answer (on its socket if it has one: the dev server may hold the port)
  ready=0
  for i in $(seq 1 180); do
    if [ -n "${APP_UDS:-}" ]; then
      curl -sf --unix-socket "$APP_UDS" http://app/healthz >/dev/null 2>&1 && { ready=1; break; }
    else
      curl -sf "http://127.0.0.1:${APP_PORT:-8000}/healthz" >/dev/null 2>&1 && { ready=1; break; }
    fi
    kill -0 "${pids[-1]}" 2>/dev/null || break
    sleep 1
  done
  [ "$ready" = 1 ] || { echo "[stack] app did not come up:"; tail -20 "$LOG/app.log"; exit 1; }
  echo "[stack] app ready after ${i}s; running: $STACK_CMD"
  bash -c "$STACK_CMD"
else
  python -m server 2>&1 | tee -a "$LOG/app.log"
fi
