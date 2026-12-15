#!/bin/bash
# All end-to-end benchmarks on one GPU (VLM + TTS on the GPU, ASR on CPU). From the repo root:
#   sbatch scripts/slurm/bench.sbatch
#   MODELS=Qwen/Qwen3-VL-8B-Instruct sbatch scripts/slurm/bench.sbatch   (default: 2B then 8B)
#   STACK_TTS=kokoro sbatch ...   TTS on CPU instead of the GPU worker (labels get _cpu-tts)
#   LABEL_SUFFIX=_rerun sbatch ...  keep earlier results: labels (and result file names) get this suffix
#SBATCH --job-name=va-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=results/raw/stack/bench-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results/raw/stack
export APP_UDS="$PWD/.cache/run/app-$SLURM_JOB_ID.sock"
U="unix:$APP_UDS"
gpu_use() {  # memory in use on THIS job's GPU, seen from inside the job (rocm-smi's indices are not Slurm's)
  echo "[gpu] $(date -Is) slurm GPU ${SLURM_JOB_GPUS:-?}: $(.venv-vllm/bin/python -c 'import torch; f, t = torch.cuda.mem_get_info(); print(f"{(t - f) / 1e9:.1f} of {t / 1e9:.0f} GB in use (by anyone)")' 2>/dev/null)"
}
gpu_use  # before we start anything: anything above ~0 % is someone else
for M in ${MODELS:-Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-8B-Instruct}; do
  L="$(basename "$M" | tr 'A-Z' 'a-z')"
  [ "${STACK_TTS:-kokoro_gpu}" = kokoro ] && L="${L}_cpu-tts"   # GPU VLM, CPU TTS
  L="${L}${LABEL_SUFFIX:-}"
  export VLM_MODEL="$M"
  export STACK_CMD="python -m bench.turn_eval ttfab --url $U --episodes ${EPISODES:-40} --label $L; \
python -m bench.turn_eval bargein --url $U --episodes ${BARGE_EPISODES:-30} --label $L; \
python -m bench.turn_eval echo --url $U --episodes ${ECHO_EPISODES:-10} --label $L"
  echo "host $(hostname)  gpu ${ROCR_VISIBLE_DEVICES:-?}  model $M  start $(date -Is)"
  bash scripts/run_stack.sh || echo "stack for $M failed"
done
gpu_use  # is another process using our GPU? (it was during job 7894)
echo "end $(date -Is)"
