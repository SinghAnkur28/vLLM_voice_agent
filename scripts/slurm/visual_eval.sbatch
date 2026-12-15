#!/bin/bash
# VLM answers for the visual benchmark on one GPU.  Submit from the repo root:
#   sbatch scripts/slurm/visual_eval.sbatch [--model Qwen/Qwen3-VL-2B-Instruct]
#SBATCH --job-name=va-visual-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=results/raw/visual_eval/slurm-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/env.sh
export HF_HUB_OFFLINE=1
echo "host $(hostname)  gpus ${ROCR_VISIBLE_DEVICES:-?}  start $(date -Is)"
.venv-vllm/bin/python scripts/vlm_answer.py "$@"
echo "end $(date -Is)"
