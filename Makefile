SHELL := /bin/bash
ENV := source scripts/env.sh >/dev/null &&

# One GPU from Slurm for short jobs (override, e.g.  make smoke-vllm SRUN="")
SRUN ?= srun --gres=gpu:1 --time=00:15:00 --cpus-per-task=16 --mem=64G
SMOKE_MODEL ?= Qwen/Qwen3-VL-2B-Instruct

.PHONY: setup models speech vad-data vllm-venv run stack bench bench-cpu test lint smoke-gpu smoke-vllm vad-eval transport-test visual-eval up up-gpu

# Install uv into ./.cache/bin (if missing), create/update .venv (the app, Python 3.12), fetch the VAD model
setup:
	@[ -x .cache/bin/uv ] || bash scripts/install_uv.sh
	@[ -f .env ] || { cp .env.example .env && chmod 600 .env && echo "created .env from .env.example"; }
	$(ENV) uv sync
	$(ENV) python scripts/fetch_assets.py models
	$(ENV) python scripts/fetch_assets.py speech

# Silero VAD model (2 MB, checksum-verified) -> .cache/models/
models:
	$(ENV) python scripts/fetch_assets.py models

# Parakeet ASR (int8 ONNX) + Kokoro TTS (ONNX for CPU, PyTorch weights for the GPU worker), pinned revisions
speech:
	$(ENV) python scripts/fetch_assets.py speech

# LibriSpeech dev-clean subset for the VAD benchmark (downloads 337 MB, keeps 16 MB) -> .cache/datasets/
vad-data:
	$(ENV) python scripts/fetch_assets.py vad-data

# vLLM for AMD ROCm (MI300X / gfx942 kernels only) in .venv-vllm (Python 3.14)
vllm-venv:
	bash scripts/install_vllm_rocm.sh

# Start the server (prints the URL to open on the laptop). Without a VLM server it can still
# run with VLM_PROVIDER=fake (canned replies) or a hosted VLM (VLM_BASE_URL/VLM_MODEL/VLM_API_KEY).
run:
	$(ENV) python -m server

# The whole local pipeline in one Slurm GPU allocation: vLLM + GPU TTS worker + app on :8000
# (stop `make run` first if it holds the port). VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct for the 8B.
STACK_SRUN ?= srun --gres=gpu:1 --cpus-per-task=32 --mem=128G --time=08:00:00 --pty
stack:
	$(STACK_SRUN) bash scripts/run_stack.sh

# End-to-end benchmarks (TTFAB, accuracy, barge-in, echo) for Qwen3-VL-2B and 8B, as a Slurm batch job
bench:
	sbatch scripts/slurm/bench.sbatch

# The same benchmarks against an already running app (e.g. make run with VLM_PROVIDER=fake: CPU speech path only)
BENCH_URL ?= ws://127.0.0.1:8000/ws
bench-cpu:
	$(ENV) python -m bench.turn_eval ttfab --url $(BENCH_URL) --episodes 40 --label local
	$(ENV) python -m bench.turn_eval bargein --url $(BENCH_URL) --episodes 30 --label local
	$(ENV) python -m bench.turn_eval echo --url $(BENCH_URL) --episodes 10 --label local

# Docker (not tested on the lab server: no Docker access there)
up:
	docker compose up --build
up-gpu:
	docker compose --profile gpu up --build

test:
	$(ENV) pytest -q

lint:
	$(ENV) ruff check server tests scripts bench && ruff format --check server tests scripts bench

# VAD precision/recall, detection delays and parameter sweep -> results/vad_eval.json
# (add ARGS=--transport to also replay through the running server)
vad-eval: vad-data
	$(ENV) python -m bench.vad_eval $(ARGS)

# Break the WebSocket on purpose (TCP resets, hung tunnel, long outage, video flood) and
# check that no audio is lost -> results/transport_test.json. Needs the server running (make run).
transport-test:
	$(ENV) python -m bench.transport_test $(ARGS)

# GPU health check (PyTorch matmul / attention / launch latency) on one Slurm GPU
smoke-gpu:
	$(ENV) $(SRUN) .venv-vllm/bin/python scripts/smoke_gpu.py

# vLLM TTFT / decode check with a small VLM on one Slurm GPU
smoke-vllm:
	$(ENV) HF_HUB_OFFLINE=$${HF_HUB_OFFLINE:-0} $(SRUN) .venv-vllm/bin/python scripts/smoke_vllm.py --model $(SMOKE_MODEL)

# Visual buffering: frame gate + keyframe selection vs uniform / all-frames baselines.
# Step 1 (CPU) generates the synthetic episodes and scores coverage; step 2 asks a VLM on
# one Slurm GPU (Qwen3-VL-2B by default); step 3 scores -> results/visual_eval.json + docs/img/visual_tradeoff.png
VLM_MODEL ?= Qwen/Qwen3-VL-2B-Instruct
visual-eval:
	$(ENV) python -m bench.visual_eval gate
	$(ENV) python -m bench.visual_eval requests
	$(ENV) HF_HUB_OFFLINE=1 $(SRUN) --time=01:00:00 .venv-vllm/bin/python scripts/vlm_answer.py --model $(VLM_MODEL)
	$(ENV) python -m bench.visual_eval score
