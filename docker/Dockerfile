# The app: FastAPI server + browser client, Silero VAD, Parakeet ASR and Kokoro TTS on CPU
# (ONNX). No GPU needed; the VLM is reached over HTTP (vLLM service or a hosted API) and the
# GPU speech worker, when present, over a Unix socket on a shared volume.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    HF_HOME=/models/hf XDG_CACHE_HOME=/models/cache
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
# runtime dependencies only (no dev/bench groups)
RUN uv sync --frozen --no-default-groups --no-install-project
COPY scripts/fetch_assets.py scripts/
# models are baked into the image (~1.5 GB) so the container starts offline
RUN uv run --no-sync python scripts/fetch_assets.py models \
    && uv run --no-sync python scripts/fetch_assets.py speech
COPY server server
COPY client client

ENV APP_HOST=0.0.0.0 APP_PORT=8000 HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s CMD curl -fs http://localhost:8000/healthz || exit 1
CMD ["uv", "run", "--no-sync", "python", "-m", "server"]
