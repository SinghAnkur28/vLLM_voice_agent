#!/usr/bin/env bash
# Creates .venv-vllm with vLLM for AMD ROCm, with GPU kernels for one architecture only.
#
# Why a script: the vLLM ROCm wheel depends on device packages for every AMD architecture
# (gfx90a, gfx942, gfx950, gfx11xx, gfx12xx: 40+ GB). We install vLLM with --no-deps, then
# its dependency list filtered to our GPU (MI300X = gfx942). Result: about 9 GB.
#
# The vLLM ROCm wheels are built for Python 3.14, hence a separate venv from the app's .venv.
#
# Usage:  bash scripts/install_vllm_rocm.sh            (defaults below)
#         GFX=gfx950 VLLM_VERSION=... bash scripts/install_vllm_rocm.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/env.sh" >/dev/null

VLLM_VERSION="${VLLM_VERSION:-0.35.0+rocm101}"
TORCH_VERSION="${TORCH_VERSION:-2.13.0+rocm10.1.0}"
ROCM_VERSION="${ROCM_VERSION:-10.1.0}"
GFX="${GFX:-gfx942}"
PYTHON="${PYTHON:-3.14}"
INDEX="https://wheels.vllm.ai/rocm/"
VENV="$ROOT/.venv-vllm"
PY="$VENV/bin/python"

uv venv "$VENV" --python "$PYTHON" --allow-existing -q

# 1. torch + ROCm runtime + device kernels for our GPU only
uv pip install --python "$PY" --extra-index-url "$INDEX" \
  "torch==$TORCH_VERSION" "amd-torch-device-$GFX==$TORCH_VERSION" "rocm-sdk-device-$GFX==$ROCM_VERSION"

# 2. vLLM itself, without its dependency list
uv pip install --python "$PY" --no-deps --extra-index-url "$INDEX" "vllm==$VLLM_VERSION"

# 3. vLLM's dependencies, with every `<pkg>[device-gfxNNN]` requirement dropped except ours
deps="$(mktemp "${TMPDIR:-/tmp}/vllm-deps.XXXXXX.txt")"
trap 'rm -f "$deps"' EXIT
"$PY" - "$GFX" > "$deps" <<'EOF'
import importlib.metadata as md
import re
import sys

gfx = sys.argv[1]
for req in md.requires("vllm") or []:
    if "extra ==" in req:
        continue
    m = re.match(r"^([\w.-]+)\[device-(gfx\w+)\]", req)
    if m and m.group(2) != gfx:
        continue
    print(req)
EOF
uv pip install --python "$PY" --extra-index-url "$INDEX" -r "$deps"

# 4. guard: no device packages for other architectures slipped in
other="$(uv pip list --python "$PY" 2>/dev/null | grep -E 'device-gfx' | grep -v "$GFX" || true)"
if [ -n "$other" ]; then
  echo "warning: device packages for other GPUs were installed:" >&2
  echo "$other" >&2
fi

"$PY" -c "import importlib.metadata as m; print('vllm', m.version('vllm'), '| torch', m.version('torch'))"
du -sh "$VENV"
