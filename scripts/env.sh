# Source this in every shell on the server:  source scripts/env.sh
# Keeps all caches and model downloads inside the project folder
# (the user quota on /mnt/data is 200 GB) and activates the project venv if present.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT

export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.cache/uv-python"
export TMPDIR="$PROJECT_ROOT/.cache/tmp"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR"

# Project-local tools (uv lives here; see scripts/install_uv.sh).
case ":$PATH:" in *":$PROJECT_ROOT/.cache/bin:"*) ;; *) export PATH="$PROJECT_ROOT/.cache/bin:$PATH";; esac

# GPUs: on this server get them through Slurm (srun --gres=gpu:1 ...), which sets
# ROCR/HIP/CUDA_VISIBLE_DEVICES. Don't set them here.

if [ -f "$PROJECT_ROOT/.env" ]; then
  set -a; . "$PROJECT_ROOT/.env"; set +a
fi

# Another venv may be active (VS Code can inherit one). Detach it so installs never land in it.
if [ -n "${VIRTUAL_ENV:-}" ] && [ "$VIRTUAL_ENV" != "$PROJECT_ROOT/.venv" ]; then
  PATH=$(echo ":$PATH:" | sed "s#:$VIRTUAL_ENV/bin:#:#g; s#^:##; s#:\$##")
  unset VIRTUAL_ENV
  type deactivate >/dev/null 2>&1 && unset -f deactivate
fi

if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
  . "$PROJECT_ROOT/.venv/bin/activate"
fi

if [ "${VIRTUAL_ENV:-}" = "$PROJECT_ROOT/.venv" ]; then
  echo "env ready: caches in $PROJECT_ROOT/.cache, project venv active"
else
  echo "env ready: caches in $PROJECT_ROOT/.cache (no project venv yet)"
fi
