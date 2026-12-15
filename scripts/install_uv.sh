#!/usr/bin/env bash
# Installs the uv binary into ./.cache/bin (no sudo, nothing outside the project).
# Downloads the official release tarball from GitHub and checks its SHA-256.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/.cache/bin"
VERSION="${UV_VERSION:-latest}"
ARCH="$(uname -m)-unknown-linux-gnu"
NAME="uv-$ARCH.tar.gz"
if [ "$VERSION" = latest ]; then
  BASE="https://github.com/astral-sh/uv/releases/latest/download"
else
  BASE="https://github.com/astral-sh/uv/releases/download/$VERSION"
fi

work="$(mktemp -d "$ROOT/.cache/tmp/uv-install.XXXXXX" 2>/dev/null || mktemp -d)"
trap 'rm -rf "$work"' EXIT

curl -fsSL -o "$work/$NAME" "$BASE/$NAME"
curl -fsSL -o "$work/$NAME.sha256" "$BASE/$NAME.sha256"
want="$(awk '{print $1}' "$work/$NAME.sha256")"
got="$(sha256sum "$work/$NAME" | awk '{print $1}')"
if [ "$want" != "$got" ]; then
  echo "checksum mismatch for $NAME: expected $want, got $got" >&2
  exit 1
fi

mkdir -p "$work/x" "$BIN"
tar -xzf "$work/$NAME" -C "$work/x"
install -m 0755 "$work/x/uv-$ARCH/uv" "$work/x/uv-$ARCH/uvx" "$BIN/"
"$BIN/uv" --version
