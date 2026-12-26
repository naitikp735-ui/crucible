#!/bin/bash
# Crucible launcher — bootstraps the local Python env if needed and starts the app.
set -euo pipefail

cd "$(dirname "$0")"

UV="${UV_BIN:-/opt/homebrew/bin/uv}"
if [ ! -x "$UV" ]; then
  UV="$(command -v uv || true)"
fi
if [ -z "$UV" ]; then
  echo "Crucible needs uv to create its Python environment."
  echo "Install it with:  brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)"
  echo "then run ./run.sh again."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating Crucible environment (.venv, Python 3.11)…"
  "$UV" venv --python 3.11 .venv
fi

if ! .venv/bin/python -c "import mlx_lm, fastapi, uvicorn, psutil, huggingface_hub" >/dev/null 2>&1; then
  echo "Installing dependencies (first run only)…"
  "$UV" pip install --python .venv/bin/python -r requirements.txt
fi

mkdir -p data/models data/datasets data/runs data/adapters data/models/fused

PORT="${CRUCIBLE_PORT:-7860}"
HOST="127.0.0.1"
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already in use. Open http://$HOST:$PORT or stop the other process."
  exit 1
fi

echo "Crucible starting on http://$HOST:$PORT  (Ctrl+C to stop)"
exec .venv/bin/python -m uvicorn app.main:app --host "$HOST" --port "$PORT"
