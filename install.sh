#!/usr/bin/env bash
# Crucible one-line installer for Apple Silicon Macs.
# Installs uv + Python 3.11, downloads Crucible, installs dependencies and adds the `crucible` command.
# Data and models stay in ~/.crucible (change with CRUCIBLE_DATA=/path).
set -euo pipefail

REPO_TARBALL="${CRUCIBLE_TARBALL:-https://github.com/naitikp735-ui/crucible/archive/refs/heads/main.tar.gz}"
INSTALL_DIR="${CRUCIBLE_HOME:-$HOME/.local/share/crucible}"
BIN_DIR="$HOME/.local/bin"
DATA_DIR="${CRUCIBLE_DATA:-$HOME/.crucible}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "Crucible is built for Apple Silicon Macs (MLX). This machine is $(uname -s) $(uname -m)." >&2
  exit 1
fi

# 1. uv (installs a self-contained Python too)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv…"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
UV="$(command -v uv || true)"
if [ -z "$UV" ]; then
  echo "uv was not found after installation. Open a new terminal and run this installer again." >&2
  exit 1
fi

# 2. Download or update the app code (no git required)
echo "Downloading Crucible into ${INSTALL_DIR}…"
mkdir -p "$INSTALL_DIR"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/crucible-install.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
curl -fsSL "$REPO_TARBALL" -o "$TMP/crucible.tar.gz"
tar -xzf "$TMP/crucible.tar.gz" -C "$TMP"
SRC="$(find "$TMP" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
if [ -z "$SRC" ] || [ ! -f "$SRC/app/main.py" ]; then
  echo "Downloaded archive did not look like Crucible." >&2
  exit 1
fi
# Keep user data out of the code folder; replace code files only.
rsync -a --delete --exclude '.venv' --exclude 'data' --exclude '.git' "$SRC/" "$INSTALL_DIR/"

# 3. Python 3.11 environment + dependencies
if [ ! -x "$INSTALL_DIR/.venv/bin/python" ]; then
  echo "Creating Python 3.11 environment…"
  "$UV" venv --python 3.11 "$INSTALL_DIR/.venv"
fi
echo "Installing dependencies…"
"$UV" pip install --python "$INSTALL_DIR/.venv/bin/python" -r "$INSTALL_DIR/requirements.txt"

# 4. `crucible` command
mkdir -p "$BIN_DIR"
chmod +x "$INSTALL_DIR/bin/crucible" "$INSTALL_DIR/run.sh" "$INSTALL_DIR/install.sh"
ln -sf "$INSTALL_DIR/bin/crucible" "$BIN_DIR/crucible"

# 5. Data folder (existing repo-local data is migrated automatically on first start)
mkdir -p "$DATA_DIR/models" "$DATA_DIR/datasets" "$DATA_DIR/runs" "$DATA_DIR/adapters" "$DATA_DIR/exports"

echo ""
echo "Crucible is installed."
if [ "$DATA_DIR" != "$HOME/.crucible" ]; then
  echo "  Data folder: $DATA_DIR  (add 'export CRUCIBLE_DATA=$DATA_DIR' to your shell profile)"
else
  echo "  Data folder: $DATA_DIR"
fi
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    echo "  Add ~/.local/bin to your PATH:  export PATH=\"\$HOME/.local/bin:\$PATH\""
    ;;
esac
echo "  Start it:   crucible"
