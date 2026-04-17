#!/usr/bin/env bash
# setup.sh — one-command environment setup for watermark-remover
# Target: macOS (M2+). Supports conda (if available) or Python 3.11 venv fallback.
set -e

# Always run from the directory containing this script
cd "$(dirname "$0")"

VENV_DIR=".venv"
YOLO_WEIGHTS_REPO="fancyfeast/joycaption-watermark-detection"
YOLO_WEIGHTS_FILE="yolo11x-train28-best.pt"

# ── Resolve Python interpreter ─────────────────────────────────────────────────
if command -v conda &>/dev/null; then
    echo "==> conda detected — using conda environment"
    CONDA_ENV="watermark-app"
    PYTHON_VERSION="3.10"
    CONDA_BASE="$(conda info --base)"
    ENV_PYTHON="$CONDA_BASE/envs/$CONDA_ENV/bin/python"
    ENV_PIP="$CONDA_BASE/envs/$CONDA_ENV/bin/pip"

    if conda env list | grep -q "^$CONDA_ENV "; then
        echo "    Environment '$CONDA_ENV' already exists, skipping create."
    else
        conda create -n "$CONDA_ENV" python="$PYTHON_VERSION" -y
    fi
    USE_CONDA=1
else
    echo "==> conda not found — falling back to Python venv"
    if command -v python3.11 &>/dev/null; then
        BASE_PYTHON="python3.11"
    elif command -v python3 &>/dev/null; then
        BASE_PYTHON="python3"
    elif command -v python3.10 &>/dev/null; then
        BASE_PYTHON="python3.10"
    else
        echo "ERROR: No Python 3.10+ interpreter found. Install Python 3.11 and re-run."
        exit 1
    fi

    PY_VER="$($BASE_PYTHON --version 2>&1)"
    echo "    Using $BASE_PYTHON ($PY_VER)"

    if [ ! -d "$VENV_DIR" ]; then
        echo "    Creating venv at $VENV_DIR ..."
        "$BASE_PYTHON" -m venv "$VENV_DIR"
    else
        echo "    Venv at $VENV_DIR already exists, skipping create."
    fi

    ENV_PYTHON="$VENV_DIR/bin/python"
    ENV_PIP="$VENV_DIR/bin/pip"
    USE_CONDA=0
fi

# ── pip dependencies ───────────────────────────────────────────────────────────
echo "==> Installing pip dependencies..."
"$ENV_PIP" install --upgrade pip
"$ENV_PIP" install -r requirements.txt
# simple-lama-inpainting has an overly strict Pillow<10 pin that conflicts with
# noai-watermark's Pillow>=10 requirement. Install without deps — all its real
# dependencies (torch, numpy, opencv, Pillow) are already installed above.
"$ENV_PIP" install simple-lama-inpainting==0.1.2 --no-deps

# ── System dependencies ────────────────────────────────────────────────────────
echo "==> Checking system dependencies..."
if ! command -v brew &>/dev/null; then
    echo "ERROR: Homebrew not found. Install it from https://brew.sh then re-run this script."
    exit 1
fi

if ! command -v exiftool &>/dev/null; then
    echo "    Installing exiftool via Homebrew..."
    brew install exiftool
else
    echo "    exiftool: OK"
fi

if ! command -v ffmpeg &>/dev/null; then
    echo "    Installing ffmpeg via Homebrew..."
    brew install ffmpeg
else
    echo "    ffmpeg: OK"
fi

# ── ProPainter ────────────────────────────────────────────────────────────────
echo "==> Cloning ProPainter..."
if [ -d "ProPainter" ]; then
    echo "    ProPainter already cloned, skipping."
else
    git clone https://github.com/sczhou/ProPainter.git
fi

echo "==> Installing ProPainter dependencies..."
if [ -f "ProPainter/requirements.txt" ]; then
    "$ENV_PIP" install -r ProPainter/requirements.txt
else
    echo "    WARNING: ProPainter/requirements.txt not found — skipping."
fi

# ── YOLO weights ──────────────────────────────────────────────────────────────
echo "==> Downloading YOLO watermark detection weights..."
mkdir -p models
YOLO_REPO="$YOLO_WEIGHTS_REPO" YOLO_FILE="$YOLO_WEIGHTS_FILE" "$ENV_PYTHON" - <<'PYEOF'
import os, shutil
from huggingface_hub import hf_hub_download

repo = os.environ["YOLO_REPO"]
filename = os.environ["YOLO_FILE"]
dest = os.path.join("models", filename)

if os.path.exists(dest):
    print(f"    Weights already present at {dest}, skipping.")
else:
    path = hf_hub_download(repo_id=repo, filename=filename)
    shutil.copy(path, dest)
    print(f"    Weights saved to {dest}")
PYEOF

# ── Output directories ────────────────────────────────────────────────────────
echo "==> Creating output directories..."
mkdir -p models temp output

# ── Launch instructions ───────────────────────────────────────────────────────
echo ""
echo "Setup complete!"
if [ "$USE_CONDA" = "1" ]; then
    echo "  Run the app with:  conda activate watermark-app && python app.py"
else
    echo "  Run the app with:  source $VENV_DIR/bin/activate && python app.py"
    echo "  Or directly:       $ENV_PYTHON app.py"
fi
