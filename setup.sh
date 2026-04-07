#!/usr/bin/env bash
# setup.sh — one-command environment setup for watermark-remover
# Target: macOS (M2+), requires conda and Homebrew
set -e

# Always run from the directory containing this script
cd "$(dirname "$0")"

CONDA_ENV="watermark-app"
PYTHON_VERSION="3.10"
YOLO_WEIGHTS_REPO="fancyfeast/joycaption-watermark-detection"
YOLO_WEIGHTS_FILE="yolo11x-train28-best.pt"

# Derive the env-local pip and python paths so all installs hit the right env
# regardless of whether conda activate works in this shell context.
CONDA_BASE="$(conda info --base)"
ENV_PYTHON="$CONDA_BASE/envs/$CONDA_ENV/bin/python"
ENV_PIP="$CONDA_BASE/envs/$CONDA_ENV/bin/pip"

echo "==> Creating conda environment: $CONDA_ENV (Python $PYTHON_VERSION)"
if conda env list | grep -q "^$CONDA_ENV "; then
    echo "    Environment already exists, skipping create."
else
    conda create -n "$CONDA_ENV" python="$PYTHON_VERSION" -y
fi

echo "==> Installing pip dependencies..."
"$ENV_PIP" install -r requirements.txt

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

echo "==> Creating output directories..."
mkdir -p models temp output

echo ""
echo "Setup complete! Run the app with:"
echo "  conda activate $CONDA_ENV && python app.py"
