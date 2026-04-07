#!/usr/bin/env bash
set -e

CONDA_ENV="watermark-app"
PYTHON_VERSION="3.10"
YOLO_WEIGHTS_REPO="fancyfeast/joycaption-watermark-detection"
YOLO_WEIGHTS_FILE="yolo11x-train28-best.pt"

echo "==> Creating conda environment: $CONDA_ENV (Python $PYTHON_VERSION)"
conda create -n "$CONDA_ENV" python="$PYTHON_VERSION" -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

echo "==> Installing pip dependencies..."
pip install -r requirements.txt

echo "==> Checking system dependencies..."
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
pip install -r ProPainter/requirements.txt

echo "==> Downloading YOLO watermark detection weights..."
mkdir -p models
python - <<'PYEOF'
from huggingface_hub import hf_hub_download
import shutil, os

dest = os.path.join("models", "yolo11x-train28-best.pt")
if os.path.exists(dest):
    print(f"    Weights already present at {dest}, skipping.")
else:
    path = hf_hub_download(
        repo_id="fancyfeast/joycaption-watermark-detection",
        filename="yolo11x-train28-best.pt",
    )
    shutil.copy(path, dest)
    print(f"    Weights saved to {dest}")
PYEOF

echo "==> Creating output directories..."
mkdir -p models temp output

echo ""
echo "Setup complete! Run the app with:"
echo "  conda activate $CONDA_ENV && python app.py"
