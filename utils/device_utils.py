import os
import logging

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)  # utils/ is one level below root

logger = logging.getLogger(__name__)

def detect_device() -> str:
    """Detect best available device: cuda > mps > cpu."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def check_propainter_available(device: str) -> bool:
    """ProPainter requires deformable convolutions — only supported on CUDA."""
    if device != "cuda":
        return False
    if not os.path.exists(os.path.join(_PROJECT_ROOT, "ProPainter")):
        logger.warning("ProPainter directory not found. Run setup.sh to clone it.")
        return False
    return True

DEVICE: str = detect_device()
PROPAINTER_AVAILABLE: bool = check_propainter_available(DEVICE)
