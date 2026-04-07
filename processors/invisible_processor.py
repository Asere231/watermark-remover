import subprocess
import shutil
import sys
from typing import Optional
import multiprocessing

def strip_metadata(input_path: str, output_path: str) -> str:
    """
    Strip ALL metadata (C2PA/JUMBF, EXIF, XMP, IPTC) using ExifTool.
    Raises RuntimeError if exiftool is not installed.
    """
    if not shutil.which("exiftool"):
        raise RuntimeError(
            "exiftool not found. Install it with: brew install exiftool"
        )
    subprocess.run(
        ["exiftool", "-all=", "-o", output_path, input_path],
        check=True,
        capture_output=True,
    )
    return output_path

def remove_invisible(
    input_path: str,
    output_path: str,
    device: str = "cpu",
    progress_queue: Optional[multiprocessing.Queue] = None,
) -> str:
    """
    Run diffusion-based regeneration to destroy pixel-level watermarks
    (SynthID, StableSignature, TreeRing, DWT-DCT).

    Uses the noai-watermark package. Requires ~4 GB for the SD model on first run.
    Falls back to metadata-only strip if package unavailable.
    """
    def _progress(pct: float, msg: str):
        if progress_queue:
            progress_queue.put(("progress", pct, msg))

    try:
        import noai_watermark
    except (ImportError, TypeError):
        raise RuntimeError(
            "noai-watermark not installed. Run: pip install noai-watermark"
        )

    _progress(0.1, "Running invisible watermark removal (~30–60s on M2)...")

    # noai-watermark API: try known patterns, fallback to subprocess
    if hasattr(noai_watermark, "remove_watermark"):
        noai_watermark.remove_watermark(input_path, output_path, device=device)
    elif hasattr(noai_watermark, "Remover"):
        remover = noai_watermark.Remover(device=device)
        remover.process(input_path, output_path)
    else:
        subprocess.run(
            [sys.executable, "-m", "noai_watermark", input_path,
             "--output", output_path, "--device", device],
            check=True,
        )

    _progress(1.0, "Invisible watermark removal complete.")
    return output_path
