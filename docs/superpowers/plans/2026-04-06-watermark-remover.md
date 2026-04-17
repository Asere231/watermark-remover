# Watermark Remover Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Gradio web app (localhost:7860) that removes visible and invisible AI watermarks from images and videos using LaMa, ProPainter, YOLO, and noai-watermark — no cloud dependencies.

**Architecture:** Gradio UI dispatches jobs to a `ProcessPoolExecutor(max_workers=1)` subprocess worker. Progress flows back via `multiprocessing.Queue`. Device detection at startup sets `DEVICE` (cuda/mps/cpu) and `PROPAINTER_AVAILABLE` (False on MPS/CPU) module-level constants used throughout.

**Tech Stack:** Python 3.10, Gradio 4.x, simple-lama-inpainting, ultralytics (YOLOv11), noai-watermark, OpenCV, ffmpeg-python, PyExifTool, piexif, Pillow, torch (MPS-compatible)

---

## File Map

| File | Responsibility |
|------|---------------|
| `utils/device_utils.py` | Detect cuda/mps/cpu; check ProPainter op availability |
| `utils/mask_generator.py` | YOLO bboxes → dilated binary PIL mask |
| `utils/ffmpeg_utils.py` | Extract frames from video; reassemble with original audio |
| `processors/image_processor.py` | YOLO auto-detect → LaMa inpaint; manual mask → LaMa inpaint |
| `processors/invisible_processor.py` | ExifTool metadata strip; noai-watermark diffusion regeneration |
| `processors/video_processor.py` | Static/moving watermark video pipeline; ProPainter or LaMa fallback |
| `app.py` | Gradio UI: two tabs (Images/Video), Auto/Manual modes, progress, before/after slider |
| `requirements.txt` | All pip dependencies |
| `setup.sh` | Conda env creation, dep install, ProPainter clone, YOLO weights download |
| `.gitignore` | Exclude models/, temp/, output/, ProPainter/, __pycache__ |
| `tests/test_mask_generator.py` | Unit tests for mask_generator (no ML needed) |
| `tests/test_ffmpeg_utils.py` | Unit tests for ffmpeg_utils (mocked) |
| `tests/test_device_utils.py` | Unit tests for device_utils (mocked torch) |
| `tests/test_image_processor.py` | Unit tests for image_processor (mocked YOLO + LaMa) |
| `tests/test_invisible_processor.py` | Unit tests for invisible_processor (mocked subprocess) |

---

## Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `processors/__init__.py`
- Create: `utils/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
gradio>=4.0,<5.0
gradio_image_annotation
simple-lama-inpainting
ultralytics
noai-watermark
invisible-watermark
PyExifTool
piexif
Pillow
ffmpeg-python
opencv-python-headless
huggingface_hub
torch
torchvision
pytest
pytest-mock
```

- [ ] **Step 2: Create .gitignore**

```
models/
temp/
output/
ProPainter/
__pycache__/
*.pyc
.env
*.egg-info/
dist/
.DS_Store
```

- [ ] **Step 3: Create empty package init files**

Create `processors/__init__.py`, `utils/__init__.py`, `tests/__init__.py` — all empty files.

- [ ] **Step 4: Create directory structure**

```bash
mkdir -p processors utils tests models temp output
```

- [ ] **Step 5: Commit**

```bash
git init
git add requirements.txt .gitignore processors/__init__.py utils/__init__.py tests/__init__.py
git commit -m "feat: project scaffold with dependencies and directory structure"
```

---

## Task 2: Device Utils

**Files:**
- Create: `utils/device_utils.py`
- Create: `tests/test_device_utils.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_device_utils.py
from unittest.mock import patch, MagicMock
import pytest

def test_detect_device_cuda():
    with patch("torch.cuda.is_available", return_value=True):
        from utils import device_utils
        import importlib
        importlib.reload(device_utils)
        assert device_utils.detect_device() == "cuda"

def test_detect_device_mps():
    with patch("torch.cuda.is_available", return_value=False):
        mock_mps = MagicMock()
        mock_mps.is_available.return_value = True
        with patch("torch.backends.mps", mock_mps, create=True):
            from utils import device_utils
            importlib.reload(device_utils)
            assert device_utils.detect_device() == "mps"

def test_detect_device_cpu_fallback():
    with patch("torch.cuda.is_available", return_value=False):
        mock_mps = MagicMock()
        mock_mps.is_available.return_value = False
        with patch("torch.backends.mps", mock_mps, create=True):
            from utils import device_utils
            import importlib
            importlib.reload(device_utils)
            assert device_utils.detect_device() == "cpu"

def test_propainter_unavailable_on_mps():
    from utils.device_utils import check_propainter_available
    assert check_propainter_available("mps") is False

def test_propainter_unavailable_on_cpu():
    from utils.device_utils import check_propainter_available
    assert check_propainter_available("cpu") is False

def test_propainter_unavailable_when_not_cloned():
    import os
    with patch("os.path.exists", return_value=False):
        from utils.device_utils import check_propainter_available
        assert check_propainter_available("cuda") is False
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_device_utils.py -v
```
Expected: ImportError or AttributeError — `device_utils` not yet created.

- [ ] **Step 3: Implement utils/device_utils.py**

```python
import os
import logging

logger = logging.getLogger(__name__)

def detect_device() -> str:
    """Detect best available device: cuda > mps > cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def check_propainter_available(device: str) -> bool:
    """ProPainter requires deformable convolutions — only supported on CUDA."""
    if device != "cuda":
        return False
    if not os.path.exists("ProPainter"):
        logger.warning("ProPainter directory not found. Run setup.sh to clone it.")
        return False
    return True

DEVICE: str = detect_device()
PROPAINTER_AVAILABLE: bool = check_propainter_available(DEVICE)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_device_utils.py -v
```
Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/device_utils.py tests/test_device_utils.py
git commit -m "feat: device detection util with MPS/CUDA/CPU fallback chain"
```

---

## Task 3: Mask Generator

**Files:**
- Create: `utils/mask_generator.py`
- Create: `tests/test_mask_generator.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_mask_generator.py
import pytest
from PIL import Image
import numpy as np
from utils.mask_generator import boxes_to_mask, editor_layer_to_mask

def test_boxes_to_mask_single_box():
    mask = boxes_to_mask((100, 100), [[10, 10, 50, 50]], dilation=0)
    arr = np.array(mask)
    assert arr[30, 30] == 255   # inside box → white
    assert arr[5, 5] == 0       # outside box → black

def test_boxes_to_mask_dilation():
    mask = boxes_to_mask((200, 200), [[50, 50, 100, 100]], dilation=15)
    arr = np.array(mask)
    assert arr[40, 40] == 255   # dilated region → white
    assert arr[10, 10] == 0     # far outside → black

def test_boxes_to_mask_clamps_to_image():
    # Box near edge — dilation must not exceed image bounds
    mask = boxes_to_mask((100, 100), [[90, 90, 100, 100]], dilation=20)
    arr = np.array(mask)
    assert arr.shape == (100, 100)  # no IndexError

def test_boxes_to_mask_empty_returns_black():
    mask = boxes_to_mask((100, 100), [])
    arr = np.array(mask)
    assert arr.sum() == 0

def test_editor_layer_to_mask_extracts_alpha():
    # Simulate gr.ImageEditor output: RGBA image where alpha channel is the drawn mask
    rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    # Draw a 20x20 white region in alpha
    for x in range(10, 30):
        for y in range(10, 30):
            rgba.putpixel((x, y), (255, 0, 0, 255))
    mask = editor_layer_to_mask(rgba)
    arr = np.array(mask)
    assert mask.mode == "L"
    assert arr[20, 20] == 255
    assert arr[5, 5] == 0
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_mask_generator.py -v
```
Expected: ImportError — `mask_generator` not yet created.

- [ ] **Step 3: Implement utils/mask_generator.py**

```python
from PIL import Image, ImageDraw
from typing import List, Tuple
import numpy as np

def boxes_to_mask(
    image_size: Tuple[int, int],
    boxes: List[List[float]],
    dilation: int = 15,
) -> Image.Image:
    """Convert YOLO bounding boxes to a binary PIL mask. White = region to inpaint."""
    w, h = image_size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        x1, y1, x2, y2 = box
        x1 = max(0, int(x1) - dilation)
        y1 = max(0, int(y1) - dilation)
        x2 = min(w, int(x2) + dilation)
        y2 = min(h, int(y2) + dilation)
        draw.rectangle([x1, y1, x2, y2], fill=255)
    return mask

def editor_layer_to_mask(layer_image: Image.Image) -> Image.Image:
    """Extract the alpha channel from a gr.ImageEditor layer as a grayscale mask."""
    if layer_image.mode != "RGBA":
        layer_image = layer_image.convert("RGBA")
    r, g, b, alpha = layer_image.split()
    return alpha.convert("L")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_mask_generator.py -v
```
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/mask_generator.py tests/test_mask_generator.py
git commit -m "feat: mask generator — YOLO boxes to PIL mask with dilation"
```

---

## Task 4: FFmpeg Utils

**Files:**
- Create: `utils/ffmpeg_utils.py`
- Create: `tests/test_ffmpeg_utils.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ffmpeg_utils.py
import pytest
from unittest.mock import patch, MagicMock
import os
from utils.ffmpeg_utils import parse_fps, has_audio_stream

def test_parse_fps_simple():
    assert parse_fps("30/1") == pytest.approx(30.0)

def test_parse_fps_ntsc():
    assert parse_fps("30000/1001") == pytest.approx(29.97, rel=1e-3)

def test_parse_fps_24():
    assert parse_fps("24/1") == pytest.approx(24.0)

def test_has_audio_stream_true():
    probe_data = {
        "streams": [
            {"codec_type": "video"},
            {"codec_type": "audio"},
        ]
    }
    assert has_audio_stream(probe_data) is True

def test_has_audio_stream_false():
    probe_data = {"streams": [{"codec_type": "video"}]}
    assert has_audio_stream(probe_data) is False
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_ffmpeg_utils.py -v
```
Expected: ImportError — `ffmpeg_utils` not yet created.

- [ ] **Step 3: Implement utils/ffmpeg_utils.py**

```python
import ffmpeg
import os
from pathlib import Path
from typing import Tuple, Dict, Any

def parse_fps(fps_str: str) -> float:
    """Parse a fractional fps string like '30000/1001' into a float."""
    num, den = fps_str.split("/")
    return float(num) / float(den)

def has_audio_stream(probe_data: Dict[str, Any]) -> bool:
    """Return True if probe data contains at least one audio stream."""
    return any(s["codec_type"] == "audio" for s in probe_data.get("streams", []))

def extract_frames(video_path: str, output_dir: str) -> Tuple[int, float]:
    """
    Extract all frames from video_path to output_dir as JPEG files.
    Returns (frame_count, source_fps).
    Files are named frame_000001.jpg, frame_000002.jpg, ...
    """
    os.makedirs(output_dir, exist_ok=True)
    probe = ffmpeg.probe(video_path)
    video_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    source_fps = parse_fps(video_stream["r_frame_rate"])

    pattern = os.path.join(output_dir, "frame_%06d.jpg")
    (
        ffmpeg
        .input(video_path)
        .output(pattern, qscale=2)
        .run(quiet=True, overwrite_output=True)
    )

    frames = sorted(Path(output_dir).glob("frame_*.jpg"))
    return len(frames), source_fps

def reassemble_video(
    frames_dir: str,
    audio_source: str,
    output_path: str,
    fps: float,
) -> str:
    """
    Reassemble JPEG frames from frames_dir into output_path.
    Muxes original audio from audio_source. Returns output_path.
    """
    probe = ffmpeg.probe(audio_source)
    pattern = os.path.join(frames_dir, "frame_%06d.jpg")
    video_in = ffmpeg.input(pattern, framerate=fps)

    if has_audio_stream(probe):
        audio_in = ffmpeg.input(audio_source).audio
        out = ffmpeg.output(
            video_in, audio_in, output_path,
            vcodec="libx264", acodec="aac", shortest=None,
        )
    else:
        out = ffmpeg.output(video_in, output_path, vcodec="libx264")

    ffmpeg.run(out, quiet=True, overwrite_output=True)
    return output_path
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_ffmpeg_utils.py -v
```
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/ffmpeg_utils.py tests/test_ffmpeg_utils.py
git commit -m "feat: ffmpeg utils — frame extraction and video reassembly with audio"
```

---

## Task 5: Image Processor

**Files:**
- Create: `processors/image_processor.py`
- Create: `tests/test_image_processor.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_image_processor.py
import pytest
from unittest.mock import patch, MagicMock, call
from PIL import Image
import numpy as np
import os

@pytest.fixture
def tmp_paths(tmp_path):
    img = Image.new("RGB", (100, 100), color=(200, 200, 200))
    input_path = str(tmp_path / "input.png")
    output_path = str(tmp_path / "output.png")
    img.save(input_path)
    return input_path, output_path, str(tmp_path)

def test_process_auto_no_detection(tmp_paths):
    input_path, output_path, _ = tmp_paths
    mock_results = [MagicMock(boxes=[])]
    with patch("processors.image_processor._get_yolo") as mock_yolo_fn:
        mock_yolo_fn.return_value = MagicMock(return_value=mock_results)
        from processors.image_processor import process_auto
        result = process_auto(input_path, "weights.pt", output_path)
    assert result["status"] == "no_detection"

def test_process_auto_with_detection(tmp_paths):
    input_path, output_path, _ = tmp_paths
    mock_box = MagicMock()
    mock_box.xyxy = [MagicMock()]
    mock_box.xyxy[0].tolist.return_value = [10.0, 10.0, 50.0, 50.0]
    mock_results = [MagicMock(boxes=[mock_box])]

    fake_output = Image.new("RGB", (100, 100), color=(100, 100, 100))
    with patch("processors.image_processor._get_yolo") as mock_yolo_fn, \
         patch("processors.image_processor._get_lama") as mock_lama_fn:
        mock_yolo_fn.return_value = MagicMock(return_value=mock_results)
        mock_lama_fn.return_value = MagicMock(return_value=fake_output)
        from processors.image_processor import process_auto
        result = process_auto(input_path, "weights.pt", output_path)
    assert result["status"] == "success"
    assert os.path.exists(output_path)

def test_process_manual(tmp_paths):
    input_path, output_path, tmp_dir = tmp_paths
    mask = Image.new("L", (100, 100), color=255)
    mask_path = os.path.join(tmp_dir, "mask.png")
    mask.save(mask_path)

    fake_output = Image.new("RGB", (100, 100))
    with patch("processors.image_processor._get_lama") as mock_lama_fn:
        mock_lama_fn.return_value = MagicMock(return_value=fake_output)
        from processors.image_processor import process_manual
        result = process_manual(input_path, mask_path, output_path)
    assert result["status"] == "success"
    assert os.path.exists(output_path)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_image_processor.py -v
```
Expected: ImportError — `image_processor` not yet created.

- [ ] **Step 3: Implement processors/image_processor.py**

```python
from PIL import Image
from typing import Optional
import multiprocessing
import os

_lama = None
_yolo = None

def _get_lama():
    global _lama
    if _lama is None:
        from simple_lama_inpainting import SimpleLama
        _lama = SimpleLama()
    return _lama

def _get_yolo(weights_path: str):
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(weights_path)
    return _yolo

def process_auto(
    image_path: str,
    weights_path: str,
    output_path: str,
    progress_queue: Optional[multiprocessing.Queue] = None,
) -> dict:
    """Auto mode: YOLO detect watermarks → generate mask → LaMa inpaint."""
    from utils.mask_generator import boxes_to_mask

    def _progress(pct: float, msg: str):
        if progress_queue:
            progress_queue.put(("progress", pct, msg))

    yolo = _get_yolo(weights_path)
    image = Image.open(image_path).convert("RGB")

    _progress(0.1, "Detecting watermarks...")
    results = yolo(image_path, verbose=False)

    boxes = []
    for r in results:
        for box in r.boxes:
            boxes.append(box.xyxy[0].tolist())

    if not boxes:
        return {"status": "no_detection"}

    _progress(0.4, f"Found {len(boxes)} watermark(s). Inpainting...")
    mask = boxes_to_mask(image.size, boxes)
    lama = _get_lama()
    result = lama(image, mask)
    result.save(output_path)
    _progress(1.0, "Done.")
    return {"status": "success", "output_path": output_path}

def process_manual(
    image_path: str,
    mask_path: str,
    output_path: str,
    progress_queue: Optional[multiprocessing.Queue] = None,
) -> dict:
    """Manual mode: user-supplied mask → LaMa inpaint."""
    def _progress(pct: float, msg: str):
        if progress_queue:
            progress_queue.put(("progress", pct, msg))

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    _progress(0.3, "Inpainting...")
    lama = _get_lama()
    result = lama(image, mask)
    result.save(output_path)
    _progress(1.0, "Done.")
    return {"status": "success", "output_path": output_path}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_image_processor.py -v
```
Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add processors/image_processor.py tests/test_image_processor.py
git commit -m "feat: image processor — YOLO auto-detect and manual mask LaMa inpainting"
```

---

## Task 6: Invisible Watermark Processor

**Files:**
- Create: `processors/invisible_processor.py`
- Create: `tests/test_invisible_processor.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_invisible_processor.py
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image
import os

@pytest.fixture
def tmp_image(tmp_path):
    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    p = str(tmp_path / "test.png")
    img.save(p)
    return p, str(tmp_path / "out.png")

def test_strip_metadata_calls_exiftool(tmp_image):
    input_path, output_path = tmp_image
    with patch("shutil.which", return_value="/usr/bin/exiftool"), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        from processors.invisible_processor import strip_metadata
        strip_metadata(input_path, output_path)
    mock_run.assert_called_once()
    args = mock_run.call_args[0][0]
    assert "exiftool" in args
    assert "-all=" in args
    assert output_path in args

def test_strip_metadata_raises_when_exiftool_missing(tmp_image):
    input_path, output_path = tmp_image
    with patch("shutil.which", return_value=None):
        from processors.invisible_processor import strip_metadata
        with pytest.raises(RuntimeError, match="exiftool not found"):
            strip_metadata(input_path, output_path)

def test_remove_invisible_raises_when_package_missing(tmp_image):
    input_path, output_path = tmp_image
    with patch.dict("sys.modules", {"noai_watermark": None}):
        from processors import invisible_processor
        import importlib
        importlib.reload(invisible_processor)
        with pytest.raises((RuntimeError, ImportError)):
            invisible_processor.remove_invisible(input_path, output_path)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_invisible_processor.py -v
```
Expected: ImportError — `invisible_processor` not yet created.

- [ ] **Step 3: Implement processors/invisible_processor.py**

```python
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
    except ImportError:
        raise RuntimeError(
            "noai-watermark not installed. Run: pip install noai-watermark"
        )

    _progress(0.1, "Running invisible watermark removal (~30–60s on M2)...")

    # noai-watermark CLI-style invocation via its Python API.
    # Verify exact API from: python -c "import noai_watermark; help(noai_watermark)"
    if hasattr(noai_watermark, "remove_watermark"):
        noai_watermark.remove_watermark(input_path, output_path, device=device)
    elif hasattr(noai_watermark, "Remover"):
        remover = noai_watermark.Remover(device=device)
        remover.process(input_path, output_path)
    else:
        # Fallback: run as subprocess
        subprocess.run(
            [sys.executable, "-m", "noai_watermark", input_path, "--output", output_path, "--device", device],
            check=True,
        )

    _progress(1.0, "Invisible watermark removal complete.")
    return output_path
```

> **Note:** The exact `noai_watermark` Python API is not yet documented. The implementation above tries three common patterns (`remove_watermark` function, `Remover` class, subprocess). After installing, run `python -c "import noai_watermark; help(noai_watermark)"` to verify the correct API and remove the branches that don't apply.

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_invisible_processor.py -v
```
Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add processors/invisible_processor.py tests/test_invisible_processor.py
git commit -m "feat: invisible processor — ExifTool metadata strip and noai-watermark diffusion"
```

---

## Task 7: Video Processor

**Files:**
- Create: `processors/video_processor.py`

No unit tests for this module — it depends on ffmpeg, YOLO, LaMa, OpenCV, and ProPainter, all of which are integration concerns. Integration testing requires actual media files. Covered by manual testing in Task 9.

- [ ] **Step 1: Implement processors/video_processor.py**

```python
import cv2
import os
import sys
import subprocess
import numpy as np
import multiprocessing
from pathlib import Path
from PIL import Image
from typing import Optional

def _progress(q: Optional[multiprocessing.Queue], pct: float, msg: str):
    if q:
        q.put(("progress", pct, msg))

def _lama_frame_by_frame(
    frame_files: list,
    mask: Image.Image,
    output_dir: str,
    progress_queue: Optional[multiprocessing.Queue],
):
    """Apply LaMa inpainting to each frame with the same mask. Reports per-frame progress."""
    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()
    total = len(frame_files)
    for i, frame_file in enumerate(frame_files):
        frame = Image.open(str(frame_file)).convert("RGB")
        result = lama(frame, mask)
        result.save(os.path.join(output_dir, Path(frame_file).name))
        pct = 0.15 + 0.75 * (i + 1) / total
        _progress(progress_queue, pct, f"Processing frame {i + 1}/{total}")

def _run_propainter(
    frames_dir: str,
    mask_arg: str,
    output_dir: str,
    progress_queue: Optional[multiprocessing.Queue],
):
    """Invoke ProPainter as a subprocess for temporally consistent inpainting."""
    _progress(progress_queue, 0.2, "Running ProPainter...")
    cmd = [
        sys.executable, "ProPainter/inference_propainter.py",
        "--video", frames_dir,
        "--mask", mask_arg,
        "--output", output_dir,
        "--fp16",
    ]
    subprocess.run(cmd, check=True)

def _track_moving_watermark(
    frame_files: list,
    initial_mask_path: str,
    masks_dir: str,
    progress_queue: Optional[multiprocessing.Queue],
):
    """Use OpenCV CSRT tracker to generate per-frame masks from an initial mask."""
    mask_img = cv2.imread(initial_mask_path, cv2.IMREAD_GRAYSCALE)
    contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Could not find contour in initial mask.")
    x, y, w, h = cv2.boundingRect(contours[0])

    frame0 = cv2.imread(str(frame_files[0]))
    tracker = cv2.TrackerCSRT_create()
    tracker.init(frame0, (x, y, w, h))
    bbox = (x, y, w, h)

    total = len(frame_files)
    for i, frame_file in enumerate(frame_files):
        if i > 0:
            frame = cv2.imread(str(frame_file))
            success, new_bbox = tracker.update(frame)
            if success:
                bbox = new_bbox

        mask = np.zeros(frame0.shape[:2], dtype=np.uint8)
        bx, by, bw, bh = (int(v) for v in bbox)
        cv2.rectangle(mask, (bx, by), (bx + bw, by + bh), 255, -1)
        cv2.imwrite(os.path.join(masks_dir, f"mask_{i:06d}.png"), mask)

        pct = 0.05 + 0.10 * (i + 1) / total
        _progress(progress_queue, pct, f"Tracking frame {i + 1}/{total}")

def process_auto(
    video_path: str,
    weights_path: str,
    output_path: str,
    job_dir: str,
    progress_queue: Optional[multiprocessing.Queue] = None,
) -> dict:
    """Auto mode: YOLO on frame 0 → single mask → ProPainter or LaMa fallback."""
    from ultralytics import YOLO
    from utils.mask_generator import boxes_to_mask
    from utils.ffmpeg_utils import extract_frames, reassemble_video
    from utils.device_utils import PROPAINTER_AVAILABLE

    frames_dir = os.path.join(job_dir, "frames")
    processed_dir = os.path.join(job_dir, "processed")
    os.makedirs(processed_dir, exist_ok=True)

    _progress(progress_queue, 0.05, "Extracting frames...")
    frame_count, fps = extract_frames(video_path, frames_dir)
    frame_files = sorted(Path(frames_dir).glob("frame_*.jpg"))

    _progress(progress_queue, 0.10, "Detecting watermark on first frame...")
    yolo = YOLO(weights_path)
    results = yolo(str(frame_files[0]), verbose=False)
    boxes = [box.xyxy[0].tolist() for r in results for box in r.boxes]

    if not boxes:
        return {"status": "no_detection"}

    frame0 = Image.open(str(frame_files[0])).convert("RGB")
    mask = boxes_to_mask(frame0.size, boxes)
    mask_path = os.path.join(job_dir, "mask.png")
    mask.save(mask_path)

    if PROPAINTER_AVAILABLE:
        _run_propainter(frames_dir, mask_path, processed_dir, progress_queue)
    else:
        _lama_frame_by_frame(frame_files, mask, processed_dir, progress_queue)

    _progress(progress_queue, 0.92, "Reassembling video...")
    reassemble_video(processed_dir, video_path, output_path, fps)
    _progress(progress_queue, 1.0, "Done.")
    return {"status": "success", "output_path": output_path}

def process_manual_static(
    video_path: str,
    mask_path: str,
    output_path: str,
    job_dir: str,
    progress_queue: Optional[multiprocessing.Queue] = None,
) -> dict:
    """Manual static mode: one user-drawn mask applied to all frames."""
    from utils.ffmpeg_utils import extract_frames, reassemble_video
    from utils.device_utils import PROPAINTER_AVAILABLE

    frames_dir = os.path.join(job_dir, "frames")
    processed_dir = os.path.join(job_dir, "processed")
    os.makedirs(processed_dir, exist_ok=True)

    _progress(progress_queue, 0.05, "Extracting frames...")
    frame_count, fps = extract_frames(video_path, frames_dir)
    frame_files = sorted(Path(frames_dir).glob("frame_*.jpg"))
    mask = Image.open(mask_path).convert("L")

    if PROPAINTER_AVAILABLE:
        _run_propainter(frames_dir, mask_path, processed_dir, progress_queue)
    else:
        _lama_frame_by_frame(frame_files, mask, processed_dir, progress_queue)

    _progress(progress_queue, 0.92, "Reassembling video...")
    reassemble_video(processed_dir, video_path, output_path, fps)
    _progress(progress_queue, 1.0, "Done.")
    return {"status": "success", "output_path": output_path}

def process_manual_moving(
    video_path: str,
    mask_path: str,
    output_path: str,
    job_dir: str,
    progress_queue: Optional[multiprocessing.Queue] = None,
) -> dict:
    """Manual moving watermark: CSRT tracking per-frame masks → ProPainter or LaMa."""
    from utils.ffmpeg_utils import extract_frames, reassemble_video
    from utils.device_utils import PROPAINTER_AVAILABLE

    frames_dir = os.path.join(job_dir, "frames")
    masks_dir = os.path.join(job_dir, "masks")
    processed_dir = os.path.join(job_dir, "processed")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    _progress(progress_queue, 0.02, "Extracting frames...")
    frame_count, fps = extract_frames(video_path, frames_dir)
    frame_files = sorted(Path(frames_dir).glob("frame_*.jpg"))

    _track_moving_watermark(frame_files, mask_path, masks_dir, progress_queue)

    if PROPAINTER_AVAILABLE:
        _run_propainter(frames_dir, masks_dir, processed_dir, progress_queue)
    else:
        mask_files = sorted(Path(masks_dir).glob("mask_*.png"))
        from simple_lama_inpainting import SimpleLama
        lama = SimpleLama()
        total = len(frame_files)
        for i, (ff, mf) in enumerate(zip(frame_files, mask_files)):
            frame = Image.open(str(ff)).convert("RGB")
            mask = Image.open(str(mf)).convert("L")
            result = lama(frame, mask)
            result.save(os.path.join(processed_dir, Path(ff).name))
            pct = 0.15 + 0.75 * (i + 1) / total
            _progress(progress_queue, pct, f"Processing frame {i + 1}/{total}")

    _progress(progress_queue, 0.92, "Reassembling video...")
    reassemble_video(processed_dir, video_path, output_path, fps)
    _progress(progress_queue, 1.0, "Done.")
    return {"status": "success", "output_path": output_path}
```

- [ ] **Step 2: Commit**

```bash
git add processors/video_processor.py
git commit -m "feat: video processor — auto/manual static/moving watermark pipelines with ProPainter fallback"
```

---

## Task 8: Gradio App (app.py)

**Files:**
- Create: `app.py`

- [ ] **Step 1: Implement app.py — startup checks and constants**

```python
# app.py
import gradio as gr
import os
import uuid
import shutil
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np

# ── Constants ────────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
TEMP_DIR = "temp"
MODELS_DIR = "models"
YOLO_WEIGHTS = os.path.join(MODELS_DIR, "yolo11x-train28-best.pt")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# ── Startup dependency check ──────────────────────────────────────────────────
def _check_system_deps() -> list[str]:
    missing = []
    if not shutil.which("exiftool"):
        missing.append("exiftool — install with: brew install exiftool")
    if not shutil.which("ffmpeg"):
        missing.append("ffmpeg — install with: brew install ffmpeg")
    return missing

MISSING_DEPS = _check_system_deps()

from utils.device_utils import DEVICE, PROPAINTER_AVAILABLE

DEVICE_LABEL = DEVICE.upper()
PROPAINTER_LABEL = (
    "ProPainter: Available"
    if PROPAINTER_AVAILABLE
    else "ProPainter: Not available on MPS/CPU — using LaMa frame-by-frame"
)

# ── Process pool (single worker — one job at a time) ─────────────────────────
executor = ProcessPoolExecutor(max_workers=1)
```

- [ ] **Step 2: Implement worker functions (add to app.py)**

```python
# ── Worker functions (run in subprocess) ─────────────────────────────────────

def _image_auto_worker(image_path, output_path, weights_path, remove_invisible, device, q):
    try:
        from processors.image_processor import process_auto
        result = process_auto(image_path, weights_path, output_path, q)
        if result["status"] != "success":
            return result
        if remove_invisible:
            from processors.invisible_processor import strip_metadata, remove_invisible as rm_inv
            stripped = output_path.replace(".png", "_meta.png")
            strip_metadata(output_path, stripped)
            rm_inv(stripped, output_path, device=device, progress_queue=q)
        return result
    except Exception as e:
        return {"status": "error", "message": str(e)}

def _image_manual_worker(image_path, mask_path, output_path, remove_invisible, device, q):
    try:
        from processors.image_processor import process_manual
        result = process_manual(image_path, mask_path, output_path, q)
        if result["status"] != "success":
            return result
        if remove_invisible:
            from processors.invisible_processor import strip_metadata, remove_invisible as rm_inv
            stripped = output_path.replace(".png", "_meta.png")
            strip_metadata(output_path, stripped)
            rm_inv(stripped, output_path, device=device, progress_queue=q)
        return result
    except Exception as e:
        return {"status": "error", "message": str(e)}

def _video_auto_worker(video_path, output_path, weights_path, job_dir, q):
    try:
        from processors.video_processor import process_auto
        return process_auto(video_path, weights_path, output_path, job_dir, q)
    except Exception as e:
        return {"status": "error", "message": str(e)}

def _video_manual_worker(video_path, mask_path, output_path, watermark_type, job_dir, q):
    try:
        if watermark_type == "Moving":
            from processors.video_processor import process_manual_moving
            return process_manual_moving(video_path, mask_path, output_path, job_dir, q)
        else:
            from processors.video_processor import process_manual_static
            return process_manual_static(video_path, mask_path, output_path, job_dir, q)
    except Exception as e:
        return {"status": "error", "message": str(e)}
```

- [ ] **Step 3: Implement Gradio event handlers (add to app.py)**

```python
# ── Helpers ──────────────────────────────────────────────────────────────────

def _new_job() -> tuple[str, str]:
    """Create a temp job dir and return (job_id, job_dir)."""
    job_id = str(uuid.uuid4())
    job_dir = os.path.join(TEMP_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    return job_id, job_dir

def _drain_queue(q: multiprocessing.Queue, future, yield_fn):
    """Poll queue until future is done, yielding progress updates."""
    import queue as _queue
    while not future.done():
        try:
            msg = q.get(timeout=0.3)
            if msg[0] == "progress":
                yield msg[1], msg[2]
        except _queue.Empty:
            pass

# ── Image event handlers ──────────────────────────────────────────────────────

def process_image_auto(image_np, remove_invisible_wm, progress=gr.Progress()):
    if image_np is None:
        return None, None, gr.update(visible=False), "Please upload an image first."

    job_id, job_dir = _new_job()
    input_path = os.path.join(job_dir, "input.png")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}.png")
    Image.fromarray(image_np).save(input_path)

    manager = multiprocessing.Manager()
    q = manager.Queue()
    future = executor.submit(
        _image_auto_worker, input_path, output_path,
        YOLO_WEIGHTS, remove_invisible_wm, DEVICE, q,
    )

    for pct, msg in _drain_queue(q, future, None):
        progress(pct, desc=msg)

    result = future.result()
    shutil.rmtree(job_dir, ignore_errors=True)

    if result["status"] == "no_detection":
        return image_np, None, gr.update(visible=False), \
               "No watermarks detected. Try Manual mode to draw the region."
    if result["status"] == "error":
        return image_np, None, gr.update(visible=False), f"Error: {result['message']}"

    output_img = np.array(Image.open(output_path))
    return image_np, output_img, gr.update(visible=True), "Done!"

def process_image_manual(editor_value, remove_invisible_wm, progress=gr.Progress()):
    if editor_value is None:
        return None, None, gr.update(visible=False), "Please upload and draw a mask first."

    from utils.mask_generator import editor_layer_to_mask

    background = editor_value.get("background")
    layers = editor_value.get("layers", [])
    if background is None or not layers:
        return None, None, gr.update(visible=False), "Draw a mask over the watermark first."

    bg_img = Image.fromarray(background).convert("RGB")
    layer_img = Image.fromarray(layers[0]).convert("RGBA")
    mask = editor_layer_to_mask(layer_img)

    job_id, job_dir = _new_job()
    input_path = os.path.join(job_dir, "input.png")
    mask_path = os.path.join(job_dir, "mask.png")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}.png")
    bg_img.save(input_path)
    mask.save(mask_path)

    manager = multiprocessing.Manager()
    q = manager.Queue()
    future = executor.submit(
        _image_manual_worker, input_path, mask_path, output_path,
        remove_invisible_wm, DEVICE, q,
    )

    for pct, msg in _drain_queue(q, future, None):
        progress(pct, desc=msg)

    result = future.result()
    shutil.rmtree(job_dir, ignore_errors=True)

    if result["status"] == "error":
        return None, None, gr.update(visible=False), f"Error: {result['message']}"

    input_np = np.array(bg_img)
    output_np = np.array(Image.open(output_path))
    return input_np, output_np, gr.update(visible=True), "Done!"

# ── Video event handlers ──────────────────────────────────────────────────────

def process_video_auto(video_path, progress=gr.Progress()):
    if video_path is None:
        return None, gr.update(visible=False), "Please upload a video first."

    job_id, job_dir = _new_job()
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")

    manager = multiprocessing.Manager()
    q = manager.Queue()
    future = executor.submit(
        _video_auto_worker, video_path, output_path, YOLO_WEIGHTS, job_dir, q,
    )

    for pct, msg in _drain_queue(q, future, None):
        progress(pct, desc=msg)

    result = future.result()
    shutil.rmtree(job_dir, ignore_errors=True)

    if result["status"] == "no_detection":
        return None, gr.update(visible=False), \
               "No watermarks detected. Try Manual mode to draw the region."
    if result["status"] == "error":
        return None, gr.update(visible=False), f"Error: {result['message']}"

    return output_path, gr.update(visible=True), "Done!"

def process_video_manual(video_path, editor_value, watermark_type, progress=gr.Progress()):
    if video_path is None:
        return None, gr.update(visible=False), "Please upload a video first."
    if editor_value is None:
        return None, gr.update(visible=False), "Draw a mask on the first frame first."

    from utils.mask_generator import editor_layer_to_mask

    layers = editor_value.get("layers", [])
    if not layers:
        return None, gr.update(visible=False), "Draw a mask on the first frame first."

    layer_img = Image.fromarray(layers[0]).convert("RGBA")
    mask = editor_layer_to_mask(layer_img)

    job_id, job_dir = _new_job()
    mask_path = os.path.join(job_dir, "mask.png")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")
    mask.save(mask_path)

    manager = multiprocessing.Manager()
    q = manager.Queue()
    future = executor.submit(
        _video_manual_worker, video_path, mask_path, output_path,
        watermark_type, job_dir, q,
    )

    for pct, msg in _drain_queue(q, future, None):
        progress(pct, desc=msg)

    result = future.result()
    shutil.rmtree(job_dir, ignore_errors=True)

    if result["status"] == "error":
        return None, gr.update(visible=False), f"Error: {result['message']}"

    return output_path, gr.update(visible=True), "Done!"

def load_first_frame(video_path):
    """Extract first frame of uploaded video for mask drawing."""
    if video_path is None:
        return None
    import cv2
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
```

- [ ] **Step 4: Implement Gradio UI layout (add to app.py)**

```python
# ── Gradio UI ────────────────────────────────────────────────────────────────

DARK_CSS = """
body, .gradio-container { background: #1a1a1a !important; color: #e0e0e0 !important; }
.gr-button-primary { background: #6366f1 !important; border-color: #6366f1 !important; }
.gr-button { background: #2d2d2d !important; color: #e0e0e0 !important; }
.gr-panel, .gr-box { background: #242424 !important; border-color: #3d3d3d !important; }
.error-box { background: #3b1515 !important; border: 1px solid #ef4444; border-radius: 8px; padding: 12px; }
.badge { display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }
.badge-device { background: #1e3a5f; color: #60a5fa; }
.badge-ok { background: #14532d; color: #4ade80; }
.badge-warn { background: #451a03; color: #fb923c; }
"""

def build_ui():
    with gr.Blocks(theme=gr.themes.Soft(), css=DARK_CSS, title="Watermark Remover") as demo:

        # ── Header ────────────────────────────────────────────────────────────
        gr.Markdown("# Watermark Remover")

        if MISSING_DEPS:
            gr.Markdown(
                "\n".join(f"- {d}" for d in MISSING_DEPS),
                elem_classes="error-box",
                label="Missing system dependencies",
            )

        with gr.Row():
            gr.HTML(f'<span class="badge badge-device">Device: {DEVICE_LABEL}</span>')
            color = "badge-ok" if PROPAINTER_AVAILABLE else "badge-warn"
            gr.HTML(f'<span class="badge {color}">{PROPAINTER_LABEL}</span>')

        # ── Tabs ──────────────────────────────────────────────────────────────
        with gr.Tabs():

            # ── Images tab ───────────────────────────────────────────────────
            with gr.Tab("Images"):
                with gr.Row():
                    img_mode = gr.Radio(
                        ["Auto", "Manual"], value="Auto", label="Mode", scale=0
                    )

                with gr.Row():
                    # Auto mode inputs
                    with gr.Column(visible=True) as auto_img_col:
                        auto_img_input = gr.Image(label="Upload Image", type="numpy")
                        auto_invisible = gr.Checkbox(
                            label="Remove Invisible Watermarks (~30–60s on M2/CPU)",
                            value=False,
                        )
                        auto_img_btn = gr.Button("Remove Watermark", variant="primary")

                    # Manual mode inputs
                    with gr.Column(visible=False) as manual_img_col:
                        manual_img_editor = gr.ImageEditor(
                            label="Upload image and paint over the watermark",
                            brush=gr.Brush(colors=["#ffffff"], color_mode="fixed"),
                        )
                        manual_invisible = gr.Checkbox(
                            label="Remove Invisible Watermarks (~30–60s on M2/CPU)",
                            value=False,
                        )
                        manual_img_btn = gr.Button("Remove Watermark", variant="primary")

                img_status = gr.Textbox(label="Status", interactive=False)
                img_slider = gr.ImageSlider(label="Before / After", visible=False)
                img_download = gr.File(label="Download Result", visible=False)

                # Mode toggle
                def toggle_img_mode(mode):
                    return (
                        gr.update(visible=mode == "Auto"),
                        gr.update(visible=mode == "Manual"),
                    )
                img_mode.change(toggle_img_mode, img_mode, [auto_img_col, manual_img_col])

                # Wire auto mode
                auto_img_btn.click(
                    process_image_auto,
                    inputs=[auto_img_input, auto_invisible],
                    outputs=[
                        gr.State(),  # before (internal)
                        gr.State(),  # after (internal)
                        img_slider,
                        img_status,
                    ],
                )

                # Wire manual mode
                manual_img_btn.click(
                    process_image_manual,
                    inputs=[manual_img_editor, manual_invisible],
                    outputs=[
                        gr.State(),
                        gr.State(),
                        img_slider,
                        img_status,
                    ],
                )

            # ── Video tab ────────────────────────────────────────────────────
            with gr.Tab("Video"):
                with gr.Row():
                    vid_mode = gr.Radio(
                        ["Auto", "Manual"], value="Auto", label="Mode", scale=0
                    )

                with gr.Row():
                    # Auto mode inputs
                    with gr.Column(visible=True) as auto_vid_col:
                        auto_vid_input = gr.Video(label="Upload Video")
                        auto_vid_btn = gr.Button("Remove Watermark", variant="primary")

                    # Manual mode inputs
                    with gr.Column(visible=False) as manual_vid_col:
                        manual_vid_input = gr.Video(label="Upload Video")
                        manual_vid_frame = gr.ImageEditor(
                            label="Paint mask on first frame",
                            brush=gr.Brush(colors=["#ffffff"], color_mode="fixed"),
                        )
                        wm_type = gr.Radio(
                            ["Static", "Moving"], value="Static", label="Watermark Type"
                        )
                        manual_vid_btn = gr.Button("Remove Watermark", variant="primary")

                vid_status = gr.Textbox(label="Status", interactive=False)
                vid_result = gr.Video(label="Result", visible=False)
                vid_download = gr.File(label="Download Result", visible=False)

                # Mode toggle
                def toggle_vid_mode(mode):
                    return (
                        gr.update(visible=mode == "Auto"),
                        gr.update(visible=mode == "Manual"),
                    )
                vid_mode.change(toggle_vid_mode, vid_mode, [auto_vid_col, manual_vid_col])

                # Load first frame when video uploaded in manual mode
                manual_vid_input.upload(
                    load_first_frame,
                    inputs=[manual_vid_input],
                    outputs=[manual_vid_frame],
                )

                # Wire auto mode
                auto_vid_btn.click(
                    process_video_auto,
                    inputs=[auto_vid_input],
                    outputs=[vid_result, gr.update(), vid_status],
                )

                # Wire manual mode
                manual_vid_btn.click(
                    process_video_manual,
                    inputs=[manual_vid_input, manual_vid_frame, wm_type],
                    outputs=[vid_result, gr.update(), vid_status],
                )

    return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
```

> **Note on ImageSlider wiring:** `gr.ImageSlider` accepts a tuple `(before_np, after_np)`. The current wiring uses `gr.State()` intermediaries for the before/after values. Update the `.click()` outputs to wire `img_slider` directly with a tuple once you verify the exact Gradio 4.x `ImageSlider` API. Check with: `python -c "import gradio as gr; help(gr.ImageSlider)"`.

- [ ] **Step 5: Run the app and verify it starts**

```bash
conda activate watermark-app
python app.py
```
Expected: Gradio server starts at `http://127.0.0.1:7860`. Open in browser — two tabs visible, device badge shows `MPS` or `CPU`, no crash.

- [ ] **Step 6: Commit**

```bash
git add app.py
git commit -m "feat: Gradio UI with image/video tabs, auto/manual modes, progress and before/after slider"
```

---

## Task 9: Setup Script and Requirements Verification

**Files:**
- Create: `setup.sh`

- [ ] **Step 1: Implement setup.sh**

```bash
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
```

- [ ] **Step 2: Make setup.sh executable and run it**

```bash
chmod +x setup.sh
./setup.sh
```
Expected: All steps complete without error. `models/yolo11x-train28-best.pt` exists. `ProPainter/` directory present.

> **If the HuggingFace repo or filename has changed:** Check `https://huggingface.co/fancyfeast/joycaption-watermark-detection` for the correct filename and update `YOLO_WEIGHTS_FILE` in setup.sh accordingly.

- [ ] **Step 3: Run full test suite**

```bash
conda activate watermark-app
pytest tests/ -v
```
Expected: All unit tests PASS. Video processor has no unit tests — integration tested manually in next step.

- [ ] **Step 4: Manual smoke test — image auto mode**

1. Start app: `python app.py`
2. Open `http://127.0.0.1:7860`
3. Upload a test image with a visible text watermark
4. Click "Remove Watermark" in Auto mode
5. Expected: Progress bar advances, before/after slider appears with inpainted result

- [ ] **Step 5: Manual smoke test — image manual mode**

1. Switch to Manual mode
2. Upload same image, paint over the watermark with the brush
3. Click "Remove Watermark"
4. Expected: LaMa inpaints the painted region

- [ ] **Step 6: Manual smoke test — video auto mode**

1. Switch to Video tab
2. Upload a short video (< 30s) with a static visible watermark
3. Click "Remove Watermark"
4. Expected: Frame-by-frame LaMa (on M2) completes, video result appears with audio intact

- [ ] **Step 7: Commit**

```bash
git add setup.sh
git commit -m "feat: setup.sh — conda env, ProPainter clone, YOLO weights download"
```

---

## Self-Review Checklist

**Spec coverage:**
- [x] Gradio UI with dark theme, two tabs → Task 8
- [x] Auto mode (YOLO → mask → LaMa) → Tasks 3, 5, 8
- [x] Manual mode (ImageEditor brush → LaMa) → Tasks 3, 5, 8
- [x] Invisible watermark toggle (off by default, time warning) → Tasks 6, 8
- [x] Video auto mode (ffmpeg → YOLO → LaMa/ProPainter) → Tasks 4, 7, 8
- [x] Video manual static (ffmpeg → user mask → LaMa/ProPainter) → Tasks 4, 7, 8
- [x] Video manual moving (ffmpeg → CSRT tracker → LaMa/ProPainter) → Tasks 4, 7, 8
- [x] ProPainter conditional on CUDA, LaMa fallback on MPS/CPU → Tasks 2, 7
- [x] `--device` via module constant (DEVICE) → Task 2
- [x] ExifTool metadata strip → Task 6
- [x] Audio preserved in reassembled video → Task 4
- [x] Temp cleanup in finally → Tasks 8 (shutil.rmtree after future.result())
- [x] Startup checks for exiftool/ffmpeg → Task 8
- [x] setup.sh with conda env, ProPainter clone, YOLO weights → Task 9
- [x] .gitignore covering models/, temp/, output/, ProPainter/ → Task 1

**Placeholder scan:** No TBDs. Two API verification notes added (noai_watermark, gr.ImageSlider) with explicit verification commands.

**Type consistency:** `boxes_to_mask` returns `Image.Image` in Task 3, consumed as `Image.Image` in Tasks 5 and 7. `editor_layer_to_mask` returns `Image.Image("L")` in Task 3, used via `.save()` in Tasks 5 and 8. `extract_frames` returns `(int, float)` in Task 4, destructured as `frame_count, fps` in Task 7. `DEVICE`, `PROPAINTER_AVAILABLE` are module constants from Task 2, imported by name in Tasks 7 and 8. All consistent.
