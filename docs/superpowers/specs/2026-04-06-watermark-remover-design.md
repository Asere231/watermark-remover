# Watermark Remover — Design Spec
**Date:** 2026-04-06  
**Status:** Approved

---

## Overview

A local Python web app for removing visible and invisible AI watermarks from images and videos. Runs at `localhost:7860` with no cloud dependencies. Primary target: macOS M2 (Apple Silicon).

---

## Key Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| GPU handling | `--device` flag, MPS→CPU fallback, ProPainter conditional | M2 MPS lacks ops ProPainter needs; degrade gracefully |
| Invisible WM removal | Optional toggle (off by default, ~30–60s warning) | Diffusion regeneration is slow; shouldn't surprise users |
| App architecture | Gradio + `ProcessPoolExecutor` subprocess workers | Non-blocking UI, clean GPU memory isolation, single startup |

---

## Architecture

### Process Model

`app.py` owns a `ProcessPoolExecutor(max_workers=1)`. Each processing job is submitted as a future. Progress flows back to the UI via a `multiprocessing.Queue`. One job runs at a time. On failure, the exception is caught and shown to the user in a red error box — no raw tracebacks.

### Device Detection (`utils/device_utils.py`)

At startup, detect in order: `cuda` → `mps` → `cpu`. Set module-level `DEVICE` constant. Check if ProPainter's deformable conv ops work on the detected device; if not, set `PROPAINTER_AVAILABLE = False` and surface a warning in the UI sidebar.

### File Structure

```
watermark-remover/
├── app.py                        # Gradio UI + ProcessPoolExecutor job dispatch
├── processors/
│   ├── image_processor.py        # YOLO detect → mask → LaMa inpaint
│   ├── video_processor.py        # ffmpeg extract → LaMa/ProPainter → reassemble
│   └── invisible_processor.py   # ExifTool strip + optional noai-watermark diffusion
├── utils/
│   ├── mask_generator.py         # YOLO bbox → binary mask (PIL/numpy)
│   ├── ffmpeg_utils.py           # frame extract, reassemble with audio
│   └── device_utils.py           # device detection, ProPainter availability check
├── models/                       # auto-downloaded weights (gitignored)
├── temp/                         # per-job temp dirs, cleaned after each run
├── output/                       # final processed files
├── ProPainter/                   # cloned by setup.sh (gitignored)
├── requirements.txt
└── setup.sh
```

---

## UI Layout

Framework: Gradio with dark theme (`gr.themes.Soft()` with dark overrides).

### Sidebar (persistent, both tabs)
- Device badge: `MPS` / `CUDA` / `CPU`
- ProPainter status: `Available` or `Not available on MPS — using LaMa frame-by-frame`
- Error display area (red box, only shown on failure)

### Tab 1 — Images

**Auto mode:**
- Upload image
- `[Remove Invisible Watermarks ☐ (~30–60s on M2)]` toggle (off by default)
- Process button
- Progress bar (shown during processing)
- `gr.ImageSlider` before/after (hidden until result ready)
- Download button

**Manual mode:**
- Upload image
- `gr.ImageEditor` with brush tool for mask drawing
- Same invisible toggle
- Process button → same progress/result UI

### Tab 2 — Video

**Auto mode (static watermark assumed):**
- Upload video
- Process button
- Progress bar with frame count: `"Processing frame 47/120"`
- `gr.Video` result preview (hidden until done)
- Download button

**Manual mode:**
- Upload video
- `gr.ImageEditor` on extracted first frame for mask drawing
- Watermark type selector: `Static | Moving`
- Process button → same progress/result UI

---

## Processing Pipelines

### Image — Auto Mode
1. YOLO11x inference → bounding boxes
2. `mask_generator.py`: boxes dilated by 15px → binary PIL mask
3. `SimpleLama()(image, mask)` → inpainted result
4. If invisible toggle: ExifTool strip → `noai-watermark` diffusion pass
5. Save to `output/`, return path

### Image — Manual Mode
1. `gr.ImageEditor` composite → extract alpha channel as mask
2. LaMa inpaint → optional invisible removal (same as auto)

### Video — Auto Mode (static watermark)
1. `ffmpeg_utils.extract_frames()` → JPEG frames in `temp/<job_id>/frames/`
2. YOLO on frame 0 → single mask applied to all frames
3. If `PROPAINTER_AVAILABLE`: call `ProPainter/inference_propainter.py` as subprocess with `--fp16` and device flag
4. If not: LaMa frame-by-frame with per-frame progress reporting
5. `ffmpeg_utils.reassemble()` → mux with original audio stream

### Video — Manual Mode (moving watermark)
1. Extract frames
2. User-drawn mask on frame 0 → CSRT tracker initialized
3. OpenCV tracks mask across all frames → per-frame mask directory
4. ProPainter with mask dir (or LaMa fallback)
5. Reassemble with audio

### Invisible Watermark Removal (post-visible, when toggled)
1. `subprocess.run(["exiftool", "-all=", "-o", out, inp])` — strips C2PA, EXIF, XMP, IPTC
2. `noai-watermark` Python API call with MPS/CPU device

---

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Missing `exiftool` / `ffmpeg` | Startup check, clear message: *"exiftool not found — run: brew install exiftool"* |
| YOLO finds no watermarks (auto mode) | *"No watermarks detected. Try Manual mode."* — no crash |
| ProPainter subprocess fails mid-job | Fall back to LaMa frame-by-frame, note it in UI |
| Any worker exception | Caught, shown in red error box, temp files cleaned |
| Temp cleanup | `finally` block deletes `temp/<job_id>/` regardless of success/failure |

---

## Setup (`setup.sh`)

1. `conda create -n watermark-app python=3.10`
2. `pip install -r requirements.txt`
3. Check for `exiftool` and `ffmpeg`; install via `brew` if missing
4. `git clone https://github.com/sczhou/ProPainter.git` + install its requirements
5. Download YOLO weights (`yolo11x-train28-best.pt`) from HuggingFace via `huggingface_hub`
6. Create `models/`, `temp/`, `output/` dirs

---

## Requirements

```
gradio>=4.0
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
```

---

## Out of Scope

- Multi-user / concurrent job support (single `max_workers=1`)
- Authentication or access control
- Cloud deployment
- Stable Diffusion model download for diffusion-quality inpainting (LaMa only for now)
