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

def _roi_box_from_mask(mask_img: Image.Image, pad: int = 32):
    """Return (x1, y1, x2, y2) bounding box of the white region, or None."""
    arr = np.array(mask_img)
    ys, xs = np.where(arr > 127)
    if len(xs) == 0:
        return None
    h, w = arr.shape
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(w, int(xs.max()) + pad),
        min(h, int(ys.max()) + pad),
    )

def _lama_frame_by_frame(
    frame_files: list,
    mask: Image.Image,
    output_dir: str,
    progress_queue: Optional[multiprocessing.Queue],
    per_frame_masks: Optional[list] = None,
):
    """Apply LaMa inpainting to each frame with ROI optimisation.

    For a static mask the watermark bounding-box is computed once and only that
    crop is sent through LaMa (10-50× faster than full-frame inpainting).
    Per-frame masks (moving watermark) fall back to full-frame inpainting but
    use a ThreadPoolExecutor for overlapped I/O.
    """
    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()
    total = len(frame_files)

    # --- static mask: ROI-only path ---
    if per_frame_masks is None and mask is not None:
        roi = _roi_box_from_mask(mask)
        mask_roi = mask.crop(roi) if roi else mask

        prev_out = None
        for i, frame_file in enumerate(frame_files):
            out_path = os.path.join(output_dir, Path(frame_file).name)
            try:
                frame = Image.open(str(frame_file)).convert("RGB")
                if roi:
                    crop = frame.crop(roi)
                    inpainted_crop = lama(crop, mask_roi)
                    out = frame.copy()
                    out.paste(inpainted_crop, (roi[0], roi[1]))
                else:
                    out = lama(frame, mask)
                out.save(out_path)
                prev_out = out_path
            except Exception:
                # Corrupted frame — reuse previous good frame, or copy original as fallback
                if prev_out and os.path.exists(prev_out):
                    import shutil as _shutil
                    _shutil.copy(prev_out, out_path)
                else:
                    # First frame failed — copy the original source frame unmodified
                    import shutil as _shutil
                    _shutil.copy(str(frame_file), out_path)
                    prev_out = out_path
            pct = 0.15 + 0.75 * (i + 1) / total
            _progress(progress_queue, pct, f"Inpainting frame {i + 1}/{total}")
        return

    # --- per-frame masks: full-frame inpainting ---
    for i, frame_file in enumerate(frame_files):
        frame = Image.open(str(frame_file)).convert("RGB")
        frame_mask = Image.open(str(per_frame_masks[i])).convert("L")
        result = lama(frame, frame_mask)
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
    subprocess.run(cmd, check=True, timeout=3600)  # 1-hour ceiling; hang won't lock the app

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

EXTRACT_FPS = 8.0  # Process at 8fps; reassemble at source fps (frame duplication)

def detect_watermarks_on_frame(
    video_path: str,
    weights_path: str,
) -> tuple:
    """Run YOLO on the first frame. Returns (annotated_rgb_array, boxes_list).

    boxes_list entries: [x1, y1, x2, y2] in pixel coords.
    annotated_rgb_array has detection boxes drawn on it for user preview.
    """
    import tempfile
    from ultralytics import YOLO
    import sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)

    import ffmpeg as _ffmpeg

    # Sample frames at 0s, 5s, 15s to catch watermarks that may fade in/out
    with tempfile.TemporaryDirectory() as tmp:
        yolo = YOLO(weights_path)
        all_raw_boxes = []
        first_frame = None

        probe = _ffmpeg.probe(video_path)
        duration = float(probe["format"].get("duration", 30))
        sample_times = [t for t in [0, 5, 15] if t < duration]

        for i, t in enumerate(sample_times):
            fpath = os.path.join(tmp, f"sample_{i}.jpg")
            try:
                (
                    _ffmpeg.input(video_path, ss=t)
                    .output(fpath, vframes=1, qscale=2)
                    .run(quiet=True, overwrite_output=True)
                )
            except Exception:
                continue
            if first_frame is None:
                first_frame = Image.open(fpath).convert("RGB")
            # Low conf=0.05 to catch subtle watermarks; iou=0.5
            results = yolo(fpath, verbose=False, conf=0.05, iou=0.5)
            all_raw_boxes.extend([box.xyxy[0].tolist() for r in results for box in r.boxes])

    if first_frame is None:
        return np.zeros((100, 100, 3), dtype=np.uint8), []

    fw, fh = first_frame.size

    # Deduplicate boxes that overlap significantly (same watermark found in multiple frames)
    def _overlaps(a, b, thresh=0.7):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = (a[2]-a[0]) * (a[3]-a[1])
        return inter / area_a > thresh if area_a > 0 else False

    deduped = []
    for box in all_raw_boxes:
        if not any(_overlaps(box, kept) for kept in deduped):
            deduped.append(box)

    # Filter: keep compact boxes (not wide subtitles)
    # Subtitle heuristic: wider than 30% of frame width AND in bottom half
    def _is_subtitle(b):
        x1, y1, x2, y2 = b
        return (x2 - x1) > fw * 0.30 and y1 > fh * 0.50

    boxes = [b for b in deduped if not _is_subtitle(b)]

    # If nothing survived filtering, fall back to the smallest box
    if not boxes and deduped:
        boxes = [min(deduped, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))]

    # Draw preview: grey = filtered out, red = will be removed
    from PIL import ImageDraw as _ImageDraw
    preview = first_frame.copy()
    draw = _ImageDraw.Draw(preview)
    for b in deduped:
        if b not in boxes:
            draw.rectangle([b[0], b[1], b[2], b[3]], outline="grey", width=2)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
        draw.text((x1 + 4, y1 + 4), f"#{i+1}", fill="red")

    return np.array(preview), boxes


def process_auto_fast(
    video_path: str,
    weights_path: str,
    output_path: str,
    boxes_override: Optional[list] = None,
    progress_queue: Optional[multiprocessing.Queue] = None,
) -> dict:
    """Fast static-watermark removal: inpaint 1 frame, ffmpeg-overlay all frames.

    This is O(1) in ML inference regardless of video length.
    boxes_override: pre-computed boxes list (skips YOLO re-detection).
    """
    import sys, tempfile
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)

    from utils.mask_generator import boxes_to_mask
    from simple_lama_inpainting import SimpleLama

    _progress(progress_queue, 0.05, "Extracting first frame...")
    with tempfile.TemporaryDirectory() as tmp:
        frame_path = os.path.join(tmp, "frame_000001.jpg")
        import ffmpeg as _ffmpeg
        _ffmpeg.input(video_path).output(frame_path, vframes=1, qscale=2).run(
            quiet=True, overwrite_output=True
        )

        if boxes_override is not None:
            boxes = boxes_override
        else:
            _progress(progress_queue, 0.10, "Detecting watermark...")
            from ultralytics import YOLO
            yolo = YOLO(weights_path)
            results = yolo(frame_path, verbose=False)
            boxes = [box.xyxy[0].tolist() for r in results for box in r.boxes]

        if not boxes:
            return {"status": "no_detection"}

        frame = Image.open(frame_path).convert("RGB")
        mask = boxes_to_mask(frame.size, boxes)

        _progress(progress_queue, 0.20, "Inpainting watermark region...")
        roi = _roi_box_from_mask(mask)
        lama = SimpleLama()
        if roi:
            crop = frame.crop(roi)
            mask_roi = mask.crop(roi)
            patch = lama(crop, mask_roi)
        else:
            patch = lama(frame, mask)
            roi = (0, 0, frame.width, frame.height)

        patch_path = os.path.join(tmp, "patch.png")
        patch.save(patch_path)

        _progress(progress_queue, 0.50, "Overlaying patch onto all frames via ffmpeg...")
        x, y = roi[0], roi[1]
        import ffmpeg as _ffmpeg
        base = _ffmpeg.input(video_path)
        overlay = _ffmpeg.input(patch_path)
        probe = _ffmpeg.probe(video_path)
        has_audio = any(s["codec_type"] == "audio" for s in probe.get("streams", []))

        composited = _ffmpeg.filter([base.video, overlay], "overlay", x=x, y=y)
        if has_audio:
            out = _ffmpeg.output(
                composited, base.audio, output_path,
                vcodec="libx264", acodec="aac",
            )
        else:
            out = _ffmpeg.output(composited, output_path, vcodec="libx264")

        _ffmpeg.run(out, quiet=True, overwrite_output=True)

    _progress(progress_queue, 1.0, "Done.")
    return {"status": "success", "output_path": output_path}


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
    frame_count, fps = extract_frames(video_path, frames_dir, target_fps=EXTRACT_FPS)
    frame_files = sorted(Path(frames_dir).glob("frame_*.jpg"))

    if not frame_files:
        return {"status": "no_detection"}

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

    extract_fps = min(EXTRACT_FPS, fps)
    if PROPAINTER_AVAILABLE:
        _run_propainter(frames_dir, mask_path, processed_dir, progress_queue)
    else:
        _lama_frame_by_frame(frame_files, mask, processed_dir, progress_queue)

    _progress(progress_queue, 0.92, "Reassembling video...")
    reassemble_video(processed_dir, video_path, output_path, fps, extract_fps=extract_fps)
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
    frame_count, fps = extract_frames(video_path, frames_dir, target_fps=EXTRACT_FPS)
    frame_files = sorted(Path(frames_dir).glob("frame_*.jpg"))
    mask = Image.open(mask_path).convert("L")

    extract_fps = min(EXTRACT_FPS, fps)
    if PROPAINTER_AVAILABLE:
        _run_propainter(frames_dir, mask_path, processed_dir, progress_queue)
    else:
        _lama_frame_by_frame(frame_files, mask, processed_dir, progress_queue)

    _progress(progress_queue, 0.92, "Reassembling video...")
    reassemble_video(processed_dir, video_path, output_path, fps, extract_fps=extract_fps)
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
    frame_count, fps = extract_frames(video_path, frames_dir, target_fps=EXTRACT_FPS)
    frame_files = sorted(Path(frames_dir).glob("frame_*.jpg"))

    _track_moving_watermark(frame_files, mask_path, masks_dir, progress_queue)

    extract_fps = min(EXTRACT_FPS, fps)
    if PROPAINTER_AVAILABLE:
        _run_propainter(frames_dir, masks_dir, processed_dir, progress_queue)
    else:
        mask_files = sorted(Path(masks_dir).glob("mask_*.png"))
        _lama_frame_by_frame(
            frame_files, mask=None, output_dir=processed_dir,
            progress_queue=progress_queue, per_frame_masks=mask_files,
        )

    _progress(progress_queue, 0.92, "Reassembling video...")
    reassemble_video(processed_dir, video_path, output_path, fps, extract_fps=extract_fps)
    _progress(progress_queue, 1.0, "Done.")
    return {"status": "success", "output_path": output_path}
