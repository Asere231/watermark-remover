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
    per_frame_masks: Optional[list] = None,
):
    """Apply LaMa inpainting to each frame.

    If per_frame_masks is provided (list of Path-like), each frame uses its own mask.
    Otherwise the same mask Image is applied to all frames.
    """
    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()
    total = len(frame_files)
    for i, frame_file in enumerate(frame_files):
        frame = Image.open(str(frame_file)).convert("RGB")
        frame_mask = Image.open(str(per_frame_masks[i])).convert("L") if per_frame_masks else mask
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
        _lama_frame_by_frame(
            frame_files, mask=None, output_dir=processed_dir,
            progress_queue=progress_queue, per_frame_masks=mask_files,
        )

    _progress(progress_queue, 0.92, "Reassembling video...")
    reassemble_video(processed_dir, video_path, output_path, fps)
    _progress(progress_queue, 1.0, "Done.")
    return {"status": "success", "output_path": output_path}
