# app.py
import gradio as gr
import os
import uuid
import shutil
import multiprocessing
import queue as _queue
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
TEMP_DIR = "temp"
MODELS_DIR = "models"
YOLO_WEIGHTS = os.path.join(MODELS_DIR, "yolo11x-train28-best.pt")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# ── Startup dependency check ───────────────────────────────────────────────────
def _check_system_deps() -> list:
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

# ── Process pool (single worker — one job at a time) ──────────────────────────
executor = ProcessPoolExecutor(max_workers=1)

# ── Worker functions (run in subprocess) ──────────────────────────────────────

def _worker_init():
    """Ensure the project root is on sys.path in spawned subprocesses."""
    import sys, os as _os
    _root = _os.path.dirname(_os.path.abspath(__file__))
    if _root not in sys.path:
        sys.path.insert(0, _root)

def _image_auto_worker(image_path, output_path, weights_path, remove_invisible_flag, device, q):
    _worker_init()
    try:
        from processors.image_processor import process_auto
        result = process_auto(image_path, weights_path, output_path, q)
        if result["status"] != "success":
            return result
        if remove_invisible_flag:
            from processors.invisible_processor import strip_metadata, remove_invisible
            from pathlib import Path as _Path
            _p = _Path(output_path)
            stripped = str(_p.with_name(_p.stem + "_meta" + _p.suffix))
            strip_metadata(output_path, stripped)
            remove_invisible(stripped, output_path, device=device, progress_queue=q)
        return result
    except Exception as e:
        return {"status": "error", "message": str(e)}

def _image_manual_worker(image_path, mask_path, output_path, remove_invisible_flag, device, q):
    _worker_init()
    try:
        from processors.image_processor import process_manual
        result = process_manual(image_path, mask_path, output_path, q)
        if result["status"] != "success":
            return result
        if remove_invisible_flag:
            from processors.invisible_processor import strip_metadata, remove_invisible
            from pathlib import Path as _Path
            _p = _Path(output_path)
            stripped = str(_p.with_name(_p.stem + "_meta" + _p.suffix))
            strip_metadata(output_path, stripped)
            remove_invisible(stripped, output_path, device=device, progress_queue=q)
        return result
    except Exception as e:
        return {"status": "error", "message": str(e)}

def _video_auto_worker(video_path, output_path, weights_path, boxes, q):
    _worker_init()
    try:
        from processors.video_processor import process_auto_fast
        return process_auto_fast(video_path, weights_path, output_path,
                                 boxes_override=boxes, progress_queue=q)
    except Exception as e:
        return {"status": "error", "message": str(e)}

def _video_manual_worker(video_path, mask_path, output_path, watermark_type, job_dir, q):
    _worker_init()
    try:
        if watermark_type == "Moving":
            from processors.video_processor import process_manual_moving
            return process_manual_moving(video_path, mask_path, output_path, job_dir, q)
        else:
            from processors.video_processor import process_manual_static
            return process_manual_static(video_path, mask_path, output_path, job_dir, q)
    except Exception as e:
        return {"status": "error", "message": str(e)}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _new_job():
    job_id = str(uuid.uuid4())
    job_dir = os.path.join(TEMP_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    return job_id, job_dir

def _drain_queue(q, future):
    """Yield (pct, msg) progress tuples until the future completes."""
    while not future.done():
        try:
            msg = q.get(timeout=0.3)
            if msg[0] == "progress":
                yield msg[1], msg[2]
        except _queue.Empty:
            pass

# ── Image event handlers ───────────────────────────────────────────────────────

def process_image_auto(image_np, remove_invisible_wm, progress=gr.Progress()):
    if image_np is None:
        return None, None, gr.update(visible=False), "Please upload an image first.", None

    job_id, job_dir = _new_job()
    input_path = os.path.join(job_dir, "input.png")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}.png")
    Image.fromarray(image_np).save(input_path)

    manager = multiprocessing.Manager()
    try:
        q = manager.Queue()
        future = executor.submit(
            _image_auto_worker, input_path, output_path,
            YOLO_WEIGHTS, remove_invisible_wm, DEVICE, q,
        )

        for pct, msg in _drain_queue(q, future):
            progress(pct, desc=msg)

        # Flush any remaining messages queued before future.done() was detected
        while True:
            try:
                msg = q.get_nowait()
                if msg[0] == "progress":
                    progress(msg[1], desc=msg[2])
            except _queue.Empty:
                break

        result = future.result()
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        manager.shutdown()

    if result["status"] == "no_detection":
        return image_np, None, gr.update(visible=False), \
               "No watermarks detected. Try Manual mode to draw the region.", None
    if result["status"] == "error":
        return image_np, None, gr.update(visible=False), f"Error: {result['message']}", None

    output_img = np.array(Image.open(output_path))
    return image_np, output_img, gr.update(visible=True), "Done!", output_path

def process_image_manual(editor_value, remove_invisible_wm, progress=gr.Progress()):
    if editor_value is None:
        return None, None, gr.update(visible=False), "Please upload and draw a mask first.", None

    from utils.mask_generator import editor_layer_to_mask

    background = editor_value.get("background")
    layers = editor_value.get("layers", [])
    if background is None or not layers:
        return None, None, gr.update(visible=False), "Draw a mask over the watermark first.", None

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
    try:
        q = manager.Queue()
        future = executor.submit(
            _image_manual_worker, input_path, mask_path, output_path,
            remove_invisible_wm, DEVICE, q,
        )

        for pct, msg in _drain_queue(q, future):
            progress(pct, desc=msg)

        # Flush any remaining messages queued before future.done() was detected
        while True:
            try:
                msg = q.get_nowait()
                if msg[0] == "progress":
                    progress(msg[1], desc=msg[2])
            except _queue.Empty:
                break

        result = future.result()
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        manager.shutdown()

    if result["status"] == "error":
        return None, None, gr.update(visible=False), f"Error: {result['message']}", None

    input_np = np.array(bg_img)
    output_np = np.array(Image.open(output_path))
    return input_np, output_np, gr.update(visible=True), "Done!", output_path

# ── Video event handlers ───────────────────────────────────────────────────────

# State shared between detect and confirm steps (per-session via gr.State)
def detect_video_watermarks(video_path, progress=gr.Progress()):
    """Step 1: run YOLO on first frame in-process (no subprocess overhead)."""
    if video_path is None:
        return gr.update(visible=False), [], gr.update(interactive=False), \
               "Please upload a video first."

    try:
        progress(0.2, desc="Extracting first frame...")
        from processors.video_processor import detect_watermarks_on_frame
        progress(0.6, desc="Running watermark detection...")
        preview_arr, boxes = detect_watermarks_on_frame(video_path, YOLO_WEIGHTS)
    except Exception as e:
        return gr.update(visible=False), [], gr.update(interactive=False), \
               f"Detection error: {e}"

    # Save preview to a file — more reliable than passing numpy arrays through gr.update
    preview_path = os.path.join(TEMP_DIR, f"preview_{uuid.uuid4()}.jpg")
    Image.fromarray(preview_arr).save(preview_path)

    progress(1.0, desc="Detection complete.")
    if not boxes:
        return gr.update(visible=True, value=preview_path), [], \
               gr.update(interactive=False), \
               "No watermarks detected. Try Manual mode to draw the mask."

    return gr.update(visible=True, value=preview_path), boxes, \
           gr.update(interactive=True), \
           f"Found {len(boxes)} region(s). Review the preview, then click Confirm."


def process_video_auto(video_path, boxes, progress=gr.Progress()):
    """Step 2: use pre-detected boxes to run fast overlay inpainting."""
    if video_path is None:
        return None, gr.update(visible=False), "Please upload a video first.", \
               gr.update(visible=False)
    if not boxes:
        return None, gr.update(visible=False), "Run Detect first.", \
               gr.update(visible=False)

    output_path = os.path.join(OUTPUT_DIR, f"{uuid.uuid4()}.mp4")

    manager = multiprocessing.Manager()
    try:
        q = manager.Queue()
        future = executor.submit(
            _video_auto_worker, video_path, output_path, YOLO_WEIGHTS, boxes, q,
        )

        for pct, msg in _drain_queue(q, future):
            progress(pct, desc=msg)

        while True:
            try:
                msg = q.get_nowait()
                if msg[0] == "progress":
                    progress(msg[1], desc=msg[2])
            except _queue.Empty:
                break

        result = future.result()
    finally:
        manager.shutdown()

    if result["status"] == "no_detection":
        return None, gr.update(visible=False), \
               "No watermarks detected. Try Manual mode.", gr.update(visible=False)
    if result["status"] == "error":
        return None, gr.update(visible=False), f"Error: {result['message']}", \
               gr.update(visible=False)

    dl_update = gr.update(visible=True, value=output_path)
    return output_path, gr.update(visible=True), "Done!", dl_update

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
    try:
        q = manager.Queue()
        future = executor.submit(
            _video_manual_worker, video_path, mask_path, output_path,
            watermark_type, job_dir, q,
        )

        for pct, msg in _drain_queue(q, future):
            progress(pct, desc=msg)

        # Flush any remaining messages queued before future.done() was detected
        while True:
            try:
                msg = q.get_nowait()
                if msg[0] == "progress":
                    progress(msg[1], desc=msg[2])
            except _queue.Empty:
                break

        result = future.result()
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        manager.shutdown()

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

# ── Gradio UI ─────────────────────────────────────────────────────────────────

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

        gr.Markdown("# Watermark Remover")

        if MISSING_DEPS:
            gr.Markdown(
                "**Missing system dependencies:**\n" + "\n".join(f"- {d}" for d in MISSING_DEPS),
                elem_classes=["error-box"],
            )

        with gr.Row():
            gr.HTML(f'<span class="badge badge-device">Device: {DEVICE_LABEL}</span>')
            badge_class = "badge-ok" if PROPAINTER_AVAILABLE else "badge-warn"
            gr.HTML(f'<span class="badge {badge_class}">{PROPAINTER_LABEL}</span>')

        with gr.Tabs():

            # ── Images tab ────────────────────────────────────────────────────
            with gr.Tab("Images"):
                img_mode = gr.Radio(["Auto", "Manual"], value="Auto", label="Mode")

                with gr.Column(visible=True) as auto_img_col:
                    auto_img_input = gr.Image(label="Upload Image", type="numpy")
                    auto_invisible = gr.Checkbox(
                        label="Remove Invisible Watermarks (~30–60s on M2/CPU)",
                        value=False,
                    )
                    auto_img_btn = gr.Button("Remove Watermark", variant="primary")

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
                with gr.Row(visible=False) as img_result_row:
                    img_before = gr.Image(label="Before", interactive=False)
                    img_after = gr.Image(label="After", interactive=False)
                img_download = gr.File(label="Download Result", visible=False)

                def toggle_img_mode(mode):
                    return gr.update(visible=mode == "Auto"), gr.update(visible=mode == "Manual")

                img_mode.change(toggle_img_mode, img_mode, [auto_img_col, manual_img_col])

                def _show_result_auto(image_np, remove_invisible_wm, progress=gr.Progress()):
                    before, after, _, status, out_file = process_image_auto(
                        image_np, remove_invisible_wm, progress
                    )
                    row_update = gr.update(visible=after is not None)
                    download_update = gr.update(visible=out_file is not None, value=out_file)
                    return before, after, row_update, status, download_update

                def _show_result_manual(editor_value, remove_invisible_wm, progress=gr.Progress()):
                    before, after, _, status, out_file = process_image_manual(
                        editor_value, remove_invisible_wm, progress
                    )
                    row_update = gr.update(visible=after is not None)
                    download_update = gr.update(visible=out_file is not None, value=out_file)
                    return before, after, row_update, status, download_update

                auto_img_btn.click(
                    _show_result_auto,
                    inputs=[auto_img_input, auto_invisible],
                    outputs=[img_before, img_after, img_result_row, img_status, img_download],
                )
                manual_img_btn.click(
                    _show_result_manual,
                    inputs=[manual_img_editor, manual_invisible],
                    outputs=[img_before, img_after, img_result_row, img_status, img_download],
                )

            # ── Video tab ─────────────────────────────────────────────────────
            with gr.Tab("Video"):
                vid_mode = gr.Radio(["Auto", "Manual"], value="Auto", label="Mode")
                detected_boxes = gr.State([])  # persists boxes between detect→confirm

                with gr.Column(visible=True) as auto_vid_col:
                    auto_vid_input = gr.Video(label="Upload Video")
                    with gr.Row():
                        auto_detect_btn = gr.Button("1. Detect Watermark", variant="secondary")
                        auto_confirm_btn = gr.Button("2. Remove Watermark", variant="primary",
                                                     interactive=False)

                with gr.Column(visible=False) as manual_vid_col:
                    manual_vid_input = gr.Video(label="Upload Video")
                    manual_vid_frame = gr.ImageEditor(
                        label="Paint mask on first frame",
                        brush=gr.Brush(colors=["#ffffff"], color_mode="fixed"),
                    )
                    wm_type = gr.Radio(["Static", "Moving"], value="Static", label="Watermark Type")
                    manual_vid_btn = gr.Button("Remove Watermark", variant="primary")

                vid_status = gr.Textbox(label="Status", interactive=False)
                auto_preview = gr.File(label="Detection Preview (download to review red boxes)",
                                       visible=False)
                vid_result = gr.Video(label="Result", visible=False)
                vid_download = gr.File(label="Download Result", visible=False)

                def toggle_vid_mode(mode):
                    return gr.update(visible=mode == "Auto"), gr.update(visible=mode == "Manual")

                vid_mode.change(toggle_vid_mode, vid_mode, [auto_vid_col, manual_vid_col])

                auto_detect_btn.click(
                    detect_video_watermarks,
                    inputs=[auto_vid_input],
                    outputs=[auto_preview, detected_boxes, auto_confirm_btn, vid_status],
                )

                def _confirm_handler(video_path, boxes, progress=gr.Progress()):
                    return process_video_auto(video_path, boxes, progress)

                auto_confirm_btn.click(
                    _confirm_handler,
                    inputs=[auto_vid_input, detected_boxes],
                    outputs=[vid_result, vid_result, vid_status, vid_download],
                )

                manual_vid_input.upload(
                    load_first_frame,
                    inputs=[manual_vid_input],
                    outputs=[manual_vid_frame],
                )

                def _video_manual_handler(video_path, editor_value, watermark_type, progress=gr.Progress()):
                    out_path, vid_update, status = process_video_manual(
                        video_path, editor_value, watermark_type, progress
                    )
                    dl_update = gr.update(visible=out_path is not None, value=out_path)
                    return out_path, vid_update, status, dl_update

                manual_vid_btn.click(
                    _video_manual_handler,
                    inputs=[manual_vid_input, manual_vid_frame, wm_type],
                    outputs=[vid_result, vid_result, vid_status, vid_download],
                )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
