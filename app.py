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

def _image_auto_worker(image_path, output_path, weights_path, remove_invisible_flag, device, q):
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
        return None, None, gr.update(visible=False), "Please upload an image first."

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
        return None, None, gr.update(visible=False), f"Error: {result['message']}"

    input_np = np.array(bg_img)
    output_np = np.array(Image.open(output_path))
    return input_np, output_np, gr.update(visible=True), "Done!"

# ── Video event handlers ───────────────────────────────────────────────────────

def process_video_auto(video_path, progress=gr.Progress()):
    if video_path is None:
        return None, gr.update(visible=False), "Please upload a video first."

    job_id, job_dir = _new_job()
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")

    manager = multiprocessing.Manager()
    try:
        q = manager.Queue()
        future = executor.submit(
            _video_auto_worker, video_path, output_path, YOLO_WEIGHTS, job_dir, q,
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
                img_slider = gr.ImageSlider(label="Before / After", visible=False)
                img_download = gr.File(label="Download Result", visible=False)

                def toggle_img_mode(mode):
                    return gr.update(visible=mode == "Auto"), gr.update(visible=mode == "Manual")

                img_mode.change(toggle_img_mode, img_mode, [auto_img_col, manual_img_col])

                def _show_slider_auto(image_np, remove_invisible_wm, progress=gr.Progress()):
                    before, after, slider_update, status = process_image_auto(
                        image_np, remove_invisible_wm, progress
                    )
                    slider_val = (before, after) if after is not None else None
                    # Find the output path from OUTPUT_DIR — get the most recently modified .png
                    import glob, os as _os
                    files = sorted(glob.glob(_os.path.join(OUTPUT_DIR, "*.png")), key=_os.path.getmtime)
                    out_file = files[-1] if files and after is not None else None
                    download_update = gr.update(visible=out_file is not None, value=out_file)
                    return slider_val, slider_update, status, download_update

                def _show_slider_manual(editor_value, remove_invisible_wm, progress=gr.Progress()):
                    before, after, slider_update, status = process_image_manual(
                        editor_value, remove_invisible_wm, progress
                    )
                    slider_val = (before, after) if after is not None else None
                    # Find the output path from OUTPUT_DIR — get the most recently modified .png
                    import glob, os as _os
                    files = sorted(glob.glob(_os.path.join(OUTPUT_DIR, "*.png")), key=_os.path.getmtime)
                    out_file = files[-1] if files and after is not None else None
                    download_update = gr.update(visible=out_file is not None, value=out_file)
                    return slider_val, slider_update, status, download_update

                auto_img_btn.click(
                    _show_slider_auto,
                    inputs=[auto_img_input, auto_invisible],
                    outputs=[img_slider, img_slider, img_status, img_download],
                )
                manual_img_btn.click(
                    _show_slider_manual,
                    inputs=[manual_img_editor, manual_invisible],
                    outputs=[img_slider, img_slider, img_status, img_download],
                )

            # ── Video tab ─────────────────────────────────────────────────────
            with gr.Tab("Video"):
                vid_mode = gr.Radio(["Auto", "Manual"], value="Auto", label="Mode")

                with gr.Column(visible=True) as auto_vid_col:
                    auto_vid_input = gr.Video(label="Upload Video")
                    auto_vid_btn = gr.Button("Remove Watermark", variant="primary")

                with gr.Column(visible=False) as manual_vid_col:
                    manual_vid_input = gr.Video(label="Upload Video")
                    manual_vid_frame = gr.ImageEditor(
                        label="Paint mask on first frame",
                        brush=gr.Brush(colors=["#ffffff"], color_mode="fixed"),
                    )
                    wm_type = gr.Radio(["Static", "Moving"], value="Static", label="Watermark Type")
                    manual_vid_btn = gr.Button("Remove Watermark", variant="primary")

                vid_status = gr.Textbox(label="Status", interactive=False)
                vid_result = gr.Video(label="Result", visible=False)

                def toggle_vid_mode(mode):
                    return gr.update(visible=mode == "Auto"), gr.update(visible=mode == "Manual")

                vid_mode.change(toggle_vid_mode, vid_mode, [auto_vid_col, manual_vid_col])

                manual_vid_input.upload(
                    load_first_frame,
                    inputs=[manual_vid_input],
                    outputs=[manual_vid_frame],
                )

                def _video_auto_handler(video_path, progress=gr.Progress()):
                    out_path, vid_update, status = process_video_auto(video_path, progress)
                    return out_path, vid_update, status

                def _video_manual_handler(video_path, editor_value, watermark_type, progress=gr.Progress()):
                    out_path, vid_update, status = process_video_manual(
                        video_path, editor_value, watermark_type, progress
                    )
                    return out_path, vid_update, status

                auto_vid_btn.click(
                    _video_auto_handler,
                    inputs=[auto_vid_input],
                    outputs=[vid_result, vid_result, vid_status],
                )
                manual_vid_btn.click(
                    _video_manual_handler,
                    inputs=[manual_vid_input, manual_vid_frame, wm_type],
                    outputs=[vid_result, vid_result, vid_status],
                )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
