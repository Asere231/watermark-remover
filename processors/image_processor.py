from PIL import Image
from typing import Optional
import multiprocessing

_lama = None
_yolo = None
_yolo_weights_path = None

def _get_lama():
    global _lama
    if _lama is None:
        from simple_lama_inpainting import SimpleLama
        _lama = SimpleLama()
    return _lama

def _get_yolo(weights_path: str):
    global _yolo, _yolo_weights_path
    if _yolo is None or _yolo_weights_path != weights_path:
        from ultralytics import YOLO
        _yolo = YOLO(weights_path)
        _yolo_weights_path = weights_path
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
