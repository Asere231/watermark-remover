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
