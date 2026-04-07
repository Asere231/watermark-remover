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
