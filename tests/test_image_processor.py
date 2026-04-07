# tests/test_image_processor.py
import pytest
from unittest.mock import patch, MagicMock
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
