# tests/test_invisible_processor.py
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image

@pytest.fixture
def tmp_image(tmp_path):
    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    p = str(tmp_path / "test.png")
    img.save(p)
    return p, str(tmp_path / "out.png")

def test_strip_metadata_calls_exiftool(tmp_image):
    input_path, output_path = tmp_image
    with patch("processors.invisible_processor.shutil.which", return_value="/usr/bin/exiftool"), \
         patch("processors.invisible_processor.subprocess.run") as mock_run:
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
    with patch("processors.invisible_processor.shutil.which", return_value=None):
        from processors.invisible_processor import strip_metadata
        with pytest.raises(RuntimeError, match="exiftool not found"):
            strip_metadata(input_path, output_path)

def test_remove_invisible_raises_when_package_missing(tmp_image):
    input_path, output_path = tmp_image
    import sys
    with patch.dict("sys.modules", {"noai_watermark": None}):
        import importlib
        import processors.invisible_processor as inv
        importlib.reload(inv)
        with pytest.raises(RuntimeError):
            inv.remove_invisible(input_path, output_path)
