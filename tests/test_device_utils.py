from unittest.mock import patch, MagicMock
import importlib
import pytest


def test_detect_device_cuda():
    with patch("torch.cuda.is_available", return_value=True):
        from utils import device_utils
        importlib.reload(device_utils)
        assert device_utils.detect_device() == "cuda"


def test_detect_device_mps():
    with patch("torch.cuda.is_available", return_value=False):
        mock_mps = MagicMock()
        mock_mps.is_available.return_value = True
        with patch("torch.backends.mps", mock_mps, create=True):
            from utils import device_utils
            importlib.reload(device_utils)
            assert device_utils.detect_device() == "mps"


def test_detect_device_cpu_fallback():
    with patch("torch.cuda.is_available", return_value=False):
        mock_mps = MagicMock()
        mock_mps.is_available.return_value = False
        with patch("torch.backends.mps", mock_mps, create=True):
            from utils import device_utils
            import importlib
            importlib.reload(device_utils)
            assert device_utils.detect_device() == "cpu"


def test_propainter_unavailable_on_mps():
    from utils.device_utils import check_propainter_available
    assert check_propainter_available("mps") is False


def test_propainter_unavailable_on_cpu():
    from utils.device_utils import check_propainter_available
    assert check_propainter_available("cpu") is False


def test_propainter_unavailable_when_not_cloned():
    import os
    with patch("os.path.exists", return_value=False):
        from utils.device_utils import check_propainter_available
        assert check_propainter_available("cuda") is False
