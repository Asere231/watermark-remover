# tests/test_ffmpeg_utils.py
import pytest
from unittest.mock import patch, MagicMock
import os
from utils.ffmpeg_utils import parse_fps, has_audio_stream

def test_parse_fps_simple():
    assert parse_fps("30/1") == pytest.approx(30.0)

def test_parse_fps_ntsc():
    assert parse_fps("30000/1001") == pytest.approx(29.97, rel=1e-3)

def test_parse_fps_24():
    assert parse_fps("24/1") == pytest.approx(24.0)

def test_has_audio_stream_true():
    probe_data = {
        "streams": [
            {"codec_type": "video"},
            {"codec_type": "audio"},
        ]
    }
    assert has_audio_stream(probe_data) is True

def test_has_audio_stream_false():
    probe_data = {"streams": [{"codec_type": "video"}]}
    assert has_audio_stream(probe_data) is False
