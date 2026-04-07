import ffmpeg
import os
from pathlib import Path
from typing import Tuple, Dict, Any

def parse_fps(fps_str: str) -> float:
    """Parse a fractional fps string like '30000/1001' into a float."""
    num, den = fps_str.split("/")
    return float(num) / float(den)

def has_audio_stream(probe_data: Dict[str, Any]) -> bool:
    """Return True if probe data contains at least one audio stream."""
    return any(s["codec_type"] == "audio" for s in probe_data.get("streams", []))

def extract_frames(video_path: str, output_dir: str) -> Tuple[int, float]:
    """
    Extract all frames from video_path to output_dir as JPEG files.
    Returns (frame_count, source_fps).
    Files are named frame_000001.jpg, frame_000002.jpg, ...
    """
    os.makedirs(output_dir, exist_ok=True)
    probe = ffmpeg.probe(video_path)
    video_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    source_fps = parse_fps(video_stream["r_frame_rate"])

    pattern = os.path.join(output_dir, "frame_%06d.jpg")
    (
        ffmpeg
        .input(video_path)
        .output(pattern, qscale=2)
        .run(quiet=True, overwrite_output=True)
    )

    frames = sorted(Path(output_dir).glob("frame_*.jpg"))
    return len(frames), source_fps

def reassemble_video(
    frames_dir: str,
    audio_source: str,
    output_path: str,
    fps: float,
) -> str:
    """
    Reassemble JPEG frames from frames_dir into output_path.
    Muxes original audio from audio_source. Returns output_path.
    """
    probe = ffmpeg.probe(audio_source)
    pattern = os.path.join(frames_dir, "frame_%06d.jpg")
    video_in = ffmpeg.input(pattern, framerate=fps)

    if has_audio_stream(probe):
        audio_in = ffmpeg.input(audio_source).audio
        out = ffmpeg.output(
            video_in, audio_in, output_path,
            vcodec="libx264", acodec="aac", shortest=None,
        )
    else:
        out = ffmpeg.output(video_in, output_path, vcodec="libx264")

    ffmpeg.run(out, quiet=True, overwrite_output=True)
    return output_path
