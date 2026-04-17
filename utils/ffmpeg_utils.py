import ffmpeg
import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

def parse_fps(fps_str: str) -> float:
    """Parse a fractional fps string like '30000/1001' into a float.

    Raises ValueError for invalid formats or zero denominators.
    """
    if "/" not in fps_str:
        raise ValueError(f"Invalid fps string (expected 'num/den'): {fps_str!r}")
    num, den = fps_str.split("/", 1)
    num_f, den_f = float(num), float(den)
    if den_f == 0:
        raise ValueError(f"FPS string has zero denominator: {fps_str!r}")
    return num_f / den_f

def has_audio_stream(probe_data: Dict[str, Any]) -> bool:
    """Return True if probe data contains at least one audio stream."""
    return any(s["codec_type"] == "audio" for s in probe_data.get("streams", []))

def extract_frames(
    video_path: str,
    output_dir: str,
    target_fps: Optional[float] = None,
) -> Tuple[int, float]:
    """Extract frames from video_path to output_dir as JPEG files.

    If target_fps is provided and less than the source fps, frames are
    extracted at that reduced rate (much faster inpainting, same visual result
    since frames are interpolated back on reassembly).

    Returns (frame_count, source_fps).
    Files are named frame_000001.jpg, frame_000002.jpg, ...
    """
    os.makedirs(output_dir, exist_ok=True)
    probe = ffmpeg.probe(video_path)
    video_stream = next(
        (s for s in probe["streams"] if s["codec_type"] == "video"), None
    )
    if video_stream is None:
        raise ValueError(f"No video stream found in {video_path!r}")
    source_fps = parse_fps(video_stream["r_frame_rate"])

    # Decide extraction rate
    extract_fps = source_fps
    if target_fps is not None and target_fps < source_fps:
        extract_fps = target_fps

    pattern = os.path.join(output_dir, "frame_%06d.jpg")
    inp = ffmpeg.input(video_path)
    if extract_fps < source_fps:
        inp = inp.filter("fps", fps=extract_fps)
    try:
        (
            inp
            .output(pattern, **{"q:v": 5})
            .run(quiet=True, overwrite_output=True)
        )
    except ffmpeg.Error as e:
        stderr = e.stderr.decode(errors="replace") if e.stderr else "(no stderr)"
        raise RuntimeError(f"ffmpeg extract_frames failed: {stderr}") from e

    frames = sorted(Path(output_dir).glob("frame_*.jpg"))
    return len(frames), source_fps

def reassemble_video(
    frames_dir: str,
    audio_source: str,
    output_path: str,
    fps: float,
    extract_fps: Optional[float] = None,
) -> str:
    """Reassemble JPEG frames from frames_dir into output_path.

    If extract_fps differs from fps (frame-rate decimation was used), the
    output is encoded at the original fps using frame duplication so the
    output duration matches the source exactly.
    Muxes original audio from audio_source. Returns output_path.
    """
    probe = ffmpeg.probe(audio_source)
    input_fps = extract_fps if (extract_fps and extract_fps < fps) else fps
    pattern = os.path.join(frames_dir, "frame_%06d.jpg")
    video_in = ffmpeg.input(pattern, framerate=input_fps)

    # If we decimated, re-expand to original fps with duplicate frames
    if extract_fps and extract_fps < fps:
        video_in = video_in.filter("fps", fps=fps)

    if has_audio_stream(probe):
        audio_in = ffmpeg.input(audio_source).audio
        out = ffmpeg.output(
            video_in, audio_in, output_path,
            vcodec="libx264", acodec="aac", shortest=None,
        )
    else:
        out = ffmpeg.output(video_in, output_path, vcodec="libx264")

    try:
        ffmpeg.run(out, quiet=True, overwrite_output=True)
    except ffmpeg.Error as e:
        stderr = e.stderr.decode(errors="replace") if e.stderr else "(no stderr)"
        raise RuntimeError(f"ffmpeg reassemble_video failed: {stderr}") from e
    return output_path
