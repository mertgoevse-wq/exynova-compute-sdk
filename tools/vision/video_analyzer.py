"""Phase 8: FFmpeg / FFprobe Video Analyzer (CLI wrapper, pure Python stdlib).

Wraps installed `ffprobe` and `ffmpeg` CLI tools to extract exact video stream
metadata and timestamped PNG keyframes inspected via `vision_bridge`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

from tools.vision.vision_bridge import inspect_image_file


class VideoAnalyzerError(RuntimeError):
    """Raised when ffprobe/ffmpeg fails or video metadata cannot be extracted."""


@dataclass(frozen=True)
class VideoMetadata:
    """Exact stream metadata extracted from a video via `ffprobe`."""

    path: str
    width: int
    height: int
    duration_s: float
    fps: float
    codec: str
    pix_fmt: str | None
    nb_frames: int | None
    has_audio: bool
    audio_codec: str | None
    byte_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KeyframeInfo:
    """Metadata for a single extracted PNG keyframe."""

    index: int
    timestamp_s: float
    path: str
    width: int
    height: int
    channels: int
    bit_depth: int
    byte_size: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VideoAnalysisResult:
    """Combined video stream metadata and extracted keyframe sequence."""

    metadata: VideoMetadata
    keyframes: list[KeyframeInfo]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "keyframes": [frame.to_dict() for frame in self.keyframes],
        }


def _resolve_binary(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise VideoAnalyzerError(f"Required CLI binary not found on PATH: {name}")
    return resolved


def _parse_fraction(raw: Any) -> float:
    if raw is None:
        return 0.0
    text = str(raw).strip()
    if not text or text in ("N/A", "0/0"):
        return 0.0
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return round(num / den, 6) if den != 0.0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(text), 6)
    except ValueError:
        return 0.0


def _parse_optional_int(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text == "N/A":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def probe_video(
    video_path: str | Path,
    *,
    ffprobe_bin: str = "ffprobe",
    timeout_s: float = 30.0,
) -> VideoMetadata:
    """Probe a video file using `ffprobe` and return exact stream metadata."""
    src = Path(video_path)
    if not src.is_file():
        raise VideoAnalyzerError(f"Video file not found: {src}")

    ffprobe_exe = _resolve_binary(ffprobe_bin)
    cmd = [
        ffprobe_exe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(src),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoAnalyzerError(f"ffprobe timed out after {timeout_s}s on {src}") from exc

    if proc.returncode != 0:
        raise VideoAnalyzerError(f"ffprobe failed (rc={proc.returncode}): {proc.stderr.strip()}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoAnalyzerError(f"Invalid JSON returned by ffprobe: {exc}") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise VideoAnalyzerError(f"No video stream found in {src}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise VideoAnalyzerError(f"Invalid video dimensions {width}x{height} in {src}")

    duration_val = _parse_optional_float(video_stream.get("duration"))
    if duration_val is None:
        duration_val = _parse_optional_float(fmt.get("duration"))
    if duration_val is None:
        duration_val = 0.0

    fps = _parse_fraction(video_stream.get("avg_frame_rate"))
    if fps <= 0.0:
        fps = _parse_fraction(video_stream.get("r_frame_rate"))

    codec = str(video_stream.get("codec_name") or "unknown")
    pix_fmt = video_stream.get("pix_fmt")
    nb_frames = _parse_optional_int(video_stream.get("nb_frames"))

    return VideoMetadata(
        path=str(src),
        width=width,
        height=height,
        duration_s=round(duration_val, 6),
        fps=fps,
        codec=codec,
        pix_fmt=str(pix_fmt) if pix_fmt else None,
        nb_frames=nb_frames,
        has_audio=audio_stream is not None,
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream and audio_stream.get("codec_name") else None,
        byte_size=src.stat().st_size,
    )


def extract_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    interval_s: float = 0.5,
    max_frames: int = 8,
    *,
    ffmpeg_bin: str = "ffmpeg",
    timeout_s: float = 60.0,
) -> list[KeyframeInfo]:
    """Extract timestamped PNG keyframes from `video_path` using `ffmpeg`."""
    if interval_s <= 0:
        raise VideoAnalyzerError("interval_s must be > 0.")
    if max_frames < 1:
        raise VideoAnalyzerError("max_frames must be >= 1.")

    src = Path(video_path)
    if not src.is_file():
        raise VideoAnalyzerError(f"Video file not found: {src}")

    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for stale in dest_dir.glob("frame_*.png"):
        stale.unlink()

    ffmpeg_exe = _resolve_binary(ffmpeg_bin)
    fps_expr = f"fps=1/{interval_s:.6f}".rstrip("0").rstrip(".")
    pattern = str(dest_dir / "frame_%04d.png")
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        fps_expr,
        "-frames:v",
        str(max_frames),
        pattern,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoAnalyzerError(f"ffmpeg timed out after {timeout_s}s on {src}") from exc

    if proc.returncode != 0:
        raise VideoAnalyzerError(f"ffmpeg keyframe extraction failed (rc={proc.returncode}): {proc.stderr.strip()}")

    frame_paths = sorted(dest_dir.glob("frame_*.png"))[:max_frames]
    if not frame_paths:
        raise VideoAnalyzerError(f"ffmpeg produced no keyframes for {src}")

    keyframes: list[KeyframeInfo] = []
    for idx, frame_path in enumerate(frame_paths):
        img_meta = inspect_image_file(frame_path)
        keyframes.append(
            KeyframeInfo(
                index=idx,
                timestamp_s=round(idx * interval_s, 6),
                path=str(frame_path),
                width=img_meta.width,
                height=img_meta.height,
                channels=img_meta.channels,
                bit_depth=img_meta.bit_depth,
                byte_size=img_meta.byte_size,
                sha256=img_meta.sha256,
            )
        )
    return keyframes


def analyze_video(
    video_path: str | Path,
    out_dir: str | Path,
    interval_s: float = 0.5,
    max_frames: int = 8,
    *,
    ffprobe_bin: str = "ffprobe",
    ffmpeg_bin: str = "ffmpeg",
) -> VideoAnalysisResult:
    """Probe video stream metadata and extract timestamped PNG keyframes."""
    metadata = probe_video(video_path, ffprobe_bin=ffprobe_bin)
    keyframes = extract_keyframes(
        video_path,
        out_dir,
        interval_s=interval_s,
        max_frames=max_frames,
        ffmpeg_bin=ffmpeg_bin,
    )
    return VideoAnalysisResult(metadata=metadata, keyframes=keyframes)
