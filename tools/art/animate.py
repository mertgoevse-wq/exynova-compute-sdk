"""Render ExyNova procedural art as an animated GIF (and optionally MP4/WebM).

The animation is a coherent flow-phase loop from
:mod:`tools.art.procedural_synth`; it is procedural, not a diffusion model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image

if __package__ in (None, ""):  # allow `python tools/art/animate.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.art.procedural_synth import STYLES, synth_frames


def save_gif(
    frames: Sequence[np.ndarray],
    out_path: str | Path,
    *,
    duration_ms: int = 60,
    loop: int = 0,
) -> dict[str, Any]:
    """Write a looping GIF and return measured metadata (frame count, size)."""
    if not frames:
        raise ValueError("frames must not be empty")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(np.asarray(f, dtype=np.uint8), mode="RGB") for f in frames]
    width, height = images[0].size
    if any(im.size != (width, height) for im in images):
        raise ValueError("all frames must share one size")
    images[0].save(
        str(path),
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=max(20, int(duration_ms)),
        loop=max(0, int(loop)),
        disposal=2,
        optimize=False,
    )
    with Image.open(path) as im:
        count = int(getattr(im, "n_frames", 1))
        size = im.size
    return {
        "path": str(path),
        "format": "gif",
        "frames": count,
        "width": int(size[0]),
        "height": int(size[1]),
        "duration_ms": max(20, int(duration_ms)),
        "bytes": path.stat().st_size,
    }


def save_video(
    frames: Sequence[np.ndarray],
    out_path: str | Path,
    *,
    fps: int = 24,
) -> dict[str, Any]:
    """Encode frames to H.264 MP4 via ffmpeg, or report honestly that it is absent."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"status": "unavailable", "reason": "ffmpeg not found on PATH", "path": None}
    if not frames:
        raise ValueError("frames must not be empty")
    arr = np.stack([np.asarray(f, dtype=np.uint8) for f in frames], axis=0)
    height, width = arr.shape[1:3]
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(max(1, int(fps))),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.run(cmd, input=arr.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        return {
            "status": "failed",
            "reason": proc.stderr.decode("utf-8", errors="replace")[-400:],
            "path": None,
        }
    return {
        "status": "ok",
        "path": str(path),
        "frames": int(arr.shape[0]),
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "bytes": path.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ExyNova procedural art -> GIF/MP4")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--style", default="aurora", choices=sorted(STYLES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--video", action="store_true", help="also encode an MP4 via ffmpeg")
    args = parser.parse_args(argv)

    size = max(64, min(1024, int(args.size)))
    frames = synth_frames(args.prompt, frames=args.frames, width=size, height=size, style=args.style, seed=args.seed)
    result: dict[str, Any] = {"gif": save_gif(frames, args.out, duration_ms=max(20, int(1000 / max(1, args.fps))))}
    if args.video:
        video_path = Path(args.out).with_suffix(".mp4")
        result["video"] = save_video(frames, video_path, fps=args.fps)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI path
    raise SystemExit(main())
