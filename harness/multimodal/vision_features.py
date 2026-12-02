"""Deterministic, dependency-light image analysis for the ExyNova multimodal mesh.

Only *measured* facts are produced here: no object labels, no OCR strings, no
invented confidences. Everything is a pure function of the decoded pixels, so
two runs on the same file return identical numbers and the same fingerprint.

NumPy does the maths; Pillow is used only to decode/encode images.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

SCHEMA_VERSION = "exynova.vision.features/1"

# Sobel threshold on luma in [0, 1]; fixed so results are comparable across runs.
EDGE_THRESHOLD = 0.12
PALETTE_MAX_COLORS = 6
FEATURE_DECIMALS = 6


def _r(value: float, decimals: int = FEATURE_DECIMALS) -> float:
    """Round deterministically and normalise -0.0 to 0.0."""
    out = round(float(value), decimals)
    return 0.0 if out == 0.0 else out


def _hex(rgb: Iterable[float]) -> str:
    r, g, b = (int(max(0, min(255, round(float(c))))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def load_rgb(path: str | Path) -> np.ndarray:
    """Decode an image to an ``(H, W, 3)`` uint8 array.

    Alpha is composited over white, greyscale is expanded, and EXIF orientation
    is applied so the pixel grid matches what a viewer sees.
    """
    with Image.open(str(path)) as img:
        img = img.convert("RGBA")
        try:
            from PIL import ImageOps

            img = ImageOps.exif_transpose(img)
        except Exception:  # pragma: no cover - optional metadata path
            pass
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        composed = Image.alpha_composite(background, img).convert("RGB")
        return np.asarray(composed, dtype=np.uint8)


def load_rgb_array(image: Any) -> np.ndarray:
    """Normalise an in-memory image (path, PIL image, or ndarray) to uint8 RGB."""
    if isinstance(image, (str, Path)):
        return load_rgb(image)
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return arr
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Unsupported image shape {arr.shape!r}; expected (H, W, 3/4)")
    if arr.shape[2] == 4:
        rgb = arr[:, :, :3].astype(np.float64)
        alpha = arr[:, :, 3:4].astype(np.float64) / 255.0
        arr = (rgb * alpha + 255.0 * (1.0 - alpha)).round()
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def luma(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma in [0, 1]."""
    f = rgb.astype(np.float64) / 255.0
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def _resize_for_analysis(rgb: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Downscale large screenshots for deterministic, bounded-cost analysis."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    with Image.fromarray(rgb, mode="RGB") as img:
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


def edge_magnitude(rgb: np.ndarray) -> np.ndarray:
    """Sobel edge magnitude on luma (float64, same spatial shape)."""
    y = luma(rgb)
    if y.shape[0] < 3 or y.shape[1] < 3:
        return np.zeros_like(y)
    # Explicit 3x3 Sobel via shifted slices keeps the operation deterministic
    # and independent of scipy/image filters.
    p = np.pad(y, 1, mode="edge")
    gx = (
        -p[:-2, :-2] - 2.0 * p[1:-1, :-2] - p[2:, :-2]
        + p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy) / 4.0


def colorfulness(rgb: np.ndarray) -> float:
    """Hasler-Süsstrunk colourfulness, normalised to 0..1 by 100."""
    f = rgb.astype(np.float64)
    rg = f[:, :, 0] - f[:, :, 1]
    yb = 0.5 * (f[:, :, 0] + f[:, :, 1]) - f[:, :, 2]
    std_root = math.sqrt(float(rg.std()) ** 2 + float(yb.std()) ** 2)
    mean_root = math.sqrt(float(rg.mean()) ** 2 + float(yb.mean()) ** 2)
    return min(1.0, (std_root + 0.3 * mean_root) / 100.0)


def _sample_pixels(rgb_flat: np.ndarray, budget: int = 20000) -> np.ndarray:
    n = rgb_flat.shape[0]
    if n <= budget:
        return rgb_flat
    step = max(1, n // budget)
    return rgb_flat[::step][:budget]


def dominant_palette(rgb: np.ndarray, colors: int = PALETTE_MAX_COLORS) -> list[dict[str, Any]]:
    """Deterministic k-means palette with luminance-quantile initialisation.

    Returns colours sorted by cluster share (descending) with shares that sum to
    1.0 within rounding. No random initialisation is used.
    """
    k = max(1, min(int(colors), 8))
    flat = rgb.reshape(-1, 3).astype(np.float64)
    samples = _sample_pixels(flat)
    if samples.size == 0:
        return []

    lums = samples @ np.array([0.299, 0.587, 0.114], dtype=np.float64)
    order = np.argsort(lums, kind="stable")
    k = min(k, samples.shape[0])
    quantiles = [(i + 0.5) / k for i in range(k)]
    idx = [min(samples.shape[0] - 1, int(q * samples.shape[0])) for q in quantiles]
    centres = samples[order[idx]].copy()

    for _ in range(12):
        dist = ((samples[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(dist, axis=1)
        new_centres = centres.copy()
        for c in range(k):
            mask = labels == c
            if bool(mask.any()):
                new_centres[c] = samples[mask].mean(axis=0)
        if np.allclose(new_centres, centres, atol=1e-6):
            centres = new_centres
            break
        centres = new_centres

    dist = ((samples[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(dist, axis=1)
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    total = float(counts.sum()) or 1.0
    entries: list[dict[str, Any]] = []
    for c in range(k):
        share = counts[c] / total
        if share <= 0.0:
            continue
        entries.append(
            {
                "hex": _hex(centres[c]),
                "share": _r(share, 5),
                "rgb": [int(round(v)) for v in centres[c]],
            }
        )
    entries.sort(key=lambda e: (-e["share"], e["hex"]))
    return entries


def _grid_means(rgb: np.ndarray, grid: tuple[int, int]) -> list[list[float]]:
    rows, cols = grid
    h, w = rgb.shape[:2]
    values: list[list[float]] = []
    y = luma(rgb)
    for gy in range(rows):
        row: list[float] = []
        y0 = min(h - 1, max(0, int(round(gy * h / rows))))
        y1 = min(h, max(y0 + 1, int(round((gy + 1) * h / rows))))
        for gx in range(cols):
            x0 = min(w - 1, max(0, int(round(gx * w / cols))))
            x1 = min(w, max(x0 + 1, int(round((gx + 1) * w / cols))))
            row.append(_r(float(y[y0:y1, x0:x1].mean()), 3))
        values.append(row)
    return values


def _saliency(rgb: np.ndarray, mag: np.ndarray) -> dict[str, Any]:
    h, w = mag.shape
    total = float(mag.sum())
    if total <= 1e-12:
        return {
            "centroid": [0.5, 0.5],
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "edge_density": 0.0,
            "peak": 0.0,
        }
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float((mag * xs).sum() / total) / max(1, w - 1)
    cy = float((mag * ys).sum() / total) / max(1, h - 1)

    threshold = float(np.quantile(mag, 0.90))
    strong = mag >= max(threshold, 1e-9)
    if bool(strong.any()):
        sy, sx = np.nonzero(strong)
        x0, x1 = float(sx.min()) / max(1, w), float(sx.max() + 1) / max(1, w)
        y0, y1 = float(sy.min()) / max(1, h), float(sy.max() + 1) / max(1, h)
    else:
        x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    return {
        "centroid": [_r(min(1.0, max(0.0, cx))), _r(min(1.0, max(0.0, cy)))],
        "bbox": [_r(x0), _r(y0), _r(x1), _r(y1)],
        "edge_density": _r(float((mag > EDGE_THRESHOLD).mean())),
        "peak": _r(float(mag.max())),
    }


def _crop(rgb: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Crop by normalised [x0, y0, x1, y1] with at least one pixel."""
    h, w = rgb.shape[:2]
    x0 = int(math.floor(max(0.0, min(1.0, float(box[0]))) * w))
    y0 = int(math.floor(max(0.0, min(1.0, float(box[1]))) * h))
    x1 = int(math.ceil(max(0.0, min(1.0, float(box[2]))) * w))
    y1 = int(math.ceil(max(0.0, min(1.0, float(box[3]))) * h))
    x1 = min(w, max(x0 + 1, x1))
    y1 = min(h, max(y0 + 1, y1))
    return rgb[y0:y1, x0:x1]


def _region_stats(rgb: np.ndarray) -> dict[str, Any]:
    mag = edge_magnitude(rgb)
    pal = dominant_palette(rgb, colors=4)
    return {
        "pixels": int(rgb.shape[0] * rgb.shape[1]),
        "brightness": _r(float(luma(rgb).mean())),
        "contrast": _r(float(luma(rgb).std())),
        "edge_density": _r(float((mag > EDGE_THRESHOLD).mean())),
        "colorfulness": _r(colorfulness(rgb)),
        "palette": pal,
    }


def analyze_image(
    image: Any,
    *,
    tap: tuple[float, float] | None = None,
    grid: tuple[int, int] = (4, 4),
    max_side: int = 512,
) -> dict[str, Any]:
    """Measure a screenshot/photo and return a JSON-serialisable report.

    ``tap`` is a normalised point ``(x, y)`` in ``[0, 1]``; a focus crop of 26%
    of the shorter side (minimum 8 px) is measured around it. Out-of-range taps
    are clamped and flagged, never silently ignored.
    """
    original = load_rgb_array(image)
    rgb = _resize_for_analysis(original, max_side=max_side)
    h, w = rgb.shape[:2]
    y = luma(rgb)
    mag = edge_magnitude(rgb)
    sal = _saliency(rgb, mag)

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "source": {
            "width": int(original.shape[1]),
            "height": int(original.shape[0]),
            "analyzed_width": int(w),
            "analyzed_height": int(h),
            "aspect": _r(float(original.shape[1]) / max(1.0, float(original.shape[0])), 4),
            "decoded_pixels": int(original.shape[0] * original.shape[1]),
            "fingerprint_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
        },
        "global": {
            "brightness": _r(float(y.mean())),
            "contrast": _r(float(y.std())),
            "colorfulness": _r(colorfulness(rgb)),
            "edge_density": sal["edge_density"],
            "dark_fraction": _r(float((y < 0.20).mean())),
            "bright_fraction": _r(float((y > 0.80).mean())),
            "palette": dominant_palette(rgb),
        },
        "layout": {
            "grid": list(grid),
            "luma_grid": _grid_means(rgb, grid),
        },
        "saliency": {
            "centroid": sal["centroid"],
            "bbox": sal["bbox"],
            "peak": sal["peak"],
        },
        "heuristics": {
            # These are structural hints, explicitly not OCR or detection.
            "text_structure_hint": _r(_text_structure_hint(mag)),
            "flat_region_share": _r(float((mag <= EDGE_THRESHOLD).mean())),
        },
        "focus": None,
    }

    if tap is not None:
        tx, ty = float(tap[0]), float(tap[1])
        clamped_x = min(1.0, max(0.0, tx))
        clamped_y = min(1.0, max(0.0, ty))
        half = max(0.08, 0.13)
        crop = _crop(rgb, (clamped_x - half, clamped_y - half, clamped_x + half, clamped_y + half))
        stats = _region_stats(crop)
        stats.update(
            {
                "tap": [_r(clamped_x, 4), _r(clamped_y, 4)],
                "tap_input": [_r(tx, 4), _r(ty, 4)],
                "clamped": bool(clamped_x != tx or clamped_y != ty),
                "box": [
                    _r(max(0.0, clamped_x - half), 4),
                    _r(max(0.0, clamped_y - half), 4),
                    _r(min(1.0, clamped_x + half), 4),
                    _r(min(1.0, clamped_y + half), 4),
                ],
            }
        )
        report["focus"] = stats

    return report


def _text_structure_hint(mag: np.ndarray) -> float:
    """Heuristic: share of rows with repeated mid-strength horizontal structure.

    Text lines produce many short horizontal edges at a stable height. This is a
    structural signal only; it must never be reported as recognised text.
    """
    if mag.shape[0] < 4:
        return 0.0
    row_energy = (mag > EDGE_THRESHOLD).mean(axis=1)
    active = row_energy > max(0.02, float(row_energy.mean()))
    transitions = np.abs(np.diff(active.astype(np.int8)))
    return float(transitions.sum()) / max(1.0, float(mag.shape[0]))


def analyze_paths(paths: Sequence[str | Path], **kwargs: Any) -> list[dict[str, Any]]:
    """Analyse several files in order (used by the verification stage)."""
    return [analyze_image(p, **kwargs) for p in paths]


__all__ = [
    "EDGE_THRESHOLD",
    "SCHEMA_VERSION",
    "analyze_image",
    "analyze_paths",
    "colorfulness",
    "dominant_palette",
    "edge_magnitude",
    "load_rgb",
    "load_rgb_array",
    "luma",
]
