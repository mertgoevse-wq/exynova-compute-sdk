"""Deterministic procedural image synthesis for ExyNova (no diffusion model).

This is a *procedural* generator: value-noise flow fields, gradients and
silhouettes derived from a SHA-256 seed of the prompt. It is not a diffusion or
GAN model, and the output must never be described as model-generated art.

The same ``(prompt, style, seed, size)`` always produces the same pixels, which
makes it testable and usable as an offline fallback when no image model is
installed. ``synth_frames`` advances only the flow phase, so the result animates
smoothly instead of flickering between independent images.
"""

from __future__ import annotations

import colorsys
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

SCHEMA_VERSION = "exynova.art.procedural/1"

STYLES: dict[str, dict[str, Any]] = {
    "aurora": {
        "anchors": [(0.02, 0.04, 0.10), (0.05, 0.55, 0.52), (0.45, 0.22, 0.75), (0.92, 0.96, 1.00)],
        "horizon": 0.68,
        "grain": 0.012,
        "stars": True,
        "bands": 3,
    },
    "ember": {
        "anchors": [(0.05, 0.02, 0.02), (0.55, 0.12, 0.04), (1.00, 0.55, 0.12), (1.00, 0.92, 0.70)],
        "horizon": 0.62,
        "grain": 0.020,
        "stars": False,
        "bands": 2,
    },
    "ocean": {
        "anchors": [(0.01, 0.05, 0.12), (0.02, 0.30, 0.45), (0.10, 0.72, 0.78), (0.85, 0.97, 0.98)],
        "horizon": 0.58,
        "grain": 0.010,
        "stars": False,
        "bands": 4,
    },
    "mono": {
        "anchors": [(0.03, 0.03, 0.04), (0.22, 0.23, 0.26), (0.72, 0.74, 0.78), (0.98, 0.98, 0.99)],
        "horizon": 0.66,
        "grain": 0.018,
        "stars": True,
        "bands": 2,
    },
}


def prompt_seed(prompt: str, style: str = "aurora", seed: int = 0) -> int:
    """Stable 64-bit seed from prompt, style and user seed."""
    payload = f"{prompt}\x1f{style}\x1f{int(seed)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _lattice(seed: int, size: int) -> np.ndarray:
    """Deterministic, tileable ``(size, size)`` value lattice in [0, 1)."""
    rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
    base = rng.random((size, size), dtype=np.float64)
    # Wrap one row/column so bilinear interpolation is seamless.
    return np.pad(base, ((0, 1), (0, 1)), mode="wrap")


def _smooth(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def value_noise(x: np.ndarray, y: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Bilinear value noise sampled at normalised coordinates (wraps in [0,1))."""
    size = lattice.shape[0] - 1
    fx = np.mod(x, 1.0) * size
    fy = np.mod(y, 1.0) * size
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    tx = _smooth(fx - x0)
    ty = _smooth(fy - y0)
    x1 = (x0 + 1) % size
    y1 = (y0 + 1) % size
    v00 = lattice[y0, x0]
    v10 = lattice[y0, x1]
    v01 = lattice[y1, x0]
    v11 = lattice[y1, x1]
    top = v00 * (1.0 - tx) + v10 * tx
    bottom = v01 * (1.0 - tx) + v11 * tx
    return top * (1.0 - ty) + bottom * ty


def fbm(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    octaves: int = 4,
    base_freq: float = 3.0,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> np.ndarray:
    """Fractal Brownian motion built from value noise, normalised to [0, 1]."""
    total = np.zeros_like(x, dtype=np.float64)
    amplitude = 1.0
    norm = 0.0
    freq = base_freq
    for octave in range(max(1, octaves)):
        lattice = _lattice(seed + 1013 * (octave + 1), 8)
        total += amplitude * value_noise(x * freq, y * freq, lattice)
        norm += amplitude
        amplitude *= gain
        freq *= lacunarity
    return total / max(1e-12, norm)


def _hsv_shift(rgb: Sequence[float], delta_h: float, sat_mul: float = 1.0, val_mul: float = 1.0) -> tuple[float, float, float]:
    h, s, v = colorsys.rgb_to_hsv(*[max(0.0, min(1.0, float(c))) for c in rgb[:3]])
    h = (h + delta_h) % 1.0
    s = max(0.0, min(1.0, s * sat_mul))
    v = max(0.0, min(1.0, v * val_mul))
    return colorsys.hsv_to_rgb(h, s, v)


def _palette(style: str, seed: int) -> list[tuple[float, float, float]]:
    spec = STYLES.get(style, STYLES["aurora"])
    # Hue rotation of at most +-0.06 keeps the style recognisable while making
    # different prompts distinguishable.
    delta = ((seed >> 8) % 1000) / 1000.0 * 0.12 - 0.06
    return [_hsv_shift(anchor, delta, sat_mul=1.05, val_mul=1.0) for anchor in spec["anchors"]]


def _silhouette(x: np.ndarray, seed: int, base: float, amplitude: float, octaves: int = 3) -> np.ndarray:
    """1-D fractal height profile in [0, 1] used for horizon shapes."""
    # x may be a 2-D meshgrid; the profile only varies along the width.
    x1 = x[0] if x.ndim == 2 else x
    lattice = _lattice(seed, 16)
    profile = value_noise(x1 * 2.0, np.full_like(x1, 0.37), lattice)
    for octave in range(1, octaves):
        lattice2 = _lattice(seed + 977 * octave, 16)
        profile = 0.65 * profile + 0.35 * value_noise(x1 * (2.0 ** (octave + 1)), np.full_like(x1, 0.61), lattice2)
    # Smooth the profile so the horizon reads as terrain, not noise spikes.
    kernel = np.ones(11, dtype=np.float64) / 11.0
    padded = np.pad(profile, 5, mode="edge")
    profile = np.convolve(padded, kernel, mode="valid")
    profile = (profile - profile.min()) / max(1e-9, float(profile.max() - profile.min()))
    return base + amplitude * profile


def _render(
    prompt: str,
    width: int,
    height: int,
    style: str,
    seed: int,
    phase: float,
    *,
    grain_scale: float = 1.0,
) -> np.ndarray:
    w = max(16, int(width))
    h = max(16, int(height))
    resolved_seed = prompt_seed(prompt, style, seed)
    spec = STYLES.get(style, STYLES["aurora"])
    palette = _palette(style, resolved_seed)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x = xx / max(1.0, w - 1.0)
    y = yy / max(1.0, h - 1.0)
    aspect = w / max(1.0, h)

    # --- background gradient -------------------------------------------------
    c0, c1, c2, c3 = palette
    bg_t = _smooth(np.clip(y, 0.0, 1.0))
    img = np.zeros((h, w, 3), dtype=np.float64)
    for c in range(3):
        img[:, :, c] = c0[c] * (1.0 - bg_t) + c1[c] * bg_t

    # --- flowing domain-warped field ----------------------------------------
    warp_x = x * aspect + 0.09 * math.cos(phase)
    warp_y = y + 0.09 * math.sin(phase)
    n1 = fbm(warp_x * 1.6, warp_y * 1.6, resolved_seed + 11, octaves=4, gain=0.45)
    n2 = fbm(warp_x * 2.3 + 0.4 * n1 + 0.05 * phase, warp_y * 2.3 - 0.3 * n1, resolved_seed + 29, octaves=4, gain=0.45)
    wx = x + 0.22 * (n1 - 0.5)
    wy = y + 0.22 * (n2 - 0.5)
    field = fbm(wx * 2.0, wy * 2.0 + 0.03 * phase, resolved_seed + 47, octaves=5, gain=0.42)

    band_glow = np.zeros((h, w), dtype=np.float64)
    for band in range(int(spec["bands"])):
        centre = spec["horizon"] - 0.16 - 0.11 * band
        width_b = 0.055 + 0.012 * band
        wave = 0.035 * np.sin(x * math.pi * (1.6 + 0.3 * band) + phase + band)
        band_glow += np.exp(-((y - (centre + wave)) ** 2) / (2.0 * width_b ** 2)) * (0.85 - 0.14 * band)
    band_glow = np.clip(band_glow, 0.0, 1.4)

    field_mix = np.clip(0.55 * field + 0.45 * band_glow, 0.0, 1.2)
    for c in range(3):
        img[:, :, c] = img[:, :, c] * (1.0 - field_mix) + c2[c] * field_mix * 0.9 + c3[c] * np.clip(field_mix - 0.55, 0, 1) * 0.55

    # --- radial light source -------------------------------------------------
    glow_x = 0.5 + 0.26 * math.cos(0.7 + phase * 0.35)
    glow_y = 0.34 + 0.10 * math.sin(0.4 + phase * 0.5)
    r = np.sqrt(((x - glow_x) * aspect) ** 2 + (y - glow_y) ** 2)
    halo = np.exp(-(r ** 2) / (2.0 * 0.16 ** 2)) * (0.55 + 0.06 * math.sin(phase * 2.0))
    for c in range(3):
        img[:, :, c] = img[:, :, c] + halo * c3[c] * 0.55

    # --- horizon silhouettes -------------------------------------------------
    horizon = float(spec["horizon"])
    ridge = _silhouette(x, resolved_seed + 131, base=horizon - 0.06, amplitude=0.10)
    mask_far = y > ridge
    img[mask_far] = img[mask_far] * 0.35 + np.array(c0) * 0.65

    ridge2 = _silhouette(x, resolved_seed + 313, base=horizon + 0.05, amplitude=0.07)
    mask_near = y > ridge2
    img[mask_near] = img[mask_near] * 0.18 + np.array(c0) * 0.82

    # --- stars (deterministic scatter) --------------------------------------
    if spec["stars"]:
        rng = np.random.default_rng(resolved_seed & 0xFFFFFFFF)
        count = max(12, (w * h) // 12000)
        sx = rng.integers(0, w, size=count)
        sy = rng.integers(0, max(1, int(h * (horizon - 0.04))), size=count)
        bright = rng.random(count) * 0.7 + 0.25
        for px, py, b in zip(sx, sy, bright):
            radius = 2.2 + 2.0 * b
            pad = int(math.ceil(radius * 2.2))
            y0, y1 = max(0, py - pad), min(h, py + pad + 1)
            x0, x1 = max(0, px - pad), min(w, px + pad + 1)
            if y1 <= y0 or x1 <= x0:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1]
            d2 = ((gx - px) ** 2 + (gy - py) ** 2) / (2.0 * radius ** 2)
            img[y0:y1, x0:x1] += (np.exp(-d2) * b * 0.75)[:, :, None]

    # --- vignette + grain ----------------------------------------------------
    rr = ((x - 0.5) * aspect) ** 2 + (y - 0.5) ** 2
    vignette = 1.0 - 0.55 * np.clip(rr / max(1e-9, 0.5), 0.0, 1.0)
    img *= vignette[:, :, None]

    grain_rng = np.random.default_rng((resolved_seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFF)
    grain = (grain_rng.random((h, w, 1)) - 0.5) * float(spec["grain"]) * 2.0 * grain_scale
    img = np.clip(img + grain, 0.0, 1.0)

    # Deterministic ordered dithering keeps large flat areas from banding.
    ordered = ((xx.astype(np.int64) + yy.astype(np.int64)) & 1).astype(np.float64) * (1.0 / 255.0)
    img = np.clip(img + (ordered[:, :, None] - 0.5 / 255.0), 0.0, 1.0)
    return np.rint(img * 255.0).astype(np.uint8)


def synth(
    prompt: str,
    width: int = 512,
    height: int = 512,
    style: str = "aurora",
    seed: int = 0,
) -> np.ndarray:
    """Render a deterministic ``(H, W, 3)`` uint8 image for ``prompt``."""
    return _render(prompt, width, height, style=style, seed=seed, phase=0.0)


def synth_frames(
    prompt: str,
    frames: int = 24,
    width: int = 512,
    height: int = 512,
    style: str = "aurora",
    seed: int = 0,
) -> list[np.ndarray]:
    """Render a coherent loop: only the flow phase advances between frames."""
    count = max(2, int(frames))
    out: list[np.ndarray] = []
    for i in range(count):
        phase = 2.0 * math.pi * (i / float(count))
        out.append(_render(prompt, width, height, style=style, seed=seed, phase=phase, grain_scale=1.0))
    return out


def save_png(image: np.ndarray, out_path: str | Path) -> Path:
    """Write a PNG without ancillary metadata (byte-stable for equal pixels)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(str(path), format="PNG", optimize=False)
    return path


def synth_png(
    prompt: str,
    out_path: str | Path,
    width: int = 512,
    height: int = 512,
    style: str = "aurora",
    seed: int = 0,
) -> Path:
    return save_png(synth(prompt, width, height, style=style, seed=seed), out_path)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Deterministic procedural prompt-to-image generator")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512, help="square edge in pixels (default 512)")
    ap.add_argument("--style", default="aurora", choices=sorted(STYLES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    path = synth_png(args.prompt, args.out, args.size, args.size, style=args.style, seed=args.seed)
    print(f"wrote {path} ({args.size}x{args.size}, style={args.style}, seed={args.seed})")
    return 0


__all__ = [
    "SCHEMA_VERSION",
    "STYLES",
    "fbm",
    "prompt_seed",
    "save_png",
    "synth",
    "synth_frames",
    "synth_png",
    "value_noise",
    "main",
]


if __name__ == "__main__":  # pragma: no cover - CLI path
    raise SystemExit(main())
