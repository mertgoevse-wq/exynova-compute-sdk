"""Tests for the deterministic procedural art generator and GIF animation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from tools.art.animate import save_gif, save_video
from tools.art.procedural_synth import STYLES, prompt_seed, synth, synth_frames, synth_png


class ProceduralSynthTests(unittest.TestCase):
    def test_same_inputs_are_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = synth_png("aurora over a dark bay", Path(tmp) / "a.png", 96, 96, style="aurora", seed=3)
            b = synth_png("aurora over a dark bay", Path(tmp) / "b.png", 96, 96, style="aurora", seed=3)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            img = np.asarray(Image.open(a).convert("RGB"))
            self.assertEqual(img.shape, (96, 96, 3))
            self.assertGreater(int(img.std()), 2)

    def test_prompts_and_styles_differ(self):
        a = synth("ember city at dusk", 64, 64, style="ember")
        b = synth("ember city at dusk", 64, 64, style="ocean")
        c = synth("a different prompt", 64, 64, style="ember")
        self.assertFalse(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertNotEqual(prompt_seed("x", "ember", 1), prompt_seed("x", "ember", 2))

    def test_all_styles_render_valid_pixels(self):
        for style in STYLES:
            img = synth(f"test {style}", 64, 64, style=style)
            self.assertEqual(img.dtype, np.uint8)
            self.assertEqual(img.shape, (64, 64, 3))
            self.assertTrue(np.all(np.isfinite(img)))
            self.assertGreater(int(img.max()), 20)

    def test_animation_advances_phase_without_flicker(self):
        frames = synth_frames("tidal neon horizon", frames=6, width=80, height=80, style="ocean", seed=1)
        self.assertEqual(len(frames), 6)
        self.assertFalse(np.array_equal(frames[0], frames[1]))
        self.assertFalse(np.array_equal(frames[0], frames[-1]))
        # Adjacent frames must stay structurally close (coherent animation).
        diff = np.abs(frames[0].astype(np.int16) - frames[1].astype(np.int16)).mean()
        self.assertLess(float(diff), 40.0)

    def test_gif_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = synth_frames("glass canyon", frames=5, width=80, height=64, style="mono")
            meta = save_gif(frames, Path(tmp) / "loop.gif", duration_ms=50)
            self.assertEqual(meta["frames"], 5)
            self.assertEqual((meta["width"], meta["height"]), (80, 64))
            self.assertGreater(meta["bytes"], 1000)
            with Image.open(meta["path"]) as im:
                self.assertEqual(getattr(im, "n_frames", 1), 5)
                self.assertEqual(im.size, (80, 64))

    def test_video_reports_absence_honestly(self):
        frames = synth_frames("short", frames=2, width=64, height=64)
        result = save_video(frames, Path(tempfile.gettempdir()) / "exynova_art_probe.mp4", fps=12)
        # Either ffmpeg encoded a real file, or the result says unavailable/failed.
        if result["status"] == "ok":
            self.assertTrue(Path(result["path"]).is_file())
            self.assertGreater(result["bytes"], 100)
        else:
            self.assertIsNone(result["path"])
            self.assertIn(result["status"], ("unavailable", "failed"))
            self.assertTrue(result["reason"])


if __name__ == "__main__":
    unittest.main()
