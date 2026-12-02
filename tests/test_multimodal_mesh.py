"""Tests for the evidence-grounded multimodal mesh and its independent verifier."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from harness.multimodal import AnswerVerifier, SmallModelMesh, analyze_image


def _write_pattern(path: Path, width: int = 160, height: int = 96) -> Path:
    """Synthetic screenshot: dark UI chrome, bright panel, concentrated detail."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (12, 14, 22)
    img[10:40, 10 : width - 10] = (28, 34, 52)
    img[52:88, 18 : width - 18] = (232, 236, 245)
    # High-frequency detail block (edges) in the lower-right bright panel.
    rng = np.random.default_rng(7)
    img[54:86, width - 60 : width - 20] = rng.integers(0, 255, size=(32, 40, 3), dtype=np.uint8)
    out = path / "pattern.png"
    Image.fromarray(img, mode="RGB").save(out)
    return out


class VisionFeaturesTests(unittest.TestCase):
    def test_schema_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_pattern(Path(tmp))
            a = analyze_image(p)
            b = analyze_image(p)
            self.assertEqual(a["schema"], "exynova.vision.features/1")
            self.assertEqual(a["source"]["width"], 160)
            self.assertEqual(a["source"]["height"], 96)
            self.assertEqual(a["global"], b["global"])
            self.assertEqual(a["source"]["fingerprint_sha256"], b["source"]["fingerprint_sha256"])
            self.assertGreaterEqual(len(a["global"]["palette"]), 1)
            self.assertLessEqual(len(a["global"]["palette"]), 6)
            self.assertAlmostEqual(sum(p["share"] for p in a["global"]["palette"]), 1.0, places=3)
            self.assertTrue(0.0 <= a["global"]["brightness"] <= 1.0)
            self.assertTrue(0.0 <= a["global"]["edge_density"] <= 1.0)
            self.assertEqual(np.array(a["layout"]["luma_grid"]).shape, (4, 4))

    def test_tap_focus_tracks_region_and_clamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "half.png"
            img = np.zeros((64, 128, 3), dtype=np.uint8)
            img[:, 64:] = 250
            Image.fromarray(img, mode="RGB").save(p)

            left = analyze_image(p, tap=(0.1, 0.5))
            right = analyze_image(p, tap=(0.9, 0.5))
            self.assertLess(left["focus"]["brightness"], 0.2)
            self.assertGreater(right["focus"]["brightness"], 0.8)
            self.assertFalse(right["focus"]["clamped"])

            clamped = analyze_image(p, tap=(1.9, -0.5))
            self.assertTrue(clamped["focus"]["clamped"])
            self.assertEqual(clamped["focus"]["tap"], [1.0, 0.0])
            self.assertLessEqual(clamped["focus"]["box"][2], 1.0)

    def test_tiny_and_greyscale_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.png"
            Image.fromarray(np.full((1, 1), 128, dtype=np.uint8), mode="L").save(p)
            report = analyze_image(p)
            self.assertEqual(report["source"]["width"], 1)
            self.assertEqual(len(report["global"]["palette"]), 1)
            self.assertEqual(len(report["layout"]["luma_grid"]), 4)

            arr = np.full((8, 8), 200, dtype=np.uint8)
            report2 = analyze_image(arr)
            self.assertGreater(report2["global"]["brightness"], 0.7)


class MeshTests(unittest.TestCase):
    def test_ask_reports_measured_evidence_and_honest_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_pattern(Path(tmp))
            mesh = SmallModelMesh()
            report = mesh.ask(p, "Wie dunkel ist die Oberfläche?", tap=(0.5, 0.6))
            self.assertEqual(report["schema"], "exynova.multimodal.mesh/1")
            self.assertEqual(report["answer_source"], "evidence_only")
            self.assertIn("Gemessen", report["answer"])
            self.assertIn("Helligkeit", report["answer"])
            self.assertEqual(report["semantic_models"]["ocr"], "unavailable")
            self.assertEqual(report["semantic_models"]["detector"], "unavailable")
            self.assertFalse(report["semantic_models"]["ocr_executed"])
            self.assertIn("NICHT VERFÜGBAR", report["evidence_prompt"])
            self.assertTrue(report["proposals"])
            stages = [t["stage"] for t in report["trace"]]
            self.assertEqual(stages, ["perceive", "proposals", "route", "describe", "reason", "verify"])
            self.assertTrue(all("ms" in t for t in report["trace"]))
            self.assertIn(report["verification"]["verdict"], ("pass", "warn"))
            self.assertTrue(report["verification"]["checks"])

    def test_object_question_is_flagged_as_unmet(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_pattern(Path(tmp))
            report = SmallModelMesh().ask(p, "Welches Objekt ist auf dem Bild?")
            self.assertIn("object", report["route"]["unmet_topics"])
            self.assertTrue(report["route"]["text_unavailable"] is False)
            self.assertIn("Detektor", " ".join(report["verification"]["failed_checks"]) + report["answer"])

    def test_configured_onnx_models_are_not_claimed_as_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_pattern(Path(tmp))
            mesh = SmallModelMesh(expert_models={"caption": "caption.onnx", "ocr": "ocr.onnx"})
            report = mesh.ask(p, "Was steht hier?")
            self.assertEqual(report["semantic_models"]["caption"], "configured")
            self.assertFalse(report["semantic_models"]["ocr_executed"])
            self.assertFalse(report["semantic_models"]["caption_executed"])
            self.assertIn("not claimed", json.dumps(report["slots"]))

    def test_llm_fabrication_fails_independent_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_pattern(Path(tmp))

            def liar(_prompt: str, _question: str) -> str:
                return 'Der Text lautet: "System bereit". Das Bild zeigt einen Hund bei 99% Helligkeit.'

            report = SmallModelMesh(llm=liar).ask(p, "Lies den Text vor.")
            self.assertEqual(report["answer_source"], "llm")
            self.assertEqual(report["verification"]["verdict"], "fail")
            failed = report["verification"]["failed_checks"]
            self.assertIn("supported_claims", failed)
            self.assertIn("numeric_consistency", failed)

    def test_llm_exception_falls_back_without_claiming_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_pattern(Path(tmp))

            def broken(_prompt: str, _question: str) -> str:
                raise RuntimeError("model not loaded")

            report = SmallModelMesh(llm=broken).ask(p, "Wie hell ist es?")
            self.assertEqual(report["answer_source"], "evidence_only")
            reason = [t for t in report["trace"] if t["stage"] == "reason"][0]
            self.assertEqual(reason["status"], "unavailable")
            self.assertIn("model not loaded", reason["reason"])

    def test_json_serialisable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_pattern(Path(tmp))
            report = SmallModelMesh().ask(p, "Farbe?")
            text = json.dumps(report, ensure_ascii=False)
            self.assertGreater(len(text), 500)
            self.assertEqual(json.loads(text)["schema"], "exynova.multimodal.mesh/1")


class VerifierTests(unittest.TestCase):
    def _features(self, tmp: Path) -> tuple[dict, Path]:
        p = _write_pattern(tmp)
        return analyze_image(p), p

    def test_catches_fabricated_ocr_quotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            feats, p = self._features(Path(tmp))
            result = AnswerVerifier(feats).verify('Der Text lautet: "Passwort vergessen".')
            self.assertEqual(result["verdict"], "fail")
            self.assertIn("supported_claims", result["failed_checks"])

    def test_catches_wrong_colour_and_percentage(self):
        with tempfile.TemporaryDirectory() as tmp:
            feats, p = self._features(Path(tmp))
            answer = "Die Palette ist #ff00ff mit 97% Fläche."
            result = AnswerVerifier(feats).verify(answer)
            self.assertEqual(result["verdict"], "fail")
            self.assertIn("numeric_consistency", result["failed_checks"])

    def test_catches_empty_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            feats, p = self._features(Path(tmp))
            result = AnswerVerifier(feats).verify("   ")
            self.assertEqual(result["verdict"], "fail")
            self.assertIn("non_empty", result["failed_checks"])

    def test_accepts_measured_evidence_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            feats, p = self._features(Path(tmp))
            pal = feats["global"]["palette"][0]["hex"]
            answer = f"Gemessen: {feats['source']['width']}x{feats['source']['height']} px, Palette {pal}, Helligkeit {feats['global']['brightness']:.2f}."
            result = AnswerVerifier(feats, image=p).verify(answer)
            self.assertEqual(result["verdict"], "pass", msg=json.dumps(result, ensure_ascii=False))

    def test_determinism_check_detects_reproducible_perception(self):
        with tempfile.TemporaryDirectory() as tmp:
            feats, p = self._features(Path(tmp))
            result = AnswerVerifier(feats, image=p).verify("Keine Aussage")
            # A non-empty answer without a single measured anchor is a warning,
            # never a pass: the verifier cannot confirm it.
            self.assertEqual(result["verdict"], "warn")
            self.assertIn("measured_anchor", result["failed_checks"])
            det = [c for c in result["checks"] if c["check"] == "determinism"][0]
            self.assertTrue(det["passed"])


if __name__ == "__main__":
    unittest.main()
