"""Regression & security tests for compile quality parity, vision, research, swarm worktree, and TradeOra bridge."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from integrations.spreadwerk.tradeora_bridge import TradeOraBridge
from tests.test_compiler_compile import build_tiny_hf
from tools.eval_compile_quality import evaluate_compile_parity
from tools.research.academic import (
    AcademicRecord,
    UnverifiedCitationError,
    VerifiedCitationLedger,
    extract_citation_ids,
    normalize_citation_id,
)
from tools.vision.vision_bridge import PayloadTooLargeError, encode_media_ref, inspect_image_file


class PlatformSubsystemsTests(unittest.TestCase):
    def test_compile_quality_parity_q4_and_f32(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="exynova_eval_par_"))
        try:
            hf = build_tiny_hf(tmp / "tiny_hf")
            res_f32 = evaluate_compile_parity(hf, quant="f32", gen_tokens=4)
            self.assertTrue(res_f32["ok"])
            self.assertGreater(res_f32["layer0_wq_cosine"], 0.999)
            self.assertTrue(res_f32["container_verified"])
            if res_f32["cpp_vs_reference_exact_match"] is not None:
                self.assertTrue(res_f32["cpp_vs_reference_exact_match"])

            res_q4 = evaluate_compile_parity(hf, quant="q4_0", gen_tokens=4)
            self.assertGreater(res_q4["layer0_wq_cosine"], 0.95)
            if res_q4["cpp_vs_reference_exact_match"] is not None:
                self.assertTrue(res_q4["cpp_vs_reference_exact_match"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_tradeora_bridge_enforces_strict_paper_only(self) -> None:
        with self.assertRaises(PermissionError):
            TradeOraBridge(allow_costs=True)
        with self.assertRaises(PermissionError):
            TradeOraBridge(execution_authority="LIVE")
        with self.assertRaises(PermissionError):
            TradeOraBridge(host="192.168.1.50")

        bridge = TradeOraBridge(port=8765)
        self.assertEqual(bridge.mode, "PAPER_ONLY")
        with self.assertRaises(PermissionError):
            bridge._validate_request("POST", "/v1/broker/order", {"mode": "LIVE"})
        with self.assertRaises(PermissionError):
            bridge._validate_request("GET", "/v1/../etc/passwd", None)
        method, norm_path = bridge._validate_request("GET", "/v1/health", None)
        self.assertEqual(method, "GET")
        self.assertEqual(norm_path, "/v1/health")

    def test_vision_bridge_inspects_branding_png_and_enforces_size_limit(self) -> None:
        logo = Path(__file__).resolve().parents[1] / "assets" / "branding" / "exynova_logo.png"
        if logo.is_file():
            meta = inspect_image_file(logo)
            self.assertEqual(meta.width, 1024)
            self.assertEqual(meta.height, 1024)
            with self.assertRaises(PayloadTooLargeError):
                encode_media_ref(logo, max_bytes=1024)

    def test_research_citation_ledger_rejects_fabricated_ids(self) -> None:
        self.assertEqual(normalize_citation_id("https://doi.org/10.1000/XYZ"), "doi:10.1000/xyz")
        ids = extract_citation_ids("See arXiv:2401.12345v2 and doi:10.1145/1234567.")
        self.assertIn("arxiv:2401.12345", ids)
        self.assertIn("doi:10.1145/1234567", ids)

        ledger = VerifiedCitationLedger()
        ledger.register_many([AcademicRecord(citation_id="arxiv:2401.12345", source="arxiv", title="Test Paper")])
        res = ledger.verify_claim("Grounded in arXiv:2401.12345.")
        self.assertTrue(res["verified"])
        with self.assertRaises(UnverifiedCitationError):
            ledger.verify_claim("Hallucinated arXiv:9999.99999.")


if __name__ == "__main__":
    unittest.main()
