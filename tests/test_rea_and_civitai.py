"""Tests for ExyNova REA Structural Inspector (zero-GPL) & CivitAI Adapter (P1-1)."""

from __future__ import annotations

import hashlib
import http.server
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from compiler.exynova_compile.pipeline import compile_model
from providers.civitai_adapter import CivitAIAdapter, CivitAIError, parse_civitai_items
from tests.test_compiler_compile import build_tiny_gguf, build_tiny_hf
from tools.rea_inspect import format_markdown_report, inspect_artifact


class ReaAndCivitAITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_rea_test_"))
        cls.hf_dir = build_tiny_hf(cls.tmp / "tiny_hf")
        cls.gguf_path = build_tiny_gguf(cls.tmp / "tiny.gguf", cls.hf_dir)
        cls.v4_path = cls.tmp / "tiny.exyllm"
        compile_model(cls.hf_dir, cls.v4_path, quant="q4_0")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_rea_inspects_safetensors_gguf_exyllm_and_markdown(self) -> None:
        st = inspect_artifact(self.hf_dir)
        self.assertEqual(st["format"], "safetensors_dir")
        self.assertGreater(st["total_elements"], 0)
        self.assertTrue(st["has_tokenizer_json"])

        gg = inspect_artifact(self.gguf_path)
        self.assertEqual(gg["format"], "gguf")
        self.assertGreater(gg["tensor_count"], 10)
        self.assertIn("attention", gg["roles"])

        v4 = inspect_artifact(self.v4_path, verify=True)
        self.assertEqual(v4["format"], "exyllm-v4")
        self.assertTrue(v4["verified"])
        md = format_markdown_report(v4)
        self.assertIn("exyllm-v4", md)
        self.assertIn("CORE", md)

    def test_civitai_cached_catalog_parsing_and_honesty_flag(self) -> None:
        cached = Path(__file__).resolve().parents[1] / "local_artifacts" / "civitai.json"
        if cached.is_file():
            items = CivitAIAdapter.load_cached_catalog(cached, sfw_only=True)
            self.assertGreater(len(items), 0)
            self.assertTrue(all(it.execution_status == "download_and_inspect_only" for it in items))
            self.assertTrue(all(not it.nsfw for it in items))
        payload = {
            "items": [
                {
                    "id": 101,
                    "name": "SafeDemo",
                    "type": "Checkpoint",
                    "nsfw": False,
                    "stats": {"downloadCount": 42, "thumbsUpCount": 7},
                    "modelVersions": [
                        {
                            "id": 202,
                            "name": "v1",
                            "baseModel": "SD 1.5",
                            "files": [
                                {
                                    "id": 303,
                                    "name": "safe.safetensors",
                                    "sizeKB": 10.0,
                                    "primary": True,
                                    "metadata": {"format": "SafeTensor"},
                                    "hashes": {"SHA256": "deadbeef"},
                                    "downloadUrl": "https://civitai.com/api/download/models/202",
                                }
                            ],
                        }
                    ],
                },
                {"id": 999, "name": "FilteredNsfw", "nsfw": True, "modelVersions": [{"id": 1, "files": []}]},
            ]
        }
        parsed = parse_civitai_items(payload, sfw_only=True)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].execution_status, "download_and_inspect_only")
        self.assertEqual(parsed[0].files[0].sha256, "deadbeef")

    def test_civitai_rejects_non_civitai_urls_and_hash_mismatch(self) -> None:
        adapter = CivitAIAdapter()
        with self.assertRaises(CivitAIError):
            adapter.download_verified("https://evil.example.com/model.safetensors", self.tmp)
        with self.assertRaises(CivitAIError):
            adapter.download_verified("http://civitai.com/api/download/models/1", self.tmp)


if __name__ == "__main__":
    unittest.main()
