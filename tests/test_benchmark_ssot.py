"""Tests for the single-source benchmark SSOT and its generated docs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.sync_benchmark_docs import (
    EVIDENCE_FIELDS,
    check_docs,
    load_ssot,
    missing_evidence,
    render_block,
    render_runtime_table,
    validate_ssot,
    verify_evidence,
    write_docs,
)

ROOT = Path(__file__).resolve().parents[1]


class SsotTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ssot = load_ssot(ROOT)
        self.problems = validate_ssot(self.ssot)
        if self.problems:
            self.fail("SSOT is invalid: " + "; ".join(self.problems))

    def test_schema_is_consistent(self) -> None:
        self.assertEqual(self.ssot["schema_version"], "1.0.0")
        ids = [e["id"] for e in self.ssot["runtime_measurements"]]
        self.assertEqual(len(ids), len(set(ids)))
        for entry in self.ssot["runtime_measurements"]:
            model = next(
                a for a in self.ssot["compiler_artifacts"] if a["model_key"] == entry["model_key"]
            )
            self.assertIn(model["parameters"], (494032768, 1543714304, 3085938688, 7615616512))
        # The 7B GPU and 7B mmap-CPU attempts are documented as failed runs,
        # never as speedups.
        failed = [e for e in self.ssot["runtime_measurements"] if e.get("status") == "failed"]
        self.assertEqual(len(failed), 2)
        gpu = next(e for e in failed if e["backend"] == "a56-gpu")
        mmap = next(e for e in failed if e.get("mmap") is True)
        for entry in (gpu, mmap):
            self.assertIsNone(entry["decode_tok_s"])
            self.assertEqual(entry["tokens_generated"], 0)
        # mmap kept RSS far below the 4.95 GB heap peak of the verified CPU run.
        self.assertLess(mmap["peak_rss_mb"], 2000)

    def test_gpu_cpu_ratios_match_evidence(self) -> None:
        for model_key in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b"):
            gpu = [e for e in self.ssot["runtime_measurements"] if e["model_key"] == model_key and e["backend"] == "a56-gpu" and e["tokens_generated"] == 32]
            cpu = [e for e in self.ssot["runtime_measurements"] if e["model_key"] == model_key and e["backend"] == "a56-cpu" and e["tokens_generated"] == 32]
            self.assertEqual(len(gpu), 1)
            self.assertEqual(len(cpu), 1)
            ratio = gpu[0]["decode_tok_s"] / cpu[0]["decode_tok_s"]
            self.assertGreater(ratio, 3.0)
            self.assertLess(ratio, 5.0)

    def test_docs_tables_match_ssot(self) -> None:
        self.assertEqual(check_docs(self.ssot, ROOT), [])

    def test_generated_tables_render_expected_cells(self) -> None:
        de32 = render_runtime_table(self.ssot, 32, "de")
        self.assertIn("| Qwen2.5-0.5B | 621.46 MiB | **6,36 tok/s** | 1,83 tok/s | **3,5×** |", de32)
        self.assertNotIn("7B", de32)
        en32 = render_runtime_table(self.ssot, 32, "en")
        self.assertIn("**6.36 tok/s**", en32)
        en4 = render_runtime_table(self.ssot, 4, "en")
        self.assertIn("**0.28 tok/s**", en4)
        self.assertIn("0.07 tok/s", en4)
        self.assertNotIn("not verified", en4)
        de4 = render_runtime_table(self.ssot, 4, "de")
        self.assertIn("**0,28 tok/s**", de4)
        self.assertIn("0,07 tok/s", de4)
        self.assertNotIn("nicht verifiziert", de4)

    def test_games_table_lists_both_runs_with_ms_units(self) -> None:
        en = render_block(self.ssot, "games", "en")
        self.assertIn("isolated per-frame UI telemetry (older build)", en)
        self.assertIn("25-frame in-app benchmark (current APK)", en)
        self.assertIn("0.027 ms", en)
        self.assertNotIn("tok/s", en)
        broke = {
            **self.ssot,
            "games": [
                {"mode": "Flappy GPU", "hardware": "Vulkan", "run": "run", "hz": 10}
            ],
        }
        self.assertTrue(any("avg_ms" in p for p in validate_ssot(broke)))

    def test_a56_gpu_table_lists_all_runs(self) -> None:
        table = render_block(self.ssot, "a56_gpu", "en")
        self.assertIn("Qwen2.5-7B", table)
        self.assertIn("Qwen2.5-0.5B", table)
        self.assertIn("Qwen2.5-1.5B", table)
        self.assertIn("Qwen2.5-3B", table)
        self.assertIn("0.24 tok/s", table)
        self.assertIn("5.45 tok/s", table)
        self.assertIn("2.64 tok/s", table)
        self.assertIn("0.47 tok/s", table)
        self.assertIn("Q8 KV cache", table)
        self.assertIn("mmap weights", table)
        self.assertNotIn("Exit 255", table)

    def test_a56_gpu_validation_and_evidence_semantics(self) -> None:
        bad = {
            **self.ssot,
            "a56_gpu_runs": [{"id": "x", "model": "M", "tokens": "many"}],
        }
        problems = validate_ssot(bad)
        self.assertTrue(any("condition" in p for p in problems), msg=problems)
        self.assertTrue(any("tokens" in p for p in problems), msg=problems)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "evidence").mkdir()
            rel = Path("evidence/gpu.json")
            (root / rel).write_text(
                json.dumps(
                    {
                        "ok": False,
                        "used_vulkan_gpu": True,
                        "tokens_generated": 8,
                        "decode_tok_s": 7.69,
                        "peak_rss_mb": 454.37,
                    }
                ),
                encoding="utf-8",
            )
            doc = {
                "runtime_measurements": [],
                "a56_gpu_runs": [
                    {
                        "id": "gpu",
                        "model": "Qwen2.5-0.5B",
                        "tokens": 8,
                        "decode_tok_s": 7.69,
                        "peak_rss_mb": 454.37,
                        "condition": "8 tokens",
                        "evidence": rel.as_posix(),
                    }
                ],
            }
            problems, checked = verify_evidence(doc, root, evidence_dir=Path("evidence"))
            self.assertEqual(checked, 1)
            self.assertTrue(any("ok=true" in p for p in problems), msg=problems)

    def test_write_round_trip_is_stable(self) -> None:
        from tools.sync_benchmark_docs import DOC_TARGETS, _replace_block

        for target in DOC_TARGETS:
            text = (ROOT / target["path"]).read_text(encoding="utf-8")
            for block in target["blocks"]:
                rendered = render_block(self.ssot, block, target["locale"])
                rewritten = _replace_block(text, block, rendered, path=target["path"])
                self.assertEqual(rewritten, text, msg=f"{target['path']}:{block}")

    def test_missing_markers_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "BENCHMARKS.md").write_text("no markers here\n", encoding="utf-8")
            (root / "README.md").write_text("no markers here\n", encoding="utf-8")
            problems = check_docs(self.ssot, root)
            self.assertTrue(any("BENCHMARKS.md" in p for p in problems))
            self.assertTrue(any("README.md" in p for p in problems))

    def test_evidence_cross_check_when_present(self) -> None:
        evidence_dir = ROOT / "local_artifacts" / "evidence"
        if not evidence_dir.is_dir():
            self.skipTest("local evidence directory is not present in this checkout")
        problems, checked = verify_evidence(self.ssot, ROOT)
        self.assertEqual(problems, [])
        self.assertGreater(checked, 0)
        self.assertEqual(missing_evidence(self.ssot, ROOT), [])

    def test_lost_failed_run_is_rejected(self) -> None:
        """An empty evidence JSON alone must not prove a failed run."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "evidence").mkdir()
            rel = Path("evidence/lost.json")
            (root / rel).write_text("", encoding="utf-8")
            entry = next(
                e for e in self.ssot["runtime_measurements"] if e.get("status") == "failed"
            )
            doc = {
                "runtime_measurements": [
                    {
                        **entry,
                        "evidence": rel.as_posix(),
                        "exit_code": None,
                        "telemetry": "evidence/missing-telemetry.json",
                    }
                ]
            }
            problems, checked = verify_evidence(doc, root, evidence_dir=Path("evidence"))
            self.assertEqual(checked, 1)
            self.assertTrue(any("telemetry" in p for p in problems), msg=problems)

    def test_tampered_telemetry_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "evidence").mkdir()
            rel = Path("evidence/lost.json")
            (root / rel).write_text("", encoding="utf-8")
            telemetry = Path("evidence/lost.telemetry.json")
            (root / telemetry).write_text(
                json.dumps({"ok": True, "tokens_generated": 4}), encoding="utf-8"
            )
            entry = next(
                e for e in self.ssot["runtime_measurements"] if e.get("status") == "failed"
            )
            doc = {
                "runtime_measurements": [
                    {
                        **entry,
                        "evidence": rel.as_posix(),
                        "exit_code": None,
                        "telemetry": telemetry.as_posix(),
                    }
                ]
            }
            problems, _ = verify_evidence(doc, root, evidence_dir=Path("evidence"))
            self.assertTrue(any("ok=false" in p for p in problems), msg=problems)
            self.assertTrue(any("token" in p for p in problems), msg=problems)

    def test_tampered_evidence_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = {
                "ok": True,
                "requested_backend": "gpu",
                "used_vulkan_gpu": True,
                "operator_placement": "hybrid_vulkan_matvec_cpu_1d_attn",
                "quant": "Q4_0",
                "model_mb": 619.16,
                "prompt_tokens": 5,
                "tokens_generated": 32,
                "load_ms": 6724.31,
                "ttft_ms": 837.79,
                "prefill_tok_s": 5.98,
                "decode_tok_s": 9.99,
                "peak_rss_mb": 736.58,
            }
            entry = next(
                e
                for e in self.ssot["runtime_measurements"]
                if e["id"] == "qwen2.5-0.5b-a56-gpu-32tok"
            )
            rel = Path("evidence") / "tampered.json"
            (root / "evidence").mkdir()
            (root / rel).write_text(json.dumps(record), encoding="utf-8")
            doc = {
                "runtime_measurements": [
                    {**entry, "evidence": rel.as_posix()},
                ]
            }
            problems, checked = verify_evidence(doc, root, evidence_dir=Path("evidence"))
            self.assertEqual(checked, 1)
            self.assertTrue(any("decode_tok_s" in p for p in problems))
            self.assertIn("used_vulkan_gpu", EVIDENCE_FIELDS)


class ControllerTest(unittest.TestCase):
    """Desktop Studio controllers split out of the monolithic server."""

    @classmethod
    def setUpClass(cls) -> None:
        from compiler.exynova_compile.pipeline import compile_model
        from tests.test_compiler_compile import build_tiny_hf

        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        source = cls.root / "tiny_hf"
        build_tiny_hf(source)
        models = cls.root / "local_artifacts" / "models"
        models.mkdir(parents=True)
        compile_model(source, models / "tiny.exyllm", quant="q4_0")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_catalog_lists_compiled_models(self) -> None:
        from windows.controllers import list_exyllm_models

        models = list_exyllm_models(self.root)
        self.assertEqual([m["name"] for m in models], ["tiny.exyllm"])
        self.assertGreater(models[0]["size_mb"], 0)
        self.assertEqual(models[0]["path"], "local_artifacts/models/tiny.exyllm")

    def test_catalog_civitai_is_download_only(self) -> None:
        from windows.controllers import load_civitai_summary

        civitai = self.root / "local_artifacts" / "civitai.json"
        civitai.write_text(
            json.dumps(
                {
                    "items": [
                        {
                            "id": 1,
                            "name": "Pony Diffusion V6 XL",
                            "type": "Checkpoint",
                            "nsfw": False,
                            "modelVersions": [
                                {
                                    "id": 2,
                                    "name": "v6.0",
                                    "baseModel": "SDXL 1.0",
                                    "downloadUrl": "https://example.invalid/model.safetensors",
                                    "files": [
                                        {
                                            "name": "pony.safetensors",
                                            "sizeKB": 6620000,
                                            "downloadUrl": "https://example.invalid/pony.safetensors",
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        entries = load_civitai_summary(self.root)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["execution_status"], "download_and_inspect_only")
        self.assertEqual(entries[0]["base_model"], "SDXL 1.0")
        self.assertEqual(entries[0]["files"][0]["name"], "pony.safetensors")

    def test_skills_and_rea_stay_inside_workspace(self) -> None:
        from windows.controllers import inspect_local_artifact, load_skills_summary

        skills = load_skills_summary(self.root)
        self.assertIsInstance(skills, list)
        outside = str(self.root.parent / "outside.nnc")
        with self.assertRaises(PermissionError):
            inspect_local_artifact(outside, self.root)
        inside = self.root / "selftest.nnc"
        inside.write_bytes(b"\x00" * 16)
        # A malformed container is rejected instead of being reported as valid.
        with self.assertRaises(ValueError):
            inspect_local_artifact(str(inside), self.root)


if __name__ == "__main__":
    unittest.main()
