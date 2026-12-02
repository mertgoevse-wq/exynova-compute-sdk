"""Tests for the desktop split: skills state, chat handler, REA, and compiler endpoints."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from compiler.exynova_compile.pipeline import compile_model
from contracts.v1 import check_workspace_path_safe
from tests.test_compiler_compile import build_tiny_hf
from tools import nnc_inspect
from windows import exynova_desktop
from windows.controllers.chat_controller import DesktopChatServices, handle_desktop_chat
from windows.controllers.converter_controller import (
    ConverterServices,
    emit_ncp_v26_payload,
    export_gguf_payload,
    inspect_rea_payload,
)
from windows.controllers.studio_controller import save_user_skills_action, skills_state


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class SkillsStateTests(unittest.TestCase):
    def _root(self, tmp: str) -> Path:
        root = Path(tmp)
        _write(
            root / "skills" / "builtin_skills.json",
            {
                "schema_version": 1,
                "skills": [
                    {"id": "code-review", "name": "Code Review", "category": "dev"},
                    {"id": "pytest", "name": "Pytest", "category": "test"},
                ],
            },
        )
        return root

    def test_state_reads_builtin_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            state = skills_state(root)
            self.assertEqual(state["active_count"], 2)
            self.assertEqual([s["id"] for s in state["skills"]], ["code-review", "pytest"])

    def test_toggle_install_delete_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            toggled = save_user_skills_action({"action": "toggle", "id": "pytest", "enabled": False}, root)
            self.assertEqual(toggled["active_count"], 1)
            self.assertEqual(
                json.loads((root / "local_artifacts" / "user_skills.json").read_text())["disabled_ids"],
                ["pytest"],
            )
            installed = save_user_skills_action(
                {"action": "install", "id": "my-skill", "name": "My Skill"}, root
            )
            self.assertEqual(installed["active_count"], 2)
            self.assertIn("my-skill", [s["id"] for s in installed["skills"]])
            deleted = save_user_skills_action({"action": "delete", "id": "my-skill"}, root)
            self.assertNotIn("my-skill", [s["id"] for s in deleted["skills"]])
            self.assertEqual(deleted["active_count"], 1)

    def test_unknown_action_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            res = save_user_skills_action({"action": "explode"}, root)
            self.assertFalse(res["ok"])
            self.assertIn("Unknown skills action", res["error"])


class BuiltinCatalogTests(unittest.TestCase):
    def test_skill_md_catalog_is_surfaced_and_injected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "skills" / "builtin_skills.json",
                {"schema_version": 1, "skills": []},
            )
            # The loader reads the real repo built-ins; the empty directory only
            # opts this temp root into the merge, so toggles stay in the temp dir.
            (root / "extensions" / "skills" / "builtin").mkdir(parents=True)
            state = skills_state(root)
            skill = next(s for s in state["skills"] if s["id"] == "llm-runtime-tuner")
            self.assertEqual(skill["name"], "Q8 KV & mmap Tuner")
            self.assertTrue(skill["enabled"])
            self.assertIn("--kv-q8", skill["prompt_injection"])
            self.assertIn("--mmap-advice sequential", skill["prompt_injection"])
            self.assertIn("MADV_RANDOM", skill["prompt_injection"])
            off = save_user_skills_action(
                {"action": "toggle", "id": "llm-runtime-tuner", "enabled": False}, root
            )
            skill = next(s for s in off["skills"] if s["id"] == "llm-runtime-tuner")
            self.assertFalse(skill["enabled"])
            skill_md = (
                Path(__file__).resolve().parents[1]
                / "extensions"
                / "skills"
                / "builtin"
                / "llm-runtime-tuner"
                / "SKILL.md"
            )
            self.assertTrue(skill_md.is_file())


class DesktopChatTests(unittest.TestCase):
    def _services(self, root: Path, *, cli: Path | None = None) -> DesktopChatServices:
        return DesktopChatServices(
            root_dir=root,
            local_artifacts=root / "local_artifacts",
            app_report_file=root / "local_artifacts" / "app.json",
            bench_results_file=root / "local_artifacts" / "bench.json",
            find_cli=lambda: cli,
            list_models=lambda: [],
            skills_state=lambda: {"ok": True, "skills": []},
        )

    def test_empty_prompt_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = handle_desktop_chat({"prompt": "  "}, self._services(Path(tmp)))
            self.assertFalse(res["ok"])
            self.assertIn("Empty prompt", res["error"])

    def test_local_mode_reports_telemetry_without_fake_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "local_artifacts" / "app.json",
                {
                    "probe": {
                        "vulkan": {"device": "Xclipse 540", "subgroup_size": "128"},
                        "enn": {"version": "ENN 2.3.30", "status": "ok"},
                    },
                    "gpu_bench": {"gpu_gflops": 182.4, "gpu_p50_us": 71.2},
                    "npu_test": {"exec_ms": 7.63, "ret_name": "SRIB_HumanSeg"},
                },
            )
            res = handle_desktop_chat(
                {"prompt": "Status?", "mode": "local", "persona": "codex"},
                self._services(root),
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "local")
            self.assertIn("Xclipse 540", res["reply"])
            self.assertIn("SRIB_HumanSeg", res["reply"])
            self.assertIn("no synthetic benchmark numbers", res["thought"])

    def test_exyllm_without_cli_fails_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = handle_desktop_chat(
                {"prompt": "hi", "mode": "exyllm"},
                self._services(Path(tmp)),
            )
            self.assertFalse(res["ok"])
            self.assertIn("not built yet", res["error"])

    def test_gateway_rejects_invalid_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = handle_desktop_chat(
                {"prompt": "hi", "mode": "gateway", "gateway_url": "file:///etc/passwd"},
                self._services(Path(tmp)),
            )
            self.assertFalse(res["ok"])
            self.assertIn("http:// or https://", res["error"])

    def test_path_escape_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = handle_desktop_chat(
                {"prompt": "hi", "mode": "exyllm", "model_path": "../../outside.exyllm"},
                self._services(Path(tmp), cli=Path("does-not-exist")),
            )
            self.assertFalse(res["ok"])
            self.assertIn("Unsafe workspace path", res["error"])


class ReaAndCompilerControllerTests(unittest.TestCase):
    def _converter_services(self, root: Path) -> ConverterServices:
        def resolve_path(raw: str) -> Path:
            ok, resolved = check_workspace_path_safe(root, raw)
            if not ok:
                raise ValueError(f"Unsafe workspace path blocked ({resolved}): {raw}")
            return Path(resolved)

        return ConverterServices(
            root_dir=root,
            local_artifacts=root / "local_artifacts",
            model_to_nnc_script=root / "tools" / "model_to_nnc.py",
            list_nnc_files=lambda: [],
            resolve_path=resolve_path,
        )

    def _build_temp_v4(self, root: Path) -> Path:
        hf_dir = build_tiny_hf(root / "hf_tiny")
        v4_path = root / "local_artifacts" / "models" / "tiny.exyllm"
        v4_path.parent.mkdir(parents=True, exist_ok=True)
        compile_model(hf_dir, v4_path, quant="q4_0", verify=True)
        return v4_path

    def test_rea_inspects_workspace_artifact_and_blocks_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside_tmp:
            root = Path(tmp)
            v4_path = self._build_temp_v4(root)
            outside_file = Path(outside_tmp) / "secret.exyllm"
            outside_file.write_bytes(v4_path.read_bytes())

            services = self._converter_services(root)
            res = inspect_rea_payload(
                {"path": "local_artifacts/models/tiny.exyllm", "verify": True},
                services,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["report"]["format"], "exyllm-v4")
            self.assertTrue(res["report"]["verified"])
            self.assertIn("ExyNova REA Inspection Report", res["markdown"])

            traversal = inspect_rea_payload({"path": "../../outside.gguf"}, services)
            self.assertFalse(traversal["ok"])
            self.assertEqual(traversal["status"], 403)
            self.assertIn("Unsafe workspace path", traversal["error"])

            outside = inspect_rea_payload({"path": str(outside_file)}, services)
            self.assertFalse(outside["ok"])
            self.assertEqual(outside["status"], 403)

    def test_ncp_emit_and_export_gguf_inside_workspace_and_block_outside(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside_tmp:
            root = Path(tmp)
            self._build_temp_v4(root)
            services = self._converter_services(root)

            ncp_res = emit_ncp_v26_payload(
                {
                    "source_path": "local_artifacts/models/tiny.exyllm",
                    "output_path": "local_artifacts/tiny_ncp26.nnc",
                },
                services,
            )
            self.assertTrue(ncp_res["ok"])
            self.assertIs(ncp_res["isa_verified"], False)
            self.assertEqual(ncp_res["hdr_version"], 26)
            self.assertTrue(ncp_res["magic2_valid"])
            out_nnc = root / "local_artifacts" / "tiny_ncp26.nnc"
            self.assertTrue(out_nnc.is_file())
            parsed = nnc_inspect.parse_nnc(out_nnc)
            self.assertEqual(parsed["magic"], "ENNC")
            self.assertTrue(parsed["ncp_sections"])
            self.assertEqual(parsed["ncp_sections"][0]["hdr_version"], 26)

            gguf_res = export_gguf_payload(
                {
                    "exyllm_path": "local_artifacts/models/tiny.exyllm",
                    "output_path": "local_artifacts/tiny_exported.gguf",
                },
                services,
            )
            self.assertTrue(gguf_res["ok"])
            self.assertEqual(gguf_res["version"], 3)
            out_gguf = root / "local_artifacts" / "tiny_exported.gguf"
            self.assertTrue(out_gguf.is_file())
            self.assertEqual(out_gguf.read_bytes()[:4], b"GGUF")

            # Also verify REA inspects the newly emitted .nnc and exported .gguf
            rea_nnc = inspect_rea_payload({"path": "local_artifacts/tiny_ncp26.nnc"}, services)
            self.assertTrue(rea_nnc["ok"])
            self.assertEqual(rea_nnc["report"]["format"], "samsung_ennc")

            rea_gguf = inspect_rea_payload({"path": "local_artifacts/tiny_exported.gguf"}, services)
            self.assertTrue(rea_gguf["ok"])
            self.assertEqual(rea_gguf["report"]["format"], "gguf")

            outside_out = Path(outside_tmp) / "evil.nnc"
            bad_ncp = emit_ncp_v26_payload(
                {
                    "source_path": "local_artifacts/models/tiny.exyllm",
                    "output_path": str(outside_out),
                },
                services,
            )
            self.assertFalse(bad_ncp["ok"])
            self.assertEqual(bad_ncp["status"], 403)
            self.assertIs(bad_ncp["isa_verified"], False)

            bad_gguf = export_gguf_payload(
                {
                    "exyllm_path": "../escape.exyllm",
                    "output_path": "local_artifacts/never.gguf",
                },
                services,
            )
            self.assertFalse(bad_gguf["ok"])
            self.assertEqual(bad_gguf["status"], 403)

    def test_http_endpoints_and_static_ui_card(self) -> None:
        html_path = Path(__file__).resolve().parents[1] / "windows" / "static" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        self.assertIn("Compiler &amp; REA Lab", html)
        self.assertIn("/api/rea", html)
        self.assertIn("/api/compiler/ncp-emit", html)
        self.assertIn("/api/compiler/export-gguf", html)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_temp_v4(root)
            with (
                mock.patch.object(exynova_desktop, "ROOT_DIR", root),
                mock.patch.object(exynova_desktop, "LOCAL_ARTIFACTS", root / "local_artifacts"),
                mock.patch.object(exynova_desktop, "MODEL_TO_NNC_SCRIPT", root / "tools" / "model_to_nnc.py"),
            ):
                srv = ThreadingHTTPServer(("127.0.0.1", 0), exynova_desktop.ExyNovaRequestHandler)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                base = f"http://127.0.0.1:{port}"
                headers = {
                    "Content-Type": "application/json",
                    "X-ExyNova-Token": exynova_desktop.DESKTOP_CSRF_TOKEN,
                }
                try:
                    req = urllib.request.Request(
                        f"{base}/api/rea",
                        data=json.dumps({"path": "local_artifacts/models/tiny.exyllm"}).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as r:
                        self.assertEqual(r.status, 200)
                        body = json.loads(r.read().decode("utf-8"))
                        self.assertTrue(body["ok"])
                        self.assertEqual(body["report"]["format"], "exyllm-v4")

                    bad_req = urllib.request.Request(
                        f"{base}/api/rea",
                        data=json.dumps({"path": "../../etc/passwd"}).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(bad_req, timeout=5)
                    self.assertEqual(ctx.exception.code, 403)
                    ctx.exception.close()

                    ncp_req = urllib.request.Request(
                        f"{base}/api/compiler/ncp-emit",
                        data=json.dumps({
                            "source_path": "local_artifacts/models/tiny.exyllm",
                            "output_path": "local_artifacts/http_ncp.nnc",
                        }).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(ncp_req, timeout=10) as r:
                        self.assertEqual(r.status, 200)
                        ncp_body = json.loads(r.read().decode("utf-8"))
                        self.assertTrue(ncp_body["ok"])
                        self.assertIs(ncp_body["isa_verified"], False)

                    gguf_req = urllib.request.Request(
                        f"{base}/api/compiler/export-gguf",
                        data=json.dumps({
                            "exyllm_path": "local_artifacts/models/tiny.exyllm",
                            "output_path": "local_artifacts/http_export.gguf",
                        }).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(gguf_req, timeout=10) as r:
                        self.assertEqual(r.status, 200)
                        gguf_body = json.loads(r.read().decode("utf-8"))
                        self.assertTrue(gguf_body["ok"])
                        self.assertEqual(gguf_body["version"], 3)
                finally:
                    srv.shutdown()
                    srv.server_close()


if __name__ == "__main__":
    unittest.main()
