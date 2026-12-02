"""Tests for the desktop split: skills state and the desktop chat handler."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from windows.controllers.chat_controller import DesktopChatServices, handle_desktop_chat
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


if __name__ == "__main__":
    unittest.main()
