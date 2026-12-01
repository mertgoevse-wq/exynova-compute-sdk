"""Tests for ExyNova 9-tier MemoryStore, Skills/CommandRouter, GitHub importer, and MCP client."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extensions.mcp import (  # noqa: E402
    McpSecurityError,
    McpTimeoutError,
    StdioMcpClient,
    get_preset,
    list_presets,
    resolve_preset_command,
)
from extensions.skills import (  # noqa: E402
    CommandRouter,
    SkillInstallError,
    SkillParseError,
    build_skill_injection,
    install_skill_from_github,
    load_skills,
    parse_skill_markdown,
)
from memory import MEMORY_TIERS, MemoryStore  # noqa: E402


class MemoryStoreTest(unittest.TestCase):
    def test_all_nine_tiers_provenance_and_stats(self) -> None:
        self.assertEqual(
            MEMORY_TIERS,
            (
                "working",
                "session",
                "episodic",
                "semantic",
                "procedural",
                "preference",
                "project",
                "hardware",
                "evidence",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "memory.db"
            with MemoryStore(db_path) as store:
                for idx, tier in enumerate(MEMORY_TIERS):
                    rec = store.put(
                        tier=tier,
                        content=f"Tier {tier} verified entry #{idx}",
                        tags=[tier, "phase6"],
                        source=f"unit-test-{idx}",
                        session_id="sess-mem-01",
                        confidence=0.85,
                    )
                    self.assertEqual(rec["tier"], tier)
                    self.assertEqual(rec["source"], f"unit-test-{idx}")
                    self.assertEqual(rec["session_id"], "sess-mem-01")
                    self.assertAlmostEqual(rec["confidence"], 0.85)
                    self.assertTrue(rec["created_at"])

                stats = store.stats()
                self.assertEqual(stats["total"], 9)
                for tier in MEMORY_TIERS:
                    self.assertEqual(stats["tiers"][tier], 1)

                hw_recent = store.recent(tier="hardware", limit=5)
                self.assertEqual(len(hw_recent), 1)
                self.assertIn("hardware", hw_recent[0]["content"])

                with self.assertRaises(ValueError):
                    store.put(tier="nonexistent_tier", content="invalid")

    def test_fts5_search_like_fallback_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "memory_fts.db"
            with MemoryStore(db_path) as store:
                store.put(
                    tier="hardware",
                    content="Samsung Xclipse540 Wave64 kernel compiled; token sk-or-v1-secret1234567890",
                    tags=["gpu", "xclipse540", "ghp_ABCDEF1234567890abcdef"],
                    source="adb-probe",
                    session_id="sess-hw",
                )
                store.put(
                    tier="evidence",
                    content="ENN 2.3.30 /dev/vertex10 ret_code=0 with Bearer supersecrettoken1234",
                    tags=["npu", "enn"],
                    source="jni-runner",
                    session_id="sess-hw",
                )

                # Secret redaction on stored content and tags
                recent_hw = store.recent(tier="hardware", limit=1)[0]
                self.assertNotIn("sk-or-v1-secret1234567890", recent_hw["content"])
                self.assertIn("[REDACTED_OPENROUTER_KEY]", recent_hw["content"])
                self.assertNotIn("ghp_ABCDEF1234567890abcdef", " ".join(recent_hw["tags"]))
                self.assertIn("[REDACTED_GH_TOKEN]", recent_hw["tags"])

                recent_ev = store.recent(tier="evidence", limit=1)[0]
                self.assertNotIn("supersecrettoken1234", recent_ev["content"])
                self.assertIn("Bearer [REDACTED_TOKEN]", recent_ev["content"])

                # FTS5 word match
                fts_hits = store.search("Wave64", tier="hardware")
                self.assertEqual(len(fts_hits), 1)
                self.assertEqual(fts_hits[0]["tier"], "hardware")

                # Substring LIKE fallback (540 inside Xclipse540, vertex10 via 'rtex1')
                like_hits = store.search("rtex1", tier="evidence")
                self.assertEqual(len(like_hits), 1)
                self.assertIn("vertex10", like_hits[0]["content"])


class SkillsAndRouterTest(unittest.TestCase):
    def test_load_builtin_and_workspace_skills_with_bounded_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            custom_dir = ws / ".exynova" / "skills" / "custom-profiler"
            custom_dir.mkdir(parents=True)
            (custom_dir / "SKILL.md").write_text(
                "---\n"
                "name: Custom Profiler\n"
                "description: Workspace custom profiling skill.\n"
                "triggers:\n"
                "  - /profile\n"
                "  - '\\profile'\n"
                "  - flamegraph\n"
                "---\n\n"
                "Collect flamegraph samples with sk-ant-secretkey1234567890 redacted.\n"
                + ("Detail line.\n" * 40),
                encoding="utf-8",
            )

            skills = load_skills(workspace_root=ws)
            slugs = {s.slug for s in skills}
            self.assertTrue(
                {
                    "vibe-coder",
                    "android-hardware-lab",
                    "model-compiler",
                    "music-producer",
                    "pdf-report-writer",
                    "custom-profiler",
                }.issubset(slugs)
            )

            injected = build_skill_injection(skills, max_skills=2, max_chars=500, max_chars_per_skill=220)
            self.assertLessEqual(len(injected), 500)
            self.assertIn("<active_skills>", injected)

            # Secret inside skill body must be redacted during prompt injection
            custom_skill = [s for s in skills if s.slug == "custom-profiler"][0]
            custom_inj = build_skill_injection([custom_skill], max_skills=1, max_chars=2000)
            self.assertNotIn("sk-ant-secretkey1234567890", custom_inj)
            self.assertIn("[REDACTED_ANTHROPIC_KEY]", custom_inj)

        with self.assertRaises(SkillParseError):
            parse_skill_markdown("# Missing frontmatter\nNo YAML block here.")

    def test_slash_and_backslash_command_routing(self) -> None:
        router = CommandRouter(workspace_root=ROOT)

        expected_commands = [
            "compile",
            "bench",
            "npu",
            "vibe",
            "pdf",
            "music",
            "rea",
            "fanout",
            "doctor",
            "skills",
        ]
        for cmd in expected_commands:
            for prefix in ("/", "\\"):
                res = router.route(f"{prefix}{cmd} --target s5e8855")
                self.assertTrue(res.matched_command, msg=f"Failed routing {prefix}{cmd}")
                self.assertEqual(res.command, cmd)
                self.assertEqual(res.prefix, prefix)
                self.assertEqual(res.args, "--target s5e8855")

        compile_slash = router.route("/compile model.safetensors")
        compile_back = router.route("\\compile model.safetensors")
        self.assertEqual(compile_slash.action, "compile_model")
        self.assertEqual(compile_back.action, "compile_model")
        self.assertEqual([s.slug for s in compile_slash.active_skills], ["model-compiler"])
        self.assertEqual([s.slug for s in compile_back.active_skills], ["model-compiler"])

        skills_res = router.route("\\skills")
        self.assertIn("vibe-coder", skills_res.summary)
        self.assertIn("model-compiler", skills_res.summary)

        # Filesystem paths must not trigger command routing
        self.assertIsNone(router.parse("/usr/bin/python script.py"))
        self.assertIsNone(router.parse("\\\\server\\share\\file.txt"))


class GitHubSkillInstallerTest(unittest.TestCase):
    VALID_SKILL_MD = (
        "---\n"
        "name: Offline Demo Skill\n"
        "description: Safe fixture skill for offline installer tests.\n"
        "triggers: [demo, /demo]\n"
        "---\n\n"
        "# Demo\nRun no scripts automatically.\n"
    ).encode("utf-8")

    def test_offline_install_and_security_rejections(self) -> None:
        captured_urls: list[str] = []

        def fake_fetcher(url: str, max_bytes: int) -> bytes:
            captured_urls.append(url)
            return self.VALID_SKILL_MD

        with tempfile.TemporaryDirectory() as tmp:
            dest_root = Path(tmp) / "skills"

            # Valid owner/repo + subpath install
            info = install_skill_from_github(
                "https://github.com/example-org/agent-skills",
                skill_subpath="packs/demo-pack",
                dest_root=dest_root,
                fetcher=fake_fetcher,
            )
            self.assertEqual(info["slug"], "demo-pack")
            self.assertFalse(info["scripts_executed"])
            self.assertTrue((dest_root / "demo-pack" / "SKILL.md").is_file())
            self.assertEqual(
                captured_urls[-1],
                "https://raw.githubusercontent.com/example-org/agent-skills/main/packs/demo-pack/SKILL.md",
            )

            # Path traversal rejections
            bad_inputs = [
                ("owner/repo", "../escape"),
                ("owner/repo", "packs/../../escape"),
                ("owner/repo", "/abs/path"),
                ("owner/repo", "packs/%2e%2e/escape"),
                ("owner/repo", "packs\\win\\escape"),
                ("../evil/repo", ""),
                ("http://github.com/owner/repo", ""),
                ("https://evil.example.com/owner/repo", ""),
                ("https://github.com/owner/repo?token=1", ""),
            ]
            for repo_arg, subpath_arg in bad_inputs:
                with self.assertRaises(SkillInstallError, msg=f"Failed to block {(repo_arg, subpath_arg)}"):
                    install_skill_from_github(
                        repo_arg,
                        skill_subpath=subpath_arg,
                        dest_root=dest_root,
                        fetcher=fake_fetcher,
                    )

            # Oversized payload rejection
            with self.assertRaises(SkillInstallError):
                install_skill_from_github(
                    "example-org/big-skill",
                    dest_root=dest_root,
                    max_bytes=32,
                    fetcher=lambda url, limit: self.VALID_SKILL_MD,
                )

            # Invalid UTF-8 rejection
            with self.assertRaises(SkillInstallError):
                install_skill_from_github(
                    "example-org/binary-skill",
                    dest_root=dest_root,
                    fetcher=lambda url, limit: b"\xff\xfe\x00\x01",
                )

            # Invalid frontmatter rejection
            with self.assertRaises(SkillInstallError):
                install_skill_from_github(
                    "example-org/bad-frontmatter",
                    dest_root=dest_root,
                    fetcher=lambda url, limit: b"# No YAML frontmatter",
                )


class McpPresetsAndClientTest(unittest.TestCase):
    def test_presets_and_allowlist_security(self) -> None:
        presets = {p.preset_id: p for p in list_presets(include_disabled=True)}
        self.assertIn("exynova-native-mcp", presets)
        self.assertIn("rea-agents", presets)
        self.assertTrue(presets["exynova-native-mcp"].enabled)
        self.assertFalse(presets["rea-agents"].enabled)
        self.assertEqual(get_preset("rea-agents").license, "MIT")

        with self.assertRaises(PermissionError):
            resolve_preset_command("rea-agents", workspace_root=ROOT)

        argv, _ = resolve_preset_command("rea-agents", workspace_root=ROOT, allow_disabled=True)
        self.assertEqual(argv, ["npx", "-y", "rea-agents"])

        with self.assertRaises(McpSecurityError):
            StdioMcpClient(["bash", "-c", "echo pwned"])

    def test_client_timeout_on_unresponsive_server(self) -> None:
        with StdioMcpClient(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            cwd=ROOT,
            request_timeout=0.25,
        ) as client:
            with self.assertRaises(McpTimeoutError):
                client.initialize(timeout=0.25)

    def test_exynova_native_mcp_handshake_and_tool_calls(self) -> None:
        if shutil.which("node") is None:
            self.skipTest("node executable not available on PATH")

        with StdioMcpClient.from_preset("exynova-native-mcp", workspace_root=ROOT, request_timeout=5.0) as client:
            init_res = client.initialize()
            self.assertEqual(init_res.get("serverInfo", {}).get("name"), "exynova-mcp-bridge")
            self.assertTrue(client.initialized)

            tools = client.list_tools()
            tool_names = {t["name"] for t in tools}
            self.assertTrue(
                {
                    "exynova_list_providers",
                    "exynova_validate_path",
                    "exynova_hardware_summary",
                }.issubset(tool_names)
            )

            path_res = client.call_tool("exynova_validate_path", {"path": "../../outside.txt"})
            self.assertFalse(path_res.get("isError"))
            payload = json.loads(path_res["content"][0]["text"])
            self.assertFalse(payload["safe"])

            hw_res = client.call_tool("exynova_hardware_summary", {})
            self.assertFalse(hw_res.get("isError"))
            hw_payload = json.loads(hw_res["content"][0]["text"])
            self.assertIn("sources", hw_payload)


if __name__ == "__main__":
    unittest.main()
