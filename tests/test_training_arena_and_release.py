"""Tests for Phase 12 SFT/DPO redacted export & A/B Arena + Phase 13 release audit."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.release_audit import ROOT, run_audit
from tools.training import (
    ArenaCandidate,
    ArenaCase,
    export_dpo_jsonl,
    export_sft_jsonl,
    format_arena_markdown,
    redact_sensitive_text,
    run_arena,
    verify_redacted_text,
)


class TrainingArenaAndReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="exynova_phase12_13_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sft_and_dpo_export_redacts_secrets_and_paths(self) -> None:
        fake_key = "sk-proj-TestSecretKey1234567890"
        fake_gh = "ghp_ExampleTokenValue9876543210"
        sessions = [
            {
                "messages": [
                    {"role": "user", "content": r"Read C:\Users\Win11 Pro\secret.txt with " + fake_key},
                    {"role": "assistant", "content": f"Bearer {fake_gh} removed."},
                ]
            }
        ]
        sft_out = self.tmp / "sft.jsonl"
        sft_stats = export_sft_jsonl(sessions, sft_out, extra_literals=("CUSTOM_SECRET_LITERAL",))
        self.assertEqual(sft_stats["records_written"], 1)
        sft_raw = sft_out.read_text(encoding="utf-8")
        self.assertNotIn(fake_key, sft_raw)
        self.assertNotIn(fake_gh, sft_raw)
        self.assertNotIn("Win11 Pro", sft_raw)
        row = json.loads(sft_raw.strip())
        self.assertEqual(len(row["messages"]), 2)
        self.assertEqual(verify_redacted_text(sft_raw), [])

        dpo_out = self.tmp / "dpo.jsonl"
        dpo_stats = export_dpo_jsonl(
            [
                {
                    "prompt": f"Call endpoint using {fake_key}",
                    "chosen": r"Inspect /home/alice/project safely",
                    "rejected": f"Authorization: Bearer {fake_gh}",
                }
            ],
            dpo_out,
        )
        self.assertEqual(dpo_stats["records_written"], 1)
        dpo_raw = dpo_out.read_text(encoding="utf-8")
        self.assertNotIn(fake_key, dpo_raw)
        self.assertNotIn(fake_gh, dpo_raw)
        self.assertEqual(verify_redacted_text(dpo_raw), [])
        self.assertIn("[REDACTED", redact_sensitive_text(fake_key))

    def test_arena_ab_evaluation_and_markdown_leaderboard(self) -> None:
        cases = [
            ArenaCase("c1", "Capital of France?", expected_substrings=("Paris",)),
            ArenaCase("c2", "Capital of Spain?", expected_substrings=("Madrid",)),
        ]
        cand_a = ArenaCandidate("model-a", lambda p: "Paris is great" if "France" in p else "Madrid is sunny")
        cand_b = ArenaCandidate("model-b", lambda _p: "Unknown city")

        report = run_arena(cases, [cand_a, cand_b])
        self.assertEqual(report["case_count"], 2)
        by_name = {c["name"]: c for c in report["candidates"]}
        self.assertEqual(by_name["model-a"]["passed_count"], 2)
        self.assertEqual(by_name["model-b"]["passed_count"], 0)
        self.assertGreaterEqual(by_name["model-a"]["mean_latency_ms"], 0.0)

        md = format_arena_markdown(report)
        self.assertIn("model-a", md)
        self.assertIn("model-b", md)

    def test_release_audit_passes_repo_and_flags_gpl_or_secrets(self) -> None:
        live_report = run_audit(ROOT)
        self.assertTrue(live_report["ok"], msg=f"Live repo release audit failed: {live_report}")

        bad_repo = self.tmp / "bad_repo"
        bad_repo.mkdir()
        for rel in ("AGENTS.md", "PROJECT_STATE.md", "BENCHMARKS.md", "benchmarks/ssot_metrics.json", "ROADMAP.md", "LICENSE"):
            p = bad_repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("placeholder", encoding="utf-8")
        (bad_repo / "requirements.txt").write_text("PyQt5>=5.15 # GPL-3.0\n", encoding="utf-8")
        (bad_repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (bad_repo / "app.apk").write_bytes(b"PK\x03\x04")

        bad_report = run_audit(bad_repo)
        self.assertFalse(bad_report["ok"])
        self.assertTrue(bad_report["gpl_violations"])
        self.assertTrue(any(".env" in x or "app.apk" in x for x in bad_report["banned_tracked"]))


if __name__ == "__main__":
    unittest.main()
