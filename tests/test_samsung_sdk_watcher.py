"""Offline tests for the official SDK watcher (no network)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.samsung_sdk_watcher import run_once, scan_body

ENDPOINTS = [
    {"id": "fake-samsung", "url": "https://example.invalid/releases", "what": "test"},
]


def _fetcher(body: bytes, status: int = 200, etag: str = '"v1"'):
    def fetch(url: str, headers=None):
        return {
            "status": status,
            "body": body,
            "headers": {"etag": etag, "last-modified": "Wed, 02 Dec 2026 10:00:00 GMT"},
        }
    return fetch


class WatcherTests(unittest.TestCase):
    def test_keyword_hit_is_recorded_with_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            summary = run_once(ENDPOINTS, state_path=state,
                              fetcher=_fetcher(b'{"release": "S5E8855 NCP v26 compiler"}'),
                              now="2026-12-02T10:00:00+00:00")
            entry = summary["endpoints"][0]
            self.assertTrue(entry["hit"])
            self.assertIn("s5e8855", entry["hit_terms"])
            self.assertEqual(len(entry["sha256"]), 64)
            self.assertEqual(len(summary["new_hits"]), 1)
            saved = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["hits"]), 1)
            self.assertEqual(saved["last_run"], "2026-12-02T10:00:00+00:00")

    def test_no_keyword_means_no_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_once(ENDPOINTS, state_path=Path(tmp) / "state.json",
                              fetcher=_fetcher(b'{"release": "unrelated"}'))
            self.assertFalse(summary["endpoints"][0]["hit"])
            self.assertEqual(summary["new_hits"], [])

    def test_304_keeps_previous_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            run_once(ENDPOINTS, state_path=state, fetcher=_fetcher(b"S5E8855"))
            first = json.loads(state.read_text(encoding="utf-8"))["endpoints"]["fake-samsung"]["sha256"]
            summary = run_once(ENDPOINTS, state_path=state, fetcher=_fetcher(b"", status=304))
            entry = summary["endpoints"][0]
            self.assertEqual(entry["sha256"], first)
            self.assertEqual(entry["note"], "not modified")
            self.assertFalse(entry["hit"])

    def test_network_error_is_not_a_hit(self) -> None:
        def failing(url: str, headers=None):
            return {"status": 0, "body": b"", "headers": {}, "error": "timeout"}
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_once(ENDPOINTS, state_path=Path(tmp) / "state.json", fetcher=failing)
            entry = summary["endpoints"][0]
            self.assertFalse(entry["hit"])
            self.assertIn("timeout", entry["note"])

    def test_duplicate_hit_is_not_appended_twice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            fetcher = _fetcher(b"nncontainer")
            run_once(ENDPOINTS, state_path=state, fetcher=fetcher)
            run_once(ENDPOINTS, state_path=state, fetcher=fetcher)
            saved = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["hits"]), 1)

    def test_scan_body_is_case_insensitive(self) -> None:
        terms = scan_body(b"NEW LITECORE release")
        self.assertIn("litecore", terms)
        self.assertEqual(scan_body(b"nothing here"), [])


if __name__ == "__main__":
    unittest.main()
