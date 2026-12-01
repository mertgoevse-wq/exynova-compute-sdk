"""End-to-end HTTP security & functionality tests for ExyNova AI Studio API server."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from api.server import ExyNovaLocalServer
from compiler.exynova_compile.pipeline import compile_model
from tests.test_compiler_compile import build_tiny_hf


class StudioApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ExyNovaLocalServer(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.token = cls.server.auth_token
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _req(self, path: str, *, method: str = "GET", body: dict | None = None, auth: bool = True, origin: str | None = None):
        headers = {}
        if auth:
            headers["Authorization"] = f"Bearer {self.token}"
        if origin:
            headers["Origin"] = origin
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
        return urllib.request.urlopen(req, timeout=15)

    def test_studio_html_and_security_boundaries(self) -> None:
        with self._req("/studio", auth=False) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("ExyNova AI Studio", html)
            self.assertIn(self.token, html)

        with self._req("/assets/branding/exynova_logo.png", auth=False) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.read()[:8], b"\x89PNG\r\n\x1a\n")

        with self.assertRaises(urllib.error.HTTPError) as ctx401:
            self._req("/v1/skills", auth=False)
        self.assertEqual(ctx401.exception.code, 401)
        ctx401.exception.close()

        with self.assertRaises(urllib.error.HTTPError) as ctx403:
            self._req("/v1/skills", auth=True, origin="https://evil.example")
        self.assertEqual(ctx403.exception.code, 403)
        ctx403.exception.close()

    def test_pdf_and_music_generation_endpoints(self) -> None:
        with self._req("/v1/skills") as resp:
            skills = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(skills["ok"])
            self.assertGreaterEqual(len(skills["skills"]), 5)

        with self._req(
            "/v1/generate/pdf",
            method="POST",
            body={"title": "Test PDF", "markdown": "# Heading\n\n- bullet one\n- bullet two\n"},
        ) as resp:
            self.assertEqual(resp.status, 201)
            pdf_res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(pdf_res["ok"])
            with self._req(pdf_res["url"]) as dl:
                raw_pdf = dl.read()
                self.assertTrue(raw_pdf.startswith(b"%PDF-1.4"))

        with self._req(
            "/v1/generate/music",
            method="POST",
            body={"prompt": "cyber silicon wave", "style": "electronic", "bpm": 120, "bars": 2},
        ) as resp:
            self.assertEqual(resp.status, 201)
            mus = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(mus["ok"])
            with self._req(mus["wav_url"]) as dl_wav:
                self.assertEqual(dl_wav.read(4), b"RIFF")
            with self._req(mus["mid_url"]) as dl_mid:
                self.assertEqual(dl_mid.read(4), b"MThd")


if __name__ == "__main__":
    unittest.main()
