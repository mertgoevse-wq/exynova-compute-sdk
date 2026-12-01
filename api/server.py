"""Hardened 127.0.0.1 HTTP Control & Artifact Server for ExyNova (Phase 3)."""

from __future__ import annotations

import hmac
import json
import re
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from contracts.v1 import redact_secrets
from harness.core.session_store import SessionStore
from harness.core.types import new_id

MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")


class ExyNovaLocalServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8770,
        workspace_root: str | Path | None = None,
        auth_token: str | None = None,
    ) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"Refusing insecure non-loopback bind host: {host}")
        self.workspace_root = Path(workspace_root or Path(__file__).resolve().parents[1]).resolve()
        self.auth_token = auth_token or secrets.token_urlsafe(32)
        self.session_store = SessionStore(self.workspace_root / ".exynova" / "sessions" / "exynova.db")
        self.artifacts_dir = self.workspace_root / ".exynova" / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        super().__init__((host, port), ExyNovaApiHandler)


class ExyNovaApiHandler(BaseHTTPRequestHandler):
    server: ExyNovaLocalServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, payload: Any) -> None:
        raw = redact_secrets(json.dumps(payload, indent=2, ensure_ascii=False)).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _check_security(self) -> bool:
        if "Origin" in self.headers:
            self._send_json(403, {"ok": False, "error": "cross_origin_forbidden"})
            return False
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            self._send_json(401, {"ok": False, "error": "missing_bearer_token"})
            return False
        supplied = auth[7:].strip()
        if not hmac.compare_digest(supplied, self.server.auth_token):
            self._send_json(401, {"ok": False, "error": "invalid_bearer_token"})
            return False
        return True

    def _read_json_body(self) -> tuple[bool, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, {"ok": False, "error": "invalid_content_length"})
            return False, None
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(413, {"ok": False, "error": "payload_too_large"})
            return False, None
        if length == 0:
            return True, {}
        data = self.rfile.read(length)
        try:
            return True, json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"ok": False, "error": f"invalid_json:{exc}"})
            return False, None

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_security():
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/v1/health":
            self._send_json(200, {"ok": True, "schema_version": "1.0.0", "workspace": str(self.server.workspace_root)})
            return

        if path == "/v1/hardware":
            state_f = self.server.workspace_root / ".exynova" / "state.json"
            audit_f = self.server.workspace_root / ".exynova" / "benchmarks" / "phase0_hardware_audit.json"
            self._send_json(
                200,
                {
                    "ok": True,
                    "state": json.loads(state_f.read_text(encoding="utf-8")) if state_f.is_file() else {},
                    "audit": json.loads(audit_f.read_text(encoding="utf-8")) if audit_f.is_file() else {},
                },
            )
            return

        if path == "/v1/sessions":
            self._send_json(200, {"ok": True, "sessions": self.server.session_store.list_sessions(50)})
            return

        if path == "/v1/providers":
            from providers.auth.credential_store import CredentialStore
            from providers.registry.catalog import list_providers

            cred = CredentialStore(self.server.workspace_root / ".exynova" / "secrets.dpapi.json")
            configured_ids = {item["provider_id"] for item in cred.list_configured()}
            items = []
            for spec in list_providers():
                d = spec.to_contract_profile()
                d["has_key"] = spec.provider_id in configured_ids
                items.append(d)
            self._send_json(200, {"ok": True, "providers": items})
            return

        m_models = re.match(r"^/v1/providers/([a-z0-9-]+)/models$", path)
        if m_models:
            from dataclasses import asdict

            from providers.adapters.base import ProviderError
            from providers.adapters.factory import create_adapter
            from providers.auth.credential_store import CredentialStore

            pid = m_models.group(1)
            cred = CredentialStore(self.server.workspace_root / ".exynova" / "secrets.dpapi.json")
            try:
                adapter = create_adapter(pid, credential_store=cred)
                models = [asdict(m) for m in adapter.fetch_models()]
                self._send_json(200, {"ok": True, "provider_id": pid, "count": len(models), "models": models})
            except (ProviderError, KeyError, Exception) as exc:  # noqa: BLE001
                code = getattr(exc, "status_code", None) or 502
                self._send_json(int(code), {"ok": False, "provider_id": pid, "error": str(exc)})
            return

        m_art = re.match(r"^/v1/artifacts/([A-Za-z0-9_-]+)$", path)
        if m_art:
            aid = m_art.group(1)
            meta_f = self.server.artifacts_dir / f"{aid}.meta.json"
            if not meta_f.is_file():
                self._send_json(404, {"ok": False, "error": "artifact_not_found"})
                return
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            content_f = self.server.artifacts_dir / meta["filename"]
            body = content_f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", meta.get("mime_type", "text/plain; charset=utf-8"))
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; img-src data:; sandbox",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_security():
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/v1/artifacts":
            ok, body = self._read_json_body()
            if not ok or not isinstance(body, dict):
                return
            kind = str(body.get("kind", "text"))
            content = str(body.get("content", ""))
            ext_map = {
                "html": (".html", "text/html; charset=utf-8"),
                "svg": (".svg", "image/svg+xml"),
                "markdown": (".md", "text/markdown; charset=utf-8"),
                "json": (".json", "application/json; charset=utf-8"),
                "text": (".txt", "text/plain; charset=utf-8"),
            }
            ext, mime = ext_map.get(kind, (".txt", "text/plain; charset=utf-8"))
            aid = new_id("art")
            if not _SAFE_ID_RE.match(aid):
                self._send_json(400, {"ok": False, "error": "bad_artifact_id"})
                return
            fname = f"{aid}{ext}"
            (self.server.artifacts_dir / fname).write_text(redact_secrets(content), encoding="utf-8")
            (self.server.artifacts_dir / f"{aid}.meta.json").write_text(
                json.dumps({"artifact_id": aid, "kind": kind, "filename": fname, "mime_type": mime}),
                encoding="utf-8",
            )
            self._send_json(201, {"ok": True, "artifact_id": aid, "url": f"/v1/artifacts/{aid}"})
            return

        m_test = re.match(r"^/v1/providers/([a-z0-9-]+)/test$", path)
        if m_test:
            from providers.adapters.factory import create_adapter
            from providers.auth.credential_store import CredentialStore

            pid = m_test.group(1)
            ok, _ = self._read_json_body()
            if not ok:
                return
            cred = CredentialStore(self.server.workspace_root / ".exynova" / "secrets.dpapi.json")
            try:
                adapter = create_adapter(pid, credential_store=cred)
                res = adapter.health_check()
            except Exception as exc:  # noqa: BLE001
                res = {"provider_id": pid, "ok": False, "status": "error", "error": str(exc)}
            self._send_json(200, res)
            return

        self._send_json(404, {"ok": False, "error": "not_found"})


def start_server(host: str = "127.0.0.1", port: int = 8770, workspace_root: str | Path | None = None) -> ExyNovaLocalServer:
    return ExyNovaLocalServer(host=host, port=port, workspace_root=workspace_root)
