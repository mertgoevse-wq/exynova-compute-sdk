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
        raw = redact_secrets(json.dumps(payload, indent=2, ensure_ascii=False, default=str)).encode("utf-8")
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

    def _register_artifact_file(self, path: Path, kind: str, mime_type: str) -> str:
        aid = new_id("art")
        dest_name = f"{aid}{path.suffix}"
        dest = self.server.artifacts_dir / dest_name
        dest.write_bytes(path.read_bytes())
        (self.server.artifacts_dir / f"{aid}.meta.json").write_text(
            json.dumps({"artifact_id": aid, "kind": kind, "filename": dest_name, "mime_type": mime_type}),
            encoding="utf-8",
        )
        return aid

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
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/studio") and "Origin" not in self.headers:
            studio_html = self.server.workspace_root / "apps" / "studio_web" / "index.html"
            if studio_html.is_file():
                html_text = studio_html.read_text(encoding="utf-8").replace(
                    "__EXYNOVA_TOKEN__", self.server.auth_token
                )
                raw = html_text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

        m_asset = re.match(r"^/assets/branding/([A-Za-z0-9_.-]+\.png)$", path)
        if m_asset and "Origin" not in self.headers:
            asset_f = (self.server.workspace_root / "assets" / "branding" / m_asset.group(1)).resolve()
            branding_dir = (self.server.workspace_root / "assets" / "branding").resolve()
            if asset_f.is_file() and str(asset_f).startswith(str(branding_dir)):
                raw = asset_f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

        if not self._check_security():
            return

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

        if path == "/v1/skills":
            from extensions.skills.loader import load_skills

            skills = load_skills(self.server.workspace_root)
            items = [
                {"slug": s.slug, "name": s.name, "description": s.description, "triggers": list(s.triggers), "source": s.source}
                for s in skills
            ]
            self._send_json(200, {"ok": True, "skills": items})
            return

        if path == "/v1/civitai/catalog":
            from providers.civitai_adapter import CivitAIAdapter

            cached = self.server.workspace_root / "local_artifacts" / "civitai.json"
            if cached.is_file():
                items = [m.to_dict() for m in CivitAIAdapter.load_cached_catalog(cached, sfw_only=True)[:20]]
                self._send_json(200, {"ok": True, "source": "cached", "models": items})
            else:
                self._send_json(200, {"ok": True, "source": "empty", "models": []})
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

        if path == "/v1/chat/completions":
            from providers.adapters.factory import create_adapter
            from providers.auth.credential_store import CredentialStore

            ok, body = self._read_json_body()
            if not ok or not isinstance(body, dict):
                return
            pid = str(body.get("provider_id", "exynova-native"))
            model = body.get("model")
            messages = body.get("messages") or []
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"ok": False, "error": "messages_required"})
                return
            cred = CredentialStore(self.server.workspace_root / ".exynova" / "secrets.dpapi.json")
            try:
                adapter = create_adapter(pid, credential_store=cred)
                resp = adapter.chat(
                    messages,
                    model=str(model) if model else None,
                    stream=False,
                    temperature=body.get("temperature"),
                    max_tokens=int(body.get("max_tokens", 256)),
                    timeout=float(body.get("timeout_s", 60.0)),
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "provider_id": resp.provider_id,
                        "model": resp.model,
                        "text": resp.text,
                        "latency_ms": resp.latency_ms,
                        "usage": resp.usage,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                code = int(getattr(exc, "status_code", None) or 502)
                self._send_json(code, {"ok": False, "provider_id": pid, "error": str(exc)})
            return

        if path == "/v1/router/fanout":
            from harness.router import AdaptiveRouter
            from harness.router.multi_provider import MultiProviderCoordinator, build_registry_endpoints

            ok, body = self._read_json_body()
            if not ok or not isinstance(body, dict):
                return
            prompt = str(body.get("prompt", "")).strip()
            if not prompt:
                self._send_json(400, {"ok": False, "error": "prompt_required"})
                return
            provider_ids = body.get("providers")
            if provider_ids is not None and not isinstance(provider_ids, list):
                self._send_json(400, {"ok": False, "error": "providers_must_be_list"})
                return
            endpoints = build_registry_endpoints(
                self.server.workspace_root,
                provider_ids=[str(p) for p in provider_ids] if provider_ids else None,
                max_tokens=int(body.get("max_tokens", 256)),
            )
            coordinator = MultiProviderCoordinator(
                AdaptiveRouter(),
                timeout_s=float(body.get("timeout_s", 30.0)),
                max_retries=int(body.get("max_retries", 1)),
            )
            fan = coordinator.dispatch(prompt, endpoints)
            self._send_json(200, fan.to_dict())
            return

        if path == "/v1/generate/pdf":
            import tempfile
            from tools.pdf_doc import markdown_to_pdf

            ok, body = self._read_json_body()
            if not ok or not isinstance(body, dict):
                return
            title = str(body.get("title", "ExyNova Studio Report"))
            markdown = str(body.get("markdown", "")).strip()
            if not markdown:
                self._send_json(400, {"ok": False, "error": "markdown_required"})
                return
            with tempfile.TemporaryDirectory(prefix="exynova_pdf_") as tmpd:
                pdf_p = Path(tmpd) / "report.pdf"
                meta = markdown_to_pdf(markdown, pdf_p, title=title)
                aid = self._register_artifact_file(pdf_p, "pdf", "application/pdf")
            self._send_json(201, {"ok": True, "artifact_id": aid, "url": f"/v1/artifacts/{aid}", "meta": meta})
            return

        if path == "/v1/generate/music":
            import tempfile
            from tools.music import compose_track

            ok, body = self._read_json_body()
            if not ok or not isinstance(body, dict):
                return
            prompt = str(body.get("prompt", "ambient cyber silicon synth"))
            style = str(body.get("style", "electronic"))
            bpm = int(body.get("bpm", 112))
            bars = max(1, min(int(body.get("bars", 4)), 8))
            with tempfile.TemporaryDirectory(prefix="exynova_mus_") as tmpd:
                res = compose_track(prompt, style=style, bpm=bpm, bars=bars, out_dir=tmpd, stems=False)
                wav_aid = self._register_artifact_file(Path(res["wav_path"]), "wav", "audio/wav")
                mid_aid = self._register_artifact_file(Path(res["midi_path"]), "midi", "audio/midi")
                svg_aid = self._register_artifact_file(Path(res["svg_path"]), "svg", "image/svg+xml")
                manifest = res["manifest"]
            self._send_json(
                201,
                {
                    "ok": True,
                    "wav_url": f"/v1/artifacts/{wav_aid}",
                    "mid_url": f"/v1/artifacts/{mid_aid}",
                    "svg_url": f"/v1/artifacts/{svg_aid}",
                    "manifest": manifest,
                },
            )
            return

        if path == "/v1/rea/inspect":
            from contracts.v1 import check_workspace_path_safe
            from tools.rea_inspect import format_markdown_report, inspect_artifact

            ok, body = self._read_json_body()
            if not ok or not isinstance(body, dict):
                return
            raw_p = str(body.get("path", "")).strip()
            safe, resolved = check_workspace_path_safe(self.server.workspace_root, raw_p)
            if not safe:
                self._send_json(403, {"ok": False, "error": resolved})
                return
            try:
                rep = inspect_artifact(resolved, verify=bool(body.get("verify", False)))
                self._send_json(200, {"ok": True, "report": rep, "markdown": format_markdown_report(rep)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/v1/skills/install":
            from extensions.skills.github_installer import install_skill_from_github

            ok, body = self._read_json_body()
            if not ok or not isinstance(body, dict):
                return
            repo = str(body.get("repo", "")).strip()
            if not repo:
                self._send_json(400, {"ok": False, "error": "repo_required"})
                return
            try:
                res = install_skill_from_github(
                    repo,
                    skill_subpath=str(body.get("subpath", "")),
                    dest_root=self.server.workspace_root / ".exynova" / "skills",
                )
                self._send_json(201, {"ok": True, **res})
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        self._send_json(404, {"ok": False, "error": "not_found"})


def start_server(host: str = "127.0.0.1", port: int = 8770, workspace_root: str | Path | None = None) -> ExyNovaLocalServer:
    return ExyNovaLocalServer(host=host, port=port, workspace_root=workspace_root)
