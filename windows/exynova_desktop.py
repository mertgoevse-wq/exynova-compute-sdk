#!/usr/bin/env python3
"""ExyNova Lab v2 Windows Desktop Server & Web UI (stdlib-only).

Serves a dark single-page workstation mirroring the Android ExyNova Lab v2:
- Einfach <-> Professionell mode toggle
- 5 Harness Themes (Codex, Claude Code, DeepSeek, Antigravity, Freebuff CLI)
- Local Telemetry / External Gateway chat with active Skills injection
- Skills Manager (skills/builtin_skills.json + local_artifacts/user_skills.json)
- TFLite (TFL3) -> Samsung ENNC (.nnc) Converter & Inspector
- Live Galaxy A56 USB (ADB) Control & Telemetry Report Viewer
"""

from __future__ import annotations

import argparse
import hmac
import json
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent

LOCAL_ARTIFACTS = ROOT_DIR / "local_artifacts"

APP_REPORT_FILE = LOCAL_ARTIFACTS / "exynova_app_report.json"
LIVE_REPORT_FILE = LOCAL_ARTIFACTS / "live_report.json"
BENCH_RESULTS_FILE = LOCAL_ARTIFACTS / "a56_bench_results.json"
DEVICE_PROFILE_FILE = LOCAL_ARTIFACTS / "device_profile.json"
MODEL_TO_NNC_SCRIPT = ROOT_DIR / "tools" / "model_to_nnc.py"


def _find_exynova_cli() -> Path | None:
    for cand in (
        ROOT_DIR / "build-host" / "Release" / "exynova_cli.exe",
        ROOT_DIR / "build-host" / "exynova_cli.exe",
        ROOT_DIR / "build-host" / "exynova_cli",
    ):
        if cand.is_file():
            return cand
    return None


def _list_exyllm_models() -> list[dict[str, Any]]:
    from windows.controllers.catalog_controller import list_exyllm_models

    return list_exyllm_models(ROOT_DIR)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from contracts.v1 import check_workspace_path_safe, redact_secrets  # noqa: E402
from tools import nnc_inspect  # noqa: E402

DESKTOP_CSRF_TOKEN = secrets.token_urlsafe(24)
SERVER_STARTED = time.monotonic()
MAX_BODY_BYTES = 2 * 1024 * 1024


def _read_json_safe(path: Path) -> Any | None:
    from contracts.v1 import read_json_safe

    return read_json_safe(path)


def _load_skills_state() -> dict[str, Any]:
    from windows.controllers.studio_controller import skills_state

    return skills_state(ROOT_DIR)


def _save_user_skills_action(payload: dict[str, Any]) -> dict[str, Any]:
    from windows.controllers.studio_controller import save_user_skills_action

    return save_user_skills_action(payload, ROOT_DIR)


def _device_services() -> Any:
    from windows.controllers.device_controller import DeviceServices

    return DeviceServices(
        root_dir=ROOT_DIR,
        local_artifacts=LOCAL_ARTIFACTS,
        app_report_file=APP_REPORT_FILE,
        live_report_file=LIVE_REPORT_FILE,
        bench_results_file=BENCH_RESULTS_FILE,
        device_profile_file=DEVICE_PROFILE_FILE,
        model_to_nnc_script=MODEL_TO_NNC_SCRIPT,
        skills_state=_load_skills_state,
        list_models=_list_exyllm_models,
        find_cli=_find_exynova_cli,
    )


def _converter_services() -> Any:
    from windows.controllers.converter_controller import ConverterServices

    return ConverterServices(
        root_dir=ROOT_DIR,
        local_artifacts=LOCAL_ARTIFACTS,
        model_to_nnc_script=MODEL_TO_NNC_SCRIPT,
        list_nnc_files=_list_nnc_files,
        resolve_path=_resolve_repo_path,
    )


def _list_nnc_files() -> list[str]:
    from windows.controllers.device_controller import list_nnc_files

    return list_nnc_files(_device_services())


def _resolve_repo_path(raw_path: str) -> Path:
    from windows.controllers.device_controller import resolve_workspace_path

    return resolve_workspace_path(_device_services(), raw_path)


def _inspect_nnc_payload(raw_path: str | None) -> dict[str, Any]:
    from windows.controllers.converter_controller import inspect_nnc_payload

    return inspect_nnc_payload(raw_path, _converter_services())


def _convert_tflite_to_nnc(payload: dict[str, Any]) -> dict[str, Any]:
    from windows.controllers.converter_controller import convert_tflite_to_nnc

    return convert_tflite_to_nnc(payload, _converter_services())


def _inspect_rea_payload(payload: dict[str, Any]) -> dict[str, Any]:
    from windows.controllers.converter_controller import inspect_rea_payload

    return inspect_rea_payload(payload, _converter_services())


def _emit_ncp_v26_payload(payload: dict[str, Any]) -> dict[str, Any]:
    from windows.controllers.converter_controller import emit_ncp_v26_payload

    return emit_ncp_v26_payload(payload, _converter_services())


def _export_gguf_payload(payload: dict[str, Any]) -> dict[str, Any]:
    from windows.controllers.converter_controller import export_gguf_payload

    return export_gguf_payload(payload, _converter_services())


def _collect_status() -> dict[str, Any]:
    from windows.controllers.device_controller import collect_status

    return collect_status(_device_services())


def _run_adb_action(payload: dict[str, Any]) -> dict[str, Any]:
    from windows.controllers.device_controller import run_adb_action

    return run_adb_action(payload, _device_services())


_TELEMETRY_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}


def _device_telemetry(*, force: bool = False) -> dict[str, Any]:
    from windows.controllers.device_controller import collect_device_telemetry

    now = time.monotonic()
    cached = _TELEMETRY_CACHE["payload"]
    if not force and cached is not None and now - float(_TELEMETRY_CACHE["at"]) < 5.0:
        return {**cached, "cached": True}
    payload = collect_device_telemetry(_device_services())
    _TELEMETRY_CACHE["at"] = now
    _TELEMETRY_CACHE["payload"] = payload
    return {**payload, "cached": False}


STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_FILE = STATIC_DIR / "index.html"


def _render_index_html() -> str:
    if not INDEX_HTML_FILE.is_file():
        raise RuntimeError(f"Missing desktop UI file: {INDEX_HTML_FILE}")
    html = INDEX_HTML_FILE.read_text(encoding="utf-8")
    if "__EXYNOVA_CSRF_TOKEN__" not in html:
        raise RuntimeError("desktop UI template has no CSRF placeholder")
    return html.replace("__EXYNOVA_CSRF_TOKEN__", DESKTOP_CSRF_TOKEN)


def _health_payload() -> dict[str, Any]:
    skills = _load_skills_state()
    return {
        "ok": True,
        "name": "ExyNova Lab Desktop",
        "version": "2.1.0",
        "uptime_s": round(time.monotonic() - SERVER_STARTED, 1),
        "python_version": sys.version.split()[0],
        "has_cli": _find_exynova_cli() is not None,
        "has_adb": shutil.which("adb") is not None,
        "models": len(_list_exyllm_models()),
        "skills": skills["active_count"],
    }


def _handle_chat(payload: dict[str, Any]) -> dict[str, Any]:
    from windows.controllers.chat_controller import DesktopChatServices, handle_desktop_chat

    services = DesktopChatServices(
        root_dir=ROOT_DIR,
        local_artifacts=LOCAL_ARTIFACTS,
        app_report_file=APP_REPORT_FILE,
        bench_results_file=BENCH_RESULTS_FILE,
        find_cli=_find_exynova_cli,
        list_models=_list_exyllm_models,
        skills_state=_load_skills_state,
    )
    return handle_desktop_chat(payload, services)


class ExyNovaRequestHandler(BaseHTTPRequestHandler):
    server_version = "ExyNovaDesktop/2.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str, status: int = 200) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(raw)

    def _is_loopback_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        p = urllib.parse.urlparse(origin)
        return p.hostname in ("127.0.0.1", "localhost", "::1")

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0") or "0"
        length = int(raw_len)
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Request body exceeds limit ({MAX_BODY_BYTES} bytes)")
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", "replace")
        if not raw.strip():
            return {}
        return json.loads(raw)

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_loopback_origin():
            self._send_json({"ok": False, "error": "Cross-origin access blocked"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            try:
                self._send_html(_render_index_html())
            except RuntimeError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        elif parsed.path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        elif parsed.path == "/api/health":
            self._send_json(_health_payload())
        elif parsed.path == "/api/telemetry":
            force = urllib.parse.parse_qs(parsed.query).get("force", ["0"])[0] == "1"
            self._send_json(_device_telemetry(force=force))
        elif parsed.path == "/api/status":
            self._send_json(_collect_status())
        elif parsed.path == "/api/providers":
            try:
                from providers.registry.catalog import list_providers

                self._send_json({"ok": True, "providers": [p.to_contract_profile() for p in list_providers()]})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
        elif parsed.path == "/api/skills":
            self._send_json(_load_skills_state())
        elif parsed.path == "/api/inspect-nnc":
            qs = urllib.parse.parse_qs(parsed.query)
            nnc_path = qs.get("path", [None])[0]
            res = _inspect_nnc_payload(nnc_path)
            self._send_json(res, 200 if res.get("ok") else 400)
        else:
            self._send_json({"ok": False, "error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if not self._is_loopback_origin():
            self._send_json({"ok": False, "error": "Cross-origin POST blocked"}, HTTPStatus.FORBIDDEN)
            return
        csrf = self.headers.get("X-ExyNova-Token", "")
        if not hmac.compare_digest(csrf, DESKTOP_CSRF_TOKEN):
            self._send_json({"ok": False, "error": "Missing or invalid X-ExyNova-Token"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urllib.parse.urlparse(self.path)
        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/skills":
            res = _save_user_skills_action(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/inspect-nnc":
            res = _inspect_nnc_payload(payload.get("path"))
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/convert-nnc":
            res = _convert_tflite_to_nnc(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/rea":
            res = _inspect_rea_payload(payload)
            self._send_json(res, 200 if res.get("ok") else int(res.get("status", 400)))
        elif parsed.path == "/api/compiler/ncp-emit":
            res = _emit_ncp_v26_payload(payload)
            self._send_json(res, 200 if res.get("ok") else int(res.get("status", 400)))
        elif parsed.path == "/api/compiler/export-gguf":
            res = _export_gguf_payload(payload)
            self._send_json(res, 200 if res.get("ok") else int(res.get("status", 400)))
        elif parsed.path == "/api/chat":
            res = _handle_chat(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/adb":
            res = _run_adb_action(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        else:
            self._send_json({"ok": False, "error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ExyNova Lab v2 Windows Desktop Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--self-test", action="store_true", help="Run HTTP self-test on ephemeral port and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        from windows.desktop_self_test import run_self_test

        return run_self_test()

    srv = ThreadingHTTPServer((args.host, args.port), ExyNovaRequestHandler)
    actual_port = srv.server_address[1]
    print(f"ExyNova Lab v2 Desktop listening at http://{args.host}:{actual_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
