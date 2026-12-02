"""Authenticated HTTP cross-device job worker and client (Phase 10).

Enforces HMAC-SHA256 PairingToken + X-ExyNova-Signature request binding on
job/checkpoint routes and strictly limits execution to allowlisted in-process
handlers (zero arbitrary shell commands).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from harness.core.types import utc_now_iso
from harness.cross_device.pairing import (
    DeviceIdentity,
    PairingError,
    PairingToken,
    PairingVerifier,
    sign_request_hmac,
    verify_request_hmac,
)

JobHandler = Callable[[dict[str, Any]], dict[str, Any]]
DEFAULT_ALLOWED_HANDLERS: tuple[str, ...] = ("echo", "hash_payload", "device_summary", "benchmark_nop")


class CrossDeviceError(RuntimeError):
    """Raised when a cross-device client/server operation fails."""


def build_default_handlers(device_name: str = "exynova-host") -> dict[str, JobHandler]:
    """Return safe, deterministic allowlisted job handlers (zero shell execution)."""

    def _echo(payload: dict[str, Any]) -> dict[str, Any]:
        return {"echo": payload.get("message", ""), "received_keys": sorted(payload.keys())}

    def _hash_payload(payload: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}

    def _device_summary(payload: dict[str, Any]) -> dict[str, Any]:
        return {"device_name": device_name, "capabilities": ["cpu", "checkpoint_sync"], "status": "ok"}

    def _benchmark_nop(payload: dict[str, Any]) -> dict[str, Any]:
        iters = max(1, min(10_000, int(payload.get("iterations", 10))))
        t0 = time.perf_counter()
        acc = 0
        for i in range(iters):
            acc = (acc * 131 + i) & 0xFFFFFFFF
        return {"iterations": iters, "checksum": acc, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    return {
        "echo": _echo,
        "hash_payload": _hash_payload,
        "device_summary": _device_summary,
        "benchmark_nop": _benchmark_nop,
    }


class CrossDeviceJobServer:
    """Loopback/LAN HTTP server executing allowlisted jobs for paired devices."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        verifier: PairingVerifier | None = None,
        identities: list[DeviceIdentity] | tuple[DeviceIdentity, ...] = (),
        handlers: dict[str, JobHandler] | None = None,
        server_name: str = "exynova-worker",
    ) -> None:
        self.verifier = verifier if verifier is not None else PairingVerifier(identities)
        self.handlers: dict[str, JobHandler] = dict(
            handlers if handlers is not None else build_default_handlers(server_name)
        )
        self.server_name = server_name
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._checkpoints: dict[str, dict[str, Any]] = {}
        self._httpd = ThreadingHTTPServer((host, int(port)), self._make_handler())
        self.host, self.port = self._httpd.server_address[:2]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="ExyNovaCrossDeviceServer",
            daemon=True,
        )
        self._started = False

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> CrossDeviceJobServer:
        if not self._started:
            self._thread.start()
            self._started = True
        return self

    def stop(self) -> None:
        if self._started:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._thread.join(timeout=3.0)
            self._started = False

    def __enter__(self) -> CrossDeviceJobServer:
        return self.start()

    def __exit__(self, *_args: Any) -> None:
        self.stop()

    def _authenticate(self, headers: Any, method: str, path: str, body: bytes) -> tuple[bool, str, str]:
        token_hdr = (headers.get("X-ExyNova-Pairing") or "").strip()
        sig_hdr = (headers.get("X-ExyNova-Signature") or "").strip()
        if not token_hdr or not sig_hdr:
            return False, "", "Missing X-ExyNova-Pairing or X-ExyNova-Signature header"
        try:
            parsed, identity = self.verifier.verify_token(token_hdr)
        except PairingError as exc:
            return False, "", str(exc)
        if not verify_request_hmac(
            identity.shared_secret,
            sig_hdr,
            method=method,
            path=path,
            body=body,
            nonce=parsed.nonce,
        ):
            return False, "", "Request HMAC signature mismatch"
        return True, identity.device_id, ""

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, data: dict[str, Any]) -> None:
                raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return b""
                if length > 2 * 1024 * 1024:
                    raise ValueError("Request body exceeds 2 MiB limit")
                return self.rfile.read(length)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "server_name": parent.server_name,
                            "handlers": sorted(parent.handlers.keys()),
                        },
                    )
                    return

                ok, _dev, err = parent._authenticate(self.headers, "GET", path, b"")
                if not ok:
                    self._send_json(401, {"ok": False, "error": err})
                    return

                if path.startswith("/jobs/"):
                    job_id = path[len("/jobs/") :]
                    with parent._lock:
                        job = parent._jobs.get(job_id)
                    if job is None:
                        self._send_json(404, {"ok": False, "error": f"Unknown job_id: {job_id}"})
                        return
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if path == "/checkpoints/sync":
                    with parent._lock:
                        cps = dict(parent._checkpoints)
                    self._send_json(200, {"ok": True, "checkpoints": cps})
                    return

                self._send_json(404, {"ok": False, "error": "Not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                try:
                    body = self._read_body()
                except ValueError as exc:
                    self._send_json(413, {"ok": False, "error": str(exc)})
                    return

                ok, device_id, err = parent._authenticate(self.headers, "POST", path, body)
                if not ok:
                    self._send_json(401, {"ok": False, "error": err})
                    return

                try:
                    payload = json.loads(body.decode("utf-8")) if body else {}
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                    return

                if path == "/jobs/submit":
                    handler_name = str(payload.get("handler") or "").strip()
                    if handler_name not in parent.handlers:
                        self._send_json(
                            403,
                            {
                                "ok": False,
                                "error": f"Handler {handler_name!r} is not in allowlist {sorted(parent.handlers)}",
                            },
                        )
                        return
                    job_id = str(payload.get("job_id") or uuid.uuid4().hex[:12])
                    args = payload.get("payload") or {}
                    if not isinstance(args, dict):
                        self._send_json(400, {"ok": False, "error": "payload field must be an object"})
                        return
                    try:
                        result = parent.handlers[handler_name](args)
                        record = {
                            "job_id": job_id,
                            "handler": handler_name,
                            "submitted_by": device_id,
                            "status": "completed",
                            "result": result,
                            "completed_at": utc_now_iso(),
                        }
                        code = 200
                    except Exception as exc:
                        record = {
                            "job_id": job_id,
                            "handler": handler_name,
                            "submitted_by": device_id,
                            "status": "failed",
                            "error": str(exc),
                            "completed_at": utc_now_iso(),
                        }
                        code = 500
                    with parent._lock:
                        parent._jobs[job_id] = record
                    self._send_json(code, {"ok": code == 200, "job": record})
                    return

                if path == "/checkpoints/sync":
                    cp_id = str(payload.get("checkpoint_id") or "").strip()
                    sha = str(payload.get("sha256") or "").strip().lower()
                    if not cp_id or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                        self._send_json(
                            400,
                            {"ok": False, "error": "checkpoint_id and valid 64-hex sha256 required"},
                        )
                        return
                    cp_record = {
                        "checkpoint_id": cp_id,
                        "sha256": sha,
                        "size_bytes": int(payload.get("size_bytes") or 0),
                        "device_id": device_id,
                        "synced_at": utc_now_iso(),
                    }
                    with parent._lock:
                        parent._checkpoints[cp_id] = cp_record
                    self._send_json(200, {"ok": True, "checkpoint": cp_record})
                    return

                self._send_json(404, {"ok": False, "error": "Not found"})

        return Handler


class CrossDeviceClient:
    """Authenticated HTTP client for submitting allowlisted jobs & checkpoint syncs."""

    def __init__(self, base_url: str, identity: DeviceIdentity, *, timeout_sec: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.identity = identity
        self.timeout_sec = float(timeout_sec)

    def _request(self, method: str, path: str, body_obj: dict[str, Any] | None = None) -> dict[str, Any]:
        body = (
            json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
            if body_obj is not None
            else b""
        )
        token = PairingToken.issue(self.identity)
        sig = sign_request_hmac(
            self.identity.shared_secret,
            method=method,
            path=path,
            body=body,
            nonce=token.nonce,
        )
        headers = {
            "X-ExyNova-Pairing": token.encode(),
            "X-ExyNova-Signature": sig,
        }
        if body_obj is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body if method.upper() == "POST" else None,
            method=method.upper(),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise CrossDeviceError(f"HTTP {exc.code} on {method} {path}: {detail}") from exc

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def submit_job(self, handler: str, payload: dict[str, Any] | None = None, *, job_id: str | None = None) -> dict[str, Any]:
        req_body: dict[str, Any] = {"handler": handler, "payload": payload or {}}
        if job_id:
            req_body["job_id"] = job_id
        return self._request("POST", "/jobs/submit", req_body)

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/jobs/{job_id}")

    def sync_checkpoint(self, checkpoint_id: str, sha256: str, *, size_bytes: int = 0) -> dict[str, Any]:
        return self._request(
            "POST",
            "/checkpoints/sync",
            {"checkpoint_id": checkpoint_id, "sha256": sha256, "size_bytes": size_bytes},
        )

    def list_checkpoints(self) -> dict[str, Any]:
        return self._request("GET", "/checkpoints/sync")
