"""Agent Client Protocol (ACP) JSON-RPC 2.0 server over stdio and loopback HTTP."""

from __future__ import annotations

import json
import secrets
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, TextIO

from extensions.mcp.client import McpSecurityError

# Prompt handler signature: (session_id, prompt_text, emit_update, cancel_event) -> str | dict[str, Any]
AcpPromptHandler = Callable[
    [str, str, Callable[[dict[str, Any]], None], threading.Event],
    str | dict[str, Any],
]


def _extract_prompt_text(prompt_field: Any) -> str:
    if isinstance(prompt_field, str):
        return prompt_field
    if isinstance(prompt_field, list):
        parts: list[str] = []
        for item in prompt_field:
            if isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif "text" in item:
                    parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if isinstance(prompt_field, dict) and "text" in prompt_field:
        return str(prompt_field["text"])
    return str(prompt_field or "")


class _AcpHttpHandler(BaseHTTPRequestHandler):
    server: "_AcpHttpServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != self.server.endpoint_path:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 4 * 1024 * 1024:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return

        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return

        if not isinstance(msg, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "expected_json_object"})
            return

        accept = (self.headers.get("Accept") or "").lower()
        method = msg.get("method")
        wants_sse = "text/event-stream" in accept and method == "session/prompt"

        if not wants_sse:
            collected: list[dict[str, Any]] = []
            resp = self.server.acp.handle_message(msg, emit_notification=collected.append)
            if resp is None:
                self.send_response(HTTPStatus.ACCEPTED)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(HTTPStatus.OK, resp)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        write_lock = threading.Lock()

        def _emit_sse(notif: dict[str, Any]) -> None:
            chunk = f"event: message\ndata: {json.dumps(notif, ensure_ascii=False)}\n\n".encode("utf-8")
            with write_lock:
                self.wfile.write(chunk)
                self.wfile.flush()

        resp = self.server.acp.handle_message(msg, emit_notification=_emit_sse)
        if resp is not None:
            final_chunk = f"event: message\ndata: {json.dumps(resp, ensure_ascii=False)}\n\n".encode("utf-8")
            with write_lock:
                self.wfile.write(final_chunk)
                self.wfile.flush()


class _AcpHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        acp: "AcpServer",
        host: str,
        port: int,
        endpoint_path: str,
    ) -> None:
        self.acp = acp
        self.endpoint_path = endpoint_path
        super().__init__((host, port), _AcpHttpHandler)


class AcpServer:
    """JSON-RPC 2.0 Agent Client Protocol (ACP) server supporting stdio and loopback HTTP."""

    def __init__(
        self,
        prompt_handler: AcpPromptHandler | None = None,
        agent_loop: Any | None = None,
        server_info: dict[str, Any] | None = None,
        workspace_root: str | Path | None = None,
    ) -> None:
        self.prompt_handler = prompt_handler
        self.agent_loop = agent_loop
        self.server_info = server_info or {
            "name": "exynova-acp-server",
            "title": "ExyNova ACP Agent",
            "version": "0.1.0",
        }
        self.workspace_root = str(Path(workspace_root).resolve()) if workspace_root else str(Path.cwd())
        self.initialized = False
        self._sessions: dict[str, dict[str, Any]] = {}
        self._sessions_lock = threading.Lock()
        self._http_server: _AcpHttpServer | None = None
        self._http_thread: threading.Thread | None = None

    def _default_handler(
        self,
        session_id: str,
        prompt_text: str,
        emit_update: Callable[[dict[str, Any]], None],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        if self.agent_loop is not None:
            def _on_delta(delta: str) -> None:
                emit_update(
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": delta},
                    }
                )

            run_res = self.agent_loop.run(
                task_prompt=prompt_text,
                session_id=session_id,
                cancel_event=cancel_event,
                on_stream_delta=_on_delta,
            )
            status = getattr(run_res, "status", "completed")
            final_text = getattr(run_res, "final_text", "")
            if status == "cancelled" or cancel_event.is_set():
                return {"stopReason": "cancelled", "text": final_text, "status": status}
            return {"stopReason": "end_turn", "text": final_text, "status": status}

        if cancel_event.is_set():
            return {"stopReason": "cancelled", "text": ""}
        reply = f"ExyNova ACP echo: {prompt_text}"
        emit_update(
            {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": reply},
            }
        )
        return {"stopReason": "end_turn", "text": reply}

    def handle_message(
        self,
        msg: dict[str, Any],
        emit_notification: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any] | None:
        """Dispatch a single JSON-RPC 2.0 ACP request or notification."""
        method = str(msg.get("method") or "")
        req_id = msg.get("id")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if method == "initialize":
            self.initialized = True
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": int(params.get("protocolVersion") or 1),
                    "agentCapabilities": {
                        "loadSession": False,
                        "promptCapabilities": {"embeddedContext": True},
                    },
                    "agentInfo": dict(self.server_info),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "session/new":
            sid = f"acp_{secrets.token_hex(8)}"
            cwd = str(params.get("cwd") or self.workspace_root)
            with self._sessions_lock:
                self._sessions[sid] = {
                    "session_id": sid,
                    "cwd": cwd,
                    "mcp_servers": list(params.get("mcpServers") or []),
                    "cancel_event": threading.Event(),
                    "created_at": time.time(),
                    "history": [],
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"sessionId": sid},
            }

        if method == "session/cancel":
            sid = str(params.get("sessionId") or "")
            with self._sessions_lock:
                sess = self._sessions.get(sid)
            if sess is None:
                if req_id is None:
                    return None
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Unknown ACP session: {sid!r}"},
                }
            sess["cancel_event"].set()
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"sessionId": sid, "cancelled": True},
            }

        if method == "session/prompt":
            sid = str(params.get("sessionId") or "")
            with self._sessions_lock:
                sess = self._sessions.get(sid)
            if sess is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Unknown ACP session: {sid!r}"},
                }
            cancel_event: threading.Event = sess["cancel_event"]
            cancel_event.clear()
            prompt_text = _extract_prompt_text(params.get("prompt"))
            sess["history"].append({"role": "user", "text": prompt_text})

            def _emit_update(update_payload: dict[str, Any]) -> None:
                if emit_notification is None:
                    return
                emit_notification(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": update_payload,
                        },
                    }
                )

            handler = self.prompt_handler or self._default_handler
            try:
                out = handler(sid, prompt_text, _emit_update, cancel_event)
                if isinstance(out, dict):
                    result = dict(out)
                else:
                    text = str(out)
                    result = {
                        "stopReason": "cancelled" if cancel_event.is_set() else "end_turn",
                        "text": text,
                    }
                if "stopReason" not in result:
                    result["stopReason"] = "cancelled" if cancel_event.is_set() else "end_turn"
                sess["history"].append({"role": "assistant", "text": result.get("text", "")})
                return {"jsonrpc": "2.0", "id": req_id, "result": result}
            except Exception as exc:  # noqa: BLE001
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run the newline-delimited JSON-RPC 2.0 ACP loop over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        write_lock = threading.Lock()
        workers: list[threading.Thread] = []

        def _write_msg(obj: dict[str, Any]) -> None:
            line = json.dumps(obj, ensure_ascii=False) + "\n"
            with write_lock:
                out_stream.write(line)
                out_stream.flush()

        for raw_line in in_stream:
            trimmed = raw_line.strip()
            if not trimmed:
                continue
            try:
                msg = json.loads(trimmed)
            except json.JSONDecodeError:
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                )
                continue

            if not isinstance(msg, dict):
                continue

            if msg.get("method") == "session/prompt":
                def _run_prompt(req_msg: dict[str, Any]) -> None:
                    resp = self.handle_message(req_msg, emit_notification=_write_msg)
                    if resp is not None:
                        _write_msg(resp)

                t = threading.Thread(target=_run_prompt, args=(msg,), daemon=True)
                t.start()
                workers.append(t)
            else:
                resp = self.handle_message(msg, emit_notification=_write_msg)
                if resp is not None:
                    _write_msg(resp)

        for t in workers:
            if t.is_alive():
                t.join(timeout=2.0)

    def start_http(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        endpoint_path: str = "/acp",
    ) -> str:
        """Start a loopback-only HTTP/SSE ACP server and return its endpoint URL."""
        normalized_host = "127.0.0.1" if host == "localhost" else host
        if normalized_host not in ("127.0.0.1", "::1"):
            raise McpSecurityError(f"Refusing non-loopback ACP HTTP bind host: {host!r}")
        path = endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"
        if self._http_server is None:
            self._http_server = _AcpHttpServer(self, normalized_host, int(port), path)
            self._http_thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
            self._http_thread.start()
        return self.http_url

    @property
    def http_url(self) -> str:
        if self._http_server is None:
            raise RuntimeError("ACP HTTP server is not running")
        host, port = self._http_server.server_address[:2]
        return f"http://{host}:{port}{self._http_server.endpoint_path}"

    def stop_http(self) -> None:
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        if self._http_thread is not None and self._http_thread.is_alive():
            self._http_thread.join(timeout=1.0)
        self._http_thread = None

    def __enter__(self) -> AcpServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop_http()
