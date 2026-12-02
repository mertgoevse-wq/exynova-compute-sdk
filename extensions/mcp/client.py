"""Stdio and Streamable-HTTP JSON-RPC 2.0 MCP clients/servers (Python stdlib only)."""

from __future__ import annotations

import ipaddress
import json
import os
import queue
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .presets import ALLOWED_STDIO_EXECUTABLES, DEFAULT_WORKSPACE_ROOT, resolve_preset_command


class McpError(RuntimeError):
    """Base error raised by StdioMcpClient on protocol or subprocess failures."""


class McpTimeoutError(McpError, TimeoutError):
    """Raised when an MCP JSON-RPC request exceeds its bounded timeout."""


class McpSecurityError(McpError, ValueError):
    """Raised when an unallowlisted or unsafe MCP server command is requested."""


def _validate_command(
    command: str | Sequence[str],
    args: Sequence[str],
    allowlist: frozenset[str],
) -> list[str]:
    if isinstance(command, str):
        cmd_parts = [command, *args]
    else:
        cmd_parts = [*command, *args]

    if not cmd_parts or not str(cmd_parts[0]).strip():
        raise McpSecurityError("MCP server command must not be empty")

    cleaned: list[str] = []
    for item in cmd_parts:
        s = str(item)
        if "\x00" in s:
            raise McpSecurityError("NUL byte is not allowed in MCP command arguments")
        cleaned.append(s)

    exe_name = Path(cleaned[0]).stem.lower()
    if exe_name not in allowlist:
        raise McpSecurityError(
            f"Executable {cleaned[0]!r} (stem={exe_name!r}) is not in MCP allowlist {sorted(allowlist)}"
        )
    return cleaned


class StdioMcpClient:
    """Clean stdio JSON-RPC 2.0 MCP client using Python stdlib only."""

    def __init__(
        self,
        command: str | Sequence[str],
        args: Sequence[str] = (),
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        request_timeout: float = 10.0,
        allowlist: Iterable[str] | None = None,
    ) -> None:
        resolved_allowlist = (
            frozenset(str(x).strip().lower() for x in allowlist if str(x).strip())
            if allowlist is not None
            else ALLOWED_STDIO_EXECUTABLES
        )
        self.argv = _validate_command(command, args, resolved_allowlist)
        self.cwd = Path(cwd) if cwd is not None else DEFAULT_WORKSPACE_ROOT
        self.env = dict(env) if env is not None else None
        self.request_timeout = max(0.1, float(request_timeout))

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=100)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._next_id = 1
        self.initialized = False
        self.protocol_version: str | None = None
        self.capabilities: dict[str, Any] = {}
        self.server_info: dict[str, Any] = {}

    @classmethod
    def from_preset(
        cls,
        preset_id: str,
        workspace_root: str | Path | None = None,
        allow_disabled: bool = False,
        request_timeout: float = 10.0,
        env: dict[str, str] | None = None,
    ) -> StdioMcpClient:
        """Create a StdioMcpClient from a registered MCP preset."""
        argv, cwd = resolve_preset_command(
            preset_id=preset_id,
            workspace_root=workspace_root,
            allow_disabled=allow_disabled,
        )
        return cls(command=argv, cwd=cwd, env=env, request_timeout=request_timeout)

    def __enter__(self) -> StdioMcpClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> StdioMcpClient:
        """Start the allowlisted MCP server subprocess and stdout/stderr reader threads."""
        if self._proc is not None and self._proc.poll() is None:
            return self

        proc_env = os.environ.copy()
        if self.env:
            proc_env.update(self.env)

        self._stdout_queue = queue.Queue()
        self._stderr_lines.clear()
        self.initialized = False

        self._proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.cwd),
            env=proc_env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            shell=False,
        )

        self._stdout_thread = threading.Thread(
            target=self._pump_stdout,
            args=(self._proc.stdout,),
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr,
            args=(self._proc.stderr,),
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()
        return self

    def _pump_stdout(self, pipe: Any) -> None:
        try:
            for line in iter(pipe.readline, ""):
                self._stdout_queue.put(line)
        finally:
            self._stdout_queue.put(None)

    def _pump_stderr(self, pipe: Any) -> None:
        for line in iter(pipe.readline, ""):
            stripped = line.rstrip("\r\n")
            if stripped:
                self._stderr_lines.append(stripped)

    def _send_json(self, message: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise McpError("MCP server subprocess is not running")
        payload = json.dumps(message, ensure_ascii=False) + "\n"
        with self._write_lock:
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except OSError as exc:
                raise McpError(f"Failed writing to MCP server stdin: {exc}") from exc

    def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        if self._proc is None:
            raise McpError("MCP client not started; call start() or initialize() first")

        with self._write_lock:
            req_id = self._next_id
            self._next_id += 1

        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params

        self._send_json(msg)

        effective_timeout = self.request_timeout if timeout is None else max(0.05, float(timeout))
        deadline = time.monotonic() + effective_timeout

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpTimeoutError(f"MCP request {method!r} timed out after {effective_timeout:.2f}s")
            try:
                line = self._stdout_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise McpTimeoutError(
                    f"MCP request {method!r} timed out after {effective_timeout:.2f}s"
                ) from exc

            if line is None:
                rc = self._proc.poll()
                stderr_tail = " | ".join(self._stderr_lines)
                raise McpError(
                    f"MCP server closed stdout unexpectedly during {method!r} (rc={rc}, stderr={stderr_tail!r})"
                )

            trimmed = line.strip()
            if not trimmed:
                continue

            try:
                response = json.loads(trimmed)
            except json.JSONDecodeError as exc:
                raise McpError(f"Invalid JSON from MCP server: {trimmed!r}") from exc

            if not isinstance(response, dict):
                continue
            if response.get("id") != req_id:
                continue

            if "error" in response and response["error"] is not None:
                err = response["error"]
                raise McpError(f"MCP JSON-RPC error on {method!r}: {err}")
            return response.get("result")

    def notify_initialized(self) -> None:
        """Send the MCP notifications/initialized notification."""
        self._send_json({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def initialize(
        self,
        client_info: dict[str, str] | None = None,
        protocol_version: str = "2024-11-05",
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Start the server if needed and complete initialize + notifications/initialized."""
        self.start()
        result = self._request(
            "initialize",
            params={
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": client_info or {"name": "exynova-mcp-client", "version": "0.1.0"},
            },
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise McpError(f"Unexpected initialize result: {result!r}")
        self.protocol_version = str(result.get("protocolVersion") or protocol_version)
        self.capabilities = dict(result.get("capabilities") or {})
        self.server_info = dict(result.get("serverInfo") or {})
        self.notify_initialized()
        self.initialized = True
        return result

    def ping(self, timeout: float | None = None) -> dict[str, Any]:
        """Send an MCP ping request."""
        result = self._request("ping", timeout=timeout)
        return result if isinstance(result, dict) else {}

    def list_tools(self, timeout: float | None = None) -> list[dict[str, Any]]:
        """List available tools exposed by the MCP server."""
        result = self._request("tools/list", timeout=timeout)
        if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
            raise McpError(f"Unexpected tools/list response: {result!r}")
        return list(result["tools"])

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Invoke an MCP tool by name with JSON arguments."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string")
        result = self._request(
            "tools/call",
            params={"name": name, "arguments": arguments or {}},
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise McpError(f"Unexpected tools/call response: {result!r}")
        return result

    def close(self, terminate_timeout: float = 2.0) -> None:
        """Terminate the MCP subprocess cleanly and close all stdio pipes."""
        proc = self._proc
        self._proc = None
        self.initialized = False
        if proc is None:
            return

        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass

        if proc.poll() is None:
            try:
                proc.wait(timeout=min(0.5, terminate_timeout))
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=terminate_timeout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)

        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

        for thread in (self._stdout_thread, self._stderr_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.5)
        self._stdout_thread = None
        self._stderr_thread = None


_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "169.254.169.254",
        "100.100.100.200",
    }
)


def _check_ip_allowed(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_loopback: bool,
    allow_private_network: bool,
) -> None:
    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
        raise McpSecurityError(f"Blocked unsafe IP address for MCP HTTP endpoint: {ip_obj}")
    if ip_obj.is_loopback:
        if not allow_loopback:
            raise McpSecurityError(f"Loopback MCP HTTP endpoint blocked: {ip_obj}")
        return
    if ip_obj.is_private or ip_obj.is_reserved:
        if not allow_private_network:
            raise McpSecurityError(f"Private/reserved network MCP HTTP endpoint blocked: {ip_obj}")


def validate_http_endpoint_url(
    endpoint_url: str,
    *,
    allow_loopback: bool = True,
    allow_private_network: bool = False,
) -> str:
    """Validate an MCP Streamable-HTTP endpoint URL against SSRF and unsafe schemes."""
    if not isinstance(endpoint_url, str) or not endpoint_url.strip():
        raise McpSecurityError("MCP HTTP endpoint URL must not be empty")
    raw = endpoint_url.strip()
    parsed = urllib.parse.urlsplit(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise McpSecurityError(f"Unsupported MCP endpoint scheme {scheme!r}; expected http or https")
    if parsed.username or parsed.password:
        raise McpSecurityError("Embedded credentials in MCP endpoint URL are not allowed")

    host = (parsed.hostname or "").strip()
    if not host:
        raise McpSecurityError(f"MCP HTTP endpoint URL missing hostname: {raw!r}")

    lower_host = host.lower()
    if lower_host in _BLOCKED_METADATA_HOSTS:
        raise McpSecurityError(f"Blocked cloud metadata host for MCP HTTP endpoint: {host!r}")

    if lower_host == "localhost":
        if not allow_loopback:
            raise McpSecurityError("Loopback 'localhost' MCP endpoint blocked")
        return raw

    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        _check_ip_allowed(
            ip_literal,
            allow_loopback=allow_loopback,
            allow_private_network=allow_private_network,
        )
        return raw

    try:
        addr_infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        for info in addr_infos:
            resolved_ip_str = info[4][0].split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(resolved_ip_str)
            except ValueError:
                continue
            _check_ip_allowed(
                resolved_ip,
                allow_loopback=allow_loopback,
                allow_private_network=allow_private_network,
            )
    except socket.gaierror:
        # Offline environments may not resolve public hostnames; literal/metadata checks already ran.
        pass

    return raw


def _parse_sse_json_events(raw_text: str) -> list[dict[str, Any]]:
    """Decode `text/event-stream` `data: {...}` payloads into JSON objects."""
    events: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        joined = "\n".join(data_lines).strip()
        data_lines.clear()
        if not joined or joined == "[DONE]":
            return
        try:
            obj = json.loads(joined)
        except json.JSONDecodeError as exc:
            raise McpError(f"Invalid JSON inside MCP SSE event: {joined!r}") from exc
        if isinstance(obj, dict):
            events.append(obj)

    for line in raw_text.splitlines():
        stripped = line.rstrip("\r")
        if stripped == "":
            _flush()
        elif stripped.startswith(":"):
            continue
        elif stripped.startswith("data:"):
            data_lines.append(stripped[5:].lstrip(" "))
        # Other SSE fields (event:, id:, retry:) do not alter JSON-RPC payload decoding.
    _flush()
    return events


class StreamableHttpMcpClient:
    """Streamable-HTTP JSON-RPC 2.0 MCP client supporting JSON and SSE responses."""

    def __init__(
        self,
        endpoint_url: str,
        headers: dict[str, str] | None = None,
        request_timeout: float = 10.0,
        *,
        allow_loopback: bool = True,
        allow_private_network: bool = False,
    ) -> None:
        self.endpoint_url = validate_http_endpoint_url(
            endpoint_url,
            allow_loopback=allow_loopback,
            allow_private_network=allow_private_network,
        )
        self.extra_headers = dict(headers) if headers else {}
        self.request_timeout = max(0.1, float(request_timeout))
        self.session_id: str | None = None
        self.initialized = False
        self.protocol_version: str | None = None
        self.capabilities: dict[str, Any] = {}
        self.server_info: dict[str, Any] = {}
        self.last_content_type: str | None = None
        self._next_id = 1
        self._lock = threading.Lock()

    def __enter__(self) -> StreamableHttpMcpClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _post_jsonrpc(
        self,
        message: dict[str, Any],
        timeout: float | None = None,
        expect_response: bool = True,
    ) -> Any:
        payload = json.dumps(message, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.extra_headers,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        req = urllib.request.Request(
            self.endpoint_url,
            data=payload,
            method="POST",
            headers=headers,
        )
        eff_timeout = self.request_timeout if timeout is None else max(0.05, float(timeout))

        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid.strip()
                ctype = (resp.headers.get("Content-Type") or "").lower()
                raw_bytes = resp.read()
                status = getattr(resp, "status", 200)
                if status != HTTPStatus.ACCEPTED:
                    self.last_content_type = ctype
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except OSError:
                pass
            finally:
                exc.close()
            raise McpError(f"HTTP {exc.code} from MCP endpoint {self.endpoint_url}: {err_body}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise McpTimeoutError(f"MCP HTTP request timed out: {exc.reason}") from exc
            raise McpError(f"Failed connecting to MCP HTTP endpoint {self.endpoint_url}: {exc.reason}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise McpTimeoutError(f"MCP HTTP request timed out after {eff_timeout:.2f}s") from exc

        text = raw_bytes.decode("utf-8", errors="replace")
        if status == HTTPStatus.ACCEPTED or (not expect_response and not text.strip()):
            return None

        req_id = message.get("id")
        if "text/event-stream" in ctype:
            events = _parse_sse_json_events(text)
            if not events:
                raise McpError("MCP SSE response contained no JSON-RPC events")
            target = next((ev for ev in events if ev.get("id") == req_id), events[-1])
            if "error" in target and target["error"] is not None:
                raise McpError(f"MCP JSON-RPC error: {target['error']}")
            return target.get("result")

        if not text.strip():
            return None
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise McpError(f"Invalid JSON from MCP HTTP endpoint: {text!r}") from exc
        if isinstance(decoded, list):
            decoded = next((item for item in decoded if isinstance(item, dict) and item.get("id") == req_id), {})
        if not isinstance(decoded, dict):
            raise McpError(f"Unexpected MCP JSON response type: {type(decoded).__name__}")
        if "error" in decoded and decoded["error"] is not None:
            raise McpError(f"MCP JSON-RPC error: {decoded['error']}")
        return decoded.get("result")

    def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        return self._post_jsonrpc(msg, timeout=timeout, expect_response=True)

    def notify_initialized(self, timeout: float | None = None) -> None:
        """Send the MCP notifications/initialized notification."""
        self._post_jsonrpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=timeout,
            expect_response=False,
        )

    def initialize(
        self,
        client_info: dict[str, str] | None = None,
        protocol_version: str = "2024-11-05",
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Complete Streamable-HTTP MCP initialize + notifications/initialized handshake."""
        result = self._request(
            "initialize",
            params={
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": client_info or {"name": "exynova-http-mcp-client", "version": "0.1.0"},
            },
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise McpError(f"Unexpected initialize result: {result!r}")
        self.protocol_version = str(result.get("protocolVersion") or protocol_version)
        self.capabilities = dict(result.get("capabilities") or {})
        self.server_info = dict(result.get("serverInfo") or {})
        self.notify_initialized(timeout=timeout)
        self.initialized = True
        return result

    def ping(self, timeout: float | None = None) -> dict[str, Any]:
        """Send an MCP ping request."""
        result = self._request("ping", timeout=timeout)
        return result if isinstance(result, dict) else {}

    def list_tools(self, timeout: float | None = None) -> list[dict[str, Any]]:
        """List available tools exposed by the Streamable-HTTP MCP server."""
        result = self._request("tools/list", timeout=timeout)
        if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
            raise McpError(f"Unexpected tools/list response: {result!r}")
        return list(result["tools"])

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Invoke an MCP tool over Streamable-HTTP."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string")
        result = self._request(
            "tools/call",
            params={"name": name, "arguments": arguments or {}},
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise McpError(f"Unexpected tools/call response: {result!r}")
        return result

    def close(self) -> None:
        """Close the HTTP MCP session via DELETE if a session ID is active."""
        sid = self.session_id
        self.initialized = False
        self.session_id = None
        if not sid:
            return
        headers = {"Mcp-Session-Id": sid, **self.extra_headers}
        req = urllib.request.Request(self.endpoint_url, method="DELETE", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=min(2.0, self.request_timeout)):
                pass
        except (urllib.error.URLError, OSError):
            pass


class _StreamableMcpHttpHandler(BaseHTTPRequestHandler):
    server: "StreamableHttpMcpServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json_bytes(
        self,
        status: int,
        payload_bytes: bytes,
        content_type: str,
        session_id: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        if session_id:
            self.send_header("Mcp-Session-Id", session_id)
        self.send_header("Content-Length", str(len(payload_bytes)))
        self.end_headers()
        self.wfile.write(payload_bytes)

    def _send_rpc_response(self, rpc_payload: dict[str, Any], session_id: str | None = None) -> None:
        mode = self.server.response_mode
        if mode == "sse":
            body = f"event: message\ndata: {json.dumps(rpc_payload, ensure_ascii=False)}\n\n".encode("utf-8")
            self._send_json_bytes(
                HTTPStatus.OK,
                body,
                "text/event-stream; charset=utf-8",
                session_id=session_id,
            )
            return
        body = json.dumps(rpc_payload, ensure_ascii=False).encode("utf-8")
        self._send_json_bytes(
            HTTPStatus.OK,
            body,
            "application/json; charset=utf-8",
            session_id=session_id,
        )

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != self.server.endpoint_path:
            self._send_json_bytes(HTTPStatus.NOT_FOUND, b'{"error":"not_found"}', "application/json")
            return
        sid = (self.headers.get("Mcp-Session-Id") or "").strip()
        if sid:
            self.server.sessions.pop(sid, None)
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != self.server.endpoint_path:
            self._send_json_bytes(HTTPStatus.NOT_FOUND, b'{"error":"not_found"}', "application/json")
            return

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 2 * 1024 * 1024:
            self._send_json_bytes(HTTPStatus.BAD_REQUEST, b'{"error":"invalid_content_length"}', "application/json")
            return

        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json_bytes(HTTPStatus.BAD_REQUEST, b'{"error":"invalid_json"}', "application/json")
            return

        if not isinstance(msg, dict):
            self._send_json_bytes(HTTPStatus.BAD_REQUEST, b'{"error":"expected_json_object"}', "application/json")
            return

        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        sid = (self.headers.get("Mcp-Session-Id") or "").strip() or None

        if method == "initialize":
            sid = secrets.token_urlsafe(16)
            self.server.sessions[sid] = {
                "created_at": time.time(),
                "client_info": params.get("clientInfo", {}),
                "initialized": False,
            }
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": str(params.get("protocolVersion") or "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": dict(self.server.server_info),
                },
            }
            self._send_rpc_response(resp, session_id=sid)
            return

        if self.server.require_session:
            if not sid or sid not in self.server.sessions:
                self._send_json_bytes(
                    HTTPStatus.NOT_FOUND if sid else HTTPStatus.BAD_REQUEST,
                    json.dumps({"error": "invalid_or_missing_mcp_session"}).encode("utf-8"),
                    "application/json",
                )
                return

        if req_id is None:
            if method == "notifications/initialized" and sid and sid in self.server.sessions:
                self.server.sessions[sid]["initialized"] = True
            self._send_json_bytes(HTTPStatus.ACCEPTED, b"", "application/json", session_id=sid)
            return

        if method == "ping":
            self._send_rpc_response({"jsonrpc": "2.0", "id": req_id, "result": {}}, session_id=sid)
            return

        if method == "tools/list":
            self._send_rpc_response(
                {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.server.list_tool_specs()}},
                session_id=sid,
            )
            return

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if tool_name not in self.server._tool_handlers:
                self._send_rpc_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    },
                    session_id=sid,
                )
                return
            try:
                out = self.server._tool_handlers[tool_name](arguments)
                if isinstance(out, dict) and "content" in out:
                    result = out
                else:
                    text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                    result = {"content": [{"type": "text", "text": text}], "isError": False}
                self._send_rpc_response({"jsonrpc": "2.0", "id": req_id, "result": result}, session_id=sid)
            except Exception as exc:  # noqa: BLE001
                self._send_rpc_response(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": str(exc)}], "isError": True},
                    },
                    session_id=sid,
                )
            return

        self._send_rpc_response(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            },
            session_id=sid,
        )


class StreamableHttpMcpServer(ThreadingHTTPServer):
    """Loopback Streamable-HTTP MCP server supporting JSON and SSE response modes."""

    allow_reuse_address = True

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        endpoint_path: str = "/mcp",
        response_mode: str = "json",
        require_session: bool = True,
        server_info: dict[str, str] | None = None,
    ) -> None:
        normalized_host = "127.0.0.1" if host == "localhost" else host
        if normalized_host not in ("127.0.0.1", "::1"):
            raise McpSecurityError(f"Refusing non-loopback StreamableHttpMcpServer host: {host!r}")
        if response_mode not in ("json", "sse"):
            raise ValueError(f"response_mode must be 'json' or 'sse', got {response_mode!r}")

        self.endpoint_path = endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"
        self.response_mode = response_mode
        self.require_session = require_session
        self.server_info = server_info or {"name": "exynova-streamable-http-mcp", "version": "0.1.0"}
        self.sessions: dict[str, dict[str, Any]] = {}
        self._tool_specs: list[dict[str, Any]] = []
        self._tool_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self._thread: threading.Thread | None = None
        super().__init__((normalized_host, int(port)), _StreamableMcpHttpHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}{self.endpoint_path}"

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
    ) -> None:
        self._tool_specs = [t for t in self._tool_specs if t.get("name") != name]
        self._tool_specs.append(
            {
                "name": name,
                "description": description,
                "inputSchema": input_schema,
            }
        )
        self._tool_handlers[name] = handler

    def list_tool_specs(self) -> list[dict[str, Any]]:
        return list(self._tool_specs)

    def start(self) -> StreamableHttpMcpServer:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self.serve_forever, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def __enter__(self) -> StreamableHttpMcpServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
