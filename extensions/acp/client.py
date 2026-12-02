"""Agent Client Protocol (ACP) JSON-RPC 2.0 client over stdio and loopback HTTP."""

from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from extensions.mcp.client import (
    McpError,
    McpSecurityError,
    McpTimeoutError,
    _parse_sse_json_events,
    _validate_command,
    validate_http_endpoint_url,
)
from extensions.mcp.presets import ALLOWED_STDIO_EXECUTABLES, DEFAULT_WORKSPACE_ROOT


class AcpError(McpError):
    """Base error raised by AcpClient on protocol or transport failures."""


class AcpTimeoutError(AcpError, McpTimeoutError):
    """Raised when an ACP JSON-RPC request exceeds its bounded timeout."""


class AcpSecurityError(AcpError, McpSecurityError):
    """Raised when an ACP endpoint or command fails security validation."""


class AcpClient:
    """JSON-RPC 2.0 Agent Client Protocol client supporting stdio and loopback HTTP/SSE."""

    def __init__(
        self,
        *,
        transport: str = "http",
        endpoint_url: str | None = None,
        command: str | Sequence[str] | None = None,
        args: Sequence[str] = (),
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        request_timeout: float = 10.0,
        allowlist: Iterable[str] | None = None,
        allow_loopback: bool = True,
        allow_private_network: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        mode = transport.lower().strip()
        if mode not in ("http", "stdio"):
            raise ValueError(f"Unsupported ACP transport: {transport!r}")
        self.transport = mode
        self.request_timeout = max(0.1, float(request_timeout))
        self.extra_headers = dict(headers) if headers else {}
        self.initialized = False
        self.agent_info: dict[str, Any] = {}
        self.agent_capabilities: dict[str, Any] = {}
        self.last_updates: list[dict[str, Any]] = []

        self._next_id = 1
        self._lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, queue.Queue[dict[str, Any] | None]] = {}
        self._on_update_callbacks: list[Callable[[dict[str, Any]], None]] = []
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=100)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

        if mode == "http":
            if not endpoint_url:
                raise ValueError("endpoint_url is required for HTTP ACP transport")
            try:
                self.endpoint_url = validate_http_endpoint_url(
                    endpoint_url,
                    allow_loopback=allow_loopback,
                    allow_private_network=allow_private_network,
                )
            except McpSecurityError as exc:
                raise AcpSecurityError(str(exc)) from exc
            self.argv: list[str] = []
            self.cwd = Path(cwd) if cwd is not None else DEFAULT_WORKSPACE_ROOT
            self.env: dict[str, str] | None = None
        else:
            if command is None:
                raise ValueError("command is required for stdio ACP transport")
            resolved_allowlist = (
                frozenset(str(x).strip().lower() for x in allowlist if str(x).strip())
                if allowlist is not None
                else ALLOWED_STDIO_EXECUTABLES
            )
            try:
                self.argv = _validate_command(command, args, resolved_allowlist)
            except McpSecurityError as exc:
                raise AcpSecurityError(str(exc)) from exc
            self.endpoint_url = ""
            self.cwd = Path(cwd) if cwd is not None else DEFAULT_WORKSPACE_ROOT
            self.env = dict(env) if env is not None else None

    @classmethod
    def http(
        cls,
        endpoint_url: str,
        *,
        request_timeout: float = 10.0,
        allow_loopback: bool = True,
        allow_private_network: bool = False,
        headers: dict[str, str] | None = None,
    ) -> AcpClient:
        return cls(
            transport="http",
            endpoint_url=endpoint_url,
            request_timeout=request_timeout,
            allow_loopback=allow_loopback,
            allow_private_network=allow_private_network,
            headers=headers,
        )

    @classmethod
    def stdio(
        cls,
        command: str | Sequence[str],
        args: Sequence[str] = (),
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        request_timeout: float = 10.0,
        allowlist: Iterable[str] | None = None,
    ) -> AcpClient:
        return cls(
            transport="stdio",
            command=command,
            args=args,
            cwd=cwd,
            env=env,
            request_timeout=request_timeout,
            allowlist=allowlist,
        )

    def __enter__(self) -> AcpClient:
        if self.transport == "stdio":
            self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> AcpClient:
        if self.transport != "stdio":
            return self
        if self._proc is not None and self._proc.poll() is None:
            return self

        proc_env = os.environ.copy()
        if self.env:
            proc_env.update(self.env)

        with self._pending_lock:
            self._pending.clear()
        self._stderr_lines.clear()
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
        self._stdout_thread = threading.Thread(target=self._pump_stdout, args=(self._proc.stdout,), daemon=True)
        self._stderr_thread = threading.Thread(target=self._pump_stderr, args=(self._proc.stderr,), daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        return self

    def _pump_stdout(self, pipe: Any) -> None:
        try:
            for line in iter(pipe.readline, ""):
                trimmed = line.strip()
                if not trimmed:
                    continue
                try:
                    decoded = json.loads(trimmed)
                except json.JSONDecodeError:
                    continue
                if not isinstance(decoded, dict):
                    continue
                if decoded.get("method") == "session/update" and "id" not in decoded:
                    upd_params = decoded.get("params")
                    if isinstance(upd_params, dict):
                        self.last_updates.append(upd_params)
                        with self._pending_lock:
                            cbs = list(self._on_update_callbacks)
                        for cb in cbs:
                            cb(upd_params)
                    continue
                req_id = decoded.get("id")
                if req_id is not None:
                    with self._pending_lock:
                        q = self._pending.get(int(req_id))
                    if q is not None:
                        q.put(decoded)
        finally:
            with self._pending_lock:
                for q in self._pending.values():
                    q.put(None)

    def _pump_stderr(self, pipe: Any) -> None:
        for line in iter(pipe.readline, ""):
            stripped = line.rstrip("\r\n")
            if stripped:
                self._stderr_lines.append(stripped)

    def _next_req_id(self) -> int:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            return rid

    def _send_stdio(self, message: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise AcpError("ACP stdio subprocess is not running")
        payload = json.dumps(message, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except OSError as exc:
                raise AcpError(f"Failed writing to ACP stdio stdin: {exc}") from exc

    def _request_stdio(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> Any:
        self.start()
        req_id = self._next_req_id()
        resp_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        with self._pending_lock:
            self._pending[req_id] = resp_queue
            if on_update is not None:
                self._on_update_callbacks.append(on_update)

        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params

        eff_timeout = self.request_timeout if timeout is None else max(0.05, float(timeout))
        try:
            self._send_stdio(msg)
            try:
                decoded = resp_queue.get(timeout=eff_timeout)
            except queue.Empty as exc:
                raise AcpTimeoutError(
                    f"ACP stdio request {method!r} timed out after {eff_timeout:.2f}s"
                ) from exc

            if decoded is None:
                rc = self._proc.poll() if self._proc is not None else None
                stderr_tail = " | ".join(self._stderr_lines)
                raise AcpError(
                    f"ACP server closed stdout unexpectedly during {method!r} (rc={rc}, stderr={stderr_tail!r})"
                )

            if "error" in decoded and decoded["error"] is not None:
                raise AcpError(f"ACP JSON-RPC error on {method!r}: {decoded['error']}")
            return decoded.get("result")
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)
                if on_update is not None and on_update in self._on_update_callbacks:
                    self._on_update_callbacks.remove(on_update)

    def _request_http(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> Any:
        req_id = self._next_req_id()
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params

        payload = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.extra_headers,
        }
        req = urllib.request.Request(self.endpoint_url, data=payload, method="POST", headers=headers)
        eff_timeout = self.request_timeout if timeout is None else max(0.05, float(timeout))

        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except OSError:
                pass
            finally:
                exc.close()
            raise AcpError(f"HTTP {exc.code} from ACP endpoint {self.endpoint_url}: {err_body}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise AcpTimeoutError(f"ACP HTTP request timed out: {exc.reason}") from exc
            raise AcpError(f"Failed connecting to ACP endpoint {self.endpoint_url}: {exc.reason}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise AcpTimeoutError(f"ACP HTTP request timed out after {eff_timeout:.2f}s") from exc

        if "text/event-stream" in ctype:
            events = _parse_sse_json_events(raw)
            final_msg: dict[str, Any] | None = None
            for ev in events:
                if ev.get("method") == "session/update" and "id" not in ev:
                    upd_params = ev.get("params")
                    if isinstance(upd_params, dict):
                        self.last_updates.append(upd_params)
                        if on_update is not None:
                            on_update(upd_params)
                elif ev.get("id") == req_id:
                    final_msg = ev
            if final_msg is None:
                raise AcpError(f"ACP SSE response missing final result for {method!r}")
            if "error" in final_msg and final_msg["error"] is not None:
                raise AcpError(f"ACP JSON-RPC error on {method!r}: {final_msg['error']}")
            return final_msg.get("result")

        decoded = json.loads(raw)
        if not isinstance(decoded, dict):
            raise AcpError(f"Unexpected ACP HTTP response: {decoded!r}")
        if "error" in decoded and decoded["error"] is not None:
            raise AcpError(f"ACP JSON-RPC error on {method!r}: {decoded['error']}")
        return decoded.get("result")

    def _request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> Any:
        if self.transport == "stdio":
            return self._request_stdio(method, params, on_update=on_update, timeout=timeout)
        return self._request_http(method, params, on_update=on_update, timeout=timeout)

    def initialize(
        self,
        protocol_version: int = 1,
        client_info: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Complete ACP initialize handshake."""
        result = self._request(
            "initialize",
            params={
                "protocolVersion": int(protocol_version),
                "clientCapabilities": {},
                "clientInfo": client_info or {"name": "exynova-acp-client", "version": "0.1.0"},
            },
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise AcpError(f"Unexpected ACP initialize result: {result!r}")
        self.agent_info = dict(result.get("agentInfo") or {})
        self.agent_capabilities = dict(result.get("agentCapabilities") or {})
        self.initialized = True
        return result

    def new_session(
        self,
        cwd: str | Path | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Create a new ACP session (`session/new`)."""
        result = self._request(
            "session/new",
            params={
                "cwd": str(cwd or self.cwd),
                "mcpServers": list(mcp_servers or []),
            },
            timeout=timeout,
        )
        if not isinstance(result, dict) or not result.get("sessionId"):
            raise AcpError(f"Unexpected session/new result: {result!r}")
        return result

    def prompt(
        self,
        session_id: str,
        content: str | list[dict[str, Any]],
        *,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send `session/prompt`, invoking `on_update` for each streamed `session/update`."""
        self.last_updates.clear()
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
        result = self._request(
            "session/prompt",
            params={"sessionId": session_id, "prompt": blocks},
            on_update=on_update,
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise AcpError(f"Unexpected session/prompt result: {result!r}")
        return result

    def cancel(self, session_id: str, timeout: float | None = None) -> dict[str, Any]:
        """Request cancellation of an active ACP session (`session/cancel`)."""
        result = self._request(
            "session/cancel",
            params={"sessionId": session_id},
            timeout=timeout,
        )
        return result if isinstance(result, dict) else {"sessionId": session_id, "cancelled": True}

    def close(self, terminate_timeout: float = 2.0) -> None:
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
