"""Stdio JSON-RPC 2.0 MCP client with allowlisted subprocess launch and bounded timeouts."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Sequence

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
