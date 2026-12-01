"""Tool registry with schema lookup, caching, and policy-gated execution."""

from __future__ import annotations

import time
from typing import Any, Callable

from contracts.v1 import compute_tool_call_fingerprint, redact_secrets
from harness.core.types import ToolResult, ToolSpec

ToolHandler = Callable[[dict[str, Any]], str]


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self._cache: dict[str, str] = {}

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def get_spec(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return [self._specs[k] for k in sorted(self._specs)]

    def clear_cache(self) -> None:
        self._cache.clear()

    def execute(self, name: str, arguments: dict[str, Any], tool_call_id: str) -> ToolResult:
        spec = self._specs.get(name)
        handler = self._handlers.get(name)
        if spec is None or handler is None:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=name,
                content=f"Unknown tool: {name}",
                is_error=True,
            )

        fp = compute_tool_call_fingerprint(name, arguments)
        if spec.idempotent and fp in self._cache:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=name,
                content=self._cache[fp],
                is_error=False,
                cached=True,
                duration_ms=0.0,
            )

        t0 = time.perf_counter()
        try:
            raw_out = handler(arguments)
            cleaned = redact_secrets(str(raw_out))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            # Invalidate idempotent read cache on any workspace-mutating tool
            if not spec.idempotent or spec.permission_tier in ("workspace_write", "destructive"):
                self._cache.clear()
            elif spec.idempotent:
                self._cache[fp] = cleaned
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=name,
                content=cleaned,
                is_error=False,
                cached=False,
                duration_ms=dt_ms,
            )
        except Exception as exc:  # noqa: BLE001
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=name,
                content=redact_secrets(f"Tool execution error ({type(exc).__name__}): {exc}"),
                is_error=True,
                cached=False,
                duration_ms=dt_ms,
            )
