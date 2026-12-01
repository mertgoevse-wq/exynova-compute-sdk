"""Shared adapter base types, HTTP/SSE helpers, rate tracking, and error classification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Iterator, Mapping
import urllib.error
import urllib.parse
import urllib.request

from providers.auth import CredentialStore
from providers.registry import ProviderSpec


@dataclass(frozen=True)
class ModelInfo:
    """Normalized model metadata returned by provider model discovery."""

    id: str
    name: str
    is_free: bool
    context_length: int | None
    capabilities: list[str]
    available: bool
    raw_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool call emitted by an assistant response."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass(frozen=True)
class StreamChunk:
    """Normalized streaming delta emitted during chat streaming."""

    delta_text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChatResponse:
    """Normalized non-streaming chat completion response."""

    provider_id: str
    model: str
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None


class ProviderError(RuntimeError):
    """Structured error raised by ExyNova provider adapters."""

    def __init__(
        self,
        provider_id: str,
        error_kind: str,
        message: str,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        raw_body: str | None = None,
    ) -> None:
        super().__init__(f"[{provider_id}] ({error_kind}) {message}")
        self.provider_id = provider_id
        self.error_kind = error_kind
        self.message = message
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.raw_body = raw_body


def _parse_retry_after(headers: Mapping[str, str] | None, body: str) -> float | None:
    if headers:
        for key, value in headers.items():
            if key.lower() == "retry-after":
                try:
                    return float(value.strip())
                except ValueError:
                    pass
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                for detail in err.get("details", []) or []:
                    if isinstance(detail, dict) and "retryDelay" in detail:
                        delay = str(detail["retryDelay"]).rstrip("s")
                        return float(delay)
    except (ValueError, TypeError):
        pass
    return None


def classify_http_error(
    provider_id: str,
    status_code: int,
    body: str,
    headers: Mapping[str, str] | None = None,
) -> ProviderError:
    """Map HTTP status codes into honest, structured ProviderError instances."""
    retry_after = _parse_retry_after(headers, body)
    snippet = body[:400].strip()

    if status_code == 401:
        extra = (
            " (ExyNova does not spoof client headers; generic HTTP clients rejected by server)"
            if provider_id == "agentrouter"
            else ""
        )
        return ProviderError(
            provider_id=provider_id,
            error_kind="auth_unauthorized",
            message=f"HTTP 401 Unauthorized{extra}: {snippet}",
            status_code=401,
            raw_body=body,
        )
    if status_code == 402:
        return ProviderError(
            provider_id=provider_id,
            error_kind="payment_required",
            message=f"HTTP 402 Payment/Credits Required: {snippet}",
            status_code=402,
            raw_body=body,
        )
    if status_code == 403:
        return ProviderError(
            provider_id=provider_id,
            error_kind="forbidden",
            message=f"HTTP 403 Forbidden: {snippet}",
            status_code=403,
            raw_body=body,
        )
    if status_code == 429:
        return ProviderError(
            provider_id=provider_id,
            error_kind="rate_limited",
            message=f"HTTP 429 Rate Limited: {snippet}",
            status_code=429,
            retry_after_s=retry_after,
            raw_body=body,
        )
    return ProviderError(
        provider_id=provider_id,
        error_kind="http_error",
        message=f"HTTP {status_code}: {snippet}",
        status_code=status_code,
        retry_after_s=retry_after,
        raw_body=body,
    )


class RpmRateTracker:
    """Thread-safe 60-second sliding-window RPM tracker (e.g., NVIDIA NIM 40 RPM)."""

    def __init__(self, rpm_limit: int, window_seconds: float = 60.0) -> None:
        if rpm_limit <= 0:
            raise ValueError("rpm_limit must be positive")
        self.rpm_limit = rpm_limit
        self.window_seconds = window_seconds
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def remaining(self) -> int:
        with self._lock:
            self._prune(time.monotonic())
            return max(0, self.rpm_limit - len(self._timestamps))

    def acquire(self, provider_id: str, wait: bool = False) -> None:
        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                self._prune(now)
                if len(self._timestamps) < self.rpm_limit:
                    self._timestamps.append(now)
                    return
                oldest = self._timestamps[0]
                sleep_for = max(0.01, (oldest + self.window_seconds) - now)
                if not wait:
                    raise ProviderError(
                        provider_id=provider_id,
                        error_kind="rate_limited",
                        message=(
                            f"Client-side RPM limit reached ({self.rpm_limit} RPM); "
                            f"retry in {sleep_for:.2f}s"
                        ),
                        status_code=429,
                        retry_after_s=sleep_for,
                    )
            time.sleep(sleep_for)


def validate_http_url(url: str, provider_id: str) -> str:
    """Ensure URL is a well-formed http or https URL."""
    cleaned = (url or "").strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProviderError(
            provider_id=provider_id,
            error_kind="invalid_config",
            message=f"Invalid http(s) URL: {url!r}",
        )
    return cleaned.rstrip("/")


def normalize_tool_definition(tool: dict[str, Any]) -> dict[str, Any]:
    """Normalize a tool schema into OpenAI function tool format."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = tool["function"]
        return {
            "type": "function",
            "function": {
                "name": str(fn["name"]),
                "description": str(fn.get("description", "")),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            },
        }
    return {
        "type": "function",
        "function": {
            "name": str(tool["name"]),
            "description": str(tool.get("description", "")),
            "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
        },
    }


def safe_json_loads(raw_args: str) -> dict[str, Any]:
    """Parse tool-call JSON arguments without crashing on partial or empty strings."""
    if not raw_args or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw": raw_args}


def http_json_request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
    provider_id: str = "",
) -> dict[str, Any] | list[Any]:
    """Execute a stdlib urllib JSON request with uniform error classification."""
    req_headers = {
        "Accept": "application/json",
        "User-Agent": "ExyNova/0.1",
    }
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        headers_dict = dict(exc.headers.items())
        exc.close()
        raise classify_http_error(provider_id, exc.code, body, headers_dict) from exc
    except TimeoutError as exc:
        raise ProviderError(provider_id, "timeout", f"Request timed out: {exc}") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise ProviderError(provider_id, "timeout", f"Request timed out: {exc.reason}") from exc
        raise ProviderError(provider_id, "network_error", f"Network error: {exc.reason}") from exc


def iter_sse_events(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = 60.0,
    provider_id: str = "",
) -> Iterator[dict[str, Any]]:
    """POST JSON and yield parsed SSE data payloads using stdlib urllib.request."""
    req_headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
        "User-Agent": "ExyNova/0.1",
    }
    req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers=req_headers,
    )
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        headers_dict = dict(exc.headers.items())
        exc.close()
        raise classify_http_error(provider_id, exc.code, body, headers_dict) from exc
    except TimeoutError as exc:
        raise ProviderError(provider_id, "timeout", f"SSE request timed out: {exc}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(provider_id, "network_error", f"SSE network error: {exc.reason}") from exc

    with resp:
        data_lines: list[str] = []
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if not data_lines:
                    continue
                joined = "\n".join(data_lines).strip()
                data_lines.clear()
                if joined == "[DONE]":
                    return
                try:
                    event = json.loads(joined)
                except json.JSONDecodeError as exc:
                    raise ProviderError(
                        provider_id, "protocol_error", f"Invalid SSE JSON payload: {joined[:200]}"
                    ) from exc
                if isinstance(event, dict):
                    yield event
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            joined = "\n".join(data_lines).strip()
            if joined and joined != "[DONE]":
                event = json.loads(joined)
                if isinstance(event, dict):
                    yield event


class ProviderAdapter(ABC):
    """Abstract interface implemented by all ExyNova provider adapters."""

    def __init__(
        self,
        spec: ProviderSpec,
        credential_store: CredentialStore | None = None,
    ) -> None:
        self.spec = spec
        self.credential_store = credential_store or CredentialStore()
        self.rpm_tracker = RpmRateTracker(spec.rpm_limit) if spec.rpm_limit else None

    @abstractmethod
    def fetch_models(self, timeout: float = 15.0) -> list[ModelInfo]:
        """Discover models directly from the live endpoint, CLI, or local disk."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float = 60.0,
    ) -> ChatResponse | Iterator[StreamChunk]:
        """Execute a chat completion or streaming chat completion."""

    def health_check(self, timeout: float = 10.0) -> dict[str, Any]:
        """Run an honest live connectivity check via fetch_models()."""
        start = time.perf_counter()
        try:
            models = self.fetch_models(timeout=timeout)
            return {
                "provider_id": self.spec.provider_id,
                "ok": True,
                "status": "reachable",
                "model_count": len(models),
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }
        except ProviderError as exc:
            return {
                "provider_id": self.spec.provider_id,
                "ok": False,
                "status": exc.error_kind,
                "status_code": exc.status_code,
                "error": exc.message,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }
