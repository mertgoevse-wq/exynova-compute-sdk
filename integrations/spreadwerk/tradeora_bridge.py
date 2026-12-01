"""Strict PAPER_ONLY loopback HTTP bridge for local TradeOra (127.0.0.1:8765-8775)."""

from __future__ import annotations

import json
import posixpath
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

LIVE_ORDER_BLOCKED_MSG = "LIVE_ORDER_BLOCKED: ExyNova Finance operates strictly in PAPER_ONLY mode"
TRADEORA_PORT_MIN = 8765
TRADEORA_PORT_MAX = 8775

ALLOWLISTED_ENDPOINTS: dict[str, tuple[str, ...]] = {
    "/v1/health": ("GET",),
    "/v1/motivation/status": ("GET",),
    "/v1/ai/reward": ("GET", "POST"),
    "/v1/neural": ("GET", "POST"),
    "/v1/execution": ("POST",),
    "/v1/training/harness/start": ("POST",),
}


class TradeOraBridge:
    """Loopback-only HTTP client for local TradeOra enforcing strict PAPER_ONLY invariants."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        timeout_s: float = 5.0,
        *,
        allow_costs: bool = False,
        execution_authority: str = "NONE",
    ) -> None:
        if allow_costs is not False or execution_authority != "NONE":
            raise PermissionError(LIVE_ORDER_BLOCKED_MSG)

        normalized_host = "127.0.0.1" if host == "localhost" else host
        if normalized_host != "127.0.0.1":
            raise PermissionError(
                f"LOOPBACK_ONLY_BLOCKED: TradeOraBridge only connects to 127.0.0.1, got {host!r}"
            )
        if not (TRADEORA_PORT_MIN <= int(port) <= TRADEORA_PORT_MAX):
            raise ValueError(
                f"TradeOra port must be in range {TRADEORA_PORT_MIN}-{TRADEORA_PORT_MAX}, got {port}"
            )

        self._host = normalized_host
        self._port = int(port)
        self._timeout_s = float(timeout_s)
        self._mode = "PAPER_ONLY"
        self._allow_costs = False
        self._execution_authority = "NONE"

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self._port}"

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def allow_costs(self) -> bool:
        return self._allow_costs

    @property
    def execution_authority(self) -> str:
        return self._execution_authority

    def _validate_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
    ) -> tuple[str, str]:
        if self._allow_costs is not False or self._execution_authority != "NONE" or self._mode != "PAPER_ONLY":
            raise PermissionError(LIVE_ORDER_BLOCKED_MSG)

        parsed = urllib.parse.urlsplit(path)
        if parsed.scheme or parsed.netloc:
            raise PermissionError(f"ABSOLUTE_URL_BLOCKED: Relative loopback path required, got {path!r}")

        raw_path = parsed.path or "/"
        if ".." in raw_path.split("/"):
            raise PermissionError(f"PATH_TRAVERSAL_BLOCKED: {path!r}")

        norm_path = posixpath.normpath(raw_path)
        if not norm_path.startswith("/"):
            norm_path = f"/{norm_path}"

        if norm_path.startswith("/v1/broker") or "/broker/" in norm_path:
            raise PermissionError(LIVE_ORDER_BLOCKED_MSG)

        if payload is not None and "mode" in payload and payload["mode"] != "PAPER":
            raise PermissionError(LIVE_ORDER_BLOCKED_MSG)

        if norm_path == "/v1/execution":
            if not isinstance(payload, dict) or payload.get("mode") != "PAPER":
                raise PermissionError(LIVE_ORDER_BLOCKED_MSG)

        allowed_methods = ALLOWLISTED_ENDPOINTS.get(norm_path)
        if allowed_methods is None:
            raise PermissionError(f"ENDPOINT_NOT_ALLOWLISTED: {norm_path}")

        verb = method.upper().strip()
        if verb not in allowed_methods:
            raise PermissionError(
                f"METHOD_NOT_ALLOWLISTED: {verb} not allowed on {norm_path} (allowed: {allowed_methods})"
            )

        target_path = norm_path if not parsed.query else f"{norm_path}?{parsed.query}"
        return verb, target_path

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate invariants and execute an allowlisted loopback HTTP request."""
        verb, target_path = self._validate_request(method, path, payload)
        url = f"{self.base_url}{target_path}"

        headers = {"Accept": "application/json"}
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=body, method=verb, headers=headers)
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {"status": resp.status}

    def health(self) -> dict[str, Any]:
        return self.request("GET", "/v1/health")

    def motivation_status(self) -> dict[str, Any]:
        return self.request("GET", "/v1/motivation/status")

    def ai_reward(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        method = "POST" if payload is not None else "GET"
        return self.request(method, "/v1/ai/reward", payload=payload)

    def neural(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        method = "POST" if payload is not None else "GET"
        return self.request(method, "/v1/neural", payload=payload)

    def execute_paper(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/v1/execution", payload=payload)

    def start_training_harness(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request("POST", "/v1/training/harness/start", payload=payload or {})
