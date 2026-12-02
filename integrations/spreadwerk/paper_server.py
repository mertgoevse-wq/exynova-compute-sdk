"""Loopback PAPER_ONLY TradeOra simulation HTTP server (127.0.0.1:8765-8775)."""

from __future__ import annotations

import json
import secrets
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from integrations.spreadwerk.tradeora_bridge import (
    ALLOWLISTED_ENDPOINTS,
    LIVE_ORDER_BLOCKED_MSG,
    TRADEORA_PORT_MAX,
    TRADEORA_PORT_MIN,
)

MAX_BODY_BYTES = 1024 * 1024


class _TradeOraPaperHttpHandler(BaseHTTPRequestHandler):
    server: "TradeOraPaperServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-TradeOra-Mode", "PAPER_ONLY")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        # The client uses Connection: close; flushing before the handler closes
        # the socket keeps Windows from resetting the connection while the
        # response is still buffered.
        self.wfile.flush()

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_content_length"})
            return None
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "payload_too_large"})
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_json"})
            return None
        if not isinstance(parsed, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "expected_json_object"})
            return None
        return parsed

    def _dispatch(self, method: str) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path or "/"

        # Read the request body before any early rejection. Closing a POST
        # connection with unread body bytes makes Windows send an RST, which
        # discards the 403 we just wrote and surfaces as a flaky
        # ConnectionAbortedError (WinError 10053) in the caller.
        payload: dict[str, Any] = {}
        if method == "POST":
            body = self._read_json_body()
            if body is None:
                return
            payload = body

        if path.startswith("/v1/broker") or "/broker/" in path:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {
                    "ok": False,
                    "error": LIVE_ORDER_BLOCKED_MSG,
                    "mode": "PAPER_ONLY",
                },
            )
            return

        allowed_methods = ALLOWLISTED_ENDPOINTS.get(path)
        if allowed_methods is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"not_found:{path}"})
            return

        if method not in allowed_methods:
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"ok": False, "error": f"method_not_allowed:{method}", "allowed": list(allowed_methods)},
            )
            return

        with self.server._state_lock:
            self.server.request_count += 1

            if path == "/v1/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "tradeora-paper-server",
                        "mode": "PAPER_ONLY",
                        "allow_costs": False,
                        "execution_authority": "NONE",
                        "port": self.server.port,
                        "uptime_s": round(time.monotonic() - self.server.started_at, 4),
                    },
                )
                return

            if path == "/v1/motivation/status":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "mode": "PAPER_ONLY",
                        "regime": "paper_simulation",
                        "motivation_score": self.server.motivation_score,
                        "active": True,
                    },
                )
                return

            if path == "/v1/ai/reward":
                if method == "POST":
                    reward_val = float(payload.get("reward", 0.0))
                    self.server.reward_history.append(
                        {"reward": reward_val, "symbol": payload.get("symbol", "PAPER"), "ts": time.time()}
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "mode": "PAPER_ONLY",
                            "recorded_reward": reward_val,
                            "history_count": len(self.server.reward_history),
                        },
                    )
                else:
                    last = self.server.reward_history[-1]["reward"] if self.server.reward_history else 0.0
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "mode": "PAPER_ONLY",
                            "latest_reward": last,
                            "history_count": len(self.server.reward_history),
                        },
                    )
                return

            if path == "/v1/neural":
                if method == "POST":
                    self.server.neural_state.update(
                        {k: v for k, v in payload.items() if k not in ("allow_costs", "execution_authority")}
                    )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "mode": "PAPER_ONLY",
                        "policy": dict(self.server.neural_state),
                    },
                )
                return

            if path == "/v1/execution":
                req_mode = payload.get("mode")
                req_allow_costs = bool(payload.get("allow_costs", False))
                req_authority = str(payload.get("execution_authority", "NONE"))
                if req_mode != "PAPER" or req_allow_costs or req_authority != "NONE":
                    self.server.blocked_requests += 1
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {
                            "ok": False,
                            "error": LIVE_ORDER_BLOCKED_MSG,
                            "mode": "PAPER_ONLY",
                            "allow_costs": False,
                            "execution_authority": "NONE",
                        },
                    )
                    return

                order_id = f"paper_{secrets.token_hex(6)}"
                order_record = {
                    "order_id": order_id,
                    "symbol": str(payload.get("symbol", "BTC-PAPER")),
                    "side": str(payload.get("side", "BUY")).upper(),
                    "qty": float(payload.get("qty", 1.0)),
                    "price": float(payload.get("price", 100.0)),
                    "mode": "PAPER",
                    "status": "FILLED_PAPER",
                    "allow_costs": False,
                    "execution_authority": "NONE",
                    "ts": time.time(),
                }
                self.server.paper_orders.append(order_record)
                self._send_json(HTTPStatus.OK, {"ok": True, "server_mode": "PAPER_ONLY", **order_record})
                return

            if path == "/v1/training/harness/start":
                run_id = f"paper_train_{secrets.token_hex(5)}"
                run_record = {
                    "run_id": run_id,
                    "mode": "PAPER_ONLY",
                    "status": "STARTED_PAPER",
                    "episodes": int(payload.get("episodes", 10)),
                    "strategy": str(payload.get("strategy", "ppo_paper")),
                    "ts": time.time(),
                }
                self.server.training_runs.append(run_record)
                self._send_json(HTTPStatus.OK, {"ok": True, **run_record})
                return

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")


class TradeOraPaperServer(ThreadingHTTPServer):
    """Loopback-only PAPER_ONLY TradeOra simulation HTTP server (127.0.0.1:8765-8775)."""

    allow_reuse_address = True

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        auto_select_port: bool = False,
        allow_costs: bool = False,
        execution_authority: str = "NONE",
    ) -> None:
        if allow_costs is not False or execution_authority != "NONE":
            raise PermissionError(LIVE_ORDER_BLOCKED_MSG)

        normalized_host = "127.0.0.1" if host == "localhost" else host
        if normalized_host != "127.0.0.1":
            raise PermissionError(
                f"LOOPBACK_ONLY_BLOCKED: TradeOraPaperServer only binds to 127.0.0.1, got {host!r}"
            )

        self._host = normalized_host
        self.started_at = time.monotonic()
        self._state_lock = threading.Lock()
        self.request_count = 0
        self.blocked_requests = 0
        self.motivation_score = 0.85
        self.reward_history: list[dict[str, Any]] = []
        self.neural_state: dict[str, Any] = {"model": "paper-policy-v1", "step": 0}
        self.paper_orders: list[dict[str, Any]] = []
        self.training_runs: list[dict[str, Any]] = []
        self._thread: threading.Thread | None = None

        if auto_select_port or port == 0:
            candidate_ports = list(range(TRADEORA_PORT_MIN, TRADEORA_PORT_MAX + 1))
            if port in candidate_ports:
                candidate_ports.remove(port)
                candidate_ports.insert(0, port)
            last_err: OSError | None = None
            bound = False
            for cand in candidate_ports:
                try:
                    super().__init__((normalized_host, cand), _TradeOraPaperHttpHandler)
                    bound = True
                    break
                except OSError as exc:
                    last_err = exc
            if not bound:
                raise OSError(
                    f"No available TradeOra port in {TRADEORA_PORT_MIN}..{TRADEORA_PORT_MAX}: {last_err}"
                )
        else:
            port_int = int(port)
            if not (TRADEORA_PORT_MIN <= port_int <= TRADEORA_PORT_MAX):
                raise ValueError(
                    f"TradeOra port must be in range {TRADEORA_PORT_MIN}-{TRADEORA_PORT_MAX}, got {port}"
                )
            super().__init__((normalized_host, port_int), _TradeOraPaperHttpHandler)

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}"

    def start(self) -> TradeOraPaperServer:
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

    def __enter__(self) -> TradeOraPaperServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


__all__ = ["TradeOraPaperServer"]
