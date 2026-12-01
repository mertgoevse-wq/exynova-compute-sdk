"""Secret-safe EventBus aligned with contracts/v1/agent_event.schema.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from contracts.v1 import redact_secrets

from .types import new_id, utc_now_iso

EventListener = Callable[[dict[str, Any]], None]


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, str):
        return redact_secrets(val)
    if isinstance(val, dict):
        return {k: _sanitize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_value(v) for v in val]
    return val


class EventBus:
    """In-memory pub/sub EventBus with optional JSONL audit sink."""

    def __init__(self, jsonl_path: str | Path | None = None) -> None:
        self._listeners: list[EventListener] = []
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return _unsubscribe

    def emit(
        self,
        session_id: str,
        step_index: int,
        event_type: str,
        payload: dict[str, Any] | None = None,
        run_id: str = "",
    ) -> dict[str, Any]:
        envelope: dict[str, Any] = {
            "schema_version": "1.0.0",
            "event_id": new_id("ev"),
            "session_id": session_id,
            "run_id": run_id,
            "step_index": max(0, int(step_index)),
            "event_type": event_type,
            "payload": _sanitize_value(payload or {}),
            "timestamp": utc_now_iso(),
        }
        if self._jsonl_path is not None:
            line = redact_secrets(json.dumps(envelope, ensure_ascii=False))
            with self._jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

        for listener in list(self._listeners):
            listener(envelope)
        return envelope
