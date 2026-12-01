"""Canonical runtime types & helpers aligned with contracts/v1/."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


@dataclass
class ToolCall:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False
    cached: bool = False
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CanonicalMessage:
    role: str
    content: list[dict[str, Any]]
    session_id: str
    message_id: str = field(default_factory=lambda: new_id("msg"))
    provider_id: str = ""
    model_id: str = ""
    usage: dict[str, Any] = field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0}
    )
    created_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def text_message(
        cls,
        session_id: str,
        role: str,
        text: str,
        provider_id: str = "",
        model_id: str = "",
        usage: dict[str, Any] | None = None,
    ) -> CanonicalMessage:
        return cls(
            role=role,
            content=[{"type": "text", "text": text}],
            session_id=session_id,
            provider_id=provider_id,
            model_id=model_id,
            usage=usage or {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0},
        )

    def plain_text(self) -> str:
        parts: list[str] = []
        for blk in self.content:
            if blk.get("type") in ("text", "reasoning") and blk.get("text"):
                parts.append(str(blk["text"]))
        return "\n".join(parts)

    def to_contract_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "message_id": self.message_id,
            "session_id": self.session_id,
            "role": self.role,
            "content": self.content,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "usage": self.usage,
            "created_at": self.created_at,
        }


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    permission_tier: str = "read_only"
    idempotent: bool = True
    timeout_ms: int = 15000
    requires_confirmation_in_hybrid: bool = False
    version: str = "1.0.0"

    def to_contract_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "input_schema": self.input_schema,
            "permission_tier": self.permission_tier,
            "idempotent": self.idempotent,
            "timeout_ms": self.timeout_ms,
            "requires_confirmation_in_hybrid": self.requires_confirmation_in_hybrid,
        }


@dataclass
class BudgetLimit:
    max_steps: int = 24
    max_tokens: int = 128000
    max_cost_usd: float = 1.0
    max_tool_calls: int = 60
    max_identical_tool_calls: int = 3


@dataclass
class BudgetLedger:
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "tool_calls": self.tool_calls,
        }


@dataclass
class RunResult:
    session_id: str
    status: str  # completed | failed | cancelled | paused | budget_exceeded | loop_halted | awaiting_approval
    final_text: str
    steps_taken: int
    tool_calls_made: int
    budget_used: BudgetLedger
    checkpoint_id: str
    provider_id: str = ""
    model_id: str = ""
    error: str = ""
