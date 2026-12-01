"""Token-aware context compaction preserving goal, constraints, and latest verification evidence."""

from __future__ import annotations

from typing import Any


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class ContextCompactor:
    """Preserves system instructions, initial task, and recent turns while summarizing older middle turns."""

    def __init__(self, max_context_tokens: int = 24000, keep_recent_messages: int = 8) -> None:
        self.max_context_tokens = max_context_tokens
        self.keep_recent_messages = keep_recent_messages

    def compact_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        total_tokens = sum(
            estimate_tokens(
                " ".join(str(b.get("text", "")) for b in m.get("content", []))
            )
            for m in messages
        )
        if total_tokens <= self.max_context_tokens or len(messages) <= self.keep_recent_messages + 2:
            return messages, False

        head: list[dict[str, Any]] = []
        idx = 0
        # Preserve leading system message(s) and first verbatim user prompt
        seen_first_user = False
        while idx < len(messages) and not seen_first_user:
            head.append(messages[idx])
            if messages[idx].get("role") == "user":
                seen_first_user = True
            idx += 1

        tail_start = max(idx, len(messages) - self.keep_recent_messages)
        middle = messages[idx:tail_start]
        tail = messages[tail_start:]

        if not middle:
            return messages, False

        summary_lines = ["[Context Compaction Summary — earlier turns compressed]"]
        for m in middle:
            role = m.get("role", "?")
            txt = " ".join(str(b.get("text", "")) for b in m.get("content", [])).strip()
            if not txt:
                tool_names = [
                    str(b.get("tool_name", ""))
                    for b in m.get("content", [])
                    if b.get("type") in ("tool_call", "tool_result")
                ]
                txt = ", ".join(filter(None, tool_names))
            snippet = txt.replace("\n", " ")[:180]
            summary_lines.append(f"- {role}: {snippet}")

        compacted_msg = {
            "schema_version": "1.0.0",
            "message_id": "compacted-summary",
            "session_id": messages[0].get("session_id", ""),
            "role": "system",
            "content": [{"type": "text", "text": "\n".join(summary_lines[:24])}],
            "created_at": messages[-1].get("created_at", "2026-12-01T00:00:00Z"),
        }
        return head + [compacted_msg] + tail, True
