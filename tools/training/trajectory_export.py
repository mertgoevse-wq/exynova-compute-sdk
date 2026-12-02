"""Privacy-safe trajectory export to TRL/Unsloth/QLoRA SFT and DPO JSONL datasets."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.v1 import redact_secrets  # noqa: E402

_SAMSUNG_SERIAL_RE = re.compile(r"\bR[0-9A-Z]{10}\b")

_SENSITIVE_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # Authorization headers (must run before bare Bearer rule so full header value is stripped)
    (
        "authorization_header_kv",
        re.compile(r"(?i)(['\"]?Authorization['\"]?\s*:\s*['\"]?)(?:(?:Bearer|Basic|Token)\s+)?[A-Za-z0-9._~+/=-]{4,}"),
        r"\1[REDACTED_AUTH]",
    ),
    (
        "authorization_header_line",
        re.compile(r"(?i)(\bAuthorization\s*:\s*)[^\r\n\"',;}\]]+"),
        r"\1[REDACTED_AUTH]",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{4,}"),
        "Bearer [REDACTED_TOKEN]",
    ),
    # API keys & provider tokens
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9_-]+\b"), "[REDACTED_API_KEY]"),
    ("github_ghp", re.compile(r"\bghp_[A-Za-z0-9]+\b"), "[REDACTED_GH_TOKEN]"),
    ("github_gho", re.compile(r"\bgho_[A-Za-z0-9]+\b"), "[REDACTED_GH_TOKEN]"),
    ("github_other", re.compile(r"\b(?:ghu|ghs)_[A-Za-z0-9]+\b"), "[REDACTED_GH_TOKEN]"),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]+\b"), "[REDACTED_GH_PAT]"),
    ("google_aizasy", re.compile(r"\bAIzaSy[A-Za-z0-9_-]+\b"), "[REDACTED_GOOGLE_KEY]"),
    ("google_aiza", re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b"), "[REDACTED_GOOGLE_KEY]"),
    ("nvidia_key", re.compile(r"\bnvapi-[A-Za-z0-9_-]{8,}\b"), "[REDACTED_NVIDIA_KEY]"),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"), "[REDACTED_HF_TOKEN]"),
    # User home directory paths (Windows with spaces, e.g. C:\Users\Win11 Pro\..., and POSIX /home/<user>/...)
    (
        "windows_home_prefix",
        re.compile(
            r"(?i)[A-Za-z]:(?:\\\\|[\\/])Users(?:\\\\|[\\/])[^\\/\r\n\"':,;()\[\]{}]{1,64}?(?=(?:\\\\|[\\/]))"
        ),
        "[REDACTED_HOME]",
    ),
    (
        "windows_home_leaf",
        re.compile(r"(?i)[A-Za-z]:(?:\\\\|[\\/])Users(?:\\\\|[\\/])[^\s\\/\r\n\"':,;()\[\]{}]+"),
        "[REDACTED_HOME]",
    ),
    (
        "posix_home",
        re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z0-9._-]+(?=[/\s\"',;)}\]]|$)"),
        "[REDACTED_HOME]",
    ),
    (
        "macos_home",
        re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9._-]+(?=[/\s\"',;)}\]]|$)"),
        "[REDACTED_HOME]",
    ),
    # ADB serials & device tokens
    (
        "adb_serial_flag",
        re.compile(r"(?i)(--serial(?:=|\s+))([A-Za-z0-9.:_-]+)"),
        r"\1[REDACTED_ADB_SERIAL]",
    ),
    (
        "adb_dash_s",
        re.compile(r"(?i)(\badb\s+-s\s+)([A-Za-z0-9.:_-]+)"),
        r"\1[REDACTED_ADB_SERIAL]",
    ),
    (
        "android_serial_env",
        re.compile(r"(?i)(\bANDROID_SERIAL\s*=\s*)([A-Za-z0-9.:_-]+)"),
        r"\1[REDACTED_ADB_SERIAL]",
    ),
    (
        "adb_emulator",
        re.compile(r"\bemulator-\d{4,5}\b"),
        "[REDACTED_ADB_SERIAL]",
    ),
    (
        "adb_mdns_serial",
        re.compile(r"\badb-[A-Za-z0-9._-]+\._adb-tls-connect\._tcp\b"),
        "[REDACTED_ADB_SERIAL]",
    ),
)

_VERIFY_IGNORE_RULES = {"authorization_header_kv", "authorization_header_line", "bearer_token", "adb_serial_flag", "adb_dash_s", "android_serial_env"}


def _replace_samsung_serial(match: re.Match[str]) -> str:
    token = match.group(0)
    digits = sum(c.isdigit() for c in token)
    letters = sum(c.isalpha() for c in token)
    if digits >= 2 and letters >= 2:
        return "[REDACTED_ADB_SERIAL]"
    return token


def redact_sensitive_text(text: str, extra_literals: Iterable[str] = ()) -> str:
    """Strip API keys, auth headers, user home paths, and ADB serials with [REDACTED_*] markers."""
    if text is None:
        return ""
    cleaned = redact_secrets(str(text), extra_literals=extra_literals)
    for _, pattern, replacement in _SENSITIVE_RULES:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = _SAMSUNG_SERIAL_RE.sub(_replace_samsung_serial, cleaned)
    return cleaned


def verify_redacted_text(text: str) -> list[str]:
    """Return list of rule names if any unredacted secret/path/serial pattern remains."""
    findings: list[str] = []
    for name, pattern, _ in _SENSITIVE_RULES:
        if name in _VERIFY_IGNORE_RULES:
            # Check those only when not already replaced by [REDACTED_*]
            for m in pattern.finditer(text):
                if "[REDACTED_" not in m.group(0):
                    findings.append(name)
                    break
            continue
        if pattern.search(text):
            findings.append(name)

    for m in _SAMSUNG_SERIAL_RE.finditer(text):
        token = m.group(0)
        if sum(c.isdigit() for c in token) >= 2 and sum(c.isalpha() for c in token) >= 2:
            findings.append("samsung_adb_serial")
            break
    return findings


def _is_sqlite_source(source: Any) -> bool:
    if isinstance(source, Path):
        return True
    if isinstance(source, str):
        p = Path(source)
        return p.suffix.lower() in {".db", ".sqlite", ".sqlite3"} or p.is_file()
    return False


def _extract_message_text(raw_content: Any, fallback_plain: str = "") -> str:
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for blk in raw_content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                btype = str(blk.get("type", ""))
                if btype in ("text", "reasoning", "output_text", "input_text") and blk.get("text"):
                    parts.append(str(blk["text"]))
                elif btype == "tool_use":
                    name = blk.get("name", "tool")
                    args = json.dumps(blk.get("input", {}), ensure_ascii=False)
                    parts.append(f"[tool_use:{name}] {args}")
                elif btype == "tool_result":
                    parts.append(f"[tool_result] {blk.get('content', '')}")
                elif blk.get("text"):
                    parts.append(str(blk["text"]))
        joined = "\n".join(p for p in parts if p)
        return joined if joined else fallback_plain
    if isinstance(raw_content, dict):
        if raw_content.get("text"):
            return str(raw_content["text"])
        return json.dumps(raw_content, ensure_ascii=False)
    return fallback_plain


def _load_sessions_from_sqlite(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"SessionStore SQLite DB not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "sessions" not in tables or "messages" not in tables:
            raise ValueError(f"SQLite DB {db_path} missing required 'sessions'/'messages' tables")

        sess_rows = conn.execute(
            "SELECT session_id FROM sessions ORDER BY created_at ASC, session_id ASC"
        ).fetchall()
        session_ids = [str(r["session_id"]) for r in sess_rows]
        if not session_ids:
            msg_sess = conn.execute("SELECT DISTINCT session_id FROM messages").fetchall()
            session_ids = [str(r["session_id"]) for r in msg_sess]

        loaded: list[dict[str, Any]] = []
        for sid in session_ids:
            rows = conn.execute(
                "SELECT role, plain_text, payload_json FROM messages WHERE session_id = ? ORDER BY id ASC",
                (sid,),
            ).fetchall()
            msgs: list[dict[str, str]] = []
            for row in rows:
                role = str(row["role"] or "user").strip().lower()
                plain = str(row["plain_text"] or "")
                content_text = plain
                raw_json = row["payload_json"]
                if raw_json:
                    try:
                        payload = json.loads(raw_json)
                        extracted = _extract_message_text(payload.get("content"), fallback_plain=plain)
                        if extracted:
                            content_text = extracted
                    except json.JSONDecodeError:
                        pass
                if content_text.strip():
                    msgs.append({"role": role, "content": content_text})
            loaded.append({"session_id": sid, "messages": msgs})
        return loaded
    finally:
        conn.close()


def _load_dpo_pairs_from_sqlite(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"SessionStore SQLite DB not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        pairs: list[dict[str, Any]] = []
        if "dpo_pairs" in tables:
            rows = conn.execute("SELECT prompt, chosen, rejected FROM dpo_pairs").fetchall()
            for r in rows:
                pairs.append({"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]})
        elif "audit_log" in tables:
            rows = conn.execute(
                "SELECT detail_json FROM audit_log WHERE action = 'dpo_pair' ORDER BY id ASC"
            ).fetchall()
            for r in rows:
                try:
                    detail = json.loads(r["detail_json"])
                except json.JSONDecodeError:
                    continue
                if all(k in detail for k in ("prompt", "chosen", "rejected")):
                    pairs.append(detail)
        return pairs
    finally:
        conn.close()


def _normalize_sft_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    raw_msgs = record.get("messages") or record.get("turns") or record.get("trajectory")
    if isinstance(raw_msgs, list):
        normalized: list[dict[str, str]] = []
        for item in raw_msgs:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "user").strip().lower()
            text = _extract_message_text(item.get("content"), fallback_plain=str(item.get("text") or ""))
            if text.strip():
                normalized.append({"role": role, "content": text})
        return normalized

    prompt = record.get("prompt") or record.get("instruction")
    response = record.get("response") or record.get("completion") or record.get("output")
    if prompt and response:
        msgs: list[dict[str, str]] = []
        if record.get("system"):
            msgs.append({"role": "system", "content": str(record["system"])})
        msgs.append({"role": "user", "content": str(prompt)})
        msgs.append({"role": "assistant", "content": str(response)})
        return msgs
    return []


def _flatten_dpo_field(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        lines: list[str] = []
        for item in value:
            if isinstance(item, dict):
                role = str(item.get("role") or "").strip()
                txt = _extract_message_text(item.get("content"), fallback_plain=str(item.get("text") or ""))
                if txt.strip():
                    lines.append(f"{role}: {txt}" if role else txt)
            elif item is not None:
                lines.append(str(item))
        return "\n".join(lines)
    if value is None:
        return ""
    return str(value)


def _finalize_jsonl(lines: list[str], out_file: Path) -> tuple[int, str]:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(lines) + "\n") if lines else ""
    out_file.write_text(payload, encoding="utf-8")
    raw_bytes = out_file.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return len(raw_bytes), sha256


def export_sft_jsonl(
    sessions: str | Path | Iterable[dict[str, Any]],
    out_path: str | Path,
    *,
    extra_literals: Iterable[str] = (),
) -> dict[str, Any]:
    """Export ExyNova trajectories or a SessionStore SQLite DB to redacted TRL/Unsloth SFT JSONL."""
    extras = tuple(extra_literals)
    if _is_sqlite_source(sessions):
        session_list = _load_sessions_from_sqlite(Path(sessions))  # type: ignore[arg-type]
    else:
        session_list = list(sessions)  # type: ignore[arg-type]

    out_file = Path(out_path)
    lines: list[str] = []
    skipped = 0
    redactions_applied = 0

    for item in session_list:
        if not isinstance(item, dict):
            skipped += 1
            continue
        msgs = _normalize_sft_messages(item)
        if not msgs:
            skipped += 1
            continue

        redacted_msgs: list[dict[str, str]] = []
        for m in msgs:
            raw_content = m["content"]
            clean_content = redact_sensitive_text(raw_content, extra_literals=extras)
            if clean_content != raw_content:
                redactions_applied += 1
            clean_role = redact_sensitive_text(m["role"], extra_literals=extras)
            redacted_msgs.append({"role": clean_role, "content": clean_content})

        line = json.dumps({"messages": redacted_msgs}, ensure_ascii=False)
        violations = verify_redacted_text(line)
        if violations:
            raise ValueError(f"Redaction verification failed on SFT record: {violations}")
        lines.append(line)

    nbytes, sha256 = _finalize_jsonl(lines, out_file)

    # Verify written file integrity line-by-line
    verified_clean = True
    for raw_line in out_file.read_text(encoding="utf-8").splitlines():
        parsed = json.loads(raw_line)
        if not isinstance(parsed.get("messages"), list) or verify_redacted_text(raw_line):
            verified_clean = False
            break

    return {
        "format": "sft_messages_jsonl",
        "out_path": str(out_file),
        "records_written": len(lines),
        "skipped": skipped,
        "redactions_applied": redactions_applied,
        "verified_clean": verified_clean,
        "bytes": nbytes,
        "sha256": sha256,
    }


def export_dpo_jsonl(
    pairs: str | Path | Iterable[dict[str, Any]],
    out_path: str | Path,
    *,
    extra_literals: Iterable[str] = (),
) -> dict[str, Any]:
    """Export preference pairs (or SQLite dpo_pairs/audit_log) to redacted TRL/Unsloth DPO JSONL."""
    extras = tuple(extra_literals)
    if _is_sqlite_source(pairs):
        pair_list = _load_dpo_pairs_from_sqlite(Path(pairs))  # type: ignore[arg-type]
    else:
        pair_list = list(pairs)  # type: ignore[arg-type]

    out_file = Path(out_path)
    lines: list[str] = []
    skipped = 0
    redactions_applied = 0

    for item in pair_list:
        if not isinstance(item, dict):
            skipped += 1
            continue
        raw_prompt = _flatten_dpo_field(item.get("prompt"))
        raw_chosen = _flatten_dpo_field(item.get("chosen") or item.get("chosen_response"))
        raw_rejected = _flatten_dpo_field(item.get("rejected") or item.get("rejected_response"))
        if not raw_prompt.strip() or not raw_chosen.strip() or not raw_rejected.strip():
            skipped += 1
            continue

        clean_prompt = redact_sensitive_text(raw_prompt, extra_literals=extras)
        clean_chosen = redact_sensitive_text(raw_chosen, extra_literals=extras)
        clean_rejected = redact_sensitive_text(raw_rejected, extra_literals=extras)

        for raw_val, clean_val in (
            (raw_prompt, clean_prompt),
            (raw_chosen, clean_chosen),
            (raw_rejected, clean_rejected),
        ):
            if clean_val != raw_val:
                redactions_applied += 1

        record = {
            "prompt": clean_prompt,
            "chosen": clean_chosen,
            "rejected": clean_rejected,
        }
        line = json.dumps(record, ensure_ascii=False)
        violations = verify_redacted_text(line)
        if violations:
            raise ValueError(f"Redaction verification failed on DPO record: {violations}")
        lines.append(line)

    nbytes, sha256 = _finalize_jsonl(lines, out_file)

    verified_clean = True
    for raw_line in out_file.read_text(encoding="utf-8").splitlines():
        parsed = json.loads(raw_line)
        if (
            not all(isinstance(parsed.get(k), str) for k in ("prompt", "chosen", "rejected"))
            or verify_redacted_text(raw_line)
        ):
            verified_clean = False
            break

    return {
        "format": "dpo_jsonl",
        "out_path": str(out_file),
        "records_written": len(lines),
        "skipped": skipped,
        "redactions_applied": redactions_applied,
        "verified_clean": verified_clean,
        "bytes": nbytes,
        "sha256": sha256,
    }
