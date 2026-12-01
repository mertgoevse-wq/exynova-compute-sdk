"""Zero-dependency Draft 2020-12 subset schema validator and ExyNova security guards."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

SCHEMA_DIR = Path(__file__).resolve().parent

ALLOWED_PERMISSION_TIERS = (
    "read_only",
    "workspace_write",
    "terminal_exec",
    "network_read",
    "network_mutating",
    "device_ui",
    "destructive",
)

ALLOWED_AUTONOMY_MODES = ("manual", "hybrid", "autonomous")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-or-v1-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_OPENROUTER_KEY]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_ANTHROPIC_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bnvapi-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_NVIDIA_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{16,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GH_PAT]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{12,}\b"), "Bearer [REDACTED_TOKEN]"),
)


def load_schema(schema_name: str) -> dict[str, Any]:
    """Load a JSON schema file from contracts/v1/."""
    filename = schema_name if schema_name.endswith(".json") else f"{schema_name}.schema.json"
    schema_path = SCHEMA_DIR / filename
    with schema_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def validate_against_schema(
    instance: Any,
    schema: dict[str, Any],
    path: str = "$",
) -> list[str]:
    """Validate an instance against a Draft 2020-12 JSON schema subset."""
    errors: list[str] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        if not any(_matches_type(instance, t) for t in allowed_types):
            errors.append(f"{path}: expected type {allowed_types}, got {type(instance).__name__}")
            return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        min_len = schema.get("minLength")
        if min_len is not None and len(instance) < int(min_len):
            errors.append(f"{path}: string length {len(instance)} < minLength {min_len}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        min_items = schema.get("minItems")
        if min_items is not None and len(instance) < int(min_items):
            errors.append(f"{path}: array length {len(instance)} < minItems {min_items}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                errors.extend(validate_against_schema(item, item_schema, f"{path}[{idx}]"))

    if isinstance(instance, dict):
        for req_key in schema.get("required", []):
            if req_key not in instance:
                errors.append(f"{path}: missing required key {req_key!r}")

        props = schema.get("properties", {})
        add_props = schema.get("additionalProperties", True)
        for key, val in instance.items():
            if key in props:
                errors.extend(validate_against_schema(val, props[key], f"{path}.{key}"))
            elif add_props is False:
                errors.append(f"{path}: unexpected additional property {key!r}")
            elif isinstance(add_props, dict):
                errors.extend(validate_against_schema(val, add_props, f"{path}.{key}"))

    return errors


def check_workspace_path_safe(
    workspace_root: str | os.PathLike[str],
    candidate_path: str | os.PathLike[str],
) -> tuple[bool, str]:
    """Ensure candidate_path resolves inside workspace_root without traversal or UNC escapes."""
    raw = str(candidate_path)
    if not raw or not raw.strip():
        return False, "empty_path"
    if "\x00" in raw:
        return False, "nul_byte_in_path"
    if raw.startswith("\\\\") or raw.startswith("//"):
        return False, "unc_or_device_path_blocked"

    root_real = os.path.realpath(os.path.abspath(os.fspath(workspace_root)))
    candidate_abs = (
        os.path.abspath(raw)
        if os.path.isabs(raw)
        else os.path.abspath(os.path.join(root_real, raw))
    )
    candidate_real = os.path.realpath(candidate_abs)

    root_cmp = os.path.normcase(root_real)
    cand_cmp = os.path.normcase(candidate_real)

    try:
        common = os.path.commonpath([root_cmp, cand_cmp])
    except ValueError:
        return False, "drive_escape_blocked"

    if common != root_cmp:
        return False, "workspace_escape_blocked"
    return True, candidate_real


def read_json_safe(path: str | Path) -> Any | None:
    """Read a JSON file, returning None for a missing or unreadable file.

    One owner for every desktop/controller reader: a corrupt local report must
    degrade to ``None`` instead of raising into an HTTP handler.
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def redact_secrets(text: str, extra_literals: Iterable[str] = ()) -> str:
    """Redact API keys, bearer tokens, and caller-supplied sensitive literals from logs/prompts."""
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    for literal in extra_literals:
        if literal:
            redacted = redacted.replace(literal, "[REDACTED_LITERAL]")
    return redacted


def compute_tool_call_fingerprint(tool_name: str, arguments: dict[str, Any] | None) -> str:
    """Return deterministic SHA-256 fingerprint for duplicate tool-call and loop detection."""
    payload = {"tool": tool_name, "args": arguments or {}}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_permission(
    autonomy_mode: str,
    permission_tier: str,
    inside_authorized_sandbox: bool = False,
    requires_confirmation_in_hybrid: bool = True,
) -> dict[str, str]:
    """Evaluate tool permission gate across manual, hybrid, and autonomous modes."""
    if autonomy_mode not in ALLOWED_AUTONOMY_MODES:
        return {"decision": "deny", "reason": f"unknown_autonomy_mode:{autonomy_mode}"}
    if permission_tier not in ALLOWED_PERMISSION_TIERS:
        return {"decision": "deny", "reason": f"unknown_permission_tier:{permission_tier}"}

    if autonomy_mode == "manual":
        if permission_tier == "read_only":
            return {"decision": "allow", "reason": "manual_read_only_allowed"}
        return {"decision": "require_approval", "reason": f"manual_gate:{permission_tier}"}

    if autonomy_mode == "hybrid":
        if permission_tier in ("read_only", "network_read"):
            return {"decision": "allow", "reason": f"hybrid_safe_read:{permission_tier}"}
        if permission_tier == "workspace_write" and not requires_confirmation_in_hybrid:
            return {"decision": "allow", "reason": "hybrid_preapproved_workspace_write"}
        return {"decision": "require_approval", "reason": f"hybrid_gate:{permission_tier}"}

    # autonomous mode
    if not inside_authorized_sandbox and permission_tier != "read_only":
        return {"decision": "require_approval", "reason": "autonomous_outside_sandbox"}
    if permission_tier == "destructive":
        return {"decision": "require_approval", "reason": "destructive_always_gated"}
    return {"decision": "allow", "reason": "autonomous_sandbox_allowed"}
