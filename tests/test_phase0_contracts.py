"""Phase 0 contract validation and security boundary tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.v1 import (  # noqa: E402
    check_workspace_path_safe,
    compute_tool_call_fingerprint,
    evaluate_permission,
    load_schema,
    redact_secrets,
    validate_against_schema,
)


class Phase0ContractsTest(unittest.TestCase):
    def test_all_v1_schemas_are_valid_json(self) -> None:
        names = [
            "message",
            "tool_spec",
            "agent_event",
            "checkpoint",
            "provider_profile",
            "hardware_telemetry",
            "task_item",
        ]
        for name in names:
            schema = load_schema(name)
            self.assertEqual(schema.get("type"), "object", msg=name)
            self.assertIn("required", schema, msg=name)

    def test_message_and_tool_spec_contracts(self) -> None:
        msg_schema = load_schema("message")
        valid_msg = {
            "schema_version": "1.0.0",
            "message_id": "msg-001",
            "session_id": "sess-001",
            "role": "assistant",
            "content": [{"type": "text", "text": "Hallo ExyNova"}],
            "usage": {"input_tokens": 12, "output_tokens": 4, "cost_usd": 0.0},
            "created_at": "2026-12-01T17:45:00+01:00",
        }
        self.assertEqual(validate_against_schema(valid_msg, msg_schema), [])

        bad_msg = dict(valid_msg, role="root_admin")
        self.assertTrue(validate_against_schema(bad_msg, msg_schema))

        tool_schema = load_schema("tool_spec")
        valid_tool = {
            "schema_version": "1.0.0",
            "name": "read_file",
            "version": "1.0.0",
            "description": "Read text slice",
            "input_schema": {"type": "object"},
            "permission_tier": "read_only",
            "idempotent": True,
            "timeout_ms": 5000,
            "requires_confirmation_in_hybrid": False,
        }
        self.assertEqual(validate_against_schema(valid_tool, tool_schema), [])

        bad_tool = dict(valid_tool, timeout_ms=True)  # bool must not pass integer check
        self.assertTrue(validate_against_schema(bad_tool, tool_schema))

    def test_agent_event_checkpoint_provider_hardware_contracts(self) -> None:
        ev = {
            "schema_version": "1.0.0",
            "event_id": "ev-1",
            "session_id": "sess-1",
            "step_index": 0,
            "event_type": "task_received",
            "timestamp": "2026-12-01T17:45:00+01:00",
        }
        self.assertEqual(validate_against_schema(ev, load_schema("agent_event")), [])

        cp = {
            "schema_version": "1.0.0",
            "checkpoint_id": "cp-1",
            "session_id": "sess-1",
            "agent_state": "paused",
            "step_index": 4,
            "message_count": 6,
            "budget_used": {"tokens": 250, "cost_usd": 0.0, "tool_calls": 2},
            "created_at": "2026-12-01T17:45:00+01:00",
        }
        self.assertEqual(validate_against_schema(cp, load_schema("checkpoint")), [])

        prov = {
            "schema_version": "1.0.0",
            "provider_id": "nvidia-nim",
            "protocol": "openai_chat",
            "auth_modes": ["api_key"],
            "capabilities": ["streaming", "tools"],
            "privacy_tier": "cloud_standard",
            "verification_status": "NOT_TESTED",
        }
        self.assertEqual(validate_against_schema(prov, load_schema("provider_profile")), [])

        hw = {
            "schema_version": "1.0.0",
            "backend_kind": "vulkan",
            "placement_truth": "HYBRID_GPU_MATVEC_CPU_1D",
            "load_ms": 112.4,
            "ttft_ms": 380.2,
            "prefill_ms": 210.0,
            "decode_ms": 1450.0,
            "prefill_tok_s": 28.5,
            "decode_tok_s": 11.0,
            "peak_rss_mb": 142.3,
        }
        self.assertEqual(validate_against_schema(hw, load_schema("hardware_telemetry")), [])

    def test_security_path_traversal_and_prefix_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ExyNova"
            ws.mkdir()
            sibling = Path(tmp) / "ExyNova_evil"
            sibling.mkdir()

            ok, _ = check_workspace_path_safe(ws, "runtime/src/llm_engine.cpp")
            self.assertTrue(ok)

            for bad in (
                "",
                "bad\x00path.txt",
                r"\\evil\share\secret.txt",
                r"..\..\Windows\System32\drivers\etc\hosts",
                str(sibling / "secret.txt"),
            ):
                safe, reason = check_workspace_path_safe(ws, bad)
                self.assertFalse(safe, msg=f"Should reject {bad!r} (reason={reason})")

    def test_secret_redaction_and_duplicate_tool_fingerprint(self) -> None:
        raw = (
            f"Authorization: Bearer {'abcdef1234567890'} "
            f"or={'sk-or-v1-' + '1234567890abcdef'} "
            f"nim={'nvapi-' + '1234567890abcdef1234'} "
            f"hf={'hf_' + 'abcdefghijklmnopqr'} "
            "device=DEMO_SERIAL_123"
        )
        cleaned = redact_secrets(raw, extra_literals=["DEMO_SERIAL_123"])
        self.assertNotIn("abcdef1234567890", cleaned)
        self.assertNotIn("sk-or-v1-", cleaned)
        self.assertNotIn("nvapi-", cleaned)
        self.assertNotIn("hf_", cleaned)
        self.assertNotIn("DEMO_SERIAL_123", cleaned)

        fp1 = compute_tool_call_fingerprint("edit_file", {"b": 2, "a": 1})
        fp2 = compute_tool_call_fingerprint("edit_file", {"a": 1, "b": 2})
        fp3 = compute_tool_call_fingerprint("edit_file", {"a": 1, "b": 3})
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

    def test_permission_modes_manual_hybrid_autonomous(self) -> None:
        self.assertEqual(evaluate_permission("manual", "read_only")["decision"], "allow")
        self.assertEqual(evaluate_permission("manual", "workspace_write")["decision"], "require_approval")
        self.assertEqual(evaluate_permission("hybrid", "network_read")["decision"], "allow")
        self.assertEqual(evaluate_permission("hybrid", "terminal_exec")["decision"], "require_approval")
        self.assertEqual(
            evaluate_permission("autonomous", "terminal_exec", inside_authorized_sandbox=False)["decision"],
            "require_approval",
        )
        self.assertEqual(
            evaluate_permission("autonomous", "terminal_exec", inside_authorized_sandbox=True)["decision"],
            "allow",
        )
        self.assertEqual(
            evaluate_permission("autonomous", "destructive", inside_authorized_sandbox=True)["decision"],
            "require_approval",
        )

    def test_persistent_tasks_json_when_present(self) -> None:
        tasks_path = ROOT / ".exynova" / "tasks.json"
        if not tasks_path.exists():
            self.skipTest(".exynova/tasks.json not initialized yet")
        data = json.loads(tasks_path.read_text(encoding="utf-8"))
        task_schema = load_schema("task_item")
        self.assertIsInstance(data.get("tasks"), list)
        self.assertGreaterEqual(len(data["tasks"]), 5)
        for item in data["tasks"]:
            errs = validate_against_schema(item, task_schema)
            self.assertEqual(errs, [], msg=f"Task {item.get('id')} invalid: {errs}")


if __name__ == "__main__":
    unittest.main()
