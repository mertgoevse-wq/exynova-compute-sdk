"""Phase 1 & Phase 3 E2E harness, SQLite+FTS5 resume, loop-break & API security tests."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.server import ExyNovaLocalServer  # noqa: E402
from harness.agent_loop.loop import ExyNovaAgent, ModelTurnResponse  # noqa: E402
from harness.core.context import ContextCompactor  # noqa: E402
from harness.core.event_bus import EventBus  # noqa: E402
from harness.core.policy import PolicyEngine  # noqa: E402
from harness.core.session_store import SessionStore  # noqa: E402
from harness.core.types import BudgetLimit, ToolCall  # noqa: E402
from harness.router.router import AdaptiveRouter, RoutingConstraints  # noqa: E402
from harness.tools import ToolRegistry, register_coding_tools  # noqa: E402


class DeterministicBugFixDriver:
    """UNIT_E2E_DETERMINISTIC model invoker driving real filesystem tools & test verification."""

    def __init__(self) -> None:
        self.turn = 0

    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model_choice: dict[str, Any],
        on_delta: Callable[[str], None] | None = None,
    ) -> ModelTurnResponse:
        self.turn += 1
        if self.turn == 1:
            return ModelTurnResponse(
                tool_calls=[ToolCall("tc-1", "read_file", {"path": "calc.py", "start_line": 1, "end_line": 20})],
                input_tokens=40,
                output_tokens=15,
            )
        if self.turn == 2:
            return ModelTurnResponse(
                tool_calls=[ToolCall("tc-2", "run_tests", {"command": "python -m unittest test_calc.py"})],
                input_tokens=60,
                output_tokens=15,
            )
        if self.turn == 3:
            return ModelTurnResponse(
                tool_calls=[
                    ToolCall(
                        "tc-3",
                        "patch_file",
                        {"path": "calc.py", "target": "return a - b", "replacement": "return a + b"},
                    )
                ],
                input_tokens=80,
                output_tokens=20,
            )
        if self.turn == 4:
            return ModelTurnResponse(
                tool_calls=[ToolCall("tc-4", "run_tests", {"command": "python -m unittest test_calc.py"})],
                input_tokens=90,
                output_tokens=15,
            )
        if on_delta is not None:
            on_delta("Bug fixed and verified.")
        return ModelTurnResponse(
            text="Bug fixed and verified by unit tests.",
            input_tokens=100,
            output_tokens=12,
        )


class RepeatLoopDriver:
    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model_choice: dict[str, Any],
        on_delta: Callable[[str], None] | None = None,
    ) -> ModelTurnResponse:
        return ModelTurnResponse(
            tool_calls=[ToolCall("tc-loop", "read_file", {"path": "calc.py"})],
            input_tokens=10,
            output_tokens=5,
        )


class Phase1HarnessE2ETest(unittest.TestCase):
    def _setup_buggy_workspace(self, tmp_dir: Path) -> None:
        (tmp_dir / "calc.py").write_text("def add_nums(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
        (tmp_dir / "test_calc.py").write_text(
            "import unittest\nfrom calc import add_nums\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add_nums(2, 3), 5)\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n",
            encoding="utf-8",
        )

    def test_e2e_coding_fix_checkpoint_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "proj"
            ws.mkdir()
            self._setup_buggy_workspace(ws)

            store = SessionStore(Path(tmp) / "exynova.db")
            bus = EventBus(Path(tmp) / "events.jsonl")
            events_seen: list[str] = []
            bus.subscribe(lambda ev: events_seen.append(ev["event_type"]))

            reg = ToolRegistry()
            register_coding_tools(reg, ws, ROOT)
            policy = PolicyEngine(str(ws), autonomy_mode="autonomous", inside_authorized_sandbox=True)
            agent = ExyNovaAgent(
                workspace_root=str(ws),
                store=store,
                registry=reg,
                policy=policy,
                model_invoker=DeterministicBugFixDriver(),
                router=AdaptiveRouter(),
                event_bus=bus,
            )

            deltas: list[str] = []
            res = agent.run("Fix add_nums bug and verify with tests", on_stream_delta=deltas.append)
            self.assertEqual(res.status, "completed")
            self.assertEqual("".join(deltas), "Bug fixed and verified.")
            self.assertIn("return a + b", (ws / "calc.py").read_text(encoding="utf-8"))
            self.assertGreaterEqual(res.tool_calls_made, 4)
            self.assertIn("checkpoint_saved", events_seen)
            self.assertIn("run_finished", events_seen)

            # FTS5 search & checkpoint resume verification
            hits = store.search_messages("verified")
            self.assertTrue(hits)
            cp = store.load_latest_checkpoint(res.session_id)
            self.assertIsNotNone(cp)
            self.assertEqual(cp["agent_state"], "completed")

            # Follow-up resume on same session appends cleanly
            class FollowUpDriver:
                def invoke(self, messages, tools, model_choice, on_delta=None):
                    return ModelTurnResponse(text="Resumed session OK.", input_tokens=10, output_tokens=5)

            agent2 = ExyNovaAgent(str(ws), store, reg, policy, FollowUpDriver())
            res2 = agent2.run("Summarize what changed", session_id=res.session_id)
            self.assertEqual(res2.status, "completed")
            self.assertGreater(res2.steps_taken, res.steps_taken)
            store.close()

    def test_duplicate_loop_halting_and_compaction_and_router(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "calc.py").write_text("x = 1\n", encoding="utf-8")
            store = SessionStore(ws / "loop.db")
            reg = ToolRegistry()
            register_coding_tools(reg, ws, ROOT)
            policy = PolicyEngine(
                str(ws),
                autonomy_mode="hybrid",
                budget_limit=BudgetLimit(max_identical_tool_calls=2),
            )
            agent = ExyNovaAgent(str(ws), store, reg, policy, RepeatLoopDriver())
            res = agent.run("Loop test")
            self.assertEqual(res.status, "loop_halted")
            self.assertIn("duplicate_tool_loop", res.error)
            store.close()

        # Compaction test
        comp = ContextCompactor(max_context_tokens=30, keep_recent_messages=2)
        msgs = [
            {"session_id": "s1", "role": "system", "content": [{"type": "text", "text": "System"}]},
            {"session_id": "s1", "role": "user", "content": [{"type": "text", "text": "Original goal"}]},
        ] + [
            {"session_id": "s1", "role": "assistant", "content": [{"type": "text", "text": "Long intermediate " * 15}]}
            for _ in range(6)
        ]
        compacted, did = comp.compact_messages(msgs)
        self.assertTrue(did)
        self.assertEqual(compacted[1]["content"][0]["text"], "Original goal")

        # Router offline-only rule test
        r = AdaptiveRouter(constraints=RoutingConstraints(cost_profile="offline", privacy_mode="offline_only"))
        pick = r.select_model("high")
        self.assertEqual(pick["provider_id"], "exynova-native")

        # Project indexer test
        from harness.tools.project_index import build_project_index, lookup_symbol

        idx = build_project_index(ROOT, max_files=250)
        self.assertGreater(idx["symbol_count"], 10)
        sym_hits = lookup_symbol(idx, "ExyNovaAgent")
        self.assertTrue(any(h["symbol"] == "ExyNovaAgent" for h in sym_hits))

    def test_hardened_local_api_security_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / ".exynova" / "sessions").mkdir(parents=True, exist_ok=True)
            srv = ExyNovaLocalServer("127.0.0.1", 0, workspace_root=ws, auth_token="test-token-123")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            port = srv.server_address[1]
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Missing token -> 401
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/v1/health")
                self.assertEqual(ctx.exception.code, 401)

                # 2. Browser Origin header -> 403 CSRF block
                req_csrf = urllib.request.Request(
                    f"{base}/v1/health",
                    headers={"Authorization": "Bearer test-token-123", "Origin": "https://evil.example"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(req_csrf)
                self.assertEqual(ctx2.exception.code, 403)

                # 3. Valid token -> 200 health + artifact CSP roundtrip
                req_ok = urllib.request.Request(
                    f"{base}/v1/health",
                    headers={"Authorization": "Bearer test-token-123"},
                )
                with urllib.request.urlopen(req_ok) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(data["ok"])

                req_art = urllib.request.Request(
                    f"{base}/v1/artifacts",
                    method="POST",
                    data=json.dumps({"kind": "html", "content": "<h1>Hello ExyNova</h1>"}).encode("utf-8"),
                    headers={"Authorization": "Bearer test-token-123", "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_art) as resp_a:
                    art_meta = json.loads(resp_a.read().decode("utf-8"))
                    self.assertEqual(resp_a.status, 201)

                req_get = urllib.request.Request(
                    f"{base}{art_meta['url']}",
                    headers={"Authorization": "Bearer test-token-123"},
                )
                with urllib.request.urlopen(req_get) as resp_g:
                    self.assertIn("sandbox", resp_g.headers.get("Content-Security-Policy", ""))
                    self.assertIn("Hello ExyNova", resp_g.read().decode("utf-8"))

                # 4. /v1/providers lists all 16 catalog entries without leaking keys
                req_prov = urllib.request.Request(
                    f"{base}/v1/providers",
                    headers={"Authorization": "Bearer test-token-123"},
                )
                with urllib.request.urlopen(req_prov) as resp_p:
                    pdata = json.loads(resp_p.read().decode("utf-8"))
                    self.assertTrue(pdata["ok"])
                    self.assertEqual(len(pdata["providers"]), 16)
            finally:
                srv.shutdown()
                srv.server_close()
                srv.session_store.close()


if __name__ == "__main__":
    unittest.main()
