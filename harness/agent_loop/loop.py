"""ExyNova Core 16-Step Agent Loop with checkpoints, circuit breaker, streaming & loop detection."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from contracts.v1 import load_schema, redact_secrets, validate_against_schema
from harness.core.context import ContextCompactor
from harness.core.event_bus import EventBus
from harness.core.policy import PolicyEngine
from harness.core.session_store import SessionStore
from harness.core.types import (
    BudgetLedger,
    BudgetLimit,
    CanonicalMessage,
    RunResult,
    ToolCall,
    new_id,
    utc_now_iso,
)
from harness.tools.registry import ToolRegistry


@dataclass
class ModelTurnResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    provider_id: str = ""
    model_id: str = ""


class ModelInvoker(Protocol):
    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model_choice: dict[str, Any],
        on_delta: Callable[[str], None] | None = None,
    ) -> ModelTurnResponse: ...


VerifierHook = Callable[[str], tuple[bool, str]]


def classify_task_complexity(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ("refactor", "architect", "debug", "test", "patch", "multi", "implement")):
        return "high"
    if len(prompt) > 200:
        return "medium"
    return "low"


class ExyNovaAgent:
    """Implements the deterministic 16-step ExyNova Core Agent Loop."""

    def __init__(
        self,
        workspace_root: str,
        store: SessionStore,
        registry: ToolRegistry,
        policy: PolicyEngine,
        model_invoker: ModelInvoker,
        router: Any = None,
        event_bus: EventBus | None = None,
        compactor: ContextCompactor | None = None,
        verifier: VerifierHook | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.store = store
        self.registry = registry
        self.policy = policy
        self.model_invoker = model_invoker
        self.router = router
        self.event_bus = event_bus or EventBus()
        self.compactor = compactor or ContextCompactor()
        self.verifier = verifier
        self._checkpoint_schema = load_schema("checkpoint")

    def _save_checkpoint(
        self,
        session_id: str,
        parent_cp: str | None,
        agent_state: str,
        step_index: int,
        message_count: int,
        ledger: BudgetLedger,
        pending_approval: dict[str, Any] | None = None,
    ) -> str:
        cp_id = new_id("cp")
        cp = {
            "schema_version": "1.0.0",
            "checkpoint_id": cp_id,
            "session_id": session_id,
            "parent_checkpoint_id": parent_cp,
            "agent_state": agent_state,
            "step_index": step_index,
            "message_count": message_count,
            "budget_used": ledger.to_dict(),
            "pending_approval": pending_approval,
            "created_at": utc_now_iso(),
        }
        errs = validate_against_schema(cp, self._checkpoint_schema)
        if errs:
            raise ValueError(f"Invalid checkpoint generated: {errs}")
        self.store.save_checkpoint(cp)
        return cp_id

    def run(
        self,
        task_prompt: str,
        session_id: str | None = None,
        system_prompt: str = "You are ExyNova Core. Solve tasks accurately using tools and verify results.",
        cancel_event: threading.Event | None = None,
        on_stream_delta: Callable[[str], None] | None = None,
        approved_overrides: set[str] | None = None,
        max_invoke_retries: int = 2,
    ) -> RunResult:
        run_id = new_id("run")
        resuming = session_id is not None and self.store.get_session(session_id) is not None
        if not resuming:
            sid = self.store.create_session(
                title=task_prompt[:80],
                workspace_root=self.workspace_root,
                autonomy_mode=self.policy.autonomy_mode,
                session_id=session_id,
            )
            self.store.append_message(CanonicalMessage.text_message(sid, "system", system_prompt))
            if task_prompt.strip():
                self.store.append_message(CanonicalMessage.text_message(sid, "user", task_prompt))
            ledger = BudgetLedger()
            step_index = 0
            parent_cp: str | None = None
        else:
            sid = str(session_id)
            cp = self.store.load_latest_checkpoint(sid)
            bu = (cp or {}).get("budget_used", {})
            ledger = BudgetLedger(
                steps=int((cp or {}).get("step_index", 0)),
                input_tokens=int(bu.get("tokens", 0)),
                output_tokens=0,
                cost_usd=float(bu.get("cost_usd", 0.0)),
                tool_calls=int(bu.get("tool_calls", 0)),
            )
            step_index = int((cp or {}).get("step_index", 0))
            parent_cp = (cp or {}).get("checkpoint_id")
            if task_prompt.strip():
                self.store.append_message(CanonicalMessage.text_message(sid, "user", task_prompt))

        # Step 1 & 2: Receive task & permissions
        self.event_bus.emit(sid, step_index, "task_received", {"task": redact_secrets(task_prompt[:300])}, run_id)
        self.event_bus.emit(
            sid,
            step_index,
            "permissions_resolved",
            {
                "autonomy_mode": self.policy.autonomy_mode,
                "inside_sandbox": self.policy.inside_authorized_sandbox,
            },
            run_id,
        )

        # Step 4 & 5: Complexity + Model selection
        complexity = classify_task_complexity(task_prompt)
        self.event_bus.emit(sid, step_index, "complexity_classified", {"complexity": complexity}, run_id)
        model_choice = (
            self.router.select_model(complexity=complexity)
            if self.router is not None
            else {"provider_id": "configured", "model_id": "default"}
        )
        self.event_bus.emit(sid, step_index, "model_selected", model_choice, run_id)

        # Step 6: Bind tools
        tool_specs = [spec.to_contract_dict() for spec in self.registry.list_specs()]
        self.event_bus.emit(sid, step_index, "tools_bound", {"tool_count": len(tool_specs)}, run_id)

        consecutive_failures = 0
        final_text = ""

        while True:
            if cancel_event is not None and cancel_event.is_set():
                cp_id = self._save_checkpoint(
                    sid, parent_cp, "cancelled", step_index, len(self.store.load_messages(sid)), ledger
                )
                self.store.update_session_status(sid, "cancelled")
                self.event_bus.emit(sid, step_index, "run_finished", {"status": "cancelled"}, run_id)
                return RunResult(sid, "cancelled", final_text, ledger.steps, ledger.tool_calls, ledger, cp_id)

            ok_b, reason_b = self.policy.check_budget(ledger)
            if not ok_b:
                cp_id = self._save_checkpoint(
                    sid, parent_cp, "failed", step_index, len(self.store.load_messages(sid)), ledger
                )
                self.store.update_session_status(sid, "budget_exceeded")
                self.event_bus.emit(sid, step_index, "run_finished", {"status": "budget_exceeded", "reason": reason_b}, run_id)
                return RunResult(sid, "budget_exceeded", final_text, ledger.steps, ledger.tool_calls, ledger, cp_id, error=reason_b)

            # Step 3: Retrieve context & compact if needed
            raw_msgs = self.store.load_messages(sid)
            prompt_msgs, compacted = self.compactor.compact_messages(raw_msgs)
            self.event_bus.emit(
                sid, step_index, "context_retrieved", {"message_count": len(prompt_msgs), "compacted": compacted}, run_id
            )

            # Step 7: Call model with retry & circuit breaker
            resp: ModelTurnResponse | None = None
            last_err = ""
            for attempt in range(max_invoke_retries + 1):
                try:
                    def _stream_cb(delta: str) -> None:
                        self.event_bus.emit(sid, step_index, "model_stream_delta", {"delta": delta[:200]}, run_id)
                        if on_stream_delta is not None:
                            on_stream_delta(delta)

                    resp = self.model_invoker.invoke(prompt_msgs, tool_specs, model_choice, _stream_cb)
                    consecutive_failures = 0
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = redact_secrets(str(exc))
                    consecutive_failures += 1
                    if attempt < max_invoke_retries:
                        time.sleep(min(0.25 * (2**attempt), 1.0))

            if resp is None:
                cp_id = self._save_checkpoint(
                    sid, parent_cp, "failed", step_index, len(raw_msgs), ledger
                )
                self.store.update_session_status(sid, "failed")
                self.event_bus.emit(sid, step_index, "run_finished", {"status": "failed", "error": last_err}, run_id)
                return RunResult(
                    sid, "failed", "", ledger.steps, ledger.tool_calls, ledger, cp_id, error=last_err
                )

            ledger.steps += 1
            step_index += 1
            ledger.input_tokens += resp.input_tokens
            ledger.output_tokens += resp.output_tokens
            ledger.cost_usd += resp.cost_usd

            # Step 8: Persist assistant message (text and/or tool calls)
            blocks: list[dict[str, Any]] = []
            if resp.text:
                blocks.append({"type": "text", "text": resp.text})
            for tc in resp.tool_calls:
                blocks.append(
                    {
                        "type": "tool_call",
                        "tool_call_id": tc.tool_call_id,
                        "tool_name": tc.tool_name,
                        "arguments": tc.arguments,
                    }
                )
            if not blocks:
                blocks.append({"type": "text", "text": ""})
            self.store.append_message(
                CanonicalMessage(
                    role="assistant",
                    content=blocks,
                    session_id=sid,
                    provider_id=resp.provider_id or str(model_choice.get("provider_id", "")),
                    model_id=resp.model_id or str(model_choice.get("model_id", "")),
                    usage={
                        "input_tokens": resp.input_tokens,
                        "output_tokens": resp.output_tokens,
                        "cached_tokens": 0,
                        "cost_usd": resp.cost_usd,
                    },
                )
            )

            # No tool calls -> Step 15 verification & finish (Step 16)
            if not resp.tool_calls:
                final_text = resp.text
                if self.verifier is not None:
                    v_ok, v_msg = self.verifier(self.workspace_root)
                    self.event_bus.emit(
                        sid, step_index, "verification_completed", {"passed": v_ok, "detail": v_msg}, run_id
                    )
                    if not v_ok:
                        self.store.append_message(
                            CanonicalMessage.text_message(
                                sid, "user", f"[Verifier failed] {v_msg}. Fix the issue and verify again."
                            )
                        )
                        parent_cp = self._save_checkpoint(
                            sid, parent_cp, "running", step_index, len(self.store.load_messages(sid)), ledger
                        )
                        self.event_bus.emit(sid, step_index, "checkpoint_saved", {"checkpoint_id": parent_cp}, run_id)
                        continue
                cp_id = self._save_checkpoint(
                    sid, parent_cp, "completed", step_index, len(self.store.load_messages(sid)), ledger
                )
                self.store.update_session_status(sid, "completed")
                self.event_bus.emit(sid, step_index, "checkpoint_saved", {"checkpoint_id": cp_id}, run_id)
                self.event_bus.emit(sid, step_index, "run_finished", {"status": "completed"}, run_id)
                return RunResult(
                    sid,
                    "completed",
                    final_text,
                    ledger.steps,
                    ledger.tool_calls,
                    ledger,
                    cp_id,
                    provider_id=resp.provider_id or str(model_choice.get("provider_id", "")),
                    model_id=resp.model_id or str(model_choice.get("model_id", "")),
                )

            # Execute proposed tool calls (Steps 9–14)
            for tc in resp.tool_calls:
                self.event_bus.emit(
                    sid,
                    step_index,
                    "tool_call_proposed",
                    {"tool_name": tc.tool_name, "tool_call_id": tc.tool_call_id},
                    run_id,
                )
                spec = self.registry.get_spec(tc.tool_name)
                if spec is None:
                    err_txt = f"Unknown tool requested: {tc.tool_name}"
                    self.event_bus.emit(sid, step_index, "tool_args_validated", {"valid": False, "error": err_txt}, run_id)
                    self.store.append_message(
                        CanonicalMessage(
                            role="tool",
                            content=[
                                {
                                    "type": "tool_result",
                                    "tool_call_id": tc.tool_call_id,
                                    "tool_name": tc.tool_name,
                                    "text": err_txt,
                                    "is_error": True,
                                }
                            ],
                            session_id=sid,
                        )
                    )
                    continue

                decision = self.policy.evaluate_tool_call(spec, tc.arguments, ledger, approved_overrides)
                self.event_bus.emit(
                    sid,
                    step_index,
                    "tool_args_validated",
                    {"valid": not decision.reason.startswith("invalid_args"), "reason": decision.reason},
                    run_id,
                )
                self.event_bus.emit(
                    sid,
                    step_index,
                    "policy_budget_checked",
                    {"allowed": decision.allowed, "needs_approval": decision.needs_approval, "reason": decision.reason},
                    run_id,
                )

                if decision.loop_detected:
                    self.event_bus.emit(sid, step_index, "loop_warning", {"reason": decision.reason}, run_id)
                    cp_id = self._save_checkpoint(
                        sid, parent_cp, "failed", step_index, len(self.store.load_messages(sid)), ledger
                    )
                    self.store.update_session_status(sid, "loop_halted")
                    self.event_bus.emit(sid, step_index, "run_finished", {"status": "loop_halted", "reason": decision.reason}, run_id)
                    return RunResult(
                        sid, "loop_halted", "", ledger.steps, ledger.tool_calls, ledger, cp_id, error=decision.reason
                    )

                if decision.needs_approval:
                    pending = {"tool_name": tc.tool_name, "tool_call_id": tc.tool_call_id, "fingerprint": decision.fingerprint}
                    cp_id = self._save_checkpoint(
                        sid,
                        parent_cp,
                        "awaiting_approval",
                        step_index,
                        len(self.store.load_messages(sid)),
                        ledger,
                        pending_approval=pending,
                    )
                    self.store.update_session_status(sid, "awaiting_approval")
                    self.event_bus.emit(sid, step_index, "checkpoint_saved", {"checkpoint_id": cp_id}, run_id)
                    return RunResult(
                        sid, "awaiting_approval", "", ledger.steps, ledger.tool_calls, ledger, cp_id, error=decision.reason
                    )

                if not decision.allowed:
                    self.store.log_audit(sid, "tool_blocked", {"tool": tc.tool_name, "reason": decision.reason})
                    self.store.append_message(
                        CanonicalMessage(
                            role="tool",
                            content=[
                                {
                                    "type": "tool_result",
                                    "tool_call_id": tc.tool_call_id,
                                    "tool_name": tc.tool_name,
                                    "text": f"Blocked by policy: {decision.reason}",
                                    "is_error": True,
                                }
                            ],
                            session_id=sid,
                        )
                    )
                    continue

                # Step 11 & 12: Execute tool
                t_res = self.registry.execute(tc.tool_name, tc.arguments, tc.tool_call_id)
                ledger.tool_calls += 1
                self.event_bus.emit(
                    sid,
                    step_index,
                    "tool_executed",
                    {"tool_name": tc.tool_name, "cached": t_res.cached, "is_error": t_res.is_error, "duration_ms": t_res.duration_ms},
                    run_id,
                )
                self.store.log_audit(
                    sid,
                    "tool_executed",
                    {"tool": tc.tool_name, "cached": t_res.cached, "is_error": t_res.is_error},
                )
                # Step 13: Return result to model history
                self.store.append_message(
                    CanonicalMessage(
                        role="tool",
                        content=[
                            {
                                "type": "tool_result",
                                "tool_call_id": t_res.tool_call_id,
                                "tool_name": t_res.tool_name,
                                "text": t_res.content,
                                "is_error": t_res.is_error,
                            }
                        ],
                        session_id=sid,
                    )
                )
                self.event_bus.emit(sid, step_index, "tool_result_recorded", {"tool_call_id": tc.tool_call_id}, run_id)

            # Step 14: Save checkpoint after tool round
            parent_cp = self._save_checkpoint(
                sid, parent_cp, "running", step_index, len(self.store.load_messages(sid)), ledger
            )
            self.event_bus.emit(sid, step_index, "checkpoint_saved", {"checkpoint_id": parent_cp}, run_id)
