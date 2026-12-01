"""6-stage tool permission, path containment, budget, and loop-detection policy engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from contracts.v1 import (
    check_workspace_path_safe,
    compute_tool_call_fingerprint,
    evaluate_permission,
    validate_against_schema,
)

from .types import BudgetLedger, BudgetLimit, ToolSpec

PreToolHook = Callable[[str, dict[str, Any]], tuple[bool, str]]


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str
    needs_approval: bool = False
    loop_detected: bool = False
    fingerprint: str = ""


class PolicyEngine:
    """Enforces 6-layer permission gates, schema validation, workspace containment, budgets & loop breaks."""

    def __init__(
        self,
        workspace_root: str,
        autonomy_mode: str = "hybrid",
        inside_authorized_sandbox: bool = False,
        budget_limit: BudgetLimit | None = None,
        denied_tools: set[str] | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.autonomy_mode = autonomy_mode
        self.inside_authorized_sandbox = inside_authorized_sandbox
        self.budget_limit = budget_limit or BudgetLimit()
        self.denied_tools = denied_tools or set()
        self._pre_hooks: list[PreToolHook] = []
        self._fp_counts: dict[str, int] = {}

    def add_pre_hook(self, hook: PreToolHook) -> None:
        self._pre_hooks.append(hook)

    def reset_loop_window(self) -> None:
        self._fp_counts.clear()

    def check_budget(self, ledger: BudgetLedger) -> tuple[bool, str]:
        if ledger.steps >= self.budget_limit.max_steps:
            return False, f"step_limit_reached:{ledger.steps}>={self.budget_limit.max_steps}"
        if ledger.total_tokens >= self.budget_limit.max_tokens:
            return False, f"token_budget_exceeded:{ledger.total_tokens}>={self.budget_limit.max_tokens}"
        if ledger.cost_usd > self.budget_limit.max_cost_usd:
            return False, f"cost_budget_exceeded:{ledger.cost_usd:.4f}>{self.budget_limit.max_cost_usd:.4f}"
        if ledger.tool_calls >= self.budget_limit.max_tool_calls:
            return False, f"tool_call_limit_reached:{ledger.tool_calls}>={self.budget_limit.max_tool_calls}"
        return True, "budget_ok"

    def evaluate_tool_call(
        self,
        spec: ToolSpec,
        arguments: dict[str, Any],
        ledger: BudgetLedger,
        approved_overrides: set[str] | None = None,
    ) -> PolicyDecision:
        # Stage 1: Budget check
        ok_budget, budget_reason = self.check_budget(ledger)
        if not ok_budget:
            return PolicyDecision(allowed=False, reason=budget_reason)

        # Stage 2: JSON Schema argument validation
        schema_errs = validate_against_schema(arguments, spec.input_schema, path=f"$.{spec.name}")
        if schema_errs:
            return PolicyDecision(allowed=False, reason="invalid_args:" + "; ".join(schema_errs[:3]))

        # Stage 3: Workspace path containment on any path-like arguments
        for key in ("path", "target_path", "file_path", "cwd"):
            if key in arguments and arguments[key] is not None:
                safe, msg = check_workspace_path_safe(self.workspace_root, str(arguments[key]))
                if not safe:
                    return PolicyDecision(allowed=False, reason=f"path_blocked:{msg}")

        # Stage 4: PreToolUse hooks
        for hook in self._pre_hooks:
            ok_hook, reason_hook = hook(spec.name, arguments)
            if not ok_hook:
                return PolicyDecision(allowed=False, reason=f"hook_denied:{reason_hook}")

        # Stage 5: Static deny & duplicate/loop detection
        if spec.name in self.denied_tools:
            return PolicyDecision(allowed=False, reason=f"tool_denied:{spec.name}")

        fp = compute_tool_call_fingerprint(spec.name, arguments)
        seen = self._fp_counts.get(fp, 0) + 1
        self._fp_counts[fp] = seen
        if seen > self.budget_limit.max_identical_tool_calls:
            return PolicyDecision(
                allowed=False,
                reason=f"duplicate_tool_loop:{spec.name} repeated {seen}x",
                loop_detected=True,
                fingerprint=fp,
            )

        # Stage 6: Autonomy mode permission gate
        perm = evaluate_permission(
            self.autonomy_mode,
            spec.permission_tier,
            inside_authorized_sandbox=self.inside_authorized_sandbox,
            requires_confirmation_in_hybrid=spec.requires_confirmation_in_hybrid,
        )
        decision = perm["decision"]
        if decision == "allow":
            return PolicyDecision(allowed=True, reason=perm["reason"], fingerprint=fp)
        if decision == "require_approval":
            if approved_overrides and (spec.name in approved_overrides or fp in approved_overrides):
                return PolicyDecision(allowed=True, reason="explicitly_approved", fingerprint=fp)
            return PolicyDecision(
                allowed=False,
                reason=perm["reason"],
                needs_approval=True,
                fingerprint=fp,
            )
        return PolicyDecision(allowed=False, reason=perm["reason"], fingerprint=fp)
