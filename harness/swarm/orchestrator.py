"""ExyNova Phase 7 Parallel Swarm Orchestrator, JSON Task Board & Independent Verifier."""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from contracts.v1 import check_workspace_path_safe
from harness.core.types import utc_now_iso
from harness.swarm.worktree import (
    MIN_FREE_DISK_BYTES,
    GitWorktreeManager,
    WorktreeDiff,
    WorktreeHandle,
)

VALID_TASK_STATUSES = ("pending", "running", "verified", "failed")
VALID_TRANSITIONS: dict[str, set[str]] = {
    "pending": {"running"},
    "running": {"verified", "failed"},
    "verified": set(),
    "failed": set(),
}
_SAFE_TASK_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class InvalidTaskTransitionError(ValueError):
    """Raised when a SwarmBoard status transition violates the task state machine."""


class MergeBlockedError(RuntimeError):
    """Raised when attempting to merge an unverified or failed task."""


@dataclass
class VerificationResult:
    """Outcome of independent verification over a worker workspace."""

    passed: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    checked_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "details": dict(self.details),
            "checked_files": list(self.checked_files),
        }


@dataclass
class SwarmTask:
    """Unit of work scheduled by SwarmOrchestrator."""

    task_id: str
    role: str
    prompt: str
    target_dir: str | Path | None = None
    runner: Callable[[SwarmTask, Path], Any] | None = None
    verifier: IndependentVerifier | Callable[..., Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_verification_result(raw: Any) -> VerificationResult:
    if isinstance(raw, VerificationResult):
        return raw
    if isinstance(raw, bool):
        return VerificationResult(
            passed=raw,
            reason="verified" if raw else "verifier returned False",
        )
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], bool):
        return VerificationResult(passed=raw[0], reason=str(raw[1]))
    if isinstance(raw, dict) and "passed" in raw:
        return VerificationResult(
            passed=bool(raw["passed"]),
            reason=str(raw.get("reason", "")),
            details=dict(raw.get("details", {})),
            checked_files=list(raw.get("checked_files", [])),
        )
    return VerificationResult(
        passed=False,
        reason=f"Unsupported verifier return value: {type(raw).__name__}",
    )


def _invoke_callable_verifier(
    fn: Callable[..., Any],
    task: SwarmTask,
    workspace: Path,
    worker_output: Any,
) -> VerificationResult:
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        positional = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_varargs or len(positional) >= 3:
            raw = fn(task, workspace, worker_output)
        elif len(positional) == 2:
            raw = fn(task, workspace)
        elif len(positional) == 1:
            raw = fn(workspace)
        else:
            raw = fn()
        return _normalize_verification_result(raw)
    except Exception as exc:
        return VerificationResult(
            passed=False,
            reason=f"Verifier raised {type(exc).__name__}: {exc}",
        )


class IndependentVerifier:
    """Validates artifacts and tests produced in a worker workspace before acceptance."""

    def __init__(
        self,
        *,
        required_files: Sequence[str] | None = None,
        validator: Callable[..., Any] | None = None,
        test_command: Sequence[str] | None = None,
        require_changes: bool = False,
        require_non_empty_files: bool = True,
        timeout_sec: float = 30.0,
    ) -> None:
        self.required_files = list(required_files) if required_files else []
        self.validator = validator
        if test_command is not None:
            if isinstance(test_command, (str, bytes)) or not list(test_command):
                raise ValueError("test_command must be a non-empty sequence of argv tokens")
            self.test_command: list[str] | None = [str(tok) for tok in test_command]
        else:
            self.test_command = None
        self.require_changes = require_changes
        self.require_non_empty_files = require_non_empty_files
        self.timeout_sec = float(timeout_sec)

    def verify(
        self,
        task: SwarmTask,
        workspace: Path,
        worker_output: Any = None,
        diff: WorktreeDiff | None = None,
    ) -> VerificationResult:
        ws = Path(workspace).resolve()
        if not ws.is_dir():
            return VerificationResult(passed=False, reason=f"Workspace missing: {ws}")

        checked: list[str] = []
        for rel in self.required_files:
            safe, resolved = check_workspace_path_safe(ws, rel)
            if not safe:
                return VerificationResult(
                    passed=False,
                    reason=f"Unsafe required file path {rel!r}: {resolved}",
                    checked_files=checked,
                )
            file_path = Path(resolved)
            if not file_path.is_file():
                return VerificationResult(
                    passed=False,
                    reason=f"Required artifact missing: {rel}",
                    checked_files=checked,
                )
            if self.require_non_empty_files and file_path.stat().st_size == 0:
                return VerificationResult(
                    passed=False,
                    reason=f"Required artifact is empty: {rel}",
                    checked_files=checked,
                )
            checked.append(rel)

        if self.require_changes and diff is not None and not diff.has_changes:
            return VerificationResult(
                passed=False,
                reason="No changes detected in worktree diff",
                checked_files=checked,
            )

        details: dict[str, Any] = {}
        if self.test_command is not None:
            try:
                proc = subprocess.run(
                    self.test_command,
                    cwd=str(ws),
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    check=False,
                )
            except Exception as exc:
                return VerificationResult(
                    passed=False,
                    reason=f"Verification command failed to launch: {exc}",
                    checked_files=checked,
                )
            details["test_returncode"] = proc.returncode
            details["test_stdout"] = proc.stdout[-2000:]
            details["test_stderr"] = proc.stderr[-2000:]
            if proc.returncode != 0:
                return VerificationResult(
                    passed=False,
                    reason=f"Verification command exited with code {proc.returncode}",
                    details=details,
                    checked_files=checked,
                )

        if self.validator is not None:
            custom_res = _invoke_callable_verifier(self.validator, task, ws, worker_output)
            if not custom_res.passed:
                return VerificationResult(
                    passed=False,
                    reason=custom_res.reason or "Custom verifier rejected task",
                    details={**details, **custom_res.details},
                    checked_files=checked + custom_res.checked_files,
                )
            details.update(custom_res.details)
            checked.extend(custom_res.checked_files)

        return VerificationResult(
            passed=True,
            reason="verified",
            details=details,
            checked_files=checked,
        )


class SwarmBoard:
    """Thread-safe, JSON-backed task board enforcing pending -> running -> verified | failed."""

    def __init__(self, board_path: str | Path | None = None) -> None:
        self.board_path = Path(board_path).resolve() if board_path is not None else None
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "schema_version": "1.0.0",
            "updated_at": utc_now_iso(),
            "tasks": {},
        }
        if self.board_path is not None:
            self.board_path.parent.mkdir(parents=True, exist_ok=True)
            if self.board_path.is_file() and self.board_path.stat().st_size > 0:
                loaded = json.loads(self.board_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("tasks"), dict):
                    self._state = loaded
            else:
                self._persist_locked()

    def _persist_locked(self) -> None:
        if self.board_path is None:
            return
        self._state["updated_at"] = utc_now_iso()
        payload = json.dumps(self._state, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".swarm_board_",
            suffix=".tmp",
            dir=str(self.board_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, self.board_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def register_task(
        self,
        task_id: str,
        role: str,
        prompt: str,
        workspace: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not task_id or not task_id.strip():
            raise ValueError("task_id must be non-empty")
        with self._lock:
            now = utc_now_iso()
            record = {
                "task_id": task_id,
                "role": role,
                "prompt": prompt,
                "status": "pending",
                "workspace": str(workspace) if workspace is not None else None,
                "metadata": dict(metadata or {}),
                "created_at": now,
                "updated_at": now,
                "history": [{"from": None, "to": "pending", "at": now}],
            }
            self._state["tasks"][task_id] = record
            self._persist_locked()
            return json.loads(json.dumps(record))

    def transition(self, task_id: str, new_status: str, **details: Any) -> dict[str, Any]:
        if new_status not in VALID_TASK_STATUSES:
            raise InvalidTaskTransitionError(f"Unknown task status: {new_status!r}")
        with self._lock:
            tasks = self._state["tasks"]
            if task_id not in tasks:
                raise KeyError(f"Unknown task_id: {task_id!r}")
            record = tasks[task_id]
            current = record["status"]
            if new_status not in VALID_TRANSITIONS[current]:
                raise InvalidTaskTransitionError(
                    f"Illegal transition for {task_id!r}: {current!r} -> {new_status!r}"
                )
            now = utc_now_iso()
            record["status"] = new_status
            record["updated_at"] = now
            for key, value in details.items():
                record[key] = value
            record["history"].append({"from": current, "to": new_status, "at": now})
            self._persist_locked()
            return json.loads(json.dumps(record))

    def get_task(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            if task_id not in self._state["tasks"]:
                raise KeyError(f"Unknown task_id: {task_id!r}")
            return json.loads(json.dumps(self._state["tasks"][task_id]))

    def list_tasks(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            records = list(self._state["tasks"].values())
            if status is not None:
                records = [r for r in records if r.get("status") == status]
            return json.loads(json.dumps(records))

    def is_verified(self, task_id: str) -> bool:
        with self._lock:
            record = self._state["tasks"].get(task_id)
            return bool(record is not None and record.get("status") == "verified")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))


@dataclass
class TaskExecutionResult:
    """Execution, verification, and merge status for a single SwarmTask."""

    task_id: str
    role: str
    status: str
    workspace: Path
    output: Any = None
    verification: VerificationResult = field(default_factory=lambda: VerificationResult(passed=False))
    diff: WorktreeDiff | None = None
    merged: bool = False
    merge_blocked: bool = False
    error: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "role": self.role,
            "status": self.status,
            "workspace": str(self.workspace),
            "verification": self.verification.to_dict(),
            "merged": self.merged,
            "merge_blocked": self.merge_blocked,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 3),
        }


@dataclass
class SwarmExecutionReport:
    """Structured execution and merge-gate report produced by SwarmOrchestrator."""

    verified_tasks: list[str]
    failed_tasks: list[str]
    blocked_tasks: list[str]
    merged_tasks: list[str]
    merge_allowed: bool
    task_merge_allowed: dict[str, bool]
    results: dict[str, TaskExecutionResult]
    board_path: str | None = None

    def can_merge(self, task_id: str) -> bool:
        return bool(self.task_merge_allowed.get(task_id, False))

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified_tasks": list(self.verified_tasks),
            "failed_tasks": list(self.failed_tasks),
            "blocked_tasks": list(self.blocked_tasks),
            "merged_tasks": list(self.merged_tasks),
            "merge_allowed": self.merge_allowed,
            "task_merge_allowed": dict(self.task_merge_allowed),
            "board_path": self.board_path,
            "results": {tid: res.to_dict() for tid, res in self.results.items()},
        }


class SwarmOrchestrator:
    """Runs independent SwarmTasks concurrently and gates merging behind verification."""

    def __init__(
        self,
        *,
        board: SwarmBoard | None = None,
        board_path: str | Path | None = None,
        max_workers: int = 4,
        workspace_root: str | Path | None = None,
        repo_root: str | Path | None = None,
        merge_dir: str | Path | None = None,
        use_worktree: bool = False,
        min_free_bytes: int = MIN_FREE_DISK_BYTES,
        auto_merge: bool = True,
        allow_partial_merge: bool = True,
        cleanup_worktrees: bool = True,
        default_verifier: IndependentVerifier | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.max_workers = int(max_workers)
        self._owns_workspace_root = workspace_root is None
        self.workspace_root = (
            Path(workspace_root).resolve()
            if workspace_root is not None
            else Path(tempfile.mkdtemp(prefix="exynova_swarm_")).resolve()
        )
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        if board is not None:
            self.board = board
        else:
            effective_board_path = (
                Path(board_path).resolve()
                if board_path is not None
                else (self.workspace_root / "swarm_board.json")
            )
            self.board = SwarmBoard(effective_board_path)
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else None
        self.merge_dir = Path(merge_dir).resolve() if merge_dir is not None else None
        self.use_worktree = bool(use_worktree)
        if self.use_worktree and self.repo_root is None:
            raise ValueError("repo_root is required when use_worktree=True")
        self.min_free_bytes = int(min_free_bytes)
        self.auto_merge = bool(auto_merge)
        self.allow_partial_merge = bool(allow_partial_merge)
        self.cleanup_worktrees = bool(cleanup_worktrees)
        self.default_verifier = default_verifier
        self._wt_manager: GitWorktreeManager | None = None

    def _provision_workspace(
        self,
        task: SwarmTask,
        wt_manager: GitWorktreeManager | None,
    ) -> tuple[Path, WorktreeHandle | None]:
        if wt_manager is not None:
            handle = wt_manager.create_worktree(task.task_id)
            return handle.path, handle
        if task.target_dir is not None:
            ws = Path(task.target_dir).resolve()
            ws.mkdir(parents=True, exist_ok=True)
            return ws, None
        safe_id = _SAFE_TASK_RE.sub("_", task.task_id).strip("._") or "task"
        ws = Path(tempfile.mkdtemp(prefix=f"{safe_id}_", dir=str(self.workspace_root))).resolve()
        return ws, None

    def _run_verifier(
        self,
        task: SwarmTask,
        workspace: Path,
        output: Any,
        diff: WorktreeDiff | None,
    ) -> VerificationResult:
        verifier = task.verifier if task.verifier is not None else self.default_verifier
        if verifier is None:
            verifier = IndependentVerifier()
        if isinstance(verifier, IndependentVerifier):
            return verifier.verify(task, workspace, worker_output=output, diff=diff)
        if callable(verifier):
            return _invoke_callable_verifier(verifier, task, workspace, output)
        return VerificationResult(passed=False, reason="Invalid verifier configured")

    def _execute_task(
        self,
        task: SwarmTask,
        wt_manager: GitWorktreeManager | None,
    ) -> TaskExecutionResult:
        started = time.perf_counter()
        workspace, handle = self._provision_workspace(task, wt_manager)
        self.board.transition(task.task_id, "running", workspace=str(workspace))

        if task.runner is None:
            err = "Task has no runner callable"
            ver = VerificationResult(passed=False, reason=err)
            self.board.transition(task.task_id, "failed", error=err, verification=ver.to_dict())
            return TaskExecutionResult(
                task_id=task.task_id,
                role=task.role,
                status="failed",
                workspace=workspace,
                verification=ver,
                merge_blocked=True,
                error=err,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        output: Any = None
        try:
            output = task.runner(task, workspace)
        except Exception as exc:
            err = f"Worker raised {type(exc).__name__}: {exc}"
            ver = VerificationResult(passed=False, reason=err)
            self.board.transition(task.task_id, "failed", error=err, verification=ver.to_dict())
            return TaskExecutionResult(
                task_id=task.task_id,
                role=task.role,
                status="failed",
                workspace=workspace,
                verification=ver,
                merge_blocked=True,
                error=err,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        diff: WorktreeDiff | None = None
        if wt_manager is not None and handle is not None:
            try:
                diff = wt_manager.inspect_diff(handle)
            except Exception as exc:
                err = f"Worktree diff inspection failed: {exc}"
                ver = VerificationResult(passed=False, reason=err)
                self.board.transition(task.task_id, "failed", error=err, verification=ver.to_dict())
                return TaskExecutionResult(
                    task_id=task.task_id,
                    role=task.role,
                    status="failed",
                    workspace=workspace,
                    output=output,
                    verification=ver,
                    merge_blocked=True,
                    error=err,
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                )

        ver = self._run_verifier(task, workspace, output, diff)
        if ver.passed:
            self.board.transition(task.task_id, "verified", verification=ver.to_dict())
            return TaskExecutionResult(
                task_id=task.task_id,
                role=task.role,
                status="verified",
                workspace=workspace,
                output=output,
                verification=ver,
                diff=diff,
                merged=False,
                merge_blocked=False,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        err = ver.reason or "Independent verification failed"
        self.board.transition(task.task_id, "failed", error=err, verification=ver.to_dict())
        return TaskExecutionResult(
            task_id=task.task_id,
            role=task.role,
            status="failed",
            workspace=workspace,
            output=output,
            verification=ver,
            diff=diff,
            merged=False,
            merge_blocked=True,
            error=err,
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    def assert_merge_allowed(self, task_id: str) -> None:
        """Strictly block merge unless the task is verified on the SwarmBoard."""
        if not self.board.is_verified(task_id):
            record = self.board.get_task(task_id)
            raise MergeBlockedError(
                f"Merge blocked for task {task_id!r}: status is {record.get('status')!r}, not 'verified'"
            )

    def _merge_workspace_into_dir(self, task_id: str, workspace: Path, dest_dir: Path) -> None:
        self.assert_merge_allowed(task_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in workspace.rglob("*"):
            if src.is_dir():
                continue
            rel = src.relative_to(workspace)
            safe, resolved_dest = check_workspace_path_safe(dest_dir, rel)
            if not safe:
                raise MergeBlockedError(f"Unsafe merge destination path for {rel}: {resolved_dest}")
            target = Path(resolved_dest)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)

    def run(self, tasks: Sequence[SwarmTask]) -> SwarmExecutionReport:
        """Execute all tasks in parallel and gate any merge on independent verification."""
        if not tasks:
            raise ValueError("tasks must not be empty")
        seen_ids: set[str] = set()
        for t in tasks:
            if t.task_id in seen_ids:
                raise ValueError(f"Duplicate task_id: {t.task_id!r}")
            seen_ids.add(t.task_id)
            self.board.register_task(
                t.task_id,
                t.role,
                t.prompt,
                workspace=t.target_dir,
                metadata=t.metadata,
            )

        wt_manager: GitWorktreeManager | None = None
        if self.use_worktree:
            assert self.repo_root is not None
            wt_manager = GitWorktreeManager(
                repo_root=self.repo_root,
                worktree_base_dir=self.workspace_root / "worktrees",
                min_free_bytes=self.min_free_bytes,
            )
            self._wt_manager = wt_manager

        raw_results: dict[str, TaskExecutionResult] = {}
        try:
            pool_size = min(self.max_workers, len(tasks))
            with ThreadPoolExecutor(max_workers=pool_size) as pool:
                future_map = {
                    pool.submit(self._execute_task, task, wt_manager): task.task_id
                    for task in tasks
                }
                for future in as_completed(future_map):
                    tid = future_map[future]
                    raw_results[tid] = future.result()

            ordered_results = {t.task_id: raw_results[t.task_id] for t in tasks}
            verified_tasks = [t.task_id for t in tasks if ordered_results[t.task_id].status == "verified"]
            failed_tasks = [t.task_id for t in tasks if ordered_results[t.task_id].status != "verified"]
            blocked_tasks = list(failed_tasks)
            merge_allowed = bool(verified_tasks) and len(failed_tasks) == 0
            task_merge_allowed = {t.task_id: (t.task_id in verified_tasks) for t in tasks}
            merged_tasks: list[str] = []

            if self.auto_merge and (merge_allowed or (self.allow_partial_merge and verified_tasks)):
                for tid in verified_tasks:
                    res = ordered_results[tid]
                    self.assert_merge_allowed(tid)
                    if wt_manager is not None and res.diff is not None and res.diff.patch.strip():
                        wt_manager.apply_patch(res.diff.patch)
                        res.merged = True
                        merged_tasks.append(tid)
                    elif self.merge_dir is not None:
                        self._merge_workspace_into_dir(tid, res.workspace, self.merge_dir)
                        res.merged = True
                        merged_tasks.append(tid)

            # Defense-in-depth: never allow a non-verified task to report merged=True
            for tid in failed_tasks:
                ordered_results[tid].merged = False
                ordered_results[tid].merge_blocked = True

            return SwarmExecutionReport(
                verified_tasks=verified_tasks,
                failed_tasks=failed_tasks,
                blocked_tasks=blocked_tasks,
                merged_tasks=merged_tasks,
                merge_allowed=merge_allowed,
                task_merge_allowed=task_merge_allowed,
                results=ordered_results,
                board_path=str(self.board.board_path) if self.board.board_path is not None else None,
            )
        finally:
            if wt_manager is not None and self.cleanup_worktrees:
                wt_manager.cleanup_all()
