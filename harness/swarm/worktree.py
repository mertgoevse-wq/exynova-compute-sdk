"""Isolated Git worktree lifecycle, diff inspection, patch verification & cleanup."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

from harness.core.types import utc_now_iso

MIN_FREE_DISK_BYTES = 5 * 1024 * 1024 * 1024  # 5 GiB

_TRANSIENT_DIR_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
_TRANSIENT_SUFFIXES = (".pyc", ".pyo", ".pyd", ".swp", ".tmp")
_SAFE_TASK_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class WorktreeError(RuntimeError):
    """Raised when a Git worktree operation fails."""


class InsufficientDiskSpaceError(WorktreeError):
    """Raised when available disk space is below the required threshold."""


@dataclass
class WorktreeHandle:
    task_id: str
    path: Path
    repo_root: Path
    base_commit: str
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class WorktreeDiff:
    worktree_path: Path
    base_commit: str
    patch: str
    modified_files: list[str]
    untracked_files: list[str]
    deleted_files: list[str]
    changed_files: list[str]
    summary: str

    @property
    def has_changes(self) -> bool:
        return bool(self.patch.strip() or self.changed_files)


def _is_transient_artifact(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    if any(part in _TRANSIENT_DIR_PARTS for part in parts):
        return True
    return norm.endswith(_TRANSIENT_SUFFIXES)


class GitWorktreeManager:
    """Manages detached temporary Git worktrees for parallel agent isolation."""

    def __init__(
        self,
        repo_root: str | Path,
        worktree_base_dir: str | Path | None = None,
        min_free_bytes: int = MIN_FREE_DISK_BYTES,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.min_free_bytes = int(min_free_bytes)
        self._owns_base_dir = worktree_base_dir is None
        self.worktree_base_dir = (
            Path(worktree_base_dir).resolve()
            if worktree_base_dir is not None
            else Path(tempfile.mkdtemp(prefix="exynova_worktrees_")).resolve()
        )
        self.worktree_base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._apply_lock = threading.Lock()
        self._active: dict[str, WorktreeHandle] = {}

    def __enter__(self) -> GitWorktreeManager:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.cleanup_all()

    def _run_git(
        self,
        args: list[str],
        cwd: Path | None = None,
        input_bytes: bytes | None = None,
        timeout: int = 30,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            input=input_bytes,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

    def check_disk_space(self, path: Path | None = None) -> int:
        """Verify free disk space meets minimum requirement; return free bytes."""
        target = path or self.worktree_base_dir
        target.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(target)
        if usage.free < self.min_free_bytes:
            free_gb = usage.free / (1024 ** 3)
            req_gb = self.min_free_bytes / (1024 ** 3)
            raise InsufficientDiskSpaceError(
                f"Insufficient free disk space at {target}: {free_gb:.2f} GiB available < {req_gb:.2f} GiB required"
            )
        return usage.free

    def head_commit(self) -> str:
        proc = self._run_git(["rev-parse", "HEAD"], cwd=self.repo_root)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise WorktreeError(f"Repository has no valid HEAD commit: {err}")
        return proc.stdout.decode("utf-8", errors="replace").strip()

    def create_worktree(self, task_id: str, ref: str = "HEAD") -> WorktreeHandle:
        """Check free disk space and create a detached worktree at `ref`."""
        with self._lock:
            self.check_disk_space(self.worktree_base_dir)
            base_commit = self.head_commit()
            safe_name = _SAFE_TASK_RE.sub("_", task_id).strip("._") or "task"
            wt_dir = Path(tempfile.mkdtemp(prefix=f"wt_{safe_name}_", dir=str(self.worktree_base_dir)))
            # git worktree add expects an empty or non-existent directory; remove placeholder cleanly
            wt_dir.rmdir()

            proc = self._run_git(["worktree", "add", "--detach", str(wt_dir), ref], cwd=self.repo_root)
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise WorktreeError(f"git worktree add failed for {task_id}: {err}")

            handle = WorktreeHandle(
                task_id=task_id,
                path=wt_dir.resolve(),
                repo_root=self.repo_root,
                base_commit=base_commit,
            )
            self._active[str(handle.path)] = handle
            return handle

    def inspect_diff(self, worktree: WorktreeHandle | Path) -> WorktreeDiff:
        """Inspect tracked modifications and untracked files inside a worktree."""
        wt_path = (worktree.path if isinstance(worktree, WorktreeHandle) else Path(worktree)).resolve()
        if not wt_path.exists():
            raise WorktreeError(f"Worktree does not exist: {wt_path}")

        base_commit = (
            worktree.base_commit
            if isinstance(worktree, WorktreeHandle)
            else self._run_git(["rev-parse", "HEAD"], cwd=wt_path).stdout.decode("utf-8", errors="replace").strip()
        )

        status_proc = self._run_git(["status", "--porcelain=v1", "-z", "-uall"], cwd=wt_path)
        if status_proc.returncode != 0:
            err = status_proc.stderr.decode("utf-8", errors="replace").strip()
            raise WorktreeError(f"git status failed in {wt_path}: {err}")

        raw_entries = status_proc.stdout.split(b"\x00")
        modified_files: list[str] = []
        untracked_files: list[str] = []
        deleted_files: list[str] = []
        intent_to_add: list[str] = []

        idx = 0
        while idx < len(raw_entries):
            entry = raw_entries[idx]
            idx += 1
            if not entry:
                continue
            decoded = entry.decode("utf-8", errors="replace")
            if len(decoded) < 4:
                continue
            xy = decoded[:2]
            rel_path = decoded[3:]
            # Rename/copy entries carry an extra NUL-terminated old path
            if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
                idx += 1

            if _is_transient_artifact(rel_path):
                continue

            if xy == "??":
                untracked_files.append(rel_path)
                intent_to_add.append(rel_path)
            elif "A" in xy:
                untracked_files.append(rel_path)
            elif "D" in xy:
                deleted_files.append(rel_path)
            else:
                modified_files.append(rel_path)

        if intent_to_add:
            add_proc = self._run_git(["add", "-N", "--", *intent_to_add], cwd=wt_path)
            if add_proc.returncode != 0:
                err = add_proc.stderr.decode("utf-8", errors="replace").strip()
                raise WorktreeError(f"git add -N failed in {wt_path}: {err}")

        changed_files = sorted(set(modified_files + untracked_files + deleted_files))
        if not changed_files:
            return WorktreeDiff(
                worktree_path=wt_path,
                base_commit=base_commit,
                patch="",
                modified_files=[],
                untracked_files=[],
                deleted_files=[],
                changed_files=[],
                summary="clean (0 files changed)",
            )

        diff_proc = self._run_git(
            ["diff", "--binary", "--no-color", "HEAD", "--", *changed_files],
            cwd=wt_path,
        )
        if diff_proc.returncode != 0:
            err = diff_proc.stderr.decode("utf-8", errors="replace").strip()
            raise WorktreeError(f"git diff failed in {wt_path}: {err}")

        stat_proc = self._run_git(
            ["diff", "--stat", "--no-color", "HEAD", "--", *changed_files],
            cwd=wt_path,
        )
        patch_text = diff_proc.stdout.decode("utf-8", errors="replace")
        stat_text = stat_proc.stdout.decode("utf-8", errors="replace").strip()
        summary = stat_text or f"{len(changed_files)} file(s) changed: {', '.join(changed_files)}"

        return WorktreeDiff(
            worktree_path=wt_path,
            base_commit=base_commit,
            patch=patch_text,
            modified_files=sorted(set(modified_files)),
            untracked_files=sorted(set(untracked_files)),
            deleted_files=sorted(set(deleted_files)),
            changed_files=changed_files,
            summary=summary,
        )

    def apply_patch(self, patch: str, check_only: bool = False) -> bool:
        """Validate with `git apply --check` and apply a patch into `self.repo_root`."""
        if not patch or not patch.strip():
            return False
        patch_bytes = patch.encode("utf-8")
        with self._apply_lock:
            check_proc = self._run_git(["apply", "--check", "-"], cwd=self.repo_root, input_bytes=patch_bytes)
            if check_proc.returncode != 0:
                err = check_proc.stderr.decode("utf-8", errors="replace").strip()
                raise WorktreeError(f"git apply --check failed: {err}")
            if check_only:
                return True
            apply_proc = self._run_git(["apply", "-"], cwd=self.repo_root, input_bytes=patch_bytes)
            if apply_proc.returncode != 0:
                err = apply_proc.stderr.decode("utf-8", errors="replace").strip()
                raise WorktreeError(f"git apply failed: {err}")
            return True

    def rollback_patch(self, patch: str) -> None:
        """Reverse-apply a previously applied patch on post-merge verification failure."""
        if not patch or not patch.strip():
            return
        with self._apply_lock:
            self._run_git(["apply", "-R", "-"], cwd=self.repo_root, input_bytes=patch.encode("utf-8"))

    def commit_files(self, files: list[str], message: str) -> str:
        """Stage and commit merged files in `self.repo_root` so dependent worktrees see them."""
        if not files:
            return self.head_commit()
        with self._apply_lock:
            add_proc = self._run_git(["add", "--", *files], cwd=self.repo_root)
            if add_proc.returncode != 0:
                err = add_proc.stderr.decode("utf-8", errors="replace").strip()
                raise WorktreeError(f"git add failed during merge commit: {err}")
            commit_proc = self._run_git(
                [
                    "-c",
                    "user.name=ExyNova Swarm",
                    "-c",
                    "user.email=swarm@exynova.local",
                    "commit",
                    "-m",
                    message,
                    "--",
                    *files,
                ],
                cwd=self.repo_root,
            )
            if commit_proc.returncode != 0:
                err = commit_proc.stderr.decode("utf-8", errors="replace").strip()
                raise WorktreeError(f"git commit failed during merge commit: {err}")
            return self.head_commit()

    def list_worktrees(self) -> list[str]:
        proc = self._run_git(["worktree", "list", "--porcelain"], cwd=self.repo_root)
        if proc.returncode != 0:
            return []
        paths: list[str] = []
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            if line.startswith("worktree "):
                paths.append(line[len("worktree ") :].strip())
        return paths

    def remove_worktree(self, worktree: WorktreeHandle | Path) -> None:
        """Force-remove a temporary worktree and prune stale administrative metadata."""
        wt_path = (worktree.path if isinstance(worktree, WorktreeHandle) else Path(worktree)).resolve()
        with self._lock:
            self._run_git(["worktree", "remove", "--force", str(wt_path)], cwd=self.repo_root)
            if wt_path.exists():
                shutil.rmtree(wt_path, ignore_errors=True)
            self._run_git(["worktree", "prune"], cwd=self.repo_root)
            self._active.pop(str(wt_path), None)

    def cleanup_all(self) -> None:
        """Force-remove all tracked active worktrees and owned temporary base directory."""
        with self._lock:
            handles = list(self._active.values())
        for handle in handles:
            self.remove_worktree(handle)
        with self._lock:
            if self._owns_base_dir and self.worktree_base_dir.exists():
                shutil.rmtree(self.worktree_base_dir, ignore_errors=True)
