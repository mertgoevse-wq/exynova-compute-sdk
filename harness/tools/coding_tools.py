"""Sandboxed coding tools for Phase 1–3: read, list, search, patch, write, test runner & git."""

from __future__ import annotations

import difflib
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from contracts.v1 import check_workspace_path_safe, redact_secrets
from harness.core.types import ToolSpec

from .project_index import build_project_index, lookup_symbol
from .registry import ToolRegistry

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "build",
    "build-host",
    "build-android",
    "local_artifacts",
    "target",
    ".gradle",
    ".venv",
}

_ALLOWED_TEST_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("python", "-m", "unittest"),
    ("python", "-m", "pytest"),
    ("ctest",),
    ("cargo", "test"),
)


def _find_rust_guard(repo_root: Path) -> Path | None:
    exe = repo_root / "harness" / "rust" / "target" / "release" / "exynova-guard.exe"
    return exe if exe.is_file() else None


def register_coding_tools(registry: ToolRegistry, workspace_root: str | Path, repo_root: str | Path | None = None) -> None:
    ws_root = Path(workspace_root).resolve()
    exynova_root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]

    def _safe_path(rel_or_abs: str) -> Path:
        ok, res = check_workspace_path_safe(ws_root, rel_or_abs)
        if not ok:
            raise ValueError(f"Unsafe workspace path blocked ({res}): {rel_or_abs}")
        return Path(res)

    def handle_read_file(args: dict[str, Any]) -> str:
        p = _safe_path(str(args["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {args['path']}")
        start = max(1, int(args.get("start_line", 1)))
        end = int(args.get("end_line", start + 199))
        end = min(end, start + 399)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        slice_lines = lines[start - 1 : end]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(slice_lines, start=start)]
        return f"File {p.relative_to(ws_root)} (lines {start}-{min(end, len(lines))} of {len(lines)}):\n" + "\n".join(numbered)

    def handle_list_files(args: dict[str, Any]) -> str:
        rel = str(args.get("path", "."))
        base = _safe_path(rel)
        if not base.is_dir():
            raise NotADirectoryError(f"Not a directory: {rel}")
        max_entries = min(300, max(1, int(args.get("max_entries", 120))))
        found: list[str] = []
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fn in sorted(files):
                full = Path(root) / fn
                found.append(str(full.relative_to(ws_root)).replace("\\", "/"))
                if len(found) >= max_entries:
                    return "\n".join(found) + f"\n... (truncated at {max_entries})"
        return "\n".join(found) if found else "(empty directory)"

    def handle_search_files(args: dict[str, Any]) -> str:
        pattern = str(args["pattern"])
        rel = str(args.get("path", "."))
        base = _safe_path(rel)
        max_results = min(100, max(1, int(args.get("max_results", 30))))

        guard = _find_rust_guard(exynova_root)
        if guard is not None:
            proc = subprocess.run(
                [str(guard), "search", str(base), pattern, "--max-results", str(max_results)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    hits = json.loads(proc.stdout)
                    if isinstance(hits, list):
                        if not hits:
                            return "No matches found."
                        return "\n".join(f"{h['file']}:{h['line']}: {h['text']}" for h in hits[:max_results])
                except json.JSONDecodeError:
                    pass

        matches: list[str] = []
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fn in sorted(files):
                fp = Path(root) / fn
                if fp.stat().st_size > 1_000_000:
                    continue
                try:
                    lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue
                for idx, line in enumerate(lines, start=1):
                    if pattern in line:
                        rel_p = str(fp.relative_to(ws_root)).replace("\\", "/")
                        matches.append(f"{rel_p}:{idx}: {line.strip()[:160]}")
                        if len(matches) >= max_results:
                            return "\n".join(matches)
        return "\n".join(matches) if matches else "No matches found."

    def handle_patch_file(args: dict[str, Any]) -> str:
        p = _safe_path(str(args["path"]))
        target = str(args["target"])
        replacement = str(args["replacement"])
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {args['path']}")
        original = p.read_text(encoding="utf-8")
        count = original.count(target)
        if count == 0:
            raise ValueError(f"Target snippet not found in {args['path']}")
        if count > 1 and not bool(args.get("allow_multi", False)):
            raise ValueError(f"Target snippet matches {count} occurrences; set more specific context or allow_multi=true")
        updated = original.replace(target, replacement) if args.get("allow_multi") else original.replace(target, replacement, 1)
        p.write_text(updated, encoding="utf-8")
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{args['path']}",
                tofile=f"b/{args['path']}",
                n=2,
            )
        )
        return diff[:4000] if diff else "Updated (no diff lines)."

    def handle_write_file(args: dict[str, Any]) -> str:
        p = _safe_path(str(args["path"]))
        overwrite = bool(args.get("overwrite", False))
        if p.exists() and not overwrite:
            raise FileExistsError(f"File exists and overwrite=false: {args['path']}")
        p.parent.mkdir(parents=True, exist_ok=True)
        content = str(args["content"])
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {p.relative_to(ws_root)}"

    def handle_run_tests(args: dict[str, Any]) -> str:
        cmd_raw = str(args["command"]).strip()
        if any(bad in cmd_raw for bad in ("&&", "||", ";", "|", "`", "$(")):
            raise ValueError("Shell metacharacters are forbidden in run_tests command")
        parts = shlex.split(cmd_raw, posix=(os.name != "nt"))
        if not parts:
            raise ValueError("Empty test command")
        exe_norm = Path(parts[0]).name.lower().removesuffix(".exe")
        norm_parts = (exe_norm,) + tuple(parts[1:])
        if not any(norm_parts[: len(prefix)] == prefix for prefix in _ALLOWED_TEST_PREFIXES):
            raise ValueError(
                f"Command {parts[0]!r} not in allowlist ({[' '.join(p) for p in _ALLOWED_TEST_PREFIXES]})"
            )
        proc = subprocess.run(
            parts,
            cwd=str(ws_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=min(120, max(5, int(args.get("timeout_sec", 45)))),
        )
        combined = redact_secrets((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return f"EXIT_CODE={proc.returncode}\n{combined[:6000]}"

    def handle_git_status(args: dict[str, Any]) -> str:
        proc = subprocess.run(
            ["git", "status", "--short", "--branch"],
            cwd=str(ws_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if proc.returncode != 0:
            return f"git status failed (rc={proc.returncode}): {proc.stderr.strip()}"
        return proc.stdout.strip() or "(clean)"

    def handle_symbol_lookup(args: dict[str, Any]) -> str:
        idx = build_project_index(ws_root)
        hits = lookup_symbol(idx, str(args["query"]), limit=min(50, int(args.get("limit", 20))))
        if not hits:
            return f"No symbols matching {args['query']!r} (indexed {idx['symbol_count']} symbols across {idx['file_count']} files)."
        return "\n".join(f"{h['symbol']} -> {h['file']}:{h['line']}" for h in hits)

    registry.register(
        ToolSpec(
            name="read_file",
            description="Read a line-numbered text slice from a workspace file.",
            input_schema={
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
            },
            permission_tier="read_only",
            idempotent=True,
            timeout_ms=5000,
        ),
        handle_read_file,
    )
    registry.register(
        ToolSpec(
            name="list_files",
            description="List files inside a workspace directory.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_entries": {"type": "integer", "minimum": 1, "maximum": 300},
                },
            },
            permission_tier="read_only",
            idempotent=True,
            timeout_ms=5000,
        ),
        handle_list_files,
    )
    registry.register(
        ToolSpec(
            name="search_files",
            description="Search for an exact substring across workspace text files (uses native Rust guard if available).",
            input_schema={
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {"type": "string", "minLength": 1},
                    "path": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            permission_tier="read_only",
            idempotent=True,
            timeout_ms=15000,
        ),
        handle_search_files,
    )
    registry.register(
        ToolSpec(
            name="patch_file",
            description="Replace a target block inside an existing workspace file cleanly and return a unified diff.",
            input_schema={
                "type": "object",
                "required": ["path", "target", "replacement"],
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "target": {"type": "string", "minLength": 1},
                    "replacement": {"type": "string"},
                    "allow_multi": {"type": "boolean"},
                },
            },
            permission_tier="workspace_write",
            idempotent=False,
            timeout_ms=10000,
            requires_confirmation_in_hybrid=False,
        ),
        handle_patch_file,
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Create or overwrite a text file inside the workspace.",
            input_schema={
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
            },
            permission_tier="workspace_write",
            idempotent=False,
            timeout_ms=10000,
            requires_confirmation_in_hybrid=False,
        ),
        handle_write_file,
    )
    registry.register(
        ToolSpec(
            name="run_tests",
            description="Execute an allowlisted test command inside the workspace (unittest/pytest/ctest/cargo test).",
            input_schema={
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string", "minLength": 3},
                    "timeout_sec": {"type": "integer", "minimum": 5, "maximum": 120},
                },
            },
            permission_tier="terminal_exec",
            idempotent=False,
            timeout_ms=120000,
            requires_confirmation_in_hybrid=True,
        ),
        handle_run_tests,
    )
    registry.register(
        ToolSpec(
            name="git_status",
            description="Inspect git status inside the workspace.",
            input_schema={"type": "object", "properties": {}},
            permission_tier="read_only",
            idempotent=True,
            timeout_ms=10000,
        ),
        handle_git_status,
    )
    registry.register(
        ToolSpec(
            name="symbol_lookup",
            description="Index workspace source files (Python, C++, Rust, JS/TS, Java) and look up matching symbol definitions.",
            input_schema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            },
            permission_tier="read_only",
            idempotent=True,
            timeout_ms=15000,
        ),
        handle_symbol_lookup,
    )
