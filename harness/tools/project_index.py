"""Lightweight multi-language symbol & file indexer for ExyNova Code (Python, C++, Rust, JS/TS, Java)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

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
    ".exynova",
}

_SYMBOL_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    ".py": (re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"),),
    ".rs": (re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+([A-Za-z_][A-Za-z0-9_]*)"),),
    ".js": (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)"),),
    ".mjs": (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)"),),
    ".ts": (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_$][A-Za-z0-9_$]*)"),),
    ".java": (re.compile(r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:class|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)"),),
    ".cpp": (re.compile(r"^\s*(?:class|struct|namespace|enum)\s+([A-Za-z_][A-Za-z0-9_]*)"),),
    ".h": (re.compile(r"^\s*(?:class|struct|namespace|enum)\s+([A-Za-z_][A-Za-z0-9_]*)"),),
    ".comp": (re.compile(r"^\s*void\s+(main)\s*\("),),
}


def build_project_index(workspace_root: str | Path, max_files: int = 1000) -> dict[str, Any]:
    root = Path(workspace_root).resolve()
    files_meta: list[dict[str, Any]] = []
    symbols: list[dict[str, Any]] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fn in sorted(filenames):
            if len(files_meta) >= max_files:
                break
            fp = Path(dirpath) / fn
            ext = fp.suffix.lower()
            if ext not in _SYMBOL_PATTERNS and ext not in (".md", ".json", ".cmake", ".toml"):
                continue
            try:
                size = fp.stat().st_size
            except OSError:
                continue
            if size > 512_000:
                continue
            rel = str(fp.relative_to(root)).replace("\\", "/")
            files_meta.append({"path": rel, "ext": ext, "bytes": size})
            pats = _SYMBOL_PATTERNS.get(ext, ())
            if pats:
                try:
                    lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue
                for lineno, line in enumerate(lines, start=1):
                    for pat in pats:
                        m = pat.match(line)
                        if m:
                            symbols.append({"symbol": m.group(1), "file": rel, "line": lineno})
                            break

    index = {
        "schema_version": "1.0.0",
        "workspace_root": str(root),
        "file_count": len(files_meta),
        "symbol_count": len(symbols),
        "files": files_meta,
        "symbols": symbols,
    }
    return index


def save_project_index(workspace_root: str | Path) -> Path:
    root = Path(workspace_root).resolve()
    idx = build_project_index(root)
    out = root / ".exynova" / "sessions" / "project_index.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def lookup_symbol(index: dict[str, Any], query: str, limit: int = 25) -> list[dict[str, Any]]:
    q = query.strip().lower()
    if not q:
        return []
    exact = [s for s in index.get("symbols", []) if s["symbol"].lower() == q]
    partial = [s for s in index.get("symbols", []) if q in s["symbol"].lower() and s not in exact]
    return (exact + partial)[:limit]
