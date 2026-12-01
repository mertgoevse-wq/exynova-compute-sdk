"""Studio controller: skills inspection and bounded REA artifact analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from contracts.v1 import check_workspace_path_safe
from extensions.skills.loader import load_skills
from tools.rea_inspect import format_markdown_report, inspect_artifact


def load_skills_summary(root_dir: Path) -> list[dict[str, Any]]:
    """Return built-in and workspace skills discovered from ``SKILL.md`` bundles."""
    skills = load_skills(root_dir)
    return [
        {
            "slug": s.slug,
            "name": s.name,
            "description": s.description,
            "triggers": list(s.triggers),
            "source": s.source,
        }
        for s in skills
    ]


def inspect_local_artifact(raw_path: str, root_dir: Path, *, verify: bool = False) -> dict[str, Any]:
    """Run ExyNova REA inspection strictly inside workspace boundaries."""
    safe, resolved = check_workspace_path_safe(root_dir, raw_path)
    if not safe:
        raise PermissionError(str(resolved))
    report = inspect_artifact(resolved, verify=verify)
    return {"ok": True, "report": report, "markdown": format_markdown_report(report)}
