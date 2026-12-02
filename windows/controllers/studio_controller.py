"""Studio controller: skills inspection and bounded REA artifact analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from contracts.v1 import check_workspace_path_safe
from extensions.skills.loader import load_skills
from tools.rea_inspect import format_markdown_report, inspect_artifact


def _read_json_safe(path: Path) -> Any | None:
    from contracts.v1 import read_json_safe

    return read_json_safe(path)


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


def skills_state(root_dir: Path) -> dict[str, Any]:
    builtin_file = root_dir / "skills" / "builtin_skills.json"
    user_file = root_dir / "local_artifacts" / "user_skills.json"
    builtin_data = _read_json_safe(builtin_file) or {"schema_version": 1, "skills": []}
    user_data = _read_json_safe(user_file) or {
        "disabled_ids": [],
        "custom_skills": [],
    }
    disabled_ids = set(user_data.get("disabled_ids", []))
    skills: list[dict[str, Any]] = []
    for sk in builtin_data.get("skills", []):
        entry = dict(sk)
        entry["custom"] = False
        entry["enabled"] = entry.get("id") not in disabled_ids
        skills.append(entry)
    for sk in user_data.get("custom_skills", []):
        entry = dict(sk)
        entry["custom"] = True
        entry["enabled"] = bool(entry.get("enabled", True))
        skills.append(entry)
    # `extensions/skills/builtin/*/SKILL.md` is the canonical catalog for the
    # CLI; surface those skills in the desktop too instead of maintaining a
    # second, silently diverging definition in builtin_skills.json.
    if (root_dir / "extensions" / "skills" / "builtin").is_dir():
        known = {s.get("id") for s in skills}
        for discovered in load_skills(root_dir):
            if discovered.slug in known:
                continue
            known.add(discovered.slug)
            skills.append(
                {
                    "id": discovered.slug,
                    "name": discovered.name,
                    "category": "Skill.md",
                    "description": discovered.description,
                    "prompt_injection": discovered.body,
                    "triggers": list(discovered.triggers),
                    "source": discovered.source,
                    "custom": False,
                    "enabled": discovered.slug not in disabled_ids,
                }
            )
    return {
        "ok": True,
        "builtin_path": str(builtin_file),
        "user_path": str(user_file),
        "active_count": sum(1 for s in skills if s.get("enabled")),
        "skills": skills,
    }


def save_user_skills_action(payload: dict[str, Any], root_dir: Path) -> dict[str, Any]:
    user_file = root_dir / "local_artifacts" / "user_skills.json"
    user_file.parent.mkdir(parents=True, exist_ok=True)
    user_data = _read_json_safe(user_file) or {
        "disabled_ids": [],
        "custom_skills": [],
    }
    disabled_ids = set(user_data.get("disabled_ids", []))
    custom_skills: list[dict[str, Any]] = list(user_data.get("custom_skills", []))
    action = payload.get("action", "toggle")

    if action == "toggle":
        skill_id = str(payload.get("id", "")).strip()
        enabled = bool(payload.get("enabled", True))
        custom_hit = False
        for c in custom_skills:
            if c.get("id") == skill_id:
                c["enabled"] = enabled
                custom_hit = True
        if not custom_hit and skill_id:
            if enabled:
                disabled_ids.discard(skill_id)
            else:
                disabled_ids.add(skill_id)
    elif action == "install":
        raw_id = str(payload.get("id", "")).strip().lower().replace(" ", "-")
        if not raw_id:
            raw_id = f"custom-{int(datetime.datetime.now().timestamp())}"
        name = str(payload.get("name", "")).strip() or raw_id
        category = str(payload.get("category", "")).strip() or "Custom Skill"
        prompt = str(payload.get("prompt_injection", "")).strip() or f"Apply {name} guidance."
        summary = str(payload.get("summary", "")).strip() or prompt
        custom_skills = [c for c in custom_skills if c.get("id") != raw_id]
        custom_skills.append(
            {
                "id": raw_id,
                "name": name,
                "category": category,
                "version": "1.0.0",
                "enabled": True,
                "tags": ["custom"],
                "summary": summary,
                "prompt_injection": prompt,
                "checklist": [],
            }
        )
    elif action == "delete":
        skill_id = str(payload.get("id", "")).strip()
        custom_skills = [c for c in custom_skills if c.get("id") != skill_id]
    else:
        return {"ok": False, "error": f"Unknown skills action: {action}"}

    user_file.write_text(
        json.dumps(
            {"disabled_ids": sorted(disabled_ids), "custom_skills": custom_skills},
            indent=2,
        ),
        encoding="utf-8",
    )
    return skills_state(root_dir)
