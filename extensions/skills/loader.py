"""SKILL.md YAML frontmatter parser, workspace/builtin loader, and CommandRouter."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from contracts.v1 import redact_secrets

BUILTIN_SKILLS_DIR = Path(__file__).resolve().parent / "builtin"
DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

_COMMAND_RE = re.compile(r"^\s*([/\\])([A-Za-z][A-Za-z0-9_-]*)(?:\s+(.*))?$", re.DOTALL)


class SkillParseError(ValueError):
    """Raised when a SKILL.md file lacks valid YAML frontmatter or required fields."""


@dataclass(frozen=True)
class Skill:
    """Parsed SKILL.md definition."""

    slug: str
    name: str
    description: str
    triggers: tuple[str, ...]
    body: str
    path: Path
    source: str = "builtin"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CommandSpec:
    """Registered slash/backslash command metadata."""

    name: str
    description: str
    action: str
    skill_slugs: tuple[str, ...] = ()


@dataclass(frozen=True)
class CommandInvocation:
    """Parsed user slash or backslash command invocation."""

    command: str
    prefix: str
    raw_command: str
    args: str
    argv: tuple[str, ...]
    spec: CommandSpec


@dataclass(frozen=True)
class RouteResult:
    """Result of routing a user message through CommandRouter and skill matching."""

    matched_command: bool
    invocation: CommandInvocation | None
    command: str | None
    prefix: str | None
    args: str
    action: str | None
    active_skills: tuple[Skill, ...]
    injected_prompt: str
    summary: str = ""


BUILTIN_COMMANDS: dict[str, CommandSpec] = {
    "compile": CommandSpec(
        name="compile",
        description="Compile HuggingFace/GGUF/TFLite models to .exyllm v4 or .nnc",
        action="compile_model",
        skill_slugs=("model-compiler",),
    ),
    "bench": CommandSpec(
        name="bench",
        description="Run host or Android hardware benchmarks and capture verified telemetry",
        action="run_benchmark",
        skill_slugs=("android-hardware-lab",),
    ),
    "npu": CommandSpec(
        name="npu",
        description="Inspect or run Samsung Exynos 1580 ENN 2.3.30 NPU graphs",
        action="npu_pipeline",
        skill_slugs=("android-hardware-lab", "model-compiler"),
    ),
    "vibe": CommandSpec(
        name="vibe",
        description="Interactive rapid prototyping, implementation, and code refactoring",
        action="vibe_coding",
        skill_slugs=("vibe-coder",),
    ),
    "pdf": CommandSpec(
        name="pdf",
        description="Generate structured technical or benchmark PDF/Markdown reports",
        action="generate_pdf_report",
        skill_slugs=("pdf-report-writer",),
    ),
    "music": CommandSpec(
        name="music",
        description="Audio synthesis, MIDI arrangement, and studio workflow automation",
        action="music_studio",
        skill_slugs=("music-producer",),
    ),
    "rea": CommandSpec(
        name="rea",
        description="Interact with optional rea-agents MCP workflow (disabled by default)",
        action="rea_agents",
        skill_slugs=(),
    ),
    "fanout": CommandSpec(
        name="fanout",
        description="Dispatch bounded parallel subagent/worktree tasks",
        action="parallel_fanout",
        skill_slugs=("vibe-coder",),
    ),
    "doctor": CommandSpec(
        name="doctor",
        description="Run environment, provider, toolchain, and hardware diagnostics",
        action="system_doctor",
        skill_slugs=("android-hardware-lab",),
    ),
    "skills": CommandSpec(
        name="skills",
        description="List loaded built-in and workspace skills and their triggers",
        action="list_skills",
        skill_slugs=(),
    ),
}


def _strip_inline_comment(raw: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or raw[idx - 1].isspace():
                return raw[:idx].rstrip()
    return raw


def _parse_scalar(raw: str) -> Any:
    text = _strip_inline_comment(raw).strip()
    if not text:
        return ""
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        inner = text[1:-1]
        inner = (
            inner.replace('\\"', '"')
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\")
        )
        return inner
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    if text.startswith("[") and text.endswith("]"):
        return _parse_inline_list(text[1:-1])
    lower = text.lower()
    if lower in ("null", "~"):
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def _parse_inline_list(inner: str) -> list[Any]:
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == "," and not in_single and not in_double:
            part = "".join(buf).strip()
            if part:
                items.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return [_parse_scalar(item) for item in items]


def _parse_yaml_mapping(lines: list[str]) -> dict[str, Any]:
    """Parse a deterministic YAML frontmatter subset using Python stdlib only."""
    result: dict[str, Any] = {}
    i = 0
    total = len(lines)
    while i < total:
        raw_line = lines[i]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if raw_line.startswith((" ", "\t")):
            raise SkillParseError(f"Unexpected indentation in frontmatter: {raw_line!r}")
        if ":" not in raw_line:
            raise SkillParseError(f"Expected 'key: value' in frontmatter: {raw_line!r}")

        key, rest = raw_line.split(":", 1)
        key = key.strip()
        if not key:
            raise SkillParseError(f"Empty key in frontmatter: {raw_line!r}")
        rest_stripped = rest.strip()

        if rest_stripped in ("|", ">"):
            fold = rest_stripped == ">"
            i += 1
            block_lines: list[str] = []
            base_indent: int | None = None
            while i < total:
                nxt = lines[i]
                if not nxt.strip():
                    block_lines.append("")
                    i += 1
                    continue
                indent = len(nxt) - len(nxt.lstrip(" "))
                if indent == 0:
                    break
                if base_indent is None:
                    base_indent = indent
                block_lines.append(nxt[base_indent:] if len(nxt) >= base_indent else nxt.lstrip())
                i += 1
            joined = " ".join(line.strip() for line in block_lines) if fold else "\n".join(block_lines)
            result[key] = joined.strip()
            continue

        if rest_stripped == "" or rest_stripped.startswith("#"):
            i += 1
            sub_lines: list[str] = []
            while i < total:
                nxt = lines[i]
                if not nxt.strip():
                    i += 1
                    continue
                if not nxt.startswith((" ", "\t")):
                    break
                sub_lines.append(nxt)
                i += 1

            non_empty = [ln for ln in sub_lines if ln.strip() and not ln.strip().startswith("#")]
            if not non_empty:
                result[key] = []
            elif all(ln.lstrip().startswith("- ") or ln.strip() == "-" for ln in non_empty):
                items: list[Any] = []
                for ln in non_empty:
                    item_raw = ln.lstrip()[1:].strip()
                    items.append(_parse_scalar(item_raw))
                result[key] = items
            else:
                nested: dict[str, Any] = {}
                for ln in non_empty:
                    clean_ln = ln.strip()
                    if ":" not in clean_ln:
                        raise SkillParseError(f"Invalid nested mapping entry: {ln!r}")
                    sub_k, sub_v = clean_ln.split(":", 1)
                    nested[sub_k.strip()] = _parse_scalar(sub_v)
                result[key] = nested
            continue

        result[key] = _parse_scalar(rest)
        i += 1
    return result


def parse_skill_markdown(
    text: str,
    path: Path | None = None,
    source: str = "builtin",
    slug: str | None = None,
) -> Skill:
    """Parse SKILL.md YAML frontmatter (name, description, triggers) and markdown body."""
    if not isinstance(text, str) or not text.strip():
        raise SkillParseError("SKILL.md content is empty")

    clean_text = text.lstrip("\ufeff")
    lines = clean_text.splitlines()
    start_idx = 0
    while start_idx < len(lines) and not lines[start_idx].strip():
        start_idx += 1

    if start_idx >= len(lines) or lines[start_idx].strip() != "---":
        raise SkillParseError("SKILL.md must begin with YAML frontmatter delimited by '---'")

    end_idx = None
    for idx in range(start_idx + 1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise SkillParseError("SKILL.md YAML frontmatter closing '---' not found")

    frontmatter = _parse_yaml_mapping(lines[start_idx + 1 : end_idx])
    name = frontmatter.get("name")
    description = frontmatter.get("description")
    if not isinstance(name, str) or not name.strip():
        raise SkillParseError("SKILL.md frontmatter missing required non-empty 'name'")
    if not isinstance(description, str) or not description.strip():
        raise SkillParseError("SKILL.md frontmatter missing required non-empty 'description'")

    raw_triggers = frontmatter.get("triggers", [])
    if raw_triggers is None:
        triggers_list: list[str] = []
    elif isinstance(raw_triggers, str):
        triggers_list = [part.strip() for part in raw_triggers.split(",") if part.strip()]
    elif isinstance(raw_triggers, list):
        triggers_list = [str(item).strip() for item in raw_triggers if str(item).strip()]
    else:
        raise SkillParseError("SKILL.md frontmatter 'triggers' must be a list or string")

    body = "\n".join(lines[end_idx + 1 :]).strip()
    resolved_path = path if path is not None else Path(f"{slug or name.strip()}/SKILL.md")
    resolved_slug = slug or (resolved_path.parent.name if resolved_path.parent.name else name.strip().lower())

    extra_meta = {
        k: v
        for k, v in frontmatter.items()
        if k not in ("name", "description", "triggers")
    }

    return Skill(
        slug=resolved_slug,
        name=name.strip(),
        description=description.strip(),
        triggers=tuple(triggers_list),
        body=body,
        path=resolved_path,
        source=source,
        metadata=extra_meta,
    )


def _scan_skill_dir(root: Path, source: str) -> list[Skill]:
    if not root.exists() or not root.is_dir():
        return []
    loaded: list[Skill] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        skill_file = child / "SKILL.md"
        if not skill_file.is_file():
            continue
        content = skill_file.read_text(encoding="utf-8")
        loaded.append(
            parse_skill_markdown(
                content,
                path=skill_file,
                source=source,
                slug=child.name,
            )
        )
    return loaded


def load_skills(
    workspace_root: str | Path | None = None,
    builtin_root: str | Path | None = None,
) -> list[Skill]:
    """Load SKILL.md bundles from built-in and workspace `.exynova/skills` directories."""
    b_root = Path(builtin_root) if builtin_root is not None else BUILTIN_SKILLS_DIR
    w_root = Path(workspace_root) if workspace_root is not None else DEFAULT_WORKSPACE_ROOT
    workspace_skills_dir = w_root / ".exynova" / "skills"

    by_slug: dict[str, Skill] = {}
    for skill in _scan_skill_dir(b_root, source="builtin"):
        by_slug[skill.slug] = skill
    for skill in _scan_skill_dir(workspace_skills_dir, source="workspace"):
        by_slug[skill.slug] = skill
    return list(by_slug.values())


def build_skill_injection(
    skills: Sequence[Skill],
    max_skills: int = 3,
    max_chars: int = 8000,
    max_chars_per_skill: int = 3000,
) -> str:
    """Format active skills into a bounded, secret-redacted prompt injection block."""
    if not skills or max_skills <= 0 or max_chars <= 0 or max_chars_per_skill <= 0:
        return ""

    selected = list(skills)[:max_skills]
    sections: list[str] = ["<active_skills>"]
    used_chars = len("<active_skills>\n</active_skills>")

    for skill in selected:
        safe_name = redact_secrets(skill.name)
        safe_desc = redact_secrets(skill.description)
        safe_body = redact_secrets(skill.body)
        if len(safe_body) > max_chars_per_skill:
            safe_body = safe_body[: max(0, max_chars_per_skill - 15)].rstrip() + "\n[...truncated]"

        block = (
            f"## Skill: {safe_name} ({skill.slug}, source={skill.source})\n"
            f"Description: {safe_desc}\n"
            f"{safe_body}"
        ).strip()

        needed = len(block) + 2
        if used_chars + needed > max_chars:
            remaining = max_chars - used_chars - 2
            if remaining <= 40:
                break
            block = block[: remaining - 15].rstrip() + "\n[...truncated]"
            sections.append(block)
            used_chars += len(block) + 2
            break

        sections.append(block)
        used_chars += needed

    if len(sections) == 1:
        return ""
    sections.append("</active_skills>")
    rendered = "\n\n".join(sections)
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars]
    return rendered


class SkillRegistry:
    """In-memory index of loaded built-in and workspace skills."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        builtin_root: str | Path | None = None,
        skills: Sequence[Skill] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root) if workspace_root is not None else DEFAULT_WORKSPACE_ROOT
        self.builtin_root = Path(builtin_root) if builtin_root is not None else BUILTIN_SKILLS_DIR
        self._skills: dict[str, Skill] = {}
        if skills is not None:
            for skill in skills:
                self._skills[skill.slug] = skill
        else:
            self.reload()

    def reload(self) -> list[Skill]:
        loaded = load_skills(workspace_root=self.workspace_root, builtin_root=self.builtin_root)
        self._skills = {skill.slug: skill for skill in loaded}
        return loaded

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def get(self, slug: str) -> Skill | None:
        return self._skills.get(slug)


class CommandRouter:
    """Route /slash and \\backslash commands and inject matching active skill prompts."""

    def __init__(
        self,
        skills: Sequence[Skill] | None = None,
        workspace_root: str | Path | None = None,
        builtin_root: str | Path | None = None,
        commands: dict[str, CommandSpec] | None = None,
    ) -> None:
        if skills is not None:
            self.registry = SkillRegistry(skills=skills)
        else:
            self.registry = SkillRegistry(workspace_root=workspace_root, builtin_root=builtin_root)
        self.commands: dict[str, CommandSpec] = dict(BUILTIN_COMMANDS)
        if commands:
            self.commands.update(commands)

    def register_command(self, spec: CommandSpec) -> None:
        """Register or override a slash/backslash command specification."""
        self.commands[spec.name.lower()] = spec

    def parse(self, text: str) -> CommandInvocation | None:
        """Parse a leading /command or \\command invocation if it matches a known command."""
        if not isinstance(text, str):
            return None
        match = _COMMAND_RE.match(text)
        if not match:
            return None

        prefix, raw_name, raw_args = match.group(1), match.group(2), (match.group(3) or "").strip()
        cmd_key = raw_name.lower()
        spec = self.commands.get(cmd_key)
        if spec is None:
            return None

        if raw_args:
            try:
                argv = tuple(shlex.split(raw_args, posix=True))
            except ValueError:
                argv = tuple(raw_args.split())
        else:
            argv = ()

        return CommandInvocation(
            command=cmd_key,
            prefix=prefix,
            raw_command=f"{prefix}{raw_name}",
            args=raw_args,
            argv=argv,
            spec=spec,
        )

    def match_skills(
        self,
        text: str,
        max_skills: int = 3,
        invocation: CommandInvocation | None = None,
    ) -> list[Skill]:
        """Select relevant skills for a command invocation or natural-language prompt."""
        if max_skills <= 0:
            return []

        inv = invocation if invocation is not None else self.parse(text)
        all_skills = self.registry.all()
        scored: list[tuple[int, int, Skill]] = []
        lowered = (text or "").lower()

        for idx, skill in enumerate(all_skills):
            score = 0
            if inv is not None:
                if skill.slug in inv.spec.skill_slugs:
                    score += 100
                cmd_slash = f"/{inv.command}"
                cmd_backslash = f"\\{inv.command}"
                for trig in skill.triggers:
                    t_low = trig.lower()
                    if t_low in (cmd_slash, cmd_backslash):
                        score += 80

            for trig in skill.triggers:
                t_low = trig.lower().strip()
                if not t_low:
                    continue
                if t_low.startswith(("/", "\\")):
                    if re.search(rf"(?:^|\s){re.escape(t_low)}(?:\s|$)", lowered):
                        score += 60
                elif t_low in lowered:
                    score += 20

            if score > 0:
                scored.append((score, -idx, skill))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:max_skills]]

    def format_skills_summary(self) -> str:
        """Render a concise summary of all loaded skills."""
        skills = self.registry.all()
        if not skills:
            return "No skills loaded."
        lines = [f"Loaded skills ({len(skills)}):"]
        for skill in skills:
            triggers = ", ".join(skill.triggers) if skill.triggers else "(none)"
            lines.append(f"- {skill.slug} [{skill.source}]: {skill.description} (triggers: {triggers})")
        return "\n".join(lines)

    def route(
        self,
        text: str,
        max_skills: int = 3,
        max_chars: int = 8000,
        max_chars_per_skill: int = 3000,
    ) -> RouteResult:
        """Route a user prompt or /slash|\\backslash command and build bounded skill injection."""
        inv = self.parse(text)
        active = tuple(self.match_skills(text, max_skills=max_skills, invocation=inv))
        injected = build_skill_injection(
            active,
            max_skills=max_skills,
            max_chars=max_chars,
            max_chars_per_skill=max_chars_per_skill,
        )
        summary = self.format_skills_summary() if inv and inv.command == "skills" else ""

        return RouteResult(
            matched_command=inv is not None,
            invocation=inv,
            command=inv.command if inv else None,
            prefix=inv.prefix if inv else None,
            args=inv.args if inv else (text or "").strip(),
            action=inv.spec.action if inv else None,
            active_skills=active,
            injected_prompt=injected,
            summary=summary,
        )
