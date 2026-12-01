"""Registry of verified local/stdio MCP server presets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from contracts.v1 import check_workspace_path_safe

DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_STDIO_EXECUTABLES: frozenset[str] = frozenset({"node", "python", "python3", "npx", "uvx"})


@dataclass(frozen=True)
class McpPreset:
    """Declarative definition for a stdio/local MCP server."""

    preset_id: str
    name: str
    description: str
    command: str
    args: tuple[str, ...]
    transport: str = "stdio"
    license: str = "MIT"
    enabled: bool = True
    verified: bool = False
    cwd_relative: str = "."
    notes: str = ""


MCP_PRESETS: dict[str, McpPreset] = {
    "exynova-native-mcp": McpPreset(
        preset_id="exynova-native-mcp",
        name="ExyNova Native MCP Bridge",
        description=(
            "Built-in Node v24 ESM stdio MCP server exposing exynova_list_providers, "
            "exynova_validate_path, and exynova_hardware_summary."
        ),
        command="node",
        args=("apps/node_bridge/exynova-mcp-server.mjs",),
        transport="stdio",
        license="Zero-GPL Native (0 external npm deps)",
        enabled=True,
        verified=True,
        cwd_relative=".",
        notes="Local workspace bridge; zero third-party packages.",
    ),
    "rea-agents": McpPreset(
        preset_id="rea-agents",
        name="REA Agents MCP (Optional)",
        description="Optional MIT-licensed rea-agents stdio MCP integration; disabled by default.",
        command="npx",
        args=("-y", "rea-agents"),
        transport="stdio",
        license="MIT",
        enabled=False,
        verified=False,
        cwd_relative=".",
        notes="Requires explicit opt-in (allow_disabled=True or enabling preset) and network npm cache.",
    ),
}


def list_presets(include_disabled: bool = True) -> list[McpPreset]:
    """Return registered MCP presets, optionally filtering out disabled entries."""
    presets = list(MCP_PRESETS.values())
    if not include_disabled:
        return [p for p in presets if p.enabled]
    return presets


def get_preset(preset_id: str) -> McpPreset:
    """Lookup an MCP preset by ID or raise KeyError."""
    if preset_id not in MCP_PRESETS:
        raise KeyError(f"Unknown MCP preset: {preset_id!r}")
    return MCP_PRESETS[preset_id]


def resolve_preset_command(
    preset_id: str,
    workspace_root: str | Path | None = None,
    allow_disabled: bool = False,
) -> tuple[list[str], Path]:
    """Resolve an MCP preset into an argv list and safe workspace working directory."""
    preset = get_preset(preset_id)
    if not preset.enabled and not allow_disabled:
        raise PermissionError(
            f"MCP preset {preset_id!r} is disabled by default; pass allow_disabled=True to enable."
        )
    root = Path(workspace_root) if workspace_root is not None else DEFAULT_WORKSPACE_ROOT
    safe_cwd, resolved_cwd = check_workspace_path_safe(root, preset.cwd_relative)
    if not safe_cwd:
        raise ValueError(f"Unsafe preset working directory: {resolved_cwd}")

    argv: list[str] = [preset.command]
    for arg in preset.args:
        if arg.endswith(".mjs") or "/" in arg or "\\" in arg:
            ok, resolved_arg = check_workspace_path_safe(root, arg)
            if not ok:
                raise ValueError(f"Unsafe preset argument path {arg!r}: {resolved_arg}")
            argv.append(resolved_arg)
        else:
            argv.append(arg)
    return argv, Path(resolved_cwd)
