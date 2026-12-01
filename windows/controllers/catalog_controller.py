"""Model catalog controller: discovers compiled .exyllm models and CivitAI download catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from providers.civitai_adapter import CivitAIAdapter


def list_exyllm_models(root_dir: Path) -> list[dict[str, Any]]:
    """List verified local .exyllm models under ``local_artifacts/models``."""
    out: list[dict[str, Any]] = []
    mdir = root_dir / "local_artifacts" / "models"
    if mdir.is_dir():
        for p in sorted(mdir.glob("*.exyllm")):
            out.append(
                {
                    "name": p.name,
                    "path": str(p.relative_to(root_dir)).replace("\\", "/"),
                    "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 1),
                }
            )
    return out


def load_civitai_summary(root_dir: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """Return SFW CivitAI catalog entries labeled honestly as ``download_and_inspect_only``."""
    cached = root_dir / "local_artifacts" / "civitai.json"
    if not cached.is_file():
        return []
    return [m.to_dict() for m in CivitAIAdapter.load_cached_catalog(cached, sfw_only=True)[:limit]]
