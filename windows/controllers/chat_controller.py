"""Chat & routing controller: slash/backslash skill dispatch & single/fan-out provider calls."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from extensions.skills.loader import CommandRouter, load_skills
from harness.router import AdaptiveRouter
from harness.router.multi_provider import MultiProviderCoordinator, build_registry_endpoints
from providers.adapters.factory import create_adapter
from providers.auth.credential_store import CredentialStore


def route_studio_prompt(
    prompt: str,
    root_dir: Path,
    *,
    provider_id: str = "exynova-native",
    model: str | None = None,
    fanout: bool = False,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Dispatch a chat prompt via CommandRouter + single adapter or MultiProviderCoordinator."""
    reg = load_skills(root_dir)
    cmd_router = CommandRouter(reg)
    cmd_match = cmd_router.parse(prompt)
    cleaned_prompt = cmd_match.argument if cmd_match else prompt

    if fanout or (cmd_match and cmd_match.command in ("fanout",)):
        endpoints = build_registry_endpoints(root_dir, max_tokens=max_tokens)
        coordinator = MultiProviderCoordinator(AdaptiveRouter(), timeout_s=30.0, max_retries=1)
        return coordinator.dispatch(cleaned_prompt or prompt, endpoints).to_dict()

    cred = CredentialStore(root_dir / ".exynova" / "secrets.dpapi.json")
    adapter = create_adapter(provider_id, credential_store=cred)
    messages = [{"role": "user", "content": cleaned_prompt or prompt}]
    resp = adapter.chat(messages, model=model, stream=False, max_tokens=max_tokens)
    return {
        "ok": True,
        "provider_id": resp.provider_id,
        "model": resp.model,
        "text": resp.text,
        "latency_ms": resp.latency_ms,
        "command": cmd_match.command if cmd_match else None,
    }
