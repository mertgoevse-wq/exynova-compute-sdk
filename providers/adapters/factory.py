"""Factory resolving any registered provider_id into its concrete ProviderAdapter."""

from __future__ import annotations

from typing import Any

from providers.auth import CredentialStore
from providers.registry import get_provider

from .antigravity_cli_adapter import AntigravityCliAdapter
from .base import ProviderAdapter
from .exynova_native_adapter import ExynovaNativeAdapter
from .gemini_adapter import GeminiAdapter
from .openai_compat import OpenAICompatAdapter


def create_adapter(
    provider_id: str,
    credential_store: CredentialStore | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> ProviderAdapter:
    """Instantiate the appropriate adapter for provider_id."""
    spec = get_provider(provider_id)
    store = credential_store or CredentialStore()

    if spec.transport == "exynova_cli" or spec.protocol == "exynova_native":
        return ExynovaNativeAdapter(spec=spec, credential_store=store, **kwargs)

    if spec.transport == "antigravity_cli":
        return AntigravityCliAdapter(spec=spec, credential_store=store, **kwargs)

    if spec.transport == "gemini_http" or spec.protocol == "gemini_generate_content":
        return GeminiAdapter(
            spec=spec,
            credential_store=store,
            base_url=base_url,
            api_key=api_key,
            **kwargs,
        )

    return OpenAICompatAdapter(
        spec=spec,
        credential_store=store,
        base_url=base_url,
        api_key=api_key,
        **kwargs,
    )
