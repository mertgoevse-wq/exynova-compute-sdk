"""ExyNova 16-provider engine, DPAPI credential store, and adapters."""

from __future__ import annotations

from .adapters import (
    ChatResponse,
    ModelInfo,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    ToolCall,
    create_adapter,
)
from .auth import (
    CredentialStore,
    PKCEAuthRequest,
    build_openrouter_auth_url,
    exchange_openrouter_code,
)
from .registry import PROVIDER_CATALOG, ProviderSpec, get_provider, list_providers

__all__ = [
    "ChatResponse",
    "CredentialStore",
    "ModelInfo",
    "PKCEAuthRequest",
    "PROVIDER_CATALOG",
    "ProviderAdapter",
    "ProviderError",
    "ProviderSpec",
    "StreamChunk",
    "ToolCall",
    "build_openrouter_auth_url",
    "create_adapter",
    "exchange_openrouter_code",
    "get_provider",
    "list_providers",
]
