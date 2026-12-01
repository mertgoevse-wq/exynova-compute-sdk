"""SSOT catalog of all 16 ExyNova inference providers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import sys
from typing import Any


@dataclass(frozen=True)
class ProviderSpec:
    """Immutable specification for an ExyNova inference provider."""

    provider_id: str
    display_name: str
    protocol: str
    transport: str
    base_url: str
    models_url: str
    auth_modes: tuple[str, ...]
    capabilities: tuple[str, ...]
    privacy_tier: str
    verification_status: str
    default_model: str | None = None
    env_var: str | None = None
    rpm_limit: int | None = None
    free_models_url: str | None = None
    notes: str = ""

    def to_contract_profile(self) -> dict[str, Any]:
        """Serialize into a dictionary matching contracts/v1/provider_profile.schema.json."""
        profile: dict[str, Any] = {
            "schema_version": "1.0.0",
            "provider_id": self.provider_id,
            "protocol": self.protocol,
            "base_url": self.base_url,
            "auth_modes": list(self.auth_modes),
            "capabilities": list(self.capabilities),
            "privacy_tier": self.privacy_tier,
            "verification_status": self.verification_status,
            "display_name": self.display_name,
            "transport": self.transport,
            "models_url": self.models_url,
        }
        if self.default_model is not None:
            profile["default_model"] = self.default_model
        if self.env_var is not None:
            profile["env_var"] = self.env_var
        if self.rpm_limit is not None:
            profile["rpm_limit"] = self.rpm_limit
        if self.free_models_url is not None:
            profile["free_models_url"] = self.free_models_url
        if self.notes:
            profile["notes"] = self.notes
        return profile

    def to_public_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary without any secret values."""
        return asdict(self)


_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        provider_id="omniroute",
        display_name="OmniRoute Local Gateway",
        protocol="openai_chat",
        transport="http",
        base_url="http://127.0.0.1:20128/v1",
        models_url="http://127.0.0.1:20128/v1/models",
        auth_modes=("none", "bearer_token"),
        capabilities=("streaming", "tools", "model_routing"),
        privacy_tier="private_vpc_selfhosted",
        verification_status="NOT_TESTED",
        default_model="auto/best-free",
        env_var="OMNIROUTE_API_KEY",
        notes="Local OmniRoute OpenAI-compatible gateway on 127.0.0.1:20128.",
    ),
    ProviderSpec(
        provider_id="antigravity-cli",
        display_name="Antigravity CLI (agy.exe)",
        protocol="custom_http",
        transport="antigravity_cli",
        base_url="",
        models_url="",
        auth_modes=("none",),
        capabilities=("streaming", "cli_subprocess", "tools"),
        privacy_tier="cloud_standard",
        verification_status="EXPERIMENTAL",
        default_model="gemini-4-neon-medium",
        notes="Invokes local agy.exe subprocess directly; never reads ~/.cc-providers or proxies OAuth cookies.",
    ),
    ProviderSpec(
        provider_id="openrouter",
        display_name="OpenRouter",
        protocol="openai_chat",
        transport="http",
        base_url="https://openrouter.ai/api/v1",
        models_url="https://openrouter.ai/api/v1/models",
        auth_modes=("bearer_token", "oauth_pkce"),
        capabilities=("streaming", "tools", "json_mode", "free_tier", "oauth_pkce_s256"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="OPENROUTER_API_KEY",
        notes="Supports Bearer API keys and OAuth PKCE S256; checks finish_reason=='error' in 200 SSE streams.",
    ),
    ProviderSpec(
        provider_id="kilo",
        display_name="Kilo AI Gateway",
        protocol="openai_chat",
        transport="http",
        base_url="https://ai-gateway.kilo.ai/api/v1",
        models_url="https://ai-gateway.kilo.ai/api/v1/models",
        free_models_url="https://ai-gateway.kilo.ai/api/v1/models?isFree=true",
        auth_modes=("bearer_token", "none"),
        capabilities=("streaming", "tools", "free_tier"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="KILO_API_KEY",
        notes="Supports /models and /models?isFree=true model discovery.",
    ),
    ProviderSpec(
        provider_id="groq",
        display_name="Groq",
        protocol="openai_chat",
        transport="http",
        base_url="https://api.groq.com/openai/v1",
        models_url="https://api.groq.com/openai/v1/models",
        auth_modes=("bearer_token",),
        capabilities=("streaming", "tools", "json_mode"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="GROQ_API_KEY",
    ),
    ProviderSpec(
        provider_id="nvidia-nim",
        display_name="NVIDIA NIM",
        protocol="openai_chat",
        transport="http",
        base_url="https://integrate.api.nvidia.com/v1",
        models_url="https://integrate.api.nvidia.com/v1/models",
        auth_modes=("bearer_token", "api_key"),
        capabilities=("streaming", "tools"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="NVIDIA_API_KEY",
        rpm_limit=40,
        notes="Developer free tier enforces ~40 RPM; client-side sliding window pacing supported.",
    ),
    ProviderSpec(
        provider_id="orcarouter",
        display_name="OrcaRouter",
        protocol="openai_chat",
        transport="http",
        base_url="https://api.orcarouter.ai/v1",
        models_url="https://api.orcarouter.ai/v1/models",
        auth_modes=("bearer_token",),
        capabilities=("streaming", "tools"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="ORCAROUTER_API_KEY",
    ),
    ProviderSpec(
        provider_id="bazaarlink",
        display_name="BazaarLink",
        protocol="openai_chat",
        transport="http",
        base_url="https://bazaarlink.ai/api/v1",
        models_url="https://bazaarlink.ai/api/v1/models",
        auth_modes=("bearer_token",),
        capabilities=("streaming", "tools"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="BAZAARLINK_API_KEY",
    ),
    ProviderSpec(
        provider_id="llm7",
        display_name="LLM7",
        protocol="openai_chat",
        transport="http",
        base_url="https://api.llm7.io/v1",
        models_url="https://api.llm7.io/v1/models",
        auth_modes=("none", "bearer_token"),
        capabilities=("streaming", "tools", "free_tier"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="LLM7_API_KEY",
    ),
    ProviderSpec(
        provider_id="bynara",
        display_name="Bynara Router",
        protocol="openai_chat",
        transport="http",
        base_url="https://router.bynara.id/v1",
        models_url="https://router.bynara.id/v1/models",
        auth_modes=("bearer_token",),
        capabilities=("streaming", "tools"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="BYNARA_API_KEY",
    ),
    ProviderSpec(
        provider_id="bluesminds",
        display_name="BluesMinds",
        protocol="openai_chat",
        transport="http",
        base_url="https://api.bluesminds.com/v1",
        models_url="https://api.bluesminds.com/v1/models",
        auth_modes=("bearer_token",),
        capabilities=("streaming", "tools"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="BLUESMINDS_API_KEY",
    ),
    ProviderSpec(
        provider_id="agentrouter",
        display_name="AgentRouter",
        protocol="openai_chat",
        transport="http",
        base_url="https://agentrouter.org/v1",
        models_url="https://agentrouter.org/v1/models",
        auth_modes=("bearer_token",),
        capabilities=("streaming",),
        privacy_tier="cloud_standard",
        verification_status="BLOCKED",
        env_var="AGENTROUTER_API_KEY",
        notes=(
            "No client header spoofing; reports HTTP 401 honestly if server rejects "
            "generic clients."
        ),
    ),
    ProviderSpec(
        provider_id="gemini-api",
        display_name="Google Gemini API",
        protocol="gemini_generate_content",
        transport="gemini_http",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        models_url="https://generativelanguage.googleapis.com/v1beta/models",
        auth_modes=("api_key",),
        capabilities=("streaming", "tools", "function_declarations"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="GEMINI_API_KEY",
        notes="Uses x-goog-api-key header, native functionDeclarations, and ?alt=sse streaming.",
    ),
    ProviderSpec(
        provider_id="huggingface",
        display_name="Hugging Face Inference Router",
        protocol="openai_chat",
        transport="http",
        base_url="https://router.huggingface.co/v1",
        models_url="https://router.huggingface.co/v1/models",
        auth_modes=("bearer_token",),
        capabilities=("streaming", "tools"),
        privacy_tier="cloud_standard",
        verification_status="NOT_TESTED",
        env_var="HF_TOKEN",
    ),
    ProviderSpec(
        provider_id="custom-http",
        display_name="Custom OpenAI-Compatible HTTP",
        protocol="openai_chat",
        transport="http",
        base_url="",
        models_url="",
        auth_modes=("none", "api_key", "bearer_token"),
        capabilities=("streaming", "tools", "configurable_url"),
        privacy_tier="private_vpc_selfhosted",
        verification_status="PARTIALLY_VERIFIED",
        env_var="CUSTOM_HTTP_API_KEY",
        notes="User-configured http(s) OpenAI-compatible endpoint.",
    ),
    ProviderSpec(
        provider_id="exynova-native",
        display_name="ExyNova Native Engine (exynova_cli)",
        protocol="exynova_native",
        transport="exynova_cli",
        base_url="",
        models_url="",
        auth_modes=("none",),
        capabilities=("offline", "local_models", "cpu", "vulkan_gpu"),
        privacy_tier="local_offline",
        verification_status="VERIFIED",
        default_model="stories15m_q4_0",
        notes="100% offline inference on .exyllm models via exynova_cli.exe.",
    ),
)

PROVIDER_CATALOG: dict[str, ProviderSpec] = {spec.provider_id: spec for spec in _SPECS}


def get_provider(provider_id: str) -> ProviderSpec:
    """Look up a registered provider by ID."""
    if provider_id not in PROVIDER_CATALOG:
        raise KeyError(f"Unknown provider_id: {provider_id!r}")
    return PROVIDER_CATALOG[provider_id]


def list_providers(
    protocol: str | None = None,
    include_blocked: bool = True,
) -> list[ProviderSpec]:
    """Return registered providers optionally filtered by protocol or blocked status."""
    results: list[ProviderSpec] = []
    for spec in _SPECS:
        if protocol and spec.protocol != protocol:
            continue
        if not include_blocked and spec.verification_status == "BLOCKED":
            continue
        results.append(spec)
    return results


def _main(argv: list[str]) -> int:
    if "--json" in argv:
        payload = [spec.to_contract_profile() for spec in _SPECS]
        print(json.dumps(payload, indent=2))
        return 0
    for spec in _SPECS:
        print(f"{spec.provider_id}\t{spec.protocol}\t{spec.verification_status}\t{spec.base_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
