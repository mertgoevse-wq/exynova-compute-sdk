"""Rule-based and score-driven adaptive model router with hardware & privacy profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HardwareProfile:
    name: str = "balanced"  # speed | quality | battery | balanced
    max_local_temp_c: float = 42.0


@dataclass
class RoutingConstraints:
    cost_profile: str = "free"  # offline | free | existing_accounts | fixed_budget | flexible
    privacy_mode: str = "standard"  # offline_only | zero_retention | standard
    hardware_profile: str = "balanced"  # speed | quality | battery | balanced
    require_tools: bool = False


@dataclass
class ModelScoreEntry:
    provider_id: str
    model_id: str
    privacy_tier: str
    is_free: bool
    supports_tools: bool
    base_quality: float = 70.0
    latency_score: float = 70.0
    reliability_score: float = 80.0
    recent_successes: int = 0
    recent_failures: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def dynamic_score(self, complexity: str, hardware_profile: str) -> float:
        q_weight = 0.6 if complexity == "high" or hardware_profile == "quality" else 0.35
        l_weight = 0.55 if hardware_profile in ("speed", "battery") else 0.3
        r_weight = 1.0 - q_weight - l_weight
        rel = max(5.0, min(100.0, self.reliability_score + self.recent_successes * 2.0 - self.recent_failures * 12.0))
        return round(self.base_quality * q_weight + self.latency_score * l_weight + rel * r_weight, 2)


class AdaptiveRouter:
    """Rule-based router respecting privacy, offline, budget, hardware profile & dynamic scores."""

    def __init__(self, candidates: list[ModelScoreEntry] | None = None, constraints: RoutingConstraints | None = None) -> None:
        self.candidates = candidates or [
            ModelScoreEntry("omniroute", "auto/best-free", "cloud_standard", True, True, base_quality=82.0, latency_score=85.0),
            ModelScoreEntry("antigravity-cli", "gemini-4-neon-medium", "cloud_standard", True, True, base_quality=92.0, latency_score=78.0),
            ModelScoreEntry("nvidia-nim", "qwen/qwen3-coder-480b-a35b-instruct", "cloud_standard", True, True, base_quality=88.0, latency_score=80.0),
            ModelScoreEntry("openrouter", "openrouter/auto", "cloud_standard", True, True, base_quality=84.0, latency_score=82.0),
            ModelScoreEntry("exynova-native", "qwen25_05b_q4_0.exyllm", "local_offline", True, False, base_quality=45.0, latency_score=65.0),
        ]
        self.constraints = constraints or RoutingConstraints()

    def record_outcome(self, provider_id: str, model_id: str, success: bool) -> None:
        for entry in self.candidates:
            if entry.provider_id == provider_id and entry.model_id == model_id:
                if success:
                    entry.recent_successes += 1
                else:
                    entry.recent_failures += 1

    def rank_models(self, complexity: str = "medium") -> list[dict[str, Any]]:
        """Return every eligible model, best first, for multi-provider fan-out."""
        eligible: list[tuple[float, ModelScoreEntry]] = []
        for entry in self.candidates:
            if self.constraints.cost_profile == "offline" or self.constraints.privacy_mode == "offline_only":
                if entry.privacy_tier != "local_offline":
                    continue
            if self.constraints.privacy_mode == "zero_retention":
                if entry.privacy_tier not in ("local_offline", "private_vpc_selfhosted", "cloud_zero_retention"):
                    continue
            if self.constraints.cost_profile == "free" and not entry.is_free:
                continue
            if self.constraints.require_tools and not entry.supports_tools:
                continue
            score = entry.dynamic_score(complexity, self.constraints.hardware_profile)
            eligible.append((score, entry))
        eligible.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "provider_id": entry.provider_id,
                "model_id": entry.model_id,
                "score": score,
                "privacy_tier": entry.privacy_tier,
                "fallback": False,
            }
            for score, entry in eligible
        ]

    def select_model(self, complexity: str = "medium") -> dict[str, Any]:
        ranked = self.rank_models(complexity)
        if not ranked:
            fallback = self.candidates[-1]
            return {
                "provider_id": fallback.provider_id,
                "model_id": fallback.model_id,
                "score": 0.0,
                "fallback": True,
            }
        return ranked[0]
