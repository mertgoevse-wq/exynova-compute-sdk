"""Parallel multi-provider fan-out with an explicit routing decision per subtask.

The single-model router in :mod:`harness.router.router` answers "which model
should handle this request?".  This module adds the missing execution layer:
split a request into independent parts, pick an eligible provider for each part
(local small model or cloud model), run them concurrently, and join the results.

Nothing here invents provider responses.  A provider is an injected callable, so
the same coordinator works with the native ``.exyllm`` engine, an OpenAI/NIM/
OpenRouter adapter, or a test double.  The coordinator never silently reroutes a
failed part to another provider: failures are returned explicitly per subtask.
"""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .router import AdaptiveRouter, ModelScoreEntry, RoutingConstraints

_NON_RETRYABLE_ERROR_KINDS = frozenset(
    {"auth_unauthorized", "forbidden", "payment_required", "invalid_request", "blocked"}
)
_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class Subtask:
    id: str
    prompt: str
    complexity: str = "medium"
    requires_tools: bool = False


@dataclass
class ProviderEndpoint:
    """A callable provider/model pair available to the coordinator."""

    provider_id: str
    model_id: str
    complete: Callable[[str], str]
    supports_tools: bool = False
    local: bool = False
    cost_tier: str = "standard"
    stream_complete: Callable[[str, float, Callable[[str], None] | None], tuple[str, dict[str, Any]]] | None = None

    @classmethod
    def from_adapter(
        cls,
        adapter: Any,
        *,
        model_id: str | None = None,
        max_tokens: int = 256,
        stream: bool = True,
    ) -> "ProviderEndpoint":
        """Wrap a real :class:`providers.adapters.base.ProviderAdapter`."""
        spec = adapter.spec
        resolved_model = model_id or spec.default_model or ""
        local = spec.privacy_tier in ("local_offline", "private_vpc_selfhosted")
        cost_tier = "local" if spec.privacy_tier == "local_offline" else (
            "free_tier" if "free_tier" in spec.capabilities else "standard"
        )

        def _invoke(
            prompt: str,
            timeout_s: float = 30.0,
            on_chunk: Callable[[str], None] | None = None,
        ) -> tuple[str, dict[str, Any]]:
            messages = [{"role": "user", "content": prompt}]
            if not resolved_model and hasattr(adapter, "fetch_models"):
                models = adapter.fetch_models(timeout=min(timeout_s, 10.0))
                chosen_model = models[0].id if models else ""
            else:
                chosen_model = resolved_model

            if stream and "streaming" in spec.capabilities:
                deadline = time.perf_counter() + float(timeout_s)
                res = adapter.chat(
                    messages,
                    model=chosen_model or None,
                    stream=True,
                    max_tokens=max_tokens,
                    timeout=timeout_s,
                )
                if hasattr(res, "__iter__") and not hasattr(res, "text"):
                    chunks: list[str] = []
                    usage: dict[str, Any] = {}
                    for chunk in res:
                        if time.perf_counter() > deadline:
                            raise TimeoutError(f"stream exceeded {timeout_s:.2f}s deadline")
                        delta = getattr(chunk, "delta_text", "") or ""
                        if delta:
                            chunks.append(delta)
                            if on_chunk is not None:
                                on_chunk(delta)
                        if getattr(chunk, "usage", None):
                            usage = dict(chunk.usage)
                    return "".join(chunks), usage
                return getattr(res, "text", ""), dict(getattr(res, "usage", {}) or {})

            resp = adapter.chat(
                messages,
                model=chosen_model or None,
                stream=False,
                max_tokens=max_tokens,
                timeout=timeout_s,
            )
            text = getattr(resp, "text", "")
            if text and on_chunk is not None:
                on_chunk(text)
            return text, dict(getattr(resp, "usage", {}) or {})

        return cls(
            provider_id=spec.provider_id,
            model_id=resolved_model or f"{spec.provider_id}/auto",
            complete=lambda prompt: _invoke(prompt)[0],
            supports_tools="tools" in spec.capabilities,
            local=local,
            cost_tier=cost_tier,
            stream_complete=_invoke,
        )

    @classmethod
    def from_openai_url(
        cls,
        provider_id: str,
        base_url: str,
        model_id: str,
        *,
        api_key: str | None = None,
        local: bool = False,
        stream: bool = False,
        supports_tools: bool = True,
        max_tokens: int = 256,
    ) -> "ProviderEndpoint":
        """Build a real HTTP OpenAI-compatible endpoint targeting ``base_url``."""
        from providers.adapters.openai_compat import OpenAICompatAdapter
        from providers.registry.catalog import ProviderSpec

        caps = ["tools"] if supports_tools else []
        if stream:
            caps.append("streaming")
        spec = ProviderSpec(
            provider_id=provider_id,
            display_name=provider_id,
            protocol="openai_chat",
            transport="http",
            base_url=base_url.rstrip("/"),
            models_url=f"{base_url.rstrip('/')}/models",
            auth_modes=("none",) if not api_key else ("bearer_token",),
            capabilities=tuple(caps),
            privacy_tier="local_offline" if local else "cloud_standard",
            verification_status="EXPERIMENTAL",
            default_model=model_id,
        )
        adapter = OpenAICompatAdapter(spec, base_url=base_url, api_key=api_key)
        return cls.from_adapter(adapter, model_id=model_id, max_tokens=max_tokens, stream=stream)


@dataclass
class SubtaskResult:
    subtask: Subtask
    provider_id: str
    model_id: str
    output: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    attempts: int = 1
    timed_out: bool = False
    cancelled: bool = False
    error_kind: str | None = None
    cost_tier: str = "standard"
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None and not self.timed_out and not self.cancelled

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtask_id": self.subtask.id,
            "complexity": self.subtask.complexity,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "error_kind": self.error_kind,
            "latency_ms": round(self.latency_ms, 2),
            "attempts": self.attempts,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "cost_tier": self.cost_tier,
            "usage": self.usage,
        }


@dataclass
class FanOutResult:
    results: list[SubtaskResult]
    elapsed_ms: float
    strategy: str = "parallel_provider_fanout"

    @property
    def ok(self) -> bool:
        return all(result.ok for result in self.results)

    @property
    def outputs(self) -> dict[str, str]:
        return {result.subtask.id: result.output for result in self.results}

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "strategy": self.strategy,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "results": [r.to_dict() for r in self.results],
        }

    def merged_text(self) -> str:
        parts: list[str] = []
        for result in self.results:
            if not result.ok:
                parts.append(f"[{result.subtask.id}: {result.error}]")
                continue
            if len(self.results) > 1:
                parts.append(f"## {result.subtask.id}\n{result.output}")
            else:
                parts.append(result.output)
        return "\n\n".join(parts)


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_HIGH_SIGNALS = (
    "architect",
    "refactor",
    "compiler",
    "security",
    "beweis",
    "proof",
    "multi-step",
    "debug",
    "root cause",
)
_CODE_SIGNALS = ("```", "def ", "class ", "traceback", "error:", "stack trace")


def split_request(prompt: str, *, max_parts: int = 4) -> list[Subtask]:
    """Split explicit bullet/numbered items, otherwise keep the request whole.

    The splitter is intentionally conservative: it only fans out when the user
    supplied independent list items.  Splitting free prose would change the
    semantics of the request and can produce contradictory answers.
    """
    lines = prompt.splitlines()
    items: list[str] = []
    current: list[str] = []
    for line in lines:
        match = _BULLET.match(line)
        if match:
            if current:
                items.append("\n".join(current).strip())
            current = [match.group(1).strip()]
        elif current:
            current.append(line)
    if current:
        items.append("\n".join(current).strip())
    items = [item for item in items if item]
    if len(items) < 2:
        return [Subtask("task-1", prompt, _complexity(prompt))]
    tasks: list[Subtask] = []
    for index, item in enumerate(items[:max_parts], start=1):
        tasks.append(Subtask(f"task-{index}", item, _complexity(item)))
    if len(items) > max_parts:
        tasks[-1] = Subtask(
            tasks[-1].id,
            tasks[-1].prompt + "\n\n" + "\n".join(items[max_parts:]),
            tasks[-1].complexity,
        )
    return tasks


def _complexity(text: str) -> str:
    lower = text.lower()
    if len(text) > 500 or any(signal in lower for signal in _HIGH_SIGNALS):
        return "high"
    if any(signal in lower for signal in _CODE_SIGNALS):
        return "medium"
    return "low"


class MultiProviderCoordinator:
    """Route each subtask to the best eligible provider and run them in parallel."""

    def __init__(
        self,
        router: AdaptiveRouter,
        *,
        max_workers: int = 4,
        complexity_router: Callable[[str], str] | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 1,
        retry_backoff_s: float = 0.2,
    ) -> None:
        self.router = router
        self.max_workers = max_workers
        self.complexity_router = complexity_router or _complexity
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))

    def dispatch(
        self,
        prompt: str,
        providers: list[ProviderEndpoint],
        *,
        subtasks: list[Subtask] | None = None,
        timeout_s: float | None = None,
        max_retries: int | None = None,
        cancel_event: threading.Event | None = None,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> FanOutResult:
        started = time.perf_counter()
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        eff_retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        tasks = subtasks or split_request(prompt)
        tasks = [
            Subtask(t.id, t.prompt, self.complexity_router(t.prompt), t.requires_tools)
            for t in tasks
        ]
        if not providers:
            return FanOutResult(
                [
                    SubtaskResult(task, "", "", error="no provider endpoint configured", error_kind="not_configured")
                    for task in tasks
                ],
                (time.perf_counter() - started) * 1000.0,
            )

        assignments = self._assign(tasks, providers)
        results: list[SubtaskResult] = []
        pool = ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks)))
        try:
            futures = [
                pool.submit(self._call, task, endpoint, eff_timeout, eff_retries, self.retry_backoff_s, cancel_event, on_chunk)
                if endpoint is not None
                else None
                for task, endpoint in assignments
            ]
            for (task, endpoint), future in zip(assignments, futures):
                if future is None or endpoint is None:
                    results.append(
                        SubtaskResult(task, "", "", error="no eligible provider endpoint", error_kind="no_eligible_provider")
                    )
                    continue
                try:
                    # Wait slightly past inner timeout + retries so slow providers return cleanly without wedging shutdown
                    outer_budget = max(0.2, eff_timeout * (eff_retries + 1) + eff_retries * self.retry_backoff_s + 0.5)
                    results.append(future.result(timeout=outer_budget))
                except FuturesTimeoutError:
                    results.append(
                        SubtaskResult(
                            task,
                            endpoint.provider_id,
                            endpoint.model_id,
                            error=f"TimeoutError: exceeded {eff_timeout:.2f}s deadline",
                            error_kind="timeout",
                            latency_ms=(time.perf_counter() - started) * 1000.0,
                            timed_out=True,
                            cost_tier=endpoint.cost_tier,
                        )
                    )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        results.sort(key=lambda result: result.subtask.id)
        return FanOutResult(results, (time.perf_counter() - started) * 1000.0)

    def _assign(
        self, tasks: list[Subtask], providers: list[ProviderEndpoint]
    ) -> list[tuple[Subtask, ProviderEndpoint | None]]:
        original = self.router.constraints
        assignments: list[tuple[Subtask, ProviderEndpoint | None]] = []
        used: set[tuple[str, str]] = set()
        try:
            for task in tasks:
                require_tools = task.requires_tools or original.require_tools
                allowed = [
                    endpoint
                    for endpoint in providers
                    if (not require_tools or endpoint.supports_tools)
                    and self._privacy_allows(original, endpoint)
                ]
                if not allowed:
                    assignments.append((task, None))
                    continue
                self.router.constraints = RoutingConstraints(
                    cost_profile=original.cost_profile,
                    privacy_mode=original.privacy_mode,
                    hardware_profile=original.hardware_profile,
                    require_tools=require_tools,
                )
                ranked_ids = [item["provider_id"] for item in self.router.rank_models(task.complexity)]
                by_id: dict[str, list[ProviderEndpoint]] = {}
                for endpoint in allowed:
                    by_id.setdefault(endpoint.provider_id, []).append(endpoint)
                ordered: list[ProviderEndpoint] = []
                for pid in ranked_ids:
                    for ep in by_id.get(pid, []):
                        if ep not in ordered:
                            ordered.append(ep)
                for endpoint in allowed:
                    if endpoint not in ordered:
                        ordered.append(endpoint)
                chosen = next(
                    (endpoint for endpoint in ordered if (endpoint.provider_id, endpoint.model_id) not in used),
                    ordered[0],  # reuse the best compatible endpoint if all are busy
                )
                assignments.append((task, chosen))
                used.add((chosen.provider_id, chosen.model_id))
        finally:
            self.router.constraints = original
        return assignments

    @staticmethod
    def _privacy_allows(constraints: RoutingConstraints, endpoint: ProviderEndpoint) -> bool:
        if constraints.privacy_mode == "offline_only" or constraints.cost_profile == "offline":
            return endpoint.local
        if constraints.privacy_mode == "zero_retention":
            return endpoint.local
        return True

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        kind = getattr(exc, "error_kind", None)
        if kind in _NON_RETRYABLE_ERROR_KINDS:
            return False
        status = getattr(exc, "status_code", None)
        if status in (401, 402, 403, 404):
            return False
        if status in _RETRYABLE_HTTP_CODES:
            return True
        if kind in ("timeout", "rate_limited", "network_error"):
            return True
        return isinstance(exc, (TimeoutError, FuturesTimeoutError))

    @classmethod
    def _call(
        cls,
        task: Subtask,
        endpoint: ProviderEndpoint,
        timeout_s: float = 30.0,
        max_retries: int = 0,
        retry_backoff_s: float = 0.2,
        cancel_event: threading.Event | None = None,
        on_chunk: Callable[[str, str], None] | None = None,
    ) -> SubtaskResult:
        started = time.perf_counter()
        if cancel_event is not None and cancel_event.is_set():
            return SubtaskResult(
                task,
                endpoint.provider_id,
                endpoint.model_id,
                error="Cancelled before execution",
                error_kind="cancelled",
                cancelled=True,
                attempts=0,
                cost_tier=endpoint.cost_tier,
            )

        last_exc: Exception | None = None
        last_timed_out = False
        attempts = 0
        for attempt in range(max_retries + 1):
            attempts = attempt + 1
            if cancel_event is not None and cancel_event.is_set():
                return SubtaskResult(
                    task,
                    endpoint.provider_id,
                    endpoint.model_id,
                    error="Cancelled during dispatch",
                    error_kind="cancelled",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    attempts=attempts - 1,
                    cancelled=True,
                    cost_tier=endpoint.cost_tier,
                )
            try:
                chunk_cb = (
                    (lambda delta: on_chunk(task.id, delta))
                    if on_chunk is not None
                    else None
                )
                usage: dict[str, Any] = {}
                inner_pool = ThreadPoolExecutor(max_workers=1)
                if endpoint.stream_complete is not None:
                    fut = inner_pool.submit(endpoint.stream_complete, task.prompt, timeout_s, chunk_cb)
                    wall_cap = max(0.02, timeout_s + 0.1)
                else:
                    fut = inner_pool.submit(endpoint.complete, task.prompt)
                    wall_cap = max(0.01, timeout_s)
                try:
                    deadline = time.perf_counter() + wall_cap
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            return SubtaskResult(
                                task,
                                endpoint.provider_id,
                                endpoint.model_id,
                                error="Cancelled during execution",
                                error_kind="cancelled",
                                latency_ms=(time.perf_counter() - started) * 1000.0,
                                attempts=attempts,
                                cancelled=True,
                                cost_tier=endpoint.cost_tier,
                            )
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0.0:
                            raise FuturesTimeoutError(f"exceeded {timeout_s:.2f}s deadline")
                        slice_wait = min(remaining, 0.05) if cancel_event is not None else remaining
                        try:
                            raw_res = fut.result(timeout=slice_wait)
                            break
                        except FuturesTimeoutError:
                            if cancel_event is not None and cancel_event.is_set():
                                return SubtaskResult(
                                    task,
                                    endpoint.provider_id,
                                    endpoint.model_id,
                                    error="Cancelled during execution",
                                    error_kind="cancelled",
                                    latency_ms=(time.perf_counter() - started) * 1000.0,
                                    attempts=attempts,
                                    cancelled=True,
                                    cost_tier=endpoint.cost_tier,
                                )
                            if time.perf_counter() >= deadline:
                                raise
                finally:
                    inner_pool.shutdown(wait=False, cancel_futures=True)

                if endpoint.stream_complete is not None:
                    output, usage = raw_res
                else:
                    output = raw_res
                    if chunk_cb is not None and output:
                        chunk_cb(output)
                return SubtaskResult(
                    task,
                    endpoint.provider_id,
                    endpoint.model_id,
                    output=output,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    attempts=attempts,
                    cost_tier=endpoint.cost_tier,
                    usage=usage,
                )
            except Exception as exc:  # noqa: BLE001 - provider failures are isolated data
                last_exc = exc
                last_timed_out = isinstance(exc, (TimeoutError, FuturesTimeoutError)) or getattr(exc, "error_kind", None) == "timeout"
                if attempt < max_retries and cls._is_retryable(exc):
                    if retry_backoff_s > 0.0:
                        delay = retry_backoff_s * (attempt + 1)
                        if cancel_event is not None:
                            if cancel_event.wait(delay):
                                return SubtaskResult(
                                    task,
                                    endpoint.provider_id,
                                    endpoint.model_id,
                                    error="Cancelled during retry backoff",
                                    error_kind="cancelled",
                                    latency_ms=(time.perf_counter() - started) * 1000.0,
                                    attempts=attempts,
                                    cancelled=True,
                                    cost_tier=endpoint.cost_tier,
                                )
                        else:
                            time.sleep(delay)
                    continue
                break

        kind = getattr(last_exc, "error_kind", None) or ("timeout" if last_timed_out else "provider_error")
        return SubtaskResult(
            task,
            endpoint.provider_id,
            endpoint.model_id,
            error=f"{type(last_exc).__name__}: {last_exc}",
            error_kind=kind,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            attempts=attempts,
            timed_out=last_timed_out,
            cost_tier=endpoint.cost_tier,
        )


def build_registry_endpoints(
    workspace_root: Path | None = None,
    *,
    provider_ids: list[str] | None = None,
    credential_store: Any | None = None,
    include_blocked: bool = False,
    max_tokens: int = 256,
    stream: bool = True,
) -> list[ProviderEndpoint]:
    """Build real :class:`ProviderEndpoint` wrappers from ``providers.registry`` + ``CredentialStore``."""
    from providers.adapters.factory import create_adapter
    from providers.auth.credential_store import CredentialStore
    from providers.registry.catalog import get_provider, list_providers

    root = Path(workspace_root) if workspace_root else Path(__file__).resolve().parents[2]
    store = credential_store or CredentialStore(root / ".exynova" / "secrets.dpapi.json")
    configured = {item["provider_id"] for item in store.list_configured()}

    specs = (
        [get_provider(pid) for pid in provider_ids]
        if provider_ids
        else list_providers(include_blocked=include_blocked)
    )
    endpoints: list[ProviderEndpoint] = []
    for spec in specs:
        if not include_blocked and spec.verification_status == "BLOCKED":
            continue
        # When auto-discovering all providers, include zero-auth local/free ones and configured ones
        needs_key = "none" not in spec.auth_modes
        has_cred = spec.provider_id in configured
        if provider_ids is None and needs_key and not has_cred:
            continue
        try:
            adapter = create_adapter(spec.provider_id, credential_store=store)
            endpoints.append(
                ProviderEndpoint.from_adapter(adapter, max_tokens=max_tokens, stream=stream)
            )
        except Exception:
            continue
    return endpoints


def local_first_candidates(local_model: str = "qwen25_05b_q4_0.exyllm") -> list[ModelScoreEntry]:
    """Sensible default pool: a local model plus cloud fallbacks."""
    return [
        ModelScoreEntry("exynova-native", local_model, "local_offline", True, False, base_quality=55.0, latency_score=80.0),
        ModelScoreEntry("nvidia-nim", "qwen/qwen3-coder-480b-a35b-instruct", "cloud_standard", True, True, base_quality=88.0, latency_score=80.0),
        ModelScoreEntry("openrouter", "openrouter/auto", "cloud_standard", True, True, base_quality=84.0, latency_score=82.0),
    ]
