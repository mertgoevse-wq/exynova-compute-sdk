"""OpenAI-compatible HTTP adapter covering OmniRoute, OpenRouter, Kilo, Groq, NIM, etc."""

from __future__ import annotations

import time
from typing import Any, Iterator

from providers.auth import CredentialStore
from providers.registry import ProviderSpec

from .base import (
    ChatResponse,
    ModelInfo,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    ToolCall,
    http_json_request,
    iter_sse_events,
    normalize_tool_definition,
    safe_json_loads,
    validate_http_url,
)


def _is_model_free(item: dict[str, Any], model_id: str) -> bool:
    if model_id.endswith(":free"):
        return True
    if isinstance(item.get("isFree"), bool):
        return item["isFree"]
    if isinstance(item.get("is_free"), bool):
        return item["is_free"]
    pricing = item.get("pricing")
    if isinstance(pricing, dict):
        prompt = str(pricing.get("prompt", "")).strip()
        completion = str(pricing.get("completion", "")).strip()
        if prompt in ("0", "0.0") and completion in ("0", "0.0"):
            return True
    return False


def _extract_context_length(item: dict[str, Any]) -> int | None:
    for key in ("context_length", "max_model_len", "context_window"):
        val = item.get(key)
        if isinstance(val, int) and val > 0:
            return val
    top_provider = item.get("top_provider")
    if isinstance(top_provider, dict):
        val = top_provider.get("context_length")
        if isinstance(val, int) and val > 0:
            return val
    return None


def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
    if not isinstance(raw_calls, list):
        return []
    parsed: list[ToolCall] = []
    for idx, entry in enumerate(raw_calls):
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function") if isinstance(entry.get("function"), dict) else {}
        name = str(fn.get("name") or entry.get("name") or "")
        raw_args = fn.get("arguments") if "arguments" in fn else entry.get("arguments", "")
        if isinstance(raw_args, dict):
            args_dict = raw_args
            raw_str = ""
        else:
            raw_str = str(raw_args or "")
            args_dict = safe_json_loads(raw_str)
        parsed.append(
            ToolCall(
                id=str(entry.get("id") or f"call_{idx}"),
                name=name,
                arguments=args_dict,
                raw_arguments=raw_str,
            )
        )
    return parsed


class OpenAICompatAdapter(ProviderAdapter):
    """Adapter for OpenAI Chat Completions & /models compatible providers."""

    def __init__(
        self,
        spec: ProviderSpec,
        credential_store: CredentialStore | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        wait_on_rate_limit: bool = False,
    ) -> None:
        super().__init__(spec, credential_store)
        raw_base = base_url if base_url is not None else spec.base_url
        self.base_url = validate_http_url(raw_base, spec.provider_id)
        self._explicit_api_key = api_key
        self.wait_on_rate_limit = wait_on_rate_limit
        if base_url is not None:
            self.models_url = f"{self.base_url}/models"
        else:
            self.models_url = spec.models_url or f"{self.base_url}/models"

    def _resolve_api_key(self) -> str | None:
        if self._explicit_api_key:
            return self._explicit_api_key
        return self.credential_store.get_key(self.spec.provider_id)

    def _build_headers(self) -> dict[str, str]:
        # Intentionally minimal standard headers; never spoof client identities (e.g., AgentRouter).
        headers: dict[str, str] = {}
        token = self._resolve_api_key()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def fetch_models(self, timeout: float = 15.0, free_only: bool = False) -> list[ModelInfo]:
        url = self.models_url
        if free_only:
            if self.spec.free_models_url and self.base_url == self.spec.base_url.rstrip("/"):
                url = self.spec.free_models_url
            else:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}isFree=true"

        payload = http_json_request(
            url=url,
            method="GET",
            headers=self._build_headers(),
            timeout=timeout,
            provider_id=self.spec.provider_id,
        )
        raw_list = payload.get("data", []) if isinstance(payload, dict) else payload
        if not isinstance(raw_list, list):
            raise ProviderError(
                self.spec.provider_id,
                "protocol_error",
                "Expected list or {'data': [...]} from /models endpoint",
            )

        models: list[ModelInfo] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id") or "").strip()
            if not model_id:
                continue
            caps: list[str] = []
            supported_params = item.get("supported_parameters")
            if isinstance(supported_params, list):
                if "tools" in supported_params:
                    caps.append("tools")
            arch = item.get("architecture")
            if isinstance(arch, dict) and arch.get("modality"):
                caps.append(str(arch["modality"]))

            models.append(
                ModelInfo(
                    id=model_id,
                    name=str(item.get("name") or model_id),
                    is_free=_is_model_free(item, model_id),
                    context_length=_extract_context_length(item),
                    capabilities=caps,
                    available=True,
                    raw_meta=item,
                )
            )
        return models

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float = 60.0,
    ) -> ChatResponse | Iterator[StreamChunk]:
        selected_model = model or self.spec.default_model
        if not selected_model:
            raise ProviderError(
                self.spec.provider_id,
                "invalid_config",
                "A model ID must be specified for this provider",
            )

        if self.rpm_tracker is not None:
            self.rpm_tracker.acquire(self.spec.provider_id, wait=self.wait_on_rate_limit)

        body: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "stream": stream,
        }
        if tools:
            body["tools"] = [normalize_tool_definition(t) for t in tools]
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if stream and self.spec.provider_id == "openrouter":
            body["stream_options"] = {"include_usage": True}

        url = f"{self.base_url}/chat/completions"
        headers = self._build_headers()

        if stream:
            return self._stream_chat(url, headers, body, timeout)

        start = time.perf_counter()
        raw = http_json_request(
            url=url,
            method="POST",
            headers=headers,
            payload=body,
            timeout=timeout,
            provider_id=self.spec.provider_id,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if not isinstance(raw, dict):
            raise ProviderError(
                self.spec.provider_id,
                "protocol_error",
                "Expected JSON object from /chat/completions",
            )

        choices = raw.get("choices") or []
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                self.spec.provider_id,
                "protocol_error",
                f"Missing choices in response: {raw}",
            )
        choice0 = choices[0] if isinstance(choices[0], dict) else {}
        message = choice0.get("message") if isinstance(choice0.get("message"), dict) else {}
        text = message.get("content") or ""
        if isinstance(text, list):
            text = "".join(
                part.get("text", "") for part in text if isinstance(part, dict)
            )
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}

        return ChatResponse(
            provider_id=self.spec.provider_id,
            model=str(raw.get("model") or selected_model),
            text=str(text),
            tool_calls=tool_calls,
            finish_reason=choice0.get("finish_reason"),
            usage=usage,
            latency_ms=latency_ms,
            raw=raw,
        )

    def _stream_chat(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: float,
    ) -> Iterator[StreamChunk]:
        accumulated_calls: dict[int, dict[str, Any]] = {}

        for event in iter_sse_events(
            url=url,
            headers=headers,
            payload=body,
            timeout=timeout,
            provider_id=self.spec.provider_id,
        ):
            if "error" in event and event["error"]:
                err = event["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise ProviderError(self.spec.provider_id, "protocol_error", f"Stream error: {msg}")

            usage = event.get("usage") if isinstance(event.get("usage"), dict) else None
            choices = event.get("choices") or []
            if not choices:
                if usage is not None:
                    yield StreamChunk(usage=usage, raw=event)
                continue

            choice0 = choices[0] if isinstance(choices[0], dict) else {}
            finish_reason = choice0.get("finish_reason")
            if finish_reason == "error":
                raise ProviderError(
                    self.spec.provider_id,
                    "protocol_error",
                    f"Provider reported finish_reason='error' inside 200 SSE stream: {event}",
                )

            delta = choice0.get("delta") if isinstance(choice0.get("delta"), dict) else {}
            delta_text = str(delta.get("content") or "")

            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index", 0))
                slot = accumulated_calls.setdefault(
                    idx, {"id": f"call_{idx}", "name": "", "arguments": ""}
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                if fn.get("name"):
                    slot["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["arguments"] += str(fn["arguments"])

            emitted_calls: list[ToolCall] = []
            if finish_reason in ("tool_calls", "function_call", "stop") and accumulated_calls:
                for idx in sorted(accumulated_calls):
                    slot = accumulated_calls[idx]
                    raw_args = slot["arguments"]
                    emitted_calls.append(
                        ToolCall(
                            id=slot["id"],
                            name=slot["name"],
                            arguments=safe_json_loads(raw_args),
                            raw_arguments=raw_args,
                        )
                    )
                accumulated_calls.clear()

            yield StreamChunk(
                delta_text=delta_text,
                tool_calls=emitted_calls,
                finish_reason=finish_reason,
                usage=usage,
                raw=event,
            )
