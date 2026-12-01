"""Google Gemini REST adapter (gemini_generate_content, x-goog-api-key, functionDeclarations)."""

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


def to_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-style function tools into Gemini functionDeclarations payload."""
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        normalized = normalize_tool_definition(tool)
        fn = normalized["function"]
        decl: dict[str, Any] = {
            "name": fn["name"],
            "description": fn.get("description", ""),
        }
        params = fn.get("parameters")
        if isinstance(params, dict) and params:
            decl["parameters"] = params
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def to_gemini_contents(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Convert OpenAI-style chat messages to Gemini systemInstruction and contents."""
    system_parts: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")

        if role == "system":
            if isinstance(content, str) and content:
                system_parts.append({"text": content})
            continue

        if role == "tool":
            tool_name = str(msg.get("name") or msg.get("tool_call_id") or "tool")
            response_obj = (
                content if isinstance(content, dict) else {"result": str(content)}
            )
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": tool_name,
                                "response": response_obj,
                            }
                        }
                    ],
                }
            )
            continue

        gemini_role = "model" if role == "assistant" else "user"
        parts: list[dict[str, Any]] = []
        if isinstance(content, str) and content:
            parts.append({"text": content})
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    parts.append({"text": str(item["text"])})

        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments", {})
            args = raw_args if isinstance(raw_args, dict) else safe_json_loads(str(raw_args))
            parts.append({"functionCall": {"name": name, "args": args}})

        if parts:
            contents.append({"role": gemini_role, "parts": parts})

    system_instruction = {"parts": system_parts} if system_parts else None
    return system_instruction, contents


def _parse_gemini_parts(parts: Any, call_offset: int = 0) -> tuple[str, list[ToolCall]]:
    if not isinstance(parts, list):
        return "", []
    text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []
    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        if "text" in part and part["text"] is not None:
            text_chunks.append(str(part["text"]))
        if "functionCall" in part and isinstance(part["functionCall"], dict):
            fc = part["functionCall"]
            args = fc.get("args")
            args_dict = args if isinstance(args, dict) else {}
            tool_calls.append(
                ToolCall(
                    id=f"gemini_call_{call_offset + idx}",
                    name=str(fc.get("name") or ""),
                    arguments=args_dict,
                )
            )
    return "".join(text_chunks), tool_calls


def _normalize_usage(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    return {
        "prompt_tokens": meta.get("promptTokenCount", 0),
        "completion_tokens": meta.get("candidatesTokenCount", 0),
        "total_tokens": meta.get("totalTokenCount", 0),
    }


class GeminiAdapter(ProviderAdapter):
    """Adapter for Google Gemini v1beta generateContent and streamGenerateContent."""

    def __init__(
        self,
        spec: ProviderSpec,
        credential_store: CredentialStore | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(spec, credential_store)
        raw_base = base_url if base_url is not None else spec.base_url
        self.base_url = validate_http_url(raw_base, spec.provider_id)
        self._explicit_api_key = api_key

    def _build_headers(self) -> dict[str, str]:
        token = self._explicit_api_key or self.credential_store.get_key(self.spec.provider_id)
        headers: dict[str, str] = {}
        if token:
            headers["x-goog-api-key"] = token
        return headers

    def fetch_models(self, timeout: float = 15.0) -> list[ModelInfo]:
        payload = http_json_request(
            url=f"{self.base_url}/models",
            method="GET",
            headers=self._build_headers(),
            timeout=timeout,
            provider_id=self.spec.provider_id,
        )
        raw_models = payload.get("models", []) if isinstance(payload, dict) else []
        if not isinstance(raw_models, list):
            raise ProviderError(
                self.spec.provider_id, "protocol_error", "Expected 'models' list from Gemini API"
            )

        models: list[ModelInfo] = []
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            full_name = str(item.get("name") or "").strip()
            if not full_name:
                continue
            model_id = full_name.removeprefix("models/")
            methods = [str(m) for m in (item.get("supportedGenerationMethods") or [])]
            models.append(
                ModelInfo(
                    id=model_id,
                    name=str(item.get("displayName") or model_id),
                    is_free=True,
                    context_length=item.get("inputTokenLimit"),
                    capabilities=methods,
                    available="generateContent" in methods if methods else True,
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
        selected_model = (model or self.spec.default_model or "gemini-2.5-flash").removeprefix(
            "models/"
        )
        system_instruction, contents = to_gemini_contents(messages)
        body: dict[str, Any] = {"contents": contents}
        if system_instruction is not None:
            body["systemInstruction"] = system_instruction
        if tools:
            gemini_tools = to_gemini_tools(tools)
            if gemini_tools:
                body["tools"] = gemini_tools

        gen_cfg: dict[str, Any] = {}
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_tokens
        if gen_cfg:
            body["generationConfig"] = gen_cfg

        headers = self._build_headers()
        if stream:
            url = f"{self.base_url}/models/{selected_model}:streamGenerateContent?alt=sse"
            return self._stream_chat(url, headers, body, timeout)

        url = f"{self.base_url}/models/{selected_model}:generateContent"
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
                self.spec.provider_id, "protocol_error", "Expected JSON object from Gemini"
            )

        candidates = raw.get("candidates") or []
        if not isinstance(candidates, list) or not candidates:
            raise ProviderError(
                self.spec.provider_id, "protocol_error", f"Missing candidates in response: {raw}"
            )
        cand0 = candidates[0] if isinstance(candidates[0], dict) else {}
        content = cand0.get("content") if isinstance(cand0.get("content"), dict) else {}
        text, tool_calls = _parse_gemini_parts(content.get("parts"))
        return ChatResponse(
            provider_id=self.spec.provider_id,
            model=selected_model,
            text=text,
            tool_calls=tool_calls,
            finish_reason=cand0.get("finishReason"),
            usage=_normalize_usage(raw.get("usageMetadata")),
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
        call_counter = 0
        for event in iter_sse_events(
            url=url,
            headers=headers,
            payload=body,
            timeout=timeout,
            provider_id=self.spec.provider_id,
        ):
            candidates = event.get("candidates") or []
            usage = (
                _normalize_usage(event.get("usageMetadata"))
                if event.get("usageMetadata")
                else None
            )
            if not candidates:
                if usage is not None:
                    yield StreamChunk(usage=usage, raw=event)
                continue
            cand0 = candidates[0] if isinstance(candidates[0], dict) else {}
            content = cand0.get("content") if isinstance(cand0.get("content"), dict) else {}
            text, tool_calls = _parse_gemini_parts(content.get("parts"), call_offset=call_counter)
            call_counter += len(tool_calls)
            yield StreamChunk(
                delta_text=text,
                tool_calls=tool_calls,
                finish_reason=cand0.get("finishReason"),
                usage=usage,
                raw=event,
            )
