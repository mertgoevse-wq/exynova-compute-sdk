"""Antigravity CLI adapter invoking local agy.exe via subprocess."""

from __future__ import annotations

import json
import shutil
import subprocess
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
)


def _format_prompt(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).upper()
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts)


class AntigravityCliAdapter(ProviderAdapter):
    """Subprocess adapter for local agy.exe without credential scraping."""

    def __init__(
        self,
        spec: ProviderSpec,
        credential_store: CredentialStore | None = None,
        executable_path: str | None = None,
    ) -> None:
        super().__init__(spec, credential_store)
        self._explicit_executable = executable_path

    def _resolve_executable(self) -> str:
        if self._explicit_executable:
            return self._explicit_executable
        found = shutil.which("agy.exe") or shutil.which("agy")
        if not found:
            raise ProviderError(
                self.spec.provider_id,
                "cli_error",
                "agy.exe executable not found on PATH",
            )
        return found

    def fetch_models(self, timeout: float = 15.0) -> list[ModelInfo]:
        exe = self._resolve_executable()
        try:
            proc = subprocess.run(
                [exe, "models"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ProviderError(self.spec.provider_id, "cli_error", f"agy models failed: {exc}") from exc

        if proc.returncode != 0:
            raise ProviderError(
                self.spec.provider_id,
                "cli_error",
                f"agy models exited with {proc.returncode}: {proc.stderr.strip()}",
            )

        models: list[ModelInfo] = []
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line or line.lower().startswith("fetching available models"):
                continue
            if "\t" in line:
                model_id, display = line.split("\t", 1)
            else:
                parts = line.split(None, 1)
                model_id = parts[0]
                display = parts[1] if len(parts) > 1 else parts[0]
            model_id = model_id.strip()
            if not model_id:
                continue
            models.append(
                ModelInfo(
                    id=model_id,
                    name=display.strip(),
                    is_free=True,
                    context_length=None,
                    capabilities=["cli_subprocess", "streaming"],
                    available=True,
                    raw_meta={"line": line},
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
        timeout: float = 120.0,
    ) -> ChatResponse | Iterator[StreamChunk]:
        exe = self._resolve_executable()
        selected_model = model or self.spec.default_model
        prompt = _format_prompt(messages)
        cmd = [exe, "--print", "--output-format", "stream-json" if stream else "json"]
        if selected_model:
            cmd.extend(["--model", selected_model])
        cmd.append(prompt)

        if stream:
            return self._stream_subprocess(cmd, timeout)

        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ProviderError(self.spec.provider_id, "cli_error", f"agy --print failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if proc.returncode != 0:
            raise ProviderError(
                self.spec.provider_id,
                "cli_error",
                f"agy --print exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}",
            )

        raw_out = proc.stdout.strip()
        text = raw_out
        raw_json: dict[str, Any] | None = None
        usage: dict[str, Any] = {}
        try:
            parsed = json.loads(raw_out)
            if isinstance(parsed, dict):
                raw_json = parsed
                text = str(parsed.get("result") or parsed.get("text") or parsed.get("response") or "")
                if isinstance(parsed.get("usage"), dict):
                    usage = parsed["usage"]
        except json.JSONDecodeError:
            pass

        return ChatResponse(
            provider_id=self.spec.provider_id,
            model=selected_model or "agy-default",
            text=text,
            finish_reason="stop",
            usage=usage,
            latency_ms=latency_ms,
            raw=raw_json,
        )

    def _stream_subprocess(self, cmd: list[str], timeout: float) -> Iterator[StreamChunk]:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            raise ProviderError(self.spec.provider_id, "cli_error", f"Failed to spawn agy: {exc}") from exc

        assert proc.stdout is not None
        deadline = time.monotonic() + timeout
        try:
            for raw_line in proc.stdout:
                if time.monotonic() > deadline:
                    proc.kill()
                    raise ProviderError(self.spec.provider_id, "timeout", "agy stream timed out")
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                    if isinstance(event, dict):
                        delta = str(
                            event.get("delta")
                            or event.get("text")
                            or event.get("result")
                            or ""
                        )
                        yield StreamChunk(
                            delta_text=delta,
                            finish_reason=event.get("finish_reason"),
                            usage=event.get("usage") if isinstance(event.get("usage"), dict) else None,
                            raw=event,
                        )
                except json.JSONDecodeError:
                    yield StreamChunk(delta_text=line)
            rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            if rc != 0:
                stderr = proc.stderr.read() if proc.stderr else ""
                raise ProviderError(self.spec.provider_id, "cli_error", f"agy stream exited {rc}: {stderr.strip()}")
        finally:
            if proc.poll() is None:
                proc.kill()
