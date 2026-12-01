"""Offline ExyNova native engine adapter wrapping exynova_cli.exe and .exyllm models."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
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

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _format_native_prompt(messages: list[dict[str, Any]]) -> str:
    if len(messages) == 1:
        content = messages[0].get("content", "")
        if isinstance(content, list):
            return "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        return str(content)
    lines: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class ExynovaNativeAdapter(ProviderAdapter):
    """Adapter executing offline inference on .exyllm files via exynova_cli.exe."""

    def __init__(
        self,
        spec: ProviderSpec,
        credential_store: CredentialStore | None = None,
        cli_path: str | os.PathLike[str] | None = None,
        models_dir: str | os.PathLike[str] | None = None,
        backend: str = "cpu",
    ) -> None:
        super().__init__(spec, credential_store)
        self._explicit_cli_path = Path(cli_path) if cli_path is not None else None
        self.models_dir = (
            Path(models_dir)
            if models_dir is not None
            else (_REPO_ROOT / "local_artifacts" / "models")
        )
        if backend not in ("auto", "cpu", "gpu"):
            raise ValueError(f"Unsupported backend {backend!r}; expected auto|cpu|gpu")
        self.backend = backend

    def _resolve_cli(self) -> Path:
        candidates: list[Path] = []
        if self._explicit_cli_path is not None:
            candidates.append(self._explicit_cli_path)
        else:
            candidates.extend(
                [
                    _REPO_ROOT / "build-host" / "Release" / "exynova_cli.exe",
                    _REPO_ROOT / "build-host" / "Debug" / "exynova_cli.exe",
                    _REPO_ROOT / "build-host" / "exynova_cli",
                ]
            )
            which_exe = shutil.which("exynova_cli.exe") or shutil.which("exynova_cli")
            if which_exe:
                candidates.append(Path(which_exe))

        for path in candidates:
            if path.is_file():
                return path
        raise ProviderError(
            self.spec.provider_id,
            "cli_error",
            "exynova_cli executable not found in build-host or PATH",
        )

    def _resolve_model_path(self, model: str | None) -> Path:
        target = (model or self.spec.default_model or "").strip()
        if target:
            direct = Path(target)
            if direct.is_file():
                return direct
            in_dir = self.models_dir / (target if target.endswith(".exyllm") else f"{target}.exyllm")
            if in_dir.is_file():
                return in_dir

        if self.models_dir.is_dir():
            files = sorted(self.models_dir.glob("*.exyllm"))
            if not target and files:
                return files[0]

        raise ProviderError(
            self.spec.provider_id,
            "invalid_config",
            f"Offline .exyllm model not found for {target!r} in {self.models_dir}",
        )

    def fetch_models(self, timeout: float = 15.0) -> list[ModelInfo]:
        del timeout
        try:
            self._resolve_cli()
            cli_ok = True
        except ProviderError:
            cli_ok = False

        if not self.models_dir.is_dir():
            return []

        models: list[ModelInfo] = []
        for path in sorted(self.models_dir.glob("*.exyllm")):
            stat = path.stat()
            models.append(
                ModelInfo(
                    id=path.stem,
                    name=path.name,
                    is_free=True,
                    context_length=None,
                    capabilities=["offline", "exynova_native", "cpu", "vulkan_gpu"],
                    available=cli_ok,
                    raw_meta={
                        "path": str(path),
                        "size_bytes": stat.st_size,
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    },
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
        del tools, temperature
        cli = self._resolve_cli()
        model_path = self._resolve_model_path(model)
        prompt_text = _format_native_prompt(messages)
        tok_limit = max_tokens if (max_tokens is not None and max_tokens > 0) else 32

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", encoding="utf-8", delete=False
        ) as tmp:
            tmp.write(prompt_text)
            prompt_file = Path(tmp.name)

        start = time.perf_counter()
        try:
            cmd = [
                str(cli),
                "llm",
                str(model_path),
                "--prompt-file",
                str(prompt_file),
                str(tok_limit),
                "--backend",
                self.backend,
                "--json",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ProviderError(
                self.spec.provider_id, "cli_error", f"exynova_cli failed: {exc}"
            ) from exc
        finally:
            try:
                prompt_file.unlink(missing_ok=True)
            except OSError:
                pass

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if proc.returncode != 0:
            raise ProviderError(
                self.spec.provider_id,
                "cli_error",
                f"exynova_cli exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}",
            )

        raw_out = proc.stdout.strip()
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                self.spec.provider_id,
                "protocol_error",
                f"Expected JSON from exynova_cli --json, got: {raw_out[:200]}",
            ) from exc

        if not isinstance(parsed, dict) or not parsed.get("ok"):
            raise ProviderError(
                self.spec.provider_id,
                "cli_error",
                f"exynova_cli reported failure: {parsed}",
            )

        usage = {
            "prompt_tokens": int(parsed.get("prompt_tokens", 0)),
            "completion_tokens": int(parsed.get("tokens_generated", 0)),
            "total_tokens": int(parsed.get("prompt_tokens", 0))
            + int(parsed.get("tokens_generated", 0)),
            "tokens_per_sec": parsed.get("tokens_per_sec"),
            "ttft_ms": parsed.get("ttft_ms"),
            "used_vulkan_gpu": parsed.get("used_vulkan_gpu"),
            "operator_placement": parsed.get("operator_placement"),
        }
        response = ChatResponse(
            provider_id=self.spec.provider_id,
            model=model_path.stem,
            text=str(parsed.get("text", "")),
            finish_reason="stop",
            usage=usage,
            latency_ms=latency_ms,
            raw=parsed,
        )
        if stream:
            return iter(
                [
                    StreamChunk(
                        delta_text=response.text,
                        finish_reason="stop",
                        usage=response.usage,
                        raw=parsed,
                    )
                ]
            )
        return response
