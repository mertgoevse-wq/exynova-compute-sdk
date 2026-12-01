"""Compare ExyNova's native .exyllm engine with a llama.cpp server run.

Only real measurements are reported.  If a side is unavailable, the comparison
records ``available=False`` with the reason and never substitutes a placeholder
throughput number.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .gguf.llamacpp_adapter import LlamaCppAdapter, LlamaCppUnavailable


@dataclass
class NativeRun:
    available: bool
    backend: str = ""
    text: str = ""
    tokens_generated: int = 0
    tokens_per_sec: float = 0.0
    ttft_ms: float = 0.0
    peak_rss_mb: float = 0.0
    error: str = ""
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "backend": self.backend,
            "tokens_generated": self.tokens_generated,
            "tokens_per_sec": round(self.tokens_per_sec, 3),
            "ttft_ms": round(self.ttft_ms, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "error": self.error,
            "text": self.text,
        }


class NativeBridge:
    """Runs the compiled ``exynova_cli`` binary against an ``.exyllm`` model."""

    def __init__(self, cli_path: str | Path, model_path: str | Path):
        self.cli_path = Path(cli_path)
        self.model_path = Path(model_path)

    def run(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        backend: str = "auto",
        timeout_s: float = 300.0,
        extra_args: tuple[str, ...] = (),
    ) -> NativeRun:
        if not self.cli_path.is_file():
            return NativeRun(False, error=f"exynova_cli not found at {self.cli_path}")
        if not self.model_path.is_file():
            return NativeRun(False, error=f"model not found at {self.model_path}")
        cmd = [
            str(self.cli_path),
            "llm",
            str(self.model_path),
            prompt,
            str(max_tokens),
            "--backend",
            backend,
            "--json",
            *extra_args,
        ]
        started = time.time()
        try:
            proc = subprocess.run(  # noqa: S603 - local trusted binary
                cmd,
                capture_output=True,
                timeout=timeout_s,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            return NativeRun(False, error=f"exynova_cli timed out after {timeout_s:.0f}s")
        elapsed_ms = (time.time() - started) * 1000.0
        if proc.returncode != 0:
            return NativeRun(False, error=(proc.stderr or proc.stdout).strip()[:500])
        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError) as exc:
            return NativeRun(False, error=f"unparseable exynova_cli output: {exc}")
        if not payload.get("ok"):
            return NativeRun(False, error=str(payload.get("error", "unknown native error")))
        return NativeRun(
            available=True,
            backend=str(payload.get("requested_backend", backend)),
            text=str(payload.get("text", "")),
            tokens_generated=int(payload.get("tokens_generated") or 0),
            tokens_per_sec=float(payload.get("tokens_per_sec") or 0.0),
            ttft_ms=float(payload.get("ttft_ms") or 0.0),
            peak_rss_mb=float(payload.get("peak_rss_mb") or 0.0),
            raw={"elapsed_ms": round(elapsed_ms, 1), **payload},
        )


def compare_local_models(
    *,
    native_cli: str | Path,
    native_model: str | Path,
    llama_base_url: str,
    prompt: str,
    max_tokens: int = 64,
    native_backend: str = "auto",
) -> dict:
    """Run both engines on the same prompt and return measured results."""
    native = NativeBridge(native_cli, native_model).run(
        prompt, max_tokens=max_tokens, backend=native_backend
    )
    llama_error = ""
    llama: dict = {"available": False}
    adapter = LlamaCppAdapter(llama_base_url)
    try:
        if not adapter.is_available():
            llama_error = f"llama-server not healthy at {llama_base_url}"
        else:
            out = adapter.generate(prompt, max_tokens=max_tokens, temperature=0.0)
            llama = {
                "available": True,
                "text": out["text"],
                "tokens_generated": out["tokens"],
                "tokens_per_sec": round(out["tokens_per_sec"], 3),
                "prompt_ms": round(out["prompt_ms"], 2),
            }
    except LlamaCppUnavailable as exc:
        llama_error = str(exc)
    if llama_error:
        llama["error"] = llama_error
    return {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "native": native.to_dict(),
        "llamacpp": llama,
        "comparable": bool(native.available and llama.get("available")),
    }


def format_comparison_markdown(result: dict) -> str:
    n = result["native"]
    l = result["llamacpp"]
    lines = [
        "# ExyNova native vs llama.cpp",
        "",
        f"Prompt: `{result['prompt'][:80]}` (max {result['max_tokens']} tokens)",
        "",
        "| Engine | Available | Backend | tok/s | TTFT ms | Tokens |",
        "|---|---|---|---|---|---|",
    ]
    if n.get("available"):
        lines.append(
            f"| ExyNova .exyllm | yes | {n['backend']} | {n['tokens_per_sec']:.2f} | "
            f"{n['ttft_ms']:.1f} | {n['tokens_generated']} |"
        )
    else:
        lines.append(f"| ExyNova .exyllm | no | – | – | – | – |")
    if l.get("available"):
        lines.append(
            f"| llama.cpp | yes | server | {l['tokens_per_sec']:.2f} | – | {l['tokens_generated']} |"
        )
    else:
        lines.append("| llama.cpp | no | – | – | – | – |")
    lines.append("")
    if n.get("error"):
        lines.append(f"- ExyNova error: {n['error']}")
    if l.get("error"):
        lines.append(f"- llama.cpp error: {l['error']}")
    lines.append(
        "- Verdict: " + ("comparable measurements collected" if result["comparable"] else "not comparable")
    )
    return "\n".join(lines) + "\n"
