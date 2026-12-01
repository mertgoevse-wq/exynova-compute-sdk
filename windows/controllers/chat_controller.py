"""Chat & routing controller: skill dispatch, fan-out providers and desktop chat."""

from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from contracts.v1 import redact_secrets
from extensions.skills.loader import CommandRouter, load_skills
from harness.router import AdaptiveRouter
from harness.router.multi_provider import MultiProviderCoordinator, build_registry_endpoints
from providers.adapters.factory import create_adapter
from providers.auth.credential_store import CredentialStore


def route_studio_prompt(
    prompt: str,
    root_dir: Path,
    *,
    provider_id: str = "exynova-native",
    model: str | None = None,
    fanout: bool = False,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Dispatch a chat prompt via CommandRouter + single adapter or MultiProviderCoordinator."""
    reg = load_skills(root_dir)
    cmd_router = CommandRouter(reg)
    cmd_match = cmd_router.parse(prompt)
    cleaned_prompt = cmd_match.argument if cmd_match else prompt

    if fanout or (cmd_match and cmd_match.command in ("fanout",)):
        endpoints = build_registry_endpoints(root_dir, max_tokens=max_tokens)
        coordinator = MultiProviderCoordinator(AdaptiveRouter(), timeout_s=30.0, max_retries=1)
        return coordinator.dispatch(cleaned_prompt or prompt, endpoints).to_dict()

    cred = CredentialStore(root_dir / ".exynova" / "secrets.dpapi.json")
    adapter = create_adapter(provider_id, credential_store=cred)
    messages = [{"role": "user", "content": cleaned_prompt or prompt}]
    resp = adapter.chat(messages, model=model, stream=False, max_tokens=max_tokens)
    return {
        "ok": True,
        "provider_id": resp.provider_id,
        "model": resp.model,
        "text": resp.text,
        "latency_ms": resp.latency_ms,
        "command": cmd_match.command if cmd_match else None,
    }


@dataclass
class DesktopChatServices:
    """Everything the desktop server owns that the chat logic needs.

    The desktop file stays the composition root (it builds the paths, the CLI
    finder and the skill state loader); the chat logic lives here so it can be
    tested without starting the HTTP server.
    """

    root_dir: Path
    local_artifacts: Path
    app_report_file: Path
    bench_results_file: Path
    find_cli: Callable[[], Path | None]
    list_models: Callable[[], list[dict[str, Any]]]
    skills_state: Callable[[], dict[str, Any]]

    def resolve_path(self, raw_path: str) -> Path:
        from contracts.v1 import check_workspace_path_safe

        ok, resolved = check_workspace_path_safe(self.root_dir, raw_path)
        if not ok:
            raise ValueError(f"Unsafe workspace path blocked ({resolved}): {raw_path}")
        return Path(resolved)


def handle_desktop_chat(
    payload: dict[str, Any], services: "DesktopChatServices"
) -> dict[str, Any]:
    prompt = str(payload.get("prompt", "")).strip()
    persona = str(payload.get("persona", "antigravity")).strip()
    mode = str(payload.get("mode", "local")).strip()
    if not prompt:
        return {"ok": False, "error": "Empty prompt"}

    skills_state = services.skills_state()
    enabled_skills = [s for s in skills_state["skills"] if s.get("enabled")]
    skill_lines = "\n".join(
        f"- [{s['id']}] {s.get('prompt_injection', '')}" for s in enabled_skills
    )

    if mode == "exyllm":
        cli_exe = services.find_cli()
        if not cli_exe:
            return {"ok": False, "error": "build-host/Release/exynova_cli.exe not built yet"}
        rel_model = str(payload.get("model_path", "")).strip()
        models = services.list_models()
        if not rel_model and models:
            rel_model = models[0]["path"]
        try:
            model_file = services.resolve_path(rel_model) if rel_model else None
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not model_file or not model_file.is_file():
            return {"ok": False, "error": f".exyllm model not found: {rel_model or 'none'}"}

        safe_user_prompt = prompt.replace("<|im_start|>", "").replace("<|im_end|>", "")
        max_tok = int(payload.get("max_tokens", 80) or 80)
        is_chatml = not model_file.name.startswith("stories")
        full_prompt = (
            f"<|im_start|>system\nDu bist {persona} in ExyNova Desktop (Windows Host CPU). Antworte klar.\n{skill_lines}<|im_end|>\n"
            f"<|im_start|>user\n{safe_user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            if is_chatml
            else safe_user_prompt
        )
        services.local_artifacts.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".txt", prefix="_desktop_prompt_", dir=str(services.local_artifacts), delete=False
        ) as tf:
            tf.write(full_prompt)
            tmp_prompt = Path(tf.name)
        try:
            proc = subprocess.run(
                [str(cli_exe), "llm", str(model_file), "--prompt-file", str(tmp_prompt), str(max_tok), "--json"],
                cwd=str(services.root_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            if proc.returncode != 0:
                return {"ok": False, "error": proc.stderr.strip() or proc.stdout.strip()}
            data = json.loads(proc.stdout)
            if not data.get("ok", False):
                return {"ok": False, "error": data.get("error", "LLM inference failed")}
            text = str(data.get("text", "")).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            return {
                "ok": True,
                "mode": "exyllm",
                "persona": persona,
                "thought": f"Host CPU {data.get('quant', '')} | {model_file.name} | {len(enabled_skills)} skills",
                "reply": text or "(Keine Ausgabe)",
                "meta": f"Host CPU {data.get('tokens_per_sec', 0.0):.2f} tok/s · {data.get('tokens_generated', 0)} Tokens · {model_file.name}",
            }
        except Exception as exc:
            return {"ok": False, "error": redact_secrets(str(exc))}
        finally:
            try:
                tmp_prompt.unlink(missing_ok=True)
            except Exception:
                pass

    if mode == "provider":
        pid = str(payload.get("provider_id", "openrouter")).strip()
        pmodel = str(payload.get("gateway_model", "")).strip() or None
        try:
            from providers.adapters.factory import create_adapter
            from providers.auth.credential_store import CredentialStore

            cred = CredentialStore(services.root_dir / ".exynova" / "secrets.dpapi.json")
            adapter = create_adapter(pid, credential_store=cred)
            resp = adapter.chat(
                messages=[{"role": "system", "content": skill_lines}, {"role": "user", "content": prompt}],
                model=pmodel,
            )
            return {
                "ok": True,
                "mode": "provider",
                "persona": persona,
                "thought": f"Provider {resp.provider_id} | {resp.model}",
                "reply": resp.text,
                "meta": f"{resp.provider_id} · {resp.model} · {resp.latency_ms:.0f} ms",
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": redact_secrets(str(exc))}

    if mode == "gateway":
        gw_url = str(payload.get("gateway_url", "")).strip()
        gw_key = str(payload.get("gateway_key", "")).strip()
        gw_model = str(payload.get("gateway_model", "gpt-4o-mini")).strip() or "gpt-4o-mini"
        parsed_gw = urllib.parse.urlparse(gw_url)
        if parsed_gw.scheme not in ("http", "https") or not parsed_gw.netloc:
            return {"ok": False, "error": "Gateway URL must use http:// or https:// with a valid host"}

        sys_prompt = (
            f"You are {persona} in ExyNova Lab v2 Desktop (Exynos 1580 / S5E8855 / Xclipse 540).\n"
            f"Active Skills:\n{skill_lines}"
        )
        is_anthropic = ("anthropic" in gw_url) or gw_url.endswith("/messages")
        headers = {"Content-Type": "application/json"}
        if is_anthropic:
            if gw_key:
                headers["x-api-key"] = gw_key
            headers["anthropic-version"] = "2023-06-01"
            body_obj = {
                "model": gw_model,
                "max_tokens": 512,
                "system": sys_prompt,
                "messages": [{"role": "user", "content": prompt}],
            }
        else:
            if gw_key:
                headers["Authorization"] = f"Bearer {gw_key}"
            body_obj = {
                "model": gw_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
            }

        req = urllib.request.Request(
            gw_url,
            data=json.dumps(body_obj).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8", "replace")
            data = json.loads(raw)
            content = ""
            thought = ""
            if "choices" in data and data["choices"]:
                msg = data["choices"][0].get("message", {})
                content = msg.get("content", "") or data["choices"][0].get("text", "")
                thought = msg.get("reasoning_content", "")
            elif "content" in data and isinstance(data["content"], list) and data["content"]:
                content = data["content"][0].get("text", "")
            else:
                content = data.get("reply") or data.get("response") or raw
            if "<think>" in content and "</think>" in content:
                s = content.index("<think>")
                e = content.index("</think>")
                thought = content[s + 7 : e].strip()
                content = (content[:s] + content[e + 8 :]).strip()
            return {
                "ok": True,
                "mode": "gateway",
                "persona": persona,
                "thought": thought,
                "reply": content,
                "meta": f"Gateway HTTP 200 · {gw_model} · {len(enabled_skills)} skills",
            }
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", "replace")
            return {"ok": False, "error": f"HTTP {he.code}: {err_body}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # Local telemetry-grounded mode (never fabricates metrics)
    app_report = _read_json_safe(services.app_report_file) or {}
    bench = _read_json_safe(services.bench_results_file) or {}
    probe = app_report.get("probe", {})
    vk = probe.get("vulkan", {})
    enn = probe.get("enn", {})
    gpu_bench = app_report.get("gpu_bench", {})
    npu_test = app_report.get("npu_test", {})

    thought = (
        f"Persona={persona} | Active Skills={len(enabled_skills)} "
        f"({', '.join(s['id'] for s in enabled_skills)})\n"
        f"Grounded strictly on local_artifacts telemetry (no synthetic benchmark numbers)."
    )
    reply_lines = [
        f"Prompt received in Local Telemetry Mode ({persona}): \"{prompt}\"",
        "",
        "Observed Galaxy A56 (S5E8855) Telemetry Snapshot:",
        f"- Vulkan GPU: {vk.get('device', 'N/A')} | subgroup={vk.get('subgroup_size', 'N/A')} | LDS={vk.get('shared_mem_bytes', 'N/A')} B | {gpu_bench.get('gpu_gflops', bench.get('gpu_gflops', 'N/A'))} GFLOPS (P50 {gpu_bench.get('gpu_p50_us', bench.get('gpu_p50_us', 'N/A'))} us)",
        f"- ENN NPU: {enn.get('version', 'N/A')} ({enn.get('status', 'N/A')}) | Model exec={npu_test.get('exec_ms', 'N/A')} ms | ret={npu_test.get('ret_name', 'N/A')}",
        f"- Active Skills ({len(enabled_skills)}): {', '.join(s['id'] for s in enabled_skills) or 'none'}",
        "",
        "Switch to External Gateway mode + API Config to send full generative prompts to OpenAI / Anthropic / DeepSeek / DroidRoute with these Skills injected.",
    ]
    return {
        "ok": True,
        "mode": "local",
        "persona": persona,
        "thought": thought,
        "reply": "\n".join(reply_lines),
        "meta": f"Local Telemetry · {len(enabled_skills)} skills active",
    }


def _read_json_safe(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
