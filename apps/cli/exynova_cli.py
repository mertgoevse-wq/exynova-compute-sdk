"""Unified ExyNova CLI (Phase 1–3): doctor, providers, chat, code, resume, benchmark, serve."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.v1 import redact_secrets  # noqa: E402
from harness.core.session_store import SessionStore  # noqa: E402


def _cmd_doctor() -> int:
    def _ver(cmd: list[str]) -> str:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
            line = (p.stdout or p.stderr or "").strip().splitlines()
            return line[0] if line else f"rc={p.returncode}"
        except Exception as exc:  # noqa: BLE001
            return f"missing ({exc})"

    def _adb_status() -> str:
        try:
            p = subprocess.run(["adb", "devices", "-l"], capture_output=True, text=True, timeout=8)
            attached: list[str] = []
            for raw in p.stdout.splitlines()[1:]:
                s = raw.strip()
                if not s:
                    continue
                parts = s.split()
                state = parts[1] if len(parts) >= 2 else "unknown"
                model = next((tok.split(":", 1)[1] for tok in parts if tok.startswith("model:")), "unknown")
                attached.append(f"{model} ({state})")
            return f"connected ({len(attached)}): {', '.join(attached)}" if attached else "no device attached"
        except Exception as exc:  # noqa: BLE001
            return f"unavailable ({exc})"

    total, used, free = shutil.disk_usage(ROOT)
    rust_guard = ROOT / "harness" / "rust" / "target" / "release" / "exynova-guard.exe"
    host_cli = ROOT / "build-host" / "Release" / "exynova_cli.exe"
    node_mcp = ROOT / "apps" / "node_bridge" / "exynova-mcp-server.mjs"

    report: dict[str, Any] = {
        "workspace": str(ROOT),
        "disk_free_gb": round(free / (1024**3), 2),
        "python": sys.version.split()[0],
        "node": _ver(["node", "--version"]),
        "rustc": _ver(["rustc", "--version"]),
        "cargo": _ver(["cargo", "--version"]),
        "ffmpeg": _ver(["ffmpeg", "-version"]),
        "sqlite3": _ver(["sqlite3", "--version"]),
        "agy_cli": _ver(["agy", "--version"]),
        "exynova_guard_bin": str(rust_guard) if rust_guard.is_file() else "not_built",
        "exynova_cpp_cli": str(host_cli) if host_cli.is_file() else "not_built",
        "node_mcp_server": str(node_mcp) if node_mcp.is_file() else "missing",
        "adb": _adb_status(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_providers(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from providers.adapters.base import ProviderError
    from providers.adapters.factory import create_adapter
    from providers.auth.credential_store import CredentialStore, build_openrouter_auth_url
    from providers.registry.catalog import list_providers

    cred = CredentialStore(ROOT / ".exynova" / "secrets.dpapi.json")
    if args.prov_cmd == "list":
        configured_ids = {item["provider_id"] for item in cred.list_configured()}
        for spec in list_providers():
            mark = "✓ KEY/LOCAL" if (spec.provider_id in configured_ids or "none" in spec.auth_modes) else "· NO KEY   "
            print(f"{spec.provider_id:18s} | {mark} | {spec.protocol:23s} | {spec.base_url or '(cli/local)'}")
        return 0

    if args.prov_cmd == "set-key":
        secret = args.key or getpass.getpass(f"API-Key für {args.provider_id}: ")
        cred.set_key(args.provider_id, secret.strip())
        print(f"Key für {args.provider_id} verschlüsselt gespeichert (DPAPI / lokale Store-Datei).")
        return 0

    if args.prov_cmd == "openrouter-pkce":
        pkce = build_openrouter_auth_url(args.callback_url)
        print(json.dumps({"auth_url": pkce.auth_url, "code_verifier": pkce.code_verifier}, indent=2))
        return 0

    if args.prov_cmd == "fetch":
        try:
            adapter = create_adapter(args.provider_id, credential_store=cred)
            models = adapter.fetch_models(timeout=20.0)
            payload = {
                "ok": True,
                "provider_id": args.provider_id,
                "count": len(models),
                "models": [asdict(m) for m in models[: args.limit]],
            }
            if args.json:
                print(redact_secrets(json.dumps(payload, indent=2, ensure_ascii=False)))
            else:
                print(f"Provider: {args.provider_id} | ok=True | Modelle={len(models)}")
                for m in models[: args.limit]:
                    free_tag = "[FREE]" if m.is_free else "      "
                    avail_tag = "✓" if m.available else "✗"
                    print(f"  {avail_tag} {free_tag} {m.id}")
            return 0
        except (ProviderError, KeyError, Exception) as exc:  # noqa: BLE001
            err_payload = {
                "ok": False,
                "provider_id": args.provider_id,
                "status_code": getattr(exc, "status_code", None),
                "error_kind": getattr(exc, "error_kind", type(exc).__name__),
                "error": redact_secrets(str(exc)),
            }
            if args.json:
                print(json.dumps(err_payload, indent=2, ensure_ascii=False))
            else:
                print(f"Provider: {args.provider_id} | ok=False | {err_payload['error']}")
            return 1

    if args.prov_cmd == "test":
        adapter = create_adapter(args.provider_id, credential_store=cred)
        res = adapter.health_check(timeout=15.0)
        print(redact_secrets(json.dumps(res, indent=2, ensure_ascii=False)))
        return 0 if res.get("ok") else 1

    return 1


def _canonical_to_provider_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", [])
        if role == "tool":
            for blk in content:
                if blk.get("type") == "tool_result":
                    converted.append(
                        {
                            "role": "tool",
                            "tool_call_id": blk.get("tool_call_id", ""),
                            "name": blk.get("tool_name", ""),
                            "content": blk.get("text", ""),
                        }
                    )
            continue
        text_parts = [str(b.get("text", "")) for b in content if b.get("type") in ("text", "reasoning") and b.get("text")]
        tool_calls = [
            {
                "id": b.get("tool_call_id", ""),
                "type": "function",
                "function": {"name": b.get("tool_name", ""), "arguments": json.dumps(b.get("arguments", {}))},
            }
            for b in content
            if b.get("type") == "tool_call"
        ]
        entry: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
        if tool_calls:
            entry["tool_calls"] = tool_calls
        converted.append(entry)
    return converted


def _cmd_chat_or_code(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from harness.agent_loop.loop import ExyNovaAgent, ModelTurnResponse
    from harness.core.event_bus import EventBus
    from harness.core.policy import PolicyEngine
    from harness.core.types import ToolCall as CoreToolCall
    from harness.tools import ToolRegistry, register_coding_tools
    from providers.adapters.base import ProviderError
    from providers.adapters.factory import create_adapter
    from providers.auth.credential_store import CredentialStore

    cred = CredentialStore(ROOT / ".exynova" / "secrets.dpapi.json")
    adapter = create_adapter(args.provider, credential_store=cred)

    if args.cmd == "chat":
        try:
            resp = adapter.chat(
                messages=[{"role": "user", "content": args.prompt}],
                model=args.model,
                max_tokens=args.max_tokens,
            )
            print(redact_secrets(json.dumps({"ok": True, **asdict(resp)}, indent=2, ensure_ascii=False)))
            return 0
        except ProviderError as exc:
            print(redact_secrets(json.dumps({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False)))
            return 1

    # code subcommand: run full ExyNovaAgent 16-step loop
    class AdapterInvoker:
        def invoke(self, messages, tools, model_choice, on_delta=None):
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
            resp = adapter.chat(
                messages=_canonical_to_provider_messages(messages),
                model=args.model or adapter.spec.default_model,
                tools=openai_tools,
            )
            if on_delta is not None and resp.text:
                on_delta(resp.text)
            usage = resp.usage or {}
            return ModelTurnResponse(
                text=resp.text,
                tool_calls=[CoreToolCall(tc.id, tc.name, tc.arguments) for tc in resp.tool_calls],
                input_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
                output_tokens=int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
                provider_id=resp.provider_id,
                model_id=resp.model,
            )

    store = SessionStore(ROOT / ".exynova" / "sessions" / "exynova.db")
    bus = EventBus(ROOT / ".exynova" / "events.jsonl")
    reg = ToolRegistry()
    register_coding_tools(reg, ROOT, ROOT)
    policy = PolicyEngine(str(ROOT), autonomy_mode=args.autonomy, inside_authorized_sandbox=False)
    agent = ExyNovaAgent(str(ROOT), store, reg, policy, AdapterInvoker(), event_bus=bus)
    res = agent.run(args.prompt)
    print(redact_secrets(json.dumps({"status": res.status, "session_id": res.session_id, "final_text": res.final_text, "steps": res.steps_taken, "error": res.error}, indent=2, ensure_ascii=False)))
    return 0 if res.status == "completed" else 1


def _cmd_resume(args: argparse.Namespace) -> int:
    store = SessionStore(ROOT / ".exynova" / "sessions" / "exynova.db")
    sess = store.get_session(args.session_id)
    cp = store.load_latest_checkpoint(args.session_id)
    print(json.dumps({"session": sess, "latest_checkpoint": cp}, indent=2, ensure_ascii=False))
    return 0 if sess else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from api.server import start_server

    srv = start_server(host="127.0.0.1", port=args.port, workspace_root=ROOT)
    print(f"ExyNova Control API läuft auf http://127.0.0.1:{srv.server_address[1]}")
    print("Bearer-Token (nicht weitergeben!):", srv.auth_token)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nServer beendet.")
    return 0


def _cmd_rea(args: argparse.Namespace) -> int:
    from tools.rea_inspect import format_rea_markdown, inspect_artifact

    rep = inspect_artifact(args.path, verify=bool(args.verify))
    rendered = (
        format_rea_markdown(rep)
        if args.out_format == "markdown"
        else json.dumps(rep, indent=2, ensure_ascii=False, default=str)
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote REA {args.out_format} report to {out_path}")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="exynova", description="ExyNova Universal Agent Harness CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect Host, Rust, Node, C++, Android A56 & CLI readiness")

    sp = sub.add_parser("providers", help="Manage and query all 16 ExyNova providers")
    psub = sp.add_subparsers(dest="prov_cmd", required=True)
    psub.add_parser("list")
    pf = psub.add_parser("fetch")
    pf.add_argument("provider_id")
    pf.add_argument("--limit", type=int, default=40)
    pf.add_argument("--json", action="store_true")
    pt = psub.add_parser("test")
    pt.add_argument("provider_id")
    pt.add_argument("--model", default=None)
    pk = psub.add_parser("set-key")
    pk.add_argument("provider_id")
    pk.add_argument("--key", default=None)
    ppk = psub.add_parser("openrouter-pkce")
    ppk.add_argument("--callback-url", default="http://127.0.0.1:8770/oauth/callback")

    sc = sub.add_parser("chat", help="Send a prompt through any configured provider/local model")
    sc.add_argument("--provider", default="exynova-native")
    sc.add_argument("--model", default=None)
    sc.add_argument("--max-tokens", type=int, default=256)
    sc.add_argument("prompt")

    scd = sub.add_parser("code", help="Run ExyNovaAgent 16-step coding loop via a provider")
    scd.add_argument("--provider", default="omniroute")
    scd.add_argument("--model", default=None)
    scd.add_argument("--autonomy", default="hybrid", choices=["manual", "hybrid", "autonomous"])
    scd.add_argument("prompt")

    sr = sub.add_parser("resume", help="Inspect latest checkpoint for a session")
    sr.add_argument("session_id")

    ss = sub.add_parser("serve", help="Start hardened localhost ExyNova Control API")
    ss.add_argument("--port", type=int, default=8770)

    sb = sub.add_parser("benchmark", help="Run host + A56 hardware ablation audit")
    sb.set_defaults(is_bench=True)

    srea = sub.add_parser("rea", help="Reverse-engineer and inspect .gguf, .safetensors, .exyllm, or .nnc artifacts")
    srea.add_argument("path", help="Path to model/container file or directory")
    srea.add_argument("--format", dest="out_format", choices=["json", "markdown"], default="json", help="Report format")
    srea.add_argument("-o", "--out", default=None, help="Optional output file path")
    srea.add_argument("--verify", action="store_true", help="Verify .exyllm v4 SHA-256 and section CRCs")

    sub.add_parser(
        "compile",
        add_help=False,
        help="Compile an HF/GGUF LLM into one .exyllm v4 for GPU/NPU execution",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "compile":
        from compiler.exynova_compile.cli import main as compile_main

        rest = argv[1:]
        if not rest or rest[0] not in {"compile", "repack", "inspect", "verify"}:
            rest = ["compile", *rest]
        return compile_main(rest)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "compile":
        from compiler.exynova_compile.cli import main as compile_main

        return compile_main([])
    if args.cmd == "doctor":
        return _cmd_doctor()
    if args.cmd == "providers":
        return _cmd_providers(args)
    if args.cmd in ("chat", "code"):
        return _cmd_chat_or_code(args)
    if args.cmd == "resume":
        return _cmd_resume(args)
    if args.cmd == "serve":
        return _cmd_serve(args)
    if args.cmd == "rea":
        return _cmd_rea(args)
    if args.cmd == "benchmark":
        proc = subprocess.run([sys.executable, str(ROOT / "tools" / "phase0_hardware_audit.py")], cwd=str(ROOT))
        return proc.returncode
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
