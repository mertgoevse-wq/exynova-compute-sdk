"""Phase 2 tests: 16-provider registry, DPAPI store, adapters (local loopback mocks), native CLI, and Node MCP bridge.

NOTE: HTTP adapter tests use a local loopback `http.server.ThreadingHTTPServer` fixture to verify
protocol encoding, SSE parsing, tool-call normalization, PKCE exchange, and error classification.
These local loopback fixture tests do NOT constitute external live cloud verification.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Any, Iterator
import unittest
from unittest import mock
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.v1 import load_schema, validate_against_schema  # noqa: E402
from providers import (  # noqa: E402
    PROVIDER_CATALOG,
    CredentialStore,
    ProviderError,
    build_openrouter_auth_url,
    create_adapter,
    exchange_openrouter_code,
    get_provider,
    list_providers,
)
from providers.adapters import (  # noqa: E402
    RpmRateTracker,
    to_gemini_contents,
    to_gemini_tools,
)
from providers.auth import ENV_VAR_MAP  # noqa: E402


class _LoopbackFixtureState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.next_status: int | None = None
        self.next_body: dict[str, Any] | None = None


def _make_handler(state: _LoopbackFixtureState) -> type[BaseHTTPRequestHandler]:
    class LoopbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _record(self, body_bytes: bytes) -> None:
            parsed_url = urllib.parse.urlparse(self.path)
            state.requests.append(
                {
                    "method": self.command,
                    "path": parsed_url.path,
                    "query": parsed_url.query,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body_bytes.decode("utf-8", errors="replace"),
                }
            )

        def _send_json(self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._record(b"")
            if state.next_status is not None:
                code = state.next_status
                body = state.next_body or {"error": "forced"}
                state.next_status = None
                state.next_body = None
                self._send_json(code, body)
                return

            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/v1/models":
                if "isFree=true" in parsed.query:
                    self._send_json(
                        200,
                        {
                            "data": [
                                {"id": "kilo/free-coder:free", "name": "Free Coder", "isFree": True}
                            ]
                        },
                    )
                    return
                self._send_json(
                    200,
                    {
                        "data": [
                            {
                                "id": "auto/best-free",
                                "name": "Auto Best Free",
                                "context_length": 32768,
                                "pricing": {"prompt": "0", "completion": "0"},
                                "supported_parameters": ["tools"],
                            },
                            {
                                "id": "pro/model-paid",
                                "name": "Paid Model",
                                "context_length": 128000,
                                "pricing": {"prompt": "0.001", "completion": "0.002"},
                            },
                        ]
                    },
                )
                return

            if parsed.path == "/v1beta/models":
                self._send_json(
                    200,
                    {
                        "models": [
                            {
                                "name": "models/gemini-2.5-flash",
                                "displayName": "Gemini 2.5 Flash",
                                "inputTokenLimit": 1048576,
                                "supportedGenerationMethods": ["generateContent"],
                            }
                        ]
                    },
                )
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            self._record(raw_body)

            if state.next_status is not None:
                code = state.next_status
                body = state.next_body or {"error": "forced"}
                state.next_status = None
                state.next_body = None
                extra = {"Retry-After": "12"} if code == 429 else None
                self._send_json(code, body, extra_headers=extra)
                return

            parsed = urllib.parse.urlparse(self.path)
            payload = json.loads(raw_body.decode("utf-8") or "{}")

            if parsed.path == "/api/v1/auth/keys":
                self._send_json(
                    200,
                    {
                        "key": "sk-or-v1-loopback-test-key-0001",
                        "user_id": "test-user",
                    },
                )
                return

            if parsed.path == "/v1/chat/completions":
                if payload.get("stream"):
                    events = [
                        {
                            "id": "chunk-1",
                            "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
                        },
                        {
                            "id": "chunk-2",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "content": "ExyNova",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_abc",
                                                "function": {"name": "get_status", "arguments": '{"target":'},
                                            }
                                        ],
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": "chunk-3",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {"index": 0, "function": {"arguments": '"gpu"}'}}
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                        },
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for ev in events:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    return

                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-1",
                        "model": payload.get("model", "auto/best-free"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": '{"city":"Berlin"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
                    },
                )
                return

            if parsed.path.endswith(":generateContent"):
                self._send_json(
                    200,
                    {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {"text": "Checking telemetry."},
                                        {"functionCall": {"name": "read_probe", "args": {"unit": "npu"}}},
                                    ],
                                },
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 11,
                            "candidatesTokenCount": 6,
                            "totalTokenCount": 17,
                        },
                    },
                )
                return

            if parsed.path.endswith(":streamGenerateContent"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev1 = {"candidates": [{"content": {"parts": [{"text": "Hi "}]}}]}
                ev2 = {
                    "candidates": [
                        {"content": {"parts": [{"text": "Gemini"}]}, "finishReason": "STOP"}
                    ],
                    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
                }
                self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(ev2)}\n\n".encode("utf-8"))
                return

            self._send_json(404, {"error": "unknown_route"})

    return LoopbackHandler


@contextmanager
def _local_http_server() -> Iterator[tuple[str, _LoopbackFixtureState]]:
    state = _LoopbackFixtureState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


class Phase2ProvidersTest(unittest.TestCase):
    def test_all_16_providers_registered_and_match_contract_schema(self) -> None:
        expected_ids = {
            "omniroute",
            "antigravity-cli",
            "openrouter",
            "kilo",
            "groq",
            "nvidia-nim",
            "orcarouter",
            "bazaarlink",
            "llm7",
            "bynara",
            "bluesminds",
            "agentrouter",
            "gemini-api",
            "huggingface",
            "custom-http",
            "exynova-native",
        }
        self.assertEqual(len(PROVIDER_CATALOG), 16)
        self.assertEqual(set(PROVIDER_CATALOG.keys()), expected_ids)

        schema = load_schema("provider_profile")
        for spec in list_providers():
            errs = validate_against_schema(spec.to_contract_profile(), schema)
            self.assertEqual(errs, [], msg=f"{spec.provider_id} schema errors: {errs}")

        omni = get_provider("omniroute")
        self.assertEqual(omni.base_url, "http://127.0.0.1:20128/v1")
        self.assertEqual(omni.models_url, "http://127.0.0.1:20128/v1/models")
        self.assertEqual(omni.auth_modes, ("none", "bearer_token"))
        self.assertEqual(omni.default_model, "auto/best-free")

        agy = get_provider("antigravity-cli")
        self.assertEqual(agy.protocol, "custom_http")
        self.assertEqual(agy.transport, "antigravity_cli")

        nim = get_provider("nvidia-nim")
        self.assertEqual(nim.rpm_limit, 40)

        agentrouter = get_provider("agentrouter")
        self.assertEqual(agentrouter.verification_status, "BLOCKED")
        self.assertIn("no client header spoofing", agentrouter.notes.lower())

    def test_dpapi_credential_store_roundtrip_env_override_and_secret_free_listing(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k not in ENV_VAR_MAP.values()}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with tempfile.TemporaryDirectory() as tmp:
                store_file = Path(tmp) / "secrets.dpapi.json"
                store = CredentialStore(store_path=store_file)
                secret_val = "sk-or-v1-test-secret-value-9999"
                store.set_key("openrouter", secret_val)

                raw_disk = store_file.read_text(encoding="utf-8")
                self.assertNotIn(secret_val, raw_disk)
                self.assertEqual(store.get_key("openrouter"), secret_val)

                if os.name == "nt":
                    disk_json = json.loads(raw_disk)
                    self.assertEqual(
                        disk_json["entries"]["openrouter"]["protection"], "windows_dpapi"
                    )

                listed = store.list_configured()
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["provider_id"], "openrouter")
                self.assertEqual(listed[0]["source"], "dpapi_store")
                self.assertNotIn(secret_val, json.dumps(listed))
                self.assertNotIn("sk-or-v1", json.dumps(listed))

                os.environ["NVIDIA_API_KEY"] = "nvapi-env-override-123456"
                self.assertEqual(store.get_key("nvidia-nim"), "nvapi-env-override-123456")
                listed_with_env = {e["provider_id"]: e for e in store.list_configured()}
                self.assertEqual(listed_with_env["nvidia-nim"]["source"], "env")
                self.assertNotIn("nvapi-env-override", json.dumps(listed_with_env))

                self.assertTrue(store.delete_key("openrouter"))
                self.assertIsNone(store.get_key("openrouter"))
                self.assertIn("agentrouter", ENV_VAR_MAP)

    def test_openrouter_oauth_pkce_s256_and_exchange_loopback(self) -> None:
        req = build_openrouter_auth_url("http://127.0.0.1:43210/callback")
        self.assertEqual(req.code_challenge_method, "S256")
        expected_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(req.code_verifier.encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        self.assertEqual(req.code_challenge, expected_challenge)
        parsed = urllib.parse.urlparse(req.auth_url)
        qs = urllib.parse.parse_qs(parsed.query)
        self.assertEqual(qs["code_challenge_method"], ["S256"])
        self.assertEqual(qs["code_challenge"], [expected_challenge])
        self.assertEqual(qs["callback_url"], ["http://127.0.0.1:43210/callback"])

        clean_env = {k: v for k, v in os.environ.items() if k not in ENV_VAR_MAP.values()}
        with mock.patch.dict(os.environ, clean_env, clear=True), _local_http_server() as (
            base_url,
            state,
        ):
            exchanged = exchange_openrouter_code(
                code="auth-code-123",
                code_verifier=req.code_verifier,
                endpoint=f"{base_url}/api/v1/auth/keys",
            )
            self.assertEqual(exchanged["key"], "sk-or-v1-loopback-test-key-0001")
            sent = json.loads(state.requests[-1]["body"])
            self.assertEqual(sent["code"], "auth-code-123")
            self.assertEqual(sent["code_verifier"], req.code_verifier)
            self.assertEqual(sent["code_challenge_method"], "S256")

    def test_openai_compat_models_tool_calls_sse_errors_and_rpm_tracker(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k not in ENV_VAR_MAP.values()}
        with mock.patch.dict(os.environ, clean_env, clear=True), _local_http_server() as (
            base_url,
            state,
        ):
            with tempfile.TemporaryDirectory() as tmp:
                store = CredentialStore(Path(tmp) / "secrets.dpapi.json")
                store.set_key("openrouter", "sk-or-v1-mock-token-1234")
                adapter = create_adapter(
                    "openrouter", credential_store=store, base_url=f"{base_url}/v1"
                )

                models = adapter.fetch_models()
                self.assertEqual(len(models), 2)
                self.assertTrue(models[0].is_free)
                self.assertFalse(models[1].is_free)
                self.assertEqual(models[0].context_length, 32768)
                self.assertIn("tools", models[0].capabilities)

                kilo = create_adapter("kilo", credential_store=store, base_url=f"{base_url}/v1")
                free_kilo = kilo.fetch_models(free_only=True)
                self.assertEqual(len(free_kilo), 1)
                self.assertEqual(free_kilo[0].id, "kilo/free-coder:free")

                tools = [
                    {
                        "name": "get_weather",
                        "description": "Fetch weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    }
                ]
                resp = adapter.chat(
                    messages=[{"role": "user", "content": "Weather in Berlin?"}],
                    model="auto/best-free",
                    tools=tools,
                    stream=False,
                )
                self.assertEqual(len(resp.tool_calls), 1)
                self.assertEqual(resp.tool_calls[0].name, "get_weather")
                self.assertEqual(resp.tool_calls[0].arguments, {"city": "Berlin"})

                chunks = list(
                    adapter.chat(
                        messages=[{"role": "user", "content": "Stream"}],
                        model="auto/best-free",
                        stream=True,
                    )
                )
                self.assertEqual("".join(c.delta_text for c in chunks), "Hello ExyNova")
                final_calls = [tc for c in chunks for tc in c.tool_calls]
                self.assertEqual(len(final_calls), 1)
                self.assertEqual(final_calls[0].name, "get_status")
                self.assertEqual(final_calls[0].arguments, {"target": "gpu"})

                # AgentRouter honest 401 & zero header spoofing check
                agentrouter = create_adapter(
                    "agentrouter",
                    credential_store=store,
                    base_url=f"{base_url}/v1",
                    api_key="ar-key-123",
                )
                state.next_status = 401
                state.next_body = {"error": "unauthorized client detected"}
                with self.assertRaises(ProviderError) as ctx401:
                    agentrouter.chat(messages=[{"role": "user", "content": "hi"}], model="claude")
                self.assertEqual(ctx401.exception.status_code, 401)
                self.assertEqual(ctx401.exception.error_kind, "auth_unauthorized")
                self.assertIn("does not spoof client headers", ctx401.exception.message)
                sent_headers = state.requests[-1]["headers"]
                self.assertEqual(sent_headers.get("user-agent"), "ExyNova/0.1")
                self.assertNotIn("anthropic-beta", sent_headers)

                # 402 / 403 / 429 classification
                for code, expected_kind in (
                    (402, "payment_required"),
                    (403, "forbidden"),
                    (429, "rate_limited"),
                ):
                    state.next_status = code
                    state.next_body = {"error": expected_kind}
                    with self.assertRaises(ProviderError) as err_ctx:
                        adapter.fetch_models()
                    self.assertEqual(err_ctx.exception.error_kind, expected_kind)
                    self.assertEqual(err_ctx.exception.status_code, code)

            # Client-side RPM tracker
            tracker = RpmRateTracker(rpm_limit=2, window_seconds=60.0)
            tracker.acquire("nvidia-nim")
            tracker.acquire("nvidia-nim")
            self.assertEqual(tracker.remaining(), 0)
            with self.assertRaises(ProviderError) as rpm_ctx:
                tracker.acquire("nvidia-nim", wait=False)
            self.assertEqual(rpm_ctx.exception.error_kind, "rate_limited")

    def test_gemini_tool_declarations_and_loopback_chat_stream(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_probe",
                    "description": "Read device hardware probe",
                    "parameters": {"type": "object", "properties": {"unit": {"type": "string"}}},
                },
            }
        ]
        gem_tools = to_gemini_tools(tools)
        self.assertEqual(gem_tools[0]["functionDeclarations"][0]["name"], "read_probe")

        sys_inst, contents = to_gemini_contents(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Check NPU."},
            ]
        )
        self.assertEqual(sys_inst, {"parts": [{"text": "Be concise."}]})
        self.assertEqual(contents[0]["role"], "user")

        clean_env = {k: v for k, v in os.environ.items() if k not in ENV_VAR_MAP.values()}
        with mock.patch.dict(os.environ, clean_env, clear=True), _local_http_server() as (
            base_url,
            state,
        ):
            with tempfile.TemporaryDirectory() as tmp:
                store = CredentialStore(Path(tmp) / "secrets.dpapi.json")
                store.set_key("gemini-api", "AIzaMockLoopbackKey1234567890")
                gemini = create_adapter(
                    "gemini-api", credential_store=store, base_url=f"{base_url}/v1beta"
                )
                models = gemini.fetch_models()
                self.assertEqual(models[0].id, "gemini-2.5-flash")
                self.assertEqual(
                    state.requests[-1]["headers"].get("x-goog-api-key"),
                    "AIzaMockLoopbackKey1234567890",
                )

                resp = gemini.chat(
                    messages=[
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Run probe"},
                    ],
                    model="gemini-2.5-flash",
                    tools=tools,
                    stream=False,
                )
                self.assertEqual(resp.text, "Checking telemetry.")
                self.assertEqual(len(resp.tool_calls), 1)
                self.assertEqual(resp.tool_calls[0].name, "read_probe")
                self.assertEqual(resp.tool_calls[0].arguments, {"unit": "npu"})
                self.assertEqual(resp.usage["total_tokens"], 17)

                chunks = list(
                    gemini.chat(
                        messages=[{"role": "user", "content": "Stream"}],
                        model="gemini-2.5-flash",
                        stream=True,
                    )
                )
                self.assertEqual("".join(c.delta_text for c in chunks), "Hi Gemini")

    def test_exynova_native_offline_stories15m_q4_0(self) -> None:
        cli_path = ROOT / "build-host" / "Release" / "exynova_cli.exe"
        model_path = ROOT / "local_artifacts" / "models" / "stories15m_q4_0.exyllm"
        if not cli_path.is_file() or not model_path.is_file():
            self.skipTest("exynova_cli.exe or stories15m_q4_0.exyllm not present")

        native = create_adapter("exynova-native", cli_path=cli_path, backend="cpu")
        models = native.fetch_models()
        model_ids = {m.id for m in models}
        self.assertIn("stories15m_q4_0", model_ids)

        resp = native.chat(
            messages=[{"role": "user", "content": "Once upon a time"}],
            model="stories15m_q4_0",
            max_tokens=8,
        )
        self.assertTrue(len(resp.text.strip()) > 0)
        self.assertEqual(resp.usage["completion_tokens"], 8)
        self.assertGreater(resp.usage["tokens_per_sec"], 0.0)

    def test_node_v24_mcp_stdio_bridge(self) -> None:
        server_script = ROOT / "apps" / "node_bridge" / "exynova-mcp-server.mjs"
        self.assertTrue(server_script.is_file())

        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test"}},
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "exynova_list_providers", "arguments": {"include_blocked": False}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "exynova_validate_path", "arguments": {"path": "../../etc/passwd"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "exynova_hardware_summary", "arguments": {}},
            },
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            ["node", str(server_script)],
            input=stdin_payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(ROOT),
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")

        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        by_id = {resp["id"]: resp for resp in responses}

        self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "exynova-mcp-bridge")
        self.assertEqual(by_id[2]["result"], {})

        tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {"exynova_list_providers", "exynova_validate_path", "exynova_hardware_summary"},
        )

        list_res = json.loads(by_id[4]["result"]["content"][0]["text"])
        self.assertEqual(list_res["count"], 15)  # 16 minus BLOCKED agentrouter

        val_res = json.loads(by_id[5]["result"]["content"][0]["text"])
        self.assertFalse(val_res["safe"])
        self.assertEqual(val_res["reason"], "workspace_escape_blocked")

        hw_res = json.loads(by_id[6]["result"]["content"][0]["text"])
        self.assertTrue(hw_res["sources"]["state_json_present"])
        self.assertTrue(hw_res["sources"]["phase0_hardware_audit_present"])
        self.assertEqual(hw_res["target_device"]["model"], "SM-A566B")


if __name__ == "__main__":
    unittest.main()
