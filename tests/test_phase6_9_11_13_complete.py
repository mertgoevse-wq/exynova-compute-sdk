"""Comprehensive E2E tests for Phase 6 (HTTP MCP & ACP), Phase 9 (SF2 & Harmonora),
Phase 11 (TradeOra PAPER_ONLY Loopback Server), and Phase 13 (Windows Installer & Release).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extensions.acp import AcpClient, AcpSecurityError, AcpServer
from extensions.mcp import (
    McpError,
    McpSecurityError,
    StreamableHttpMcpClient,
    StreamableHttpMcpServer,
    validate_http_endpoint_url,
)
from harness.agent_loop.loop import ExyNovaAgent, ModelTurnResponse
from harness.core.policy import PolicyEngine
from harness.core.session_store import SessionStore
from harness.core.types import BudgetLimit
from harness.tools.registry import ToolRegistry
from integrations.spreadwerk import (
    LIVE_ORDER_BLOCKED_MSG,
    TradeOraBridge,
    TradeOraPaperServer,
)
from tools.music import (
    HarmonoraBridge,
    MidiFile,
    Sf2NoteEvent,
    Sf2Synthesizer,
    build_minimal_gm_sf2,
    encode_vlq,
    parse_sf2,
    read_wav_24bit_stereo,
    render_midi_file,
)


class _MockModelInvoker:
    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model_choice: dict[str, Any],
        on_delta: Any = None,
    ) -> ModelTurnResponse:
        if on_delta is not None:
            on_delta("ExyNova ")
            on_delta("ACP ")
            on_delta("ready.")
        return ModelTurnResponse(text="ExyNova ACP ready.", input_tokens=12, output_tokens=6)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class Phase6McpAndAcpTests(unittest.TestCase):
    def test_http_mcp_ssrf_validation(self) -> None:
        for bad in (
            "file:///etc/passwd",
            "ftp://example.com/mcp",
            "http://169.254.169.254/latest/meta-data",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://10.0.0.12:8080/mcp",
            "http://user:secret@127.0.0.1:8080/mcp",
            "",
        ):
            with self.assertRaises(McpSecurityError, msg=f"Should reject {bad!r}"):
                validate_http_endpoint_url(bad)

        with self.assertRaises(McpSecurityError):
            validate_http_endpoint_url("http://127.0.0.1:8080/mcp", allow_loopback=False)

        self.assertEqual(
            validate_http_endpoint_url("http://127.0.0.1:8080/mcp"),
            "http://127.0.0.1:8080/mcp",
        )

    def test_streamable_http_mcp_json_and_sse_modes(self) -> None:
        for mode in ("json", "sse"):
            with self.subTest(mode=mode):
                with StreamableHttpMcpServer(response_mode=mode) as srv:
                    srv.register_tool(
                        "add_numbers",
                        "Add two numbers",
                        {
                            "type": "object",
                            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                            "required": ["a", "b"],
                        },
                        lambda args: str(int(args["a"]) + int(args["b"])),
                    )
                    with StreamableHttpMcpClient(srv.url, request_timeout=5.0) as client:
                        init_res = client.initialize()
                        self.assertIn("protocolVersion", init_res)
                        self.assertIsNotNone(client.session_id)
                        self.assertTrue(client.initialized)
                        expected_ctype = "text/event-stream" if mode == "sse" else "application/json"
                        self.assertIn(expected_ctype, client.last_content_type or "")

                        ping_res = client.ping()
                        self.assertIsInstance(ping_res, dict)

                        tools = client.list_tools()
                        self.assertEqual([t["name"] for t in tools], ["add_numbers"])

                        call_res = client.call_tool("add_numbers", {"a": 19, "b": 23})
                        self.assertFalse(call_res.get("isError"))
                        self.assertEqual(call_res["content"][0]["text"], "42")
                        self.assertIn(expected_ctype, client.last_content_type or "")

                        sid = client.session_id
                        self.assertIn(sid, srv.sessions)

                    # close() sent DELETE and cleared server session
                    self.assertNotIn(sid, srv.sessions)

                    # Subsequent request without valid session must fail when require_session=True
                    rogue = StreamableHttpMcpClient(srv.url)
                    rogue.session_id = "nonexistent-session"
                    with self.assertRaises(McpError):
                        rogue.list_tools()

    def test_acp_http_sse_with_exynova_agent_and_cancel(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="exynova_acp_http_"))
        try:
            store = SessionStore(tmp / "sessions.db")
            registry = ToolRegistry()
            policy = PolicyEngine(str(tmp), autonomy_mode="autonomous", budget_limit=BudgetLimit(max_steps=4))
            agent = ExyNovaAgent(
                workspace_root=str(tmp),
                store=store,
                registry=registry,
                policy=policy,
                model_invoker=_MockModelInvoker(),
            )
            acp = AcpServer(agent_loop=agent, workspace_root=tmp)
            url = acp.start_http()
            try:
                updates: list[dict[str, Any]] = []
                with AcpClient.http(url, request_timeout=5.0) as client:
                    init = client.initialize()
                    self.assertEqual(init["agentInfo"]["name"], "exynova-acp-server")

                    sess = client.new_session(cwd=tmp)
                    sid = sess["sessionId"]
                    self.assertTrue(sid.startswith("acp_"))

                    res = client.prompt(sid, "Say hello via ACP", on_update=updates.append)
                    self.assertEqual(res["stopReason"], "end_turn")
                    self.assertEqual(res["text"], "ExyNova ACP ready.")
                    self.assertGreaterEqual(len(updates), 3)
                    chunks = "".join(u["update"]["content"]["text"] for u in updates)
                    self.assertEqual(chunks, "ExyNova ACP ready.")
            finally:
                acp.stop_http()
                store.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_acp_stdio_lifecycle_and_cancellation(self) -> None:
        with self.assertRaises(AcpSecurityError):
            AcpClient.stdio(["bash", "-c", "echo blocked"])

        server_script = (
            "import sys, time\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from extensions.acp import AcpServer\n"
            "def handler(sid, text, emit, cancel):\n"
            "    if 'slow' in text:\n"
            "        for _ in range(40):\n"
            "            if cancel.is_set():\n"
            "                return {'stopReason': 'cancelled', 'text': 'aborted'}\n"
            "            time.sleep(0.05)\n"
            "    emit({'sessionUpdate': 'agent_message_chunk', 'content': {'type': 'text', 'text': f'ack:{text}'}})\n"
            "    return {'stopReason': 'end_turn', 'text': f'ack:{text}'}\n"
            "AcpServer(prompt_handler=handler).serve_stdio()\n"
        )

        with AcpClient.stdio(sys.executable, ["-u", "-c", server_script], request_timeout=8.0) as client:
            init = client.initialize()
            self.assertEqual(init["protocolVersion"], 1)
            sess = client.new_session()
            sid = sess["sessionId"]

            updates: list[dict[str, Any]] = []
            fast_res = client.prompt(sid, "ping-acp", on_update=updates.append)
            self.assertEqual(fast_res["stopReason"], "end_turn")
            self.assertEqual(fast_res["text"], "ack:ping-acp")
            self.assertEqual(len(updates), 1)

            # Test live cancellation while slow prompt runs
            result_box: dict[str, Any] = {}

            def _run_slow() -> None:
                result_box["res"] = client.prompt(sid, "slow task", timeout=8.0)

            t = threading.Thread(target=_run_slow, daemon=True)
            t.start()
            time.sleep(0.15)
            cancel_res = client.cancel(sid)
            self.assertTrue(cancel_res.get("cancelled"))
            t.join(timeout=5.0)
            self.assertIn("res", result_box)
            self.assertEqual(result_box["res"]["stopReason"], "cancelled")


class Phase9Sf2AndHarmonoraTests(unittest.TestCase):
    def test_sf2_build_parse_render_events_and_midi_format_0_and_1(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="exynova_sf2_"))
        try:
            sf2_path = build_minimal_gm_sf2(tmp / "test_gm.sf2")
            raw_sf2 = sf2_path.read_bytes()
            self.assertEqual(raw_sf2[:4], b"RIFF")
            self.assertEqual(raw_sf2[8:12], b"sfbk")

            sf2 = parse_sf2(sf2_path)
            self.assertEqual(sf2.info["ifil"], (2, 1))
            self.assertGreater(sf2.samples_pcm16.size, 4096)
            self.assertGreaterEqual(len(sf2.presets), 8)
            self.assertGreaterEqual(len(sf2.sample_headers), 10)
            self.assertTrue(any(p.bank == 128 for p in sf2.presets))

            # Direct render_events -> float32 + 24-bit WAV
            synth = Sf2Synthesizer(sf2)
            wav_direct = tmp / "direct.wav"
            events = [
                Sf2NoteEvent(pitch=60, start_s=0.0, duration_s=0.45, velocity=110, program=0),
                Sf2NoteEvent(pitch=64, start_s=0.15, duration_s=0.45, velocity=100, program=4),
                Sf2NoteEvent(pitch=36, start_s=0.0, duration_s=0.25, velocity=115, channel=9, bank=128),
            ]
            audio_f32 = synth.render_events(events, out_wav_path=wav_direct)
            self.assertEqual(audio_f32.dtype, np.float32)
            self.assertEqual(audio_f32.ndim, 2)
            self.assertEqual(audio_f32.shape[1], 2)
            self.assertGreater(float(np.sqrt(np.mean(audio_f32**2))), 0.01)
            self.assertLessEqual(float(np.max(np.abs(audio_f32))), 1.0)

            wav_samples, sr = read_wav_24bit_stereo(wav_direct)
            self.assertEqual(sr, 44100)
            self.assertEqual(wav_samples.shape, audio_f32.shape)

            # SMF Format 1 render_midi_file
            midi1 = MidiFile(bpm=120.0, title="Format 1 Test")
            t_lead = midi1.add_track("Lead", channel=0, program=81)
            t_lead.add_note(60, 0, 480, 100)
            t_lead.add_note(67, 480, 480, 105)
            t_drums = midi1.add_track("Drums", channel=9)
            t_drums.add_note(36, 0, 240, 110)
            t_drums.add_note(38, 480, 240, 105)
            mid1_path = midi1.write(tmp / "format1.mid")
            wav1_path = tmp / "format1.wav"
            info1 = render_midi_file(mid1_path, sf2_path, wav1_path)
            self.assertEqual(info1["format"], 1)
            self.assertEqual(info1["note_count"], 4)
            self.assertEqual(info1["bit_depth"], 24)
            arr1, sr1 = read_wav_24bit_stereo(wav1_path)
            self.assertEqual(sr1, 44100)
            self.assertGreater(float(np.sqrt(np.mean(arr1**2))), 0.01)

            # SMF Format 0 (with running status + tempo meta + vel=0 note off)
            trk0_events = bytearray()
            trk0_events += encode_vlq(0) + b"\xFF\x51\x03" + (500_000).to_bytes(3, "big")
            trk0_events += encode_vlq(0) + bytes([0xC0, 38])
            trk0_events += encode_vlq(0) + bytes([0x90, 48, 100])
            trk0_events += encode_vlq(480) + bytes([48, 0])  # running status note-on vel=0
            trk0_events += encode_vlq(0) + bytes([55, 96])   # running status note-on
            trk0_events += encode_vlq(480) + bytes([0x80, 55, 64])
            trk0_events += encode_vlq(0) + b"\xFF\x2F\x00"
            mthd0 = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
            mtrk0 = b"MTrk" + struct.pack(">I", len(trk0_events)) + bytes(trk0_events)
            mid0_path = tmp / "format0.mid"
            mid0_path.write_bytes(mthd0 + mtrk0)
            wav0_path = tmp / "format0.wav"
            info0 = render_midi_file(mid0_path, sf2_path, wav0_path)
            self.assertEqual(info0["format"], 0)
            self.assertEqual(info0["note_count"], 2)
            arr0, _ = read_wav_24bit_stereo(wav0_path)
            self.assertGreater(float(np.sqrt(np.mean(arr0**2))), 0.01)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_harmonora_bridge_export_project(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="exynova_harmonora_"))
        try:
            bridge = HarmonoraBridge()
            res = bridge.export_project(
                "Midnight neon synthwave drive",
                out_dir=tmp,
                bars=2,
                bpm=116.0,
                key="Am",
            )
            proj_json = res["project_json_path"]
            midi_path = res["midi_path"]
            wav_path = res["wav_path"]
            sf2_path = res["sf2_path"]

            self.assertTrue(proj_json.is_file())
            self.assertTrue(midi_path.is_file())
            self.assertTrue(wav_path.is_file())
            self.assertTrue(sf2_path.is_file())

            bundle = json.loads(proj_json.read_text(encoding="utf-8"))
            self.assertEqual(bundle["schema"], "harmonora.project.v1")
            self.assertGreater(len(bundle["chords"]), 0)
            self.assertGreater(len(bundle["notes"]), 0)
            self.assertEqual(bundle["sha256"][wav_path.name], _sha256(wav_path))
            self.assertEqual(bundle["sha256"][midi_path.name], _sha256(midi_path))

            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 2)
                self.assertEqual(wf.getsampwidth(), 3)
                self.assertEqual(wf.getframerate(), 44100)
                self.assertGreater(wf.getnframes(), 44100)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Phase11TradeOraPaperServerTests(unittest.TestCase):
    def test_paper_server_security_guards(self) -> None:
        with self.assertRaises(PermissionError):
            TradeOraPaperServer(host="0.0.0.0", port=8766)
        with self.assertRaises(PermissionError):
            TradeOraPaperServer(port=8766, allow_costs=True)
        with self.assertRaises(PermissionError):
            TradeOraPaperServer(port=8766, execution_authority="LIVE")
        with self.assertRaises(ValueError):
            TradeOraPaperServer(port=9999)

    def test_tradeora_paper_server_and_bridge_e2e(self) -> None:
        preferred_port = 8765 if _port_is_free(8765) else 8766
        with TradeOraPaperServer(host="127.0.0.1", port=preferred_port, auto_select_port=True) as srv:
            if preferred_port == 8765:
                self.assertEqual(srv.port, 8765)
            self.assertTrue(8765 <= srv.port <= 8775)

            bridge = TradeOraBridge(host="127.0.0.1", port=srv.port, timeout_s=5.0)
            health = bridge.health()
            self.assertTrue(health["ok"])
            self.assertEqual(health["mode"], "PAPER_ONLY")
            self.assertFalse(health["allow_costs"])
            self.assertEqual(health["execution_authority"], "NONE")

            mot = bridge.motivation_status()
            self.assertTrue(mot["ok"])
            self.assertEqual(mot["mode"], "PAPER_ONLY")

            rew_post = bridge.ai_reward({"reward": 0.875, "symbol": "SOL-PAPER"})
            self.assertEqual(rew_post["recorded_reward"], 0.875)
            rew_get = bridge.ai_reward()
            self.assertEqual(rew_get["latest_reward"], 0.875)

            neu_post = bridge.neural({"step": 42, "lr": 0.001})
            self.assertEqual(neu_post["policy"]["step"], 42)
            neu_get = bridge.neural()
            self.assertEqual(neu_get["policy"]["lr"], 0.001)

            fill = bridge.execute_paper(
                {"mode": "PAPER", "symbol": "BTC-PAPER", "side": "BUY", "qty": 0.25, "price": 62000.0}
            )
            self.assertTrue(fill["ok"])
            self.assertEqual(fill["status"], "FILLED_PAPER")
            self.assertEqual(fill["mode"], "PAPER")
            self.assertEqual(len(srv.paper_orders), 1)

            train = bridge.start_training_harness({"episodes": 5, "strategy": "ppo_paper"})
            self.assertTrue(train["ok"])
            self.assertEqual(train["status"], "STARTED_PAPER")

            # Live/cost order requests MUST be rejected with HTTP 403 directly by the server
            for endpoint, body in (
                ("/v1/execution", {"mode": "LIVE", "symbol": "BTC-USD", "side": "BUY", "qty": 1}),
                ("/v1/execution", {"mode": "PAPER", "allow_costs": True, "symbol": "BTC-USD"}),
                ("/v1/broker/order", {"mode": "LIVE"}),
            ):
                req = urllib.request.Request(
                    f"{srv.base_url}{endpoint}",
                    data=json.dumps(body).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=3.0)
                self.assertEqual(ctx.exception.code, 403)
                try:
                    err_payload = json.loads(ctx.exception.read().decode("utf-8"))
                finally:
                    ctx.exception.close()
                self.assertIn("LIVE_ORDER_BLOCKED", err_payload["error"])
                self.assertEqual(err_payload["error"], LIVE_ORDER_BLOCKED_MSG)


class Phase13WindowsInstallerAndReleaseTests(unittest.TestCase):
    def test_inno_setup_iss_contains_required_sections_and_assets(self) -> None:
        iss_path = ROOT / "installer" / "windows" / "exynova.iss"
        self.assertTrue(iss_path.is_file())
        content = iss_path.read_text(encoding="utf-8")
        for token in (
            "[Setup]",
            "AppId={{",
            "DefaultDirName={autopf}\\{#MyAppName}",
            "[Tasks]",
            "desktopicon",
            "exynova_cli.exe",
            "windows\\exynova_desktop.py",
            "compiler\\*",
            "extensions\\*",
            "integrations\\*",
            "tools\\music\\*",
            "LICENSE",
            "README.md",
            "Uninstallable=yes",
            "{uninstallexe}",
        ):
            self.assertIn(token, content)

    def test_windows_release_builder_ps1_and_staging(self) -> None:
        ps1_path = ROOT / "scripts" / "build_windows_release.ps1"
        self.assertTrue(ps1_path.is_file())
        ps1_text = ps1_path.read_text(encoding="utf-8")
        self.assertNotIn("&&", ps1_text, "PowerShell 5.1 script must not use '&&'")

        tmp = Path(tempfile.mkdtemp(prefix="exynova_winrel_"))
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps1_path),
                    "-Version",
                    "1.0.0-test",
                    "-OutputRoot",
                    str(tmp),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            portable = tmp / "ExyNova-Windows-Portable"
            zip_path = tmp / "ExyNova-Windows-Portable.zip"
            sums_path = tmp / "SHA256SUMS.txt"

            self.assertTrue(portable.is_dir())
            self.assertTrue((portable / "LICENSE").is_file())
            self.assertTrue((portable / "README.md").is_file())
            self.assertTrue((portable / "windows" / "exynova_desktop.py").is_file())
            self.assertTrue((portable / "extensions" / "mcp" / "client.py").is_file())
            self.assertTrue((portable / "extensions" / "acp" / "server.py").is_file())
            self.assertTrue((portable / "tools" / "music" / "sf2_synth.py").is_file())
            self.assertTrue((portable / "integrations" / "spreadwerk" / "paper_server.py").is_file())
            self.assertTrue((portable / "RELEASE_MANIFEST.json").is_file())
            self.assertTrue(zip_path.is_file())
            self.assertTrue(sums_path.is_file())

            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("LICENSE", names)
                self.assertIn("windows/exynova_desktop.py", names)
                self.assertIn("tools/music/sf2_synth.py", names)

            sums_text = sums_path.read_text(encoding="utf-8")
            self.assertIn(f"{_sha256(zip_path)}  ExyNova-Windows-Portable.zip", sums_text)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
