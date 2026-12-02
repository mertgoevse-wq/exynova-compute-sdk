"""Follow-up platform tests: HTTP Range resume + SHA-256, REA workflow/CLI, real HTTP multi-provider dispatch, CivitAI resume/honesty, and safe GitHub SKILL.md installer."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.cli.exynova_cli import main as cli_main  # noqa: E402
from compiler.exynova_compile.pipeline import compile_model  # noqa: E402
from extensions.skills.github_installer import SkillInstallError, install_skill_from_github  # noqa: E402
from harness.router import AdaptiveRouter  # noqa: E402
from harness.router.multi_provider import MultiProviderCoordinator, ProviderEndpoint  # noqa: E402
from inference.gguf.gguf_parser import build_minimal_gguf_bytes  # noqa: E402
from inference.gguf.model_manager import (  # noqa: E402
    ChecksumMismatchError,
    CuratedModel,
    ModelManager,
    ModelManagerError,
    download_model,
)
from providers.adapters.openai_compat import OpenAICompatAdapter  # noqa: E402
from providers.civitai_adapter import (  # noqa: E402
    CivitAIAdapter,
    CivitAIError,
    download_model_asset,
    probe_local_image_backend,
)
from providers.registry.catalog import ProviderSpec  # noqa: E402
from tests.test_compiler_compile import build_tiny_hf  # noqa: E402
from tools.rea_inspect import format_rea_markdown, inspect_artifact  # noqa: E402


class _LocalCuratedModel(CuratedModel):
    base_url_override: str = ""

    def __init__(self, *, url_override: str, **kwargs):
        super().__init__(**kwargs)
        object.__setattr__(self, "base_url_override", url_override)

    @property
    def url(self) -> str:
        return self.base_url_override


def _start_range_server(payload: bytes, *, interrupt_first_at: int | None = None, ignore_range: bool = False):
    state = {"requests": 0, "ranges": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            state["requests"] += 1
            rng = self.headers.get("Range")
            state["ranges"].append(rng)

            if interrupt_first_at is not None and state["requests"] == 1 and not rng:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:interrupt_first_at])
                self.wfile.flush()
                return

            if rng and not ignore_range:
                m = re.match(r"^bytes=(\d+)-(\d*)$", rng.strip())
                if not m:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(payload)}")
                    self.end_headers()
                    return
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else len(payload) - 1
                if start >= len(payload):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(payload)}")
                    self.end_headers()
                    return
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{start + len(chunk) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return

            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread, state


def _build_synthetic_ennc_with_ncp_v26() -> bytes:
    """Build a minimal valid ENNC FlatBuffer containing an embedded NCP v26 header."""
    ncp = bytearray(256)
    struct.pack_into("<I", ncp, 0, 0x0C0FFEE0)  # NCP_MAGIC1
    struct.pack_into("<IIII", ncp, 4, 26, 0xC8, 0x00010000, 0x00020000)  # v26, hdr_size=0xC8
    ncp[20:32] = b"exynos_ncp26"
    struct.pack_into("<I", ncp, 40 + 3 * 4, 4096)  # workload
    struct.pack_into("<I", ncp, 40 + 4 * 4, 128)  # comp_workload_kops
    struct.pack_into("<I", ncp, 40 + 5 * 4, 64)  # io_workload_kb
    struct.pack_into("<I", ncp, 0xC4, 0xC0DEC0DE)  # NCP_MAGIC2

    buf = bytearray(8192)
    head = len(buf)

    def offset() -> int:
        return len(buf) - head

    def prep(align_bytes: int, additional: int = 0) -> None:
        nonlocal head
        pad = (-((len(buf) - head) + additional)) % align_bytes
        head -= pad

    def put_bytes(b: bytes) -> int:
        nonlocal head
        head -= len(b)
        buf[head : head + len(b)] = b
        return offset()

    def put_u8(v: int) -> int:
        return put_bytes(struct.pack("<B", v))

    def put_u16(v: int) -> int:
        prep(2)
        return put_bytes(struct.pack("<H", v))

    def put_i32(v: int) -> int:
        prep(4)
        return put_bytes(struct.pack("<i", v))

    def put_u32(v: int) -> int:
        prep(4)
        return put_bytes(struct.pack("<I", v))

    def put_rel(target_off: int) -> int:
        prep(4)
        cur_field_off = offset() + 4
        return put_u32(cur_field_off - target_off)

    def create_str(s: str) -> int:
        raw = s.encode("utf-8")
        prep(4, len(raw) + 1)
        put_u8(0)
        put_bytes(raw)
        return put_u32(len(raw))

    def create_u8_vec(raw: bytes) -> int:
        prep(4, len(raw))
        put_bytes(raw)
        return put_u32(len(raw))

    def create_i32_vec(vals: list[int]) -> int:
        prep(4, 4 * len(vals))
        for v in reversed(vals):
            put_i32(v)
        return put_u32(len(vals))

    def create_off_vec(targets: list[int]) -> int:
        prep(4, 4 * len(targets))
        for tgt in reversed(targets):
            put_rel(tgt)
        return put_u32(len(targets))

    def finish_table(vtable_slots: list[tuple[int, int]], body_start_off: int) -> int:
        table_body_len = offset() - body_start_off
        total_table_len = 4 + table_body_len
        pad = (-total_table_len) % 4
        if pad:
            put_bytes(b"\x00" * pad)
            total_table_len += pad
        table_off = offset() + 4
        vt_entries = [0] * (max((idx for idx, _ in vtable_slots), default=-1) + 1)
        for idx, field_off in vtable_slots:
            vt_entries[idx] = table_off - field_off
        put_u32(0)
        table_start_idx = head
        vt_size = 4 + 2 * len(vt_entries)
        for vo in reversed(vt_entries):
            put_u16(vo)
        put_u16(total_table_len)
        put_u16(vt_size)
        vt_start_idx = head
        struct.pack_into("<i", buf, table_start_idx, table_start_idx - vt_start_idx)
        return table_off

    # Buffers: buffer 0 (empty), buffer 1 (NCP v26 payload)
    b0_start = offset()
    b0 = finish_table([], b0_start)
    ncp_vec = create_u8_vec(bytes(ncp))
    b1_start = offset()
    f_b1_data = put_rel(ncp_vec)
    b1 = finish_table([(0, f_b1_data)], b1_start)
    bvec = create_off_vec([b0, b1])

    # OperatorCode ENN_NPU (1013)
    oc_start = offset()
    f_oc_bcode = put_i32(1013)
    f_oc_ver = put_i32(1)
    oc0 = finish_table([(2, f_oc_ver), (3, f_oc_bcode)], oc_start)
    ocvec = create_off_vec([oc0])

    # Tensors: input_0 (buf 0), output_0 (buf 0), NCP_BINARY_0 (buf 1)
    shape_io = create_i32_vec([1, 4])
    shape_bin = create_i32_vec([len(ncp)])
    t_offs = []
    for tname, ttype, bidx, sh in (
        ("input_0", 0, 0, shape_io),
        ("output_0", 0, 0, shape_io),
        ("NCP_BINARY_0", 3, 1, shape_bin),
    ):
        name_off = create_str(tname)
        t_start = offset()
        f_name = put_rel(name_off)
        f_buf = put_u32(bidx)
        f_type = put_u8(ttype)
        f_shape = put_rel(sh)
        t_offs.append(finish_table([(0, f_shape), (1, f_type), (2, f_buf), (3, f_name)], t_start))
    tvec = create_off_vec(t_offs)

    sg_in = create_i32_vec([0])
    sg_out = create_i32_vec([1])
    op_in = create_i32_vec([0, 2])
    op_out = create_i32_vec([1])

    op_start = offset()
    f_op_out = put_rel(op_out)
    f_op_in = put_rel(op_in)
    f_op_idx = put_u32(0)
    op0 = finish_table([(0, f_op_idx), (1, f_op_in), (2, f_op_out)], op_start)
    opvec = create_off_vec([op0])

    sg_name = create_str("main")
    sg_start = offset()
    f_sg_name = put_rel(sg_name)
    f_sg_ops = put_rel(opvec)
    f_sg_out = put_rel(sg_out)
    f_sg_in = put_rel(sg_in)
    f_sg_tensors = put_rel(tvec)
    sg0 = finish_table(
        [(0, f_sg_tensors), (1, f_sg_in), (2, f_sg_out), (3, f_sg_ops), (4, f_sg_name)],
        sg_start,
    )
    sgvec = create_off_vec([sg0])

    desc_off = create_str("ExyNova Synthetic ENNC NCP v26")
    root_start = offset()
    f_bufs = put_rel(bvec)
    f_desc = put_rel(desc_off)
    f_sgs = put_rel(sgvec)
    f_ocs = put_rel(ocvec)
    f_mver = put_u32(3)
    root_off = finish_table(
        [(0, f_mver), (1, f_ocs), (2, f_sgs), (3, f_desc), (4, f_bufs)],
        root_start,
    )

    prep(4, 8)
    root_idx = len(buf) - root_off
    put_bytes(b"ENNC")
    head -= 4
    struct.pack_into("<I", buf, head, root_idx - head)
    return bytes(buf[head:])


class ModelManagerRangeResumeTests(unittest.TestCase):
    def test_interrupted_download_resumes_with_206_and_verifies_sha256(self) -> None:
        payload = bytes((i * 31) % 251 for i in range(96_000))
        expected_sha = hashlib.sha256(payload).hexdigest()
        srv, _th, state = _start_range_server(payload, interrupt_first_at=32_768)
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/demo.gguf"
            model = _LocalCuratedModel(
                url_override=url,
                id="demo-local",
                display_name="Demo",
                repo="local/demo",
                filename="demo.gguf",
                quant="Q4_0",
                approx_bytes=len(payload),
                sha256=expected_sha,
            )
            with tempfile.TemporaryDirectory() as tmp:
                mgr = ModelManager(tmp)
                with self.assertRaises(ModelManagerError):
                    mgr.download(model, timeout_s=5.0)
                part = Path(tmp) / "demo.gguf.part"
                self.assertTrue(part.is_file())
                self.assertEqual(part.stat().st_size, 32_768)

                res = download_model(model, tmp, timeout_s=5.0)
                self.assertTrue(res.verified)
                self.assertEqual(res.resumed_from_bytes, 32_768)
                self.assertEqual(res.bytes, len(payload))
                self.assertEqual(res.sha256, expected_sha)
                self.assertEqual(res.path.read_bytes(), payload)
                self.assertEqual(state["ranges"][1], "bytes=32768-")
                self.assertEqual(res.to_dict()["resumed_from_bytes"], 32_768)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_200_rewind_and_416_complete_file_and_bad_sha_cleanup(self) -> None:
        payload = b"ExyNova-GGUF-Resume-Check-" * 2048
        expected_sha = hashlib.sha256(payload).hexdigest()

        # 200 OK rewind when server ignores Range
        srv200, _th200, _ = _start_range_server(payload, ignore_range=True)
        try:
            url = f"http://127.0.0.1:{srv200.server_address[1]}/rewind.gguf"
            model = _LocalCuratedModel(
                url_override=url,
                id="rewind",
                display_name="Rewind",
                repo="local/rewind",
                filename="rewind.gguf",
                quant="Q4_0",
                approx_bytes=len(payload),
                sha256=expected_sha,
            )
            with tempfile.TemporaryDirectory() as tmp:
                part = Path(tmp) / "rewind.gguf.part"
                part.write_bytes(b"CORRUPT_PREFIX_" * 50)
                res = ModelManager(tmp).download(model, timeout_s=5.0)
                self.assertEqual(res.resumed_from_bytes, 0)
                self.assertTrue(res.verified)
                self.assertEqual(res.path.read_bytes(), payload)
        finally:
            srv200.shutdown()
            srv200.server_close()

        # 416 Range Not Satisfiable when .part already contains full file
        srv416, _th416, _ = _start_range_server(payload)
        try:
            url = f"http://127.0.0.1:{srv416.server_address[1]}/done.gguf"
            model_ok = _LocalCuratedModel(
                url_override=url,
                id="done416",
                display_name="Done416",
                repo="local/done416",
                filename="done.gguf",
                quant="Q4_0",
                approx_bytes=len(payload),
                sha256=expected_sha,
            )
            with tempfile.TemporaryDirectory() as tmp:
                part = Path(tmp) / "done.gguf.part"
                part.write_bytes(payload)
                res = ModelManager(tmp).download(model_ok, timeout_s=5.0)
                self.assertTrue(res.verified)
                self.assertEqual(res.resumed_from_bytes, len(payload))
                self.assertEqual(res.bytes, len(payload))
                self.assertEqual(res.path.read_bytes(), payload)

            # Checksum mismatch unlinks .part
            model_bad = _LocalCuratedModel(
                url_override=url,
                id="badsha",
                display_name="BadSha",
                repo="local/bad",
                filename="bad.gguf",
                quant="Q4_0",
                approx_bytes=len(payload),
                sha256="0" * 64,
            )
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ChecksumMismatchError):
                    ModelManager(tmp).download(model_bad, timeout_s=5.0)
                self.assertFalse((Path(tmp) / "bad.gguf.part").exists())
        finally:
            srv416.shutdown()
            srv416.server_close()


class ReaWorkflowAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_rea_followup_"))
        cls.hf_dir = build_tiny_hf(cls.tmp / "tiny_hf")
        cls.st_file = cls.hf_dir / "model.safetensors"
        cls.gguf_path = cls.tmp / "tok.gguf"
        cls.gguf_path.write_bytes(
            build_minimal_gguf_bytes(
                "llama",
                kv_extra={
                    "llama.block_count": 2,
                    "llama.embedding_length": 64,
                    "llama.context_length": 512,
                    "llama.attention.head_count": 4,
                    "llama.attention.head_count_kv": 2,
                    "tokenizer.ggml.model": "llama",
                    "tokenizer.ggml.tokens": ["<s>", "</s>", "hello", "world"],
                    "tokenizer.ggml.bos_token_id": 0,
                    "tokenizer.ggml.eos_token_id": 1,
                },
                tensors=[
                    {"name": "token_embd.weight", "dims": (64, 4), "ggml_type": 0, "data": b"\x00" * (64 * 4 * 4)},
                    {"name": "blk.0.attn_q.weight", "dims": (64, 64), "ggml_type": 1, "data": b"\x00" * (64 * 64 * 2)},
                    {"name": "blk.0.ffn_gate.weight", "dims": (64, 128), "ggml_type": 2, "data": b"\x00" * 1024},
                    {"name": "output_norm.weight", "dims": (64,), "ggml_type": 0, "data": b"\x00" * (64 * 4)},
                ],
            )
        )
        cls.v4_path = cls.tmp / "tiny.exyllm"
        compile_model(cls.hf_dir, cls.v4_path, quant="q4_0")
        cls.nnc_path = cls.tmp / "synthetic_ncp26.nnc"
        cls.nnc_path.write_bytes(_build_synthetic_ennc_with_ncp_v26())

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_inspect_all_four_formats_and_markdown_reports(self) -> None:
        # 1. SafeTensors file + dir
        st_file_rep = inspect_artifact(self.st_file)
        self.assertEqual(st_file_rep["format"], "safetensors")
        self.assertIn("attention", st_file_rep["roles"])
        self.assertTrue(st_file_rep["tokenizer"]["present"])
        self.assertFalse(st_file_rep["npu"]["ncp_present"])

        st_dir_rep = inspect_artifact(self.hf_dir)
        self.assertEqual(st_dir_rep["format"], "safetensors_dir")
        self.assertEqual(st_dir_rep["architecture"], "llama")
        self.assertIn("F32", st_dir_rep["dtypes"])
        self.assertIn("## Tensor Roles & DTypes", format_rea_markdown(st_dir_rep))

        # 2. GGUF with tokenizer & graph
        gg_rep = inspect_artifact(self.gguf_path)
        self.assertEqual(gg_rep["format"], "gguf")
        self.assertEqual(gg_rep["architecture"], "llama")
        self.assertEqual(gg_rep["tokenizer"]["model"], "llama")
        self.assertEqual(gg_rep["tokenizer"]["vocab_size"], 4)
        self.assertIn("attention", gg_rep["roles"])
        self.assertIn("F16", gg_rep["dtypes"])
        gg_md = format_rea_markdown(gg_rep)
        self.assertIn("## Tokenizer Summary", gg_md)
        self.assertIn("## Architecture & Graph", gg_md)

        # 3. .exyllm v4
        v4_rep = inspect_artifact(self.v4_path, verify=True)
        self.assertEqual(v4_rep["format"], "exyllm-v4")
        self.assertTrue(v4_rep["verified"])
        self.assertIn("vocab_size", v4_rep["tokenizer"])
        v4_md = format_rea_markdown(v4_rep)
        self.assertIn("## Container Sections", v4_md)
        self.assertIn("CORE", v4_md)

        # 4. .nnc (ENNC + NCP v26)
        nnc_rep = inspect_artifact(self.nnc_path)
        self.assertEqual(nnc_rep["format"], "samsung_ennc")
        self.assertEqual(nnc_rep["magic"], "ENNC")
        self.assertTrue(nnc_rep["npu"]["ncp_present"])
        self.assertEqual(nnc_rep["npu"]["ncp_versions"], [26])
        self.assertTrue(nnc_rep["npu"]["ncp_magic2_valid"])
        self.assertEqual(nnc_rep["graph"]["opcodes"], ["ENN_NPU"])
        nnc_md = format_rea_markdown(nnc_rep)
        self.assertIn("## NPU / NCP Status", nnc_md)
        self.assertIn("exynos_ncp26", nnc_md)

    def test_cli_rea_subcommand_json_and_markdown_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["rea", str(self.nnc_path), "--format", "json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["format"], "samsung_ennc")
        self.assertTrue(parsed["npu"]["ncp_present"])

        out_md = self.tmp / "reports" / "rea_report.md"
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = cli_main(["rea", str(self.v4_path), "--format", "markdown", "-o", str(out_md), "--verify"])
        self.assertEqual(rc2, 0)
        self.assertTrue(out_md.is_file())
        content = out_md.read_text(encoding="utf-8")
        self.assertIn("ExyNova REA Inspection Report", content)
        self.assertIn("exyllm-v4", content)


def _start_openai_mock_server(mode: str = "ok", delay_s: float = 0.0, tag: str = "srv"):
    state = {"calls": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            state["calls"] += 1
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length) if length else b"{}"
            req_json = json.loads(raw_body.decode("utf-8"))
            prompt = req_json.get("messages", [{}])[-1].get("content", "")
            model = req_json.get("model", "test-model")

            if delay_s > 0:
                time.sleep(delay_s)

            if mode == "auth_401":
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": "bad api key"}}).encode("utf-8"))
                return

            if mode == "transient_429_once" and state["calls"] == 1:
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": "rate limit"}}).encode("utf-8"))
                return

            if req_json.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ev1 = {"choices": [{"delta": {"content": f"{tag}:"}, "finish_reason": None}]}
                ev2 = {"choices": [{"delta": {"content": prompt}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
                self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(ev2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = {
                "id": f"chatcmpl-{state['calls']}",
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"{tag}:{prompt}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            }
            try:
                self.wfile.write(json.dumps(body).encode("utf-8"))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    class QuietServer(http.server.ThreadingHTTPServer):
        def handle_error(self, request, client_address) -> None:
            return

    srv = QuietServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, state


class MultiProviderRealHttpTests(unittest.TestCase):
    def test_parallel_dispatch_across_two_loopback_openai_endpoints(self) -> None:
        srv_a, _ta, st_a = _start_openai_mock_server(delay_s=0.14, tag="epA")
        srv_b, _tb, st_b = _start_openai_mock_server(delay_s=0.14, tag="epB")
        try:
            ep_a = ProviderEndpoint.from_openai_url(
                "loopback-a",
                f"http://127.0.0.1:{srv_a.server_address[1]}/v1",
                "model-a",
                stream=False,
            )
            spec_b = ProviderSpec(
                provider_id="loopback-b",
                display_name="Loopback B",
                protocol="openai_chat",
                transport="http",
                base_url=f"http://127.0.0.1:{srv_b.server_address[1]}/v1",
                models_url=f"http://127.0.0.1:{srv_b.server_address[1]}/v1/models",
                auth_modes=("none",),
                capabilities=("streaming", "tools"),
                privacy_tier="cloud_standard",
                verification_status="EXPERIMENTAL",
                default_model="model-b",
            )
            ep_b = ProviderEndpoint.from_adapter(OpenAICompatAdapter(spec_b), stream=True)

            coord = MultiProviderCoordinator(AdaptiveRouter(), max_workers=2, timeout_s=2.0)
            started = time.perf_counter()
            res = coord.dispatch("- alpha\n- beta", [ep_a, ep_b])
            elapsed = time.perf_counter() - started

            self.assertTrue(res.ok)
            self.assertLess(elapsed, 0.25)  # parallel (< 0.28s)
            self.assertEqual(st_a["calls"], 1)
            self.assertEqual(st_b["calls"], 1)
            self.assertEqual(res.outputs, {"task-1": "epA:alpha", "task-2": "epB:beta"})
        finally:
            srv_a.shutdown()
            srv_a.server_close()
            srv_b.shutdown()
            srv_b.server_close()

    def test_http_transient_retry_401_non_retry_timeout_and_cancel(self) -> None:
        srv_429, _t1, st_429 = _start_openai_mock_server(mode="transient_429_once", tag="recovered")
        srv_401, _t2, st_401 = _start_openai_mock_server(mode="auth_401", tag="denied")
        srv_slow, _t3, _st_slow = _start_openai_mock_server(delay_s=0.45, tag="slow")
        try:
            ep_429 = ProviderEndpoint.from_openai_url(
                "http-429",
                f"http://127.0.0.1:{srv_429.server_address[1]}/v1",
                "m1",
                stream=False,
            )
            ep_401 = ProviderEndpoint.from_openai_url(
                "http-401",
                f"http://127.0.0.1:{srv_401.server_address[1]}/v1",
                "m2",
                stream=False,
            )
            ep_slow = ProviderEndpoint.from_openai_url(
                "http-slow",
                f"http://127.0.0.1:{srv_slow.server_address[1]}/v1",
                "m3",
                stream=False,
            )

            coord = MultiProviderCoordinator(
                AdaptiveRouter(),
                max_workers=3,
                timeout_s=0.10,
                max_retries=1,
                retry_backoff_s=0.01,
            )
            res = coord.dispatch("- one\n- two\n- three", [ep_429, ep_401, ep_slow])
            self.assertFalse(res.ok)
            by_pid = {r.provider_id: r for r in res.results}

            self.assertTrue(by_pid["http-429"].ok)
            self.assertEqual(by_pid["http-429"].attempts, 2)
            self.assertEqual(st_429["calls"], 2)

            self.assertFalse(by_pid["http-401"].ok)
            self.assertEqual(by_pid["http-401"].attempts, 1)  # never retries 401
            self.assertEqual(st_401["calls"], 1)
            self.assertEqual(by_pid["http-401"].error_kind, "auth_unauthorized")

            self.assertFalse(by_pid["http-slow"].ok)
            self.assertTrue(by_pid["http-slow"].timed_out)
            self.assertEqual(by_pid["http-slow"].error_kind, "timeout")

            # Mid-flight cancellation stops quickly without waiting full 0.45s slow delay
            cancel = threading.Event()
            timer = threading.Timer(0.05, cancel.set)
            timer.start()
            t0 = time.perf_counter()
            cancel_res = coord.dispatch("cancel me", [ep_slow], timeout_s=1.0, max_retries=0, cancel_event=cancel)
            cancel_elapsed = time.perf_counter() - t0
            timer.cancel()
            self.assertTrue(cancel_res.results[0].cancelled)
            self.assertLess(cancel_elapsed, 0.30)
        finally:
            srv_429.shutdown()
            srv_429.server_close()
            srv_401.shutdown()
            srv_401.server_close()
            srv_slow.shutdown()
            srv_slow.server_close()


class CivitAIAndSkillInstallerTests(unittest.TestCase):
    def test_civitai_honest_image_probe_and_range_resume(self) -> None:
        probe = probe_local_image_backend()
        self.assertFalse(probe["available"])
        self.assertEqual(probe["execution_mode"], "download_and_inspect_only")
        self.assertNotIn("latency_ms", probe)

        payload = b"SAFETENSORS_DEMO_ASSET_" * 1024
        sha = hashlib.sha256(payload).hexdigest()
        srv, _th, state = _start_range_server(payload, interrupt_first_at=4096)
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            adapter = CivitAIAdapter(base_url=base, allow_loopback=True)
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(CivitAIError):
                    adapter.download_model_asset(f"{base}/asset.safetensors", tmp, expected_sha256=sha)
                part = Path(tmp) / "asset.safetensors.part"
                self.assertTrue(part.is_file())
                self.assertEqual(part.stat().st_size, 4096)

                res = adapter.download_model_asset(f"{base}/asset.safetensors", tmp, expected_sha256=sha)
                self.assertTrue(res["ok"])
                self.assertTrue(res["sha256_verified"])
                self.assertEqual(res["resumed_from_bytes"], 4096)
                self.assertEqual(res["execution_mode"], "download_and_inspect_only")
                self.assertEqual(Path(res["path"]).read_bytes(), payload)
                self.assertEqual(state["ranges"][1], "bytes=4096-")

            # Still rejects non-HTTPS civitai.com and external hosts
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(CivitAIError):
                    download_model_asset("http://civitai.com/api/download/models/1", tmp)
                with self.assertRaises(CivitAIError):
                    download_model_asset("https://evil.example.com/model.safetensors", tmp)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_github_skill_installer_rejects_unsafe_without_network_side_effects(self) -> None:
        skill_md = (
            "---\n"
            "name: Followup Demo\n"
            "description: Safe HTTPS skill test.\n"
            "triggers: [/followup]\n"
            "---\n\n"
            "No scripts executed.\n"
        ).encode("utf-8")

        fetched_urls: list[str] = []

        def fake_fetch(url: str, max_bytes: int) -> bytes:
            fetched_urls.append(url)
            return skill_md

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("real network call forbidden")):
                res = install_skill_from_github(
                    "example-org/followup-skill",
                    dest_root=tmp,
                    fetcher=fake_fetch,
                )
                self.assertEqual(res["slug"], "followup-skill")
                self.assertFalse(res["scripts_executed"])
                self.assertEqual(
                    fetched_urls[-1],
                    "https://raw.githubusercontent.com/example-org/followup-skill/main/SKILL.md",
                )

                calls_before = len(fetched_urls)
                unsafe_cases = [
                    ("http://github.com/owner/repo", "", None),
                    ("https://evil.example.com/owner/repo", "", None),
                    ("git@github.com:owner/repo", "", None),
                    ("../escape/repo", "", None),
                    ("owner/..", "", None),
                    ("owner/repo", "../../etc", None),
                    ("owner/repo", "packs/%2e%2e/x", None),
                    ("owner/repo", "", "../badref"),
                    ("https://github.com/owner/repo", "", "../badref"),
                ]
                for repo, subpath, ref in unsafe_cases:
                    with self.assertRaises(SkillInstallError, msg=f"Should reject {(repo, subpath, ref)}"):
                        install_skill_from_github(
                            repo,
                            skill_subpath=subpath,
                            dest_root=tmp,
                            ref=ref,
                            fetcher=fake_fetch,
                        )
                self.assertEqual(len(fetched_urls), calls_before)


if __name__ == "__main__":
    unittest.main()
