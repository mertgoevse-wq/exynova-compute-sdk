"""Tests for clean-room NCP v26 emission, GGUF v3 export roundtrip, and reproducible builds."""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from compiler.exynova_compile.cli import main as cli_main
from compiler.exynova_compile.container import read_container
from compiler.exynova_compile.core_reader import read_core
from compiler.exynova_compile.gguf_export import export_exyllm_to_gguf
from compiler.exynova_compile.ncp_v26 import (
    ISA_STATUS,
    NCP_ADDR_VEC_STRIDE,
    NCP_CUCODE_ARENA_BYTES,
    NCP_GRP_VEC_STRIDE,
    NCP_HDR_SIZE,
    NCP_HDR_VERSION,
    NCP_IO_VEC_STRIDE,
    NCP_LLC_VEC_STRIDE,
    NCP_MEM_VEC_STRIDE,
    NCP_MIN_IMB_ARENA_BYTES,
    NCP_THR_VEC_STRIDE,
    S5E8855_ABI_VERSION,
    S5E8855_INTRINSIC_VERSION,
    TFLITE_OP_ADD,
    TFLITE_OP_CONV_2D,
    TFLITE_OP_FULLY_CONNECTED,
    TFLITE_OP_MUL,
    build_enn_standard_op_nnc,
    build_ncp_v26_binary,
    decode_s5e8855_cmdq_stream,
    emit_ncp_v26_package,
    encode_s5e8855_cmdq_nop_stream,
    summarize_s5e8855_cmdq_stream,
    wrap_ncp_v26_in_ennc,
)
from compiler.exynova_compile.npu_tflite import inspect_npu_bundle_segment
from compiler.exynova_compile.pipeline import compile_model
from compiler.exynova_compile.quant import QuantPolicy
from compiler.exynova_compile.spec import build_graph
from compiler.exynova_compile.frontends.hf import load_hf
from inference.gguf.gguf_parser import parse_gguf_file
from tests.test_compiler_compile import build_tiny_hf
from tools.nnc_inspect import FlatBufferReader, parse_ncp_header, parse_nnc


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float64).ravel()
    fb = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom == 0.0:
        return 1.0 if np.allclose(fa, fb) else 0.0
    return float(np.dot(fa, fb) / denom)


class NcpV26AndGgufExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_ncp_gguf_test_"))
        cls.hf_dir = build_tiny_hf(cls.tmp / "tiny_hf")
        cls.v4_q4 = cls.tmp / "tiny_q4.exyllm"
        cls.v4_q8 = cls.tmp / "tiny_q8.exyllm"
        cls.v4_f32 = cls.tmp / "tiny_f32.exyllm"
        compile_model(cls.hf_dir, cls.v4_q4, quant="q4_0", target="sm-a566b")
        compile_model(cls.hf_dir, cls.v4_q8, quant="q8_0", target="sm-a566b")
        compile_model(cls.hf_dir, cls.v4_f32, quant="f32", target="sm-a566b")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_ncp_v26_binary_and_ennc_wrapper_parse_with_nnc_inspect(self) -> None:
        hf = load_hf(self.hf_dir)
        graph = build_graph(hf.spec, QuantPolicy.parse("q4_0"))
        ncp_bytes, ncp_meta = build_ncp_v26_binary(graph, model_name="tiny_npu")

        self.assertGreater(len(ncp_bytes), NCP_HDR_SIZE)
        self.assertEqual(ncp_meta["hdr_version"], NCP_HDR_VERSION)
        self.assertEqual(ncp_meta["hdr_size"], ncp_meta["body_offset"])
        self.assertGreater(ncp_meta["hdr_size"], NCP_HDR_SIZE)
        self.assertEqual(ncp_meta["intrinsic_version"], f"0x{S5E8855_INTRINSIC_VERSION:08x}")
        self.assertEqual(ncp_meta["abi_version"], f"0x{S5E8855_ABI_VERSION:08x}")
        self.assertEqual(ncp_meta["body_version"], 0)
        self.assertEqual(ncp_meta["unique_id"], 0)
        self.assertEqual(ncp_meta["rq_vec_size"], 0)
        self.assertEqual(ncp_meta["rq_vec_offset"], len(ncp_bytes))
        self.assertIs(ncp_meta["isa_verified"], False)
        self.assertEqual(ncp_meta["isa_status"], ISA_STATUS)
        self.assertIs(ncp_meta["layout_v26_matched"], True)

        vecs = ncp_meta["vectors"]
        self.assertEqual(vecs["address"]["offset"], 0xC8)
        self.assertEqual(vecs["address"]["count"], 9)
        self.assertEqual(vecs["address"]["stride"], NCP_ADDR_VEC_STRIDE)
        self.assertEqual(vecs["memory"]["count"], 9)
        self.assertEqual(vecs["memory"]["stride"], NCP_MEM_VEC_STRIDE)
        self.assertEqual(vecs["group"]["count"], 1)
        self.assertEqual(vecs["group"]["stride"], NCP_GRP_VEC_STRIDE)
        self.assertEqual(vecs["thread"]["count"], 1)
        self.assertEqual(vecs["thread"]["stride"], NCP_THR_VEC_STRIDE)
        self.assertEqual(vecs["io"]["count"], 0)
        self.assertEqual(vecs["io"]["offset"], ncp_meta["body_offset"])
        self.assertEqual(vecs["io"]["stride"], NCP_IO_VEC_STRIDE)
        self.assertEqual(vecs["llc"]["count"], 1)
        self.assertEqual(vecs["llc"]["stride"], NCP_LLC_VEC_STRIDE)
        self.assertEqual(vecs["memory"]["offset"] - vecs["address"]["offset"], 9 * 16)
        self.assertEqual(vecs["group"]["offset"] - vecs["memory"]["offset"], 9 * 36)
        self.assertEqual(vecs["thread"]["offset"] - vecs["group"]["offset"], 1 * 68)
        self.assertEqual(vecs["llc"]["offset"] - vecs["thread"]["offset"], 1 * 28)
        self.assertEqual(ncp_meta["body_offset"] % 16, 0)
        self.assertGreaterEqual(ncp_meta["body_offset"] - vecs["llc"]["offset"], 1 * 16)

        # Verify exact S5E8855 9-entry addr_vec, 9-entry mem_vec, grp_vec, thr_vec, llc_vec bytes
        addr_entries = [struct.unpack_from("<4I", ncp_bytes, 200 + i * 16) for i in range(9)]
        self.assertEqual(addr_entries[0], (0, 0, 0, NCP_CUCODE_ARENA_BYTES))
        for i in range(1, 5):
            self.assertEqual(addr_entries[i], (i, 0, 0, 0))
        self.assertGreater(addr_entries[5][3], 0)
        self.assertEqual(addr_entries[6], (6, 4096, 0, 0))
        self.assertGreaterEqual(addr_entries[7][3], NCP_MIN_IMB_ARENA_BYTES)
        self.assertGreater(addr_entries[8][3], 0)

        mem_entries = [struct.unpack_from("<9I", ncp_bytes, 344 + i * 36) for i in range(9)]
        self.assertEqual(mem_entries[0], (3, 0, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(mem_entries[1], (4, 0, 0, 0, 0, 0, 0, 0, 1))
        self.assertEqual(mem_entries[2], (5, 0, 0, 0, 0, 0, 0, 0, 2))
        self.assertEqual(mem_entries[3], (6, 0, 0, 0, 0, 0, 0, 0, 3))
        self.assertEqual(mem_entries[4], (6, 0, 0, 0, 0, 0, 0, 0, 4))
        self.assertEqual((mem_entries[5][0], mem_entries[5][7], mem_entries[5][8]), (0, 64, 5))
        self.assertEqual(mem_entries[6], (7, 1, 1, 1, 1, 1, 1, 0, 6))
        self.assertEqual(mem_entries[7], (2, 1, 1, 1, 1, 1, 1, 1, 7))
        self.assertEqual((mem_entries[8][0], mem_entries[8][7], mem_entries[8][8]), (1, 192, 8))

        body_sz = ncp_meta["body_size"]
        self.assertEqual(body_sz % 48, 0)
        self.assertEqual(
            struct.unpack_from("<17I", ncp_bytes, vecs["group"]["offset"]),
            (0, 0, 1, body_sz, 0, 0, 1, 0, 0, 0, 0, 0, 0, body_sz, 0, 0, body_sz),
        )
        self.assertEqual(
            struct.unpack_from("<7I", ncp_bytes, vecs["thread"]["offset"]),
            (0, 0, 8, 0, 0, 0, 0),
        )
        self.assertEqual(
            struct.unpack_from("<4I", ncp_bytes, vecs["llc"]["offset"]),
            (0, 0, 524288, 128),
        )

        parsed_hdr = parse_ncp_header(ncp_bytes, 0, len(ncp_bytes))
        self.assertIsNotNone(parsed_hdr)
        assert parsed_hdr is not None
        self.assertEqual(parsed_hdr["hdr_version"], 26)
        self.assertEqual(parsed_hdr["hdr_size"], parsed_hdr["body_offset"])
        self.assertEqual(parsed_hdr["intrinsic_version"], "0x00000018")
        self.assertEqual(parsed_hdr["abi_version"], "0x03010100")
        self.assertEqual(parsed_hdr["body_version"], 0)
        self.assertEqual(parsed_hdr["unique_id"], 0)
        self.assertEqual(parsed_hdr["magic1"], "0x0c0ffee0")
        self.assertEqual(parsed_hdr["magic2"], "0xc0dec0de")
        self.assertTrue(parsed_hdr["magic2_valid"])
        self.assertEqual(parsed_hdr["address_vector_cnt"], 9)
        self.assertEqual(parsed_hdr["memory_vector_cnt"], 9)
        self.assertEqual(parsed_hdr["group_vector_cnt"], 1)
        self.assertEqual(parsed_hdr["thread_vector_cnt"], 1)
        self.assertEqual(parsed_hdr["io_vector_cnt"], 0)
        self.assertEqual(parsed_hdr["llc_vector_cnt"], 1)

        nnc_path = self.tmp / "wrapped.nnc"
        ennc_bytes = wrap_ncp_v26_in_ennc(
            ncp_bytes,
            model_name="tiny_npu",
            input_shapes=ncp_meta["input_shapes"],
            output_shapes=ncp_meta["output_shapes"],
            out_path=nnc_path,
        )
        self.assertEqual(ennc_bytes[4:8], b"ENNC")
        seg = inspect_npu_bundle_segment(nnc_path)
        self.assertEqual(seg["magic"], "ENNC")

        nnc_info = parse_nnc(nnc_path)
        self.assertEqual(nnc_info["magic"], "ENNC")
        self.assertEqual(nnc_info["schema_version"], 211)
        self.assertEqual(len(nnc_info["buffers"]), 2)
        self.assertEqual(nnc_info["buffers"][1]["size"], len(ncp_bytes) + 1)
        self.assertEqual(nnc_info["buffers"][1]["offset"] % 4096, 0)
        self.assertEqual(len(nnc_info["ncp_sections"]), 1)
        sec = nnc_info["ncp_sections"][0]
        self.assertEqual(sec["hdr_version"], 26)
        self.assertEqual(sec["hdr_size"], sec["body_offset"])
        self.assertEqual(sec["intrinsic_version"], "0x00000018")
        self.assertEqual(sec["abi_version"], "0x03010100")
        self.assertEqual(sec["buffer_size"], len(ncp_bytes) + 1)
        self.assertEqual(sec["file_offset"] % 4096, 0)
        self.assertEqual(sec["tensor_name"], "NPU_BINARY")
        self.assertTrue(sec["magic2_valid"])
        self.assertEqual(sec["model_name"], "tiny_npu")
        npu_bin_tensor = [t for t in nnc_info["subgraphs"][0]["tensors"] if t["name"] == "NPU_BINARY"][0]
        self.assertEqual(npu_bin_tensor["shape"], [len(ncp_bytes)])
        self.assertEqual(
            ennc_bytes[sec["file_offset"] : sec["file_offset"] + len(ncp_bytes)],
            ncp_bytes,
        )
        self.assertEqual(ennc_bytes[sec["file_offset"] + len(ncp_bytes)], 0)
        self.assertEqual(nnc_info["subgraphs"][0]["operators"][0]["opcode"], "ENN_NPU")
        self.assertEqual(nnc_info["subgraphs"][0]["operators"][0]["builtin_code"], 1013)
        self.assertEqual(nnc_info["compiler_metadata"]["SOC_TYPE"], "S5E8855")
        self.assertEqual(str(nnc_info["compiler_metadata"]["NCP_VERSION"]), "26")
        self.assertIs(nnc_info["compiler_metadata"]["ISA_VERIFIED"], False)
        self.assertEqual(nnc_info["compiler_metadata"]["ISA_STATUS"], ISA_STATUS)

    def test_emit_ncp_v26_package_and_cli_ncp_emit(self) -> None:
        out_nnc = self.tmp / "cli_out.nnc"
        out_ncp = self.tmp / "cli_out.ncp"
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            rc = cli_main(
                [
                    "ncp-emit",
                    str(self.v4_q4),
                    "-o",
                    str(out_nnc),
                    "--ncp-out",
                    str(out_ncp),
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(stdout_buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["hdr_version"], 26)
        self.assertTrue(payload["magic2_valid"])
        self.assertIs(payload["isa_verified"], False)
        self.assertEqual(payload["isa_status"], ISA_STATUS)
        self.assertTrue(out_nnc.is_file())
        self.assertTrue(out_ncp.is_file())

        nnc_info = parse_nnc(out_nnc)
        self.assertEqual(len(nnc_info["ncp_sections"]), 1)
        self.assertEqual(nnc_info["ncp_sections"][0]["hdr_version"], 26)
        self.assertTrue(nnc_info["ncp_sections"][0]["magic2_valid"])

        raw_hdr = parse_ncp_header(out_ncp.read_bytes(), 0, out_ncp.stat().st_size)
        self.assertIsNotNone(raw_hdr)
        assert raw_hdr is not None
        self.assertEqual(raw_hdr["hdr_version"], 26)
        self.assertTrue(raw_hdr["magic2_valid"])

        # Direct Python API from HF directory as well
        hf_nnc = self.tmp / "hf_out.nnc"
        pkg = emit_ncp_v26_package(self.hf_dir, hf_nnc)
        self.assertIs(pkg["isa_verified"], False)
        self.assertEqual(parse_nnc(hf_nnc)["ncp_sections"][0]["hdr_version"], 26)

    def _assert_gguf_roundtrip(self, v4_path: Path, quant: str, *, min_cos: float, max_diff: float) -> None:
        gguf_path = self.tmp / f"exported_{quant}.gguf"
        recompiled_path = self.tmp / f"recompiled_{quant}.exyllm"

        exp_info = export_exyllm_to_gguf(v4_path, gguf_path)
        self.assertTrue(exp_info["ok"])
        self.assertEqual(exp_info["version"], 3)
        self.assertTrue(gguf_path.is_file())

        meta = parse_gguf_file(gguf_path)
        self.assertEqual(meta.version, 3)
        self.assertEqual(meta.alignment, 32)
        self.assertIsNotNone(meta.data_offset)
        assert meta.data_offset is not None
        self.assertEqual(meta.data_offset % 32, 0)
        for t in meta.tensors:
            self.assertEqual(t.offset % 32, 0)

        res = compile_model(gguf_path, recompiled_path, quant=quant, target="sm-a566b")
        self.assertTrue(res.info.verified, msg=str(res.info.problems))

        orig_core = read_core(read_container(v4_path).read_section("CORE"))
        rt_core = read_core(read_container(recompiled_path).read_section("CORE"))

        self.assertEqual(orig_core.config.vocab_size, rt_core.config.vocab_size)
        self.assertEqual(orig_core.config.dim, rt_core.config.dim)
        self.assertEqual(orig_core.config.hidden_dim, rt_core.config.hidden_dim)
        self.assertEqual(orig_core.config.n_layers, rt_core.config.n_layers)
        self.assertEqual(orig_core.config.n_heads, rt_core.config.n_heads)
        self.assertEqual(orig_core.config.n_kv_heads, rt_core.config.n_kv_heads)
        self.assertEqual(orig_core.config.bos_id, rt_core.config.bos_id)
        self.assertEqual(orig_core.config.eos_id, rt_core.config.eos_id)

        self.assertEqual(orig_core.embedding.shape, rt_core.embedding.shape)
        self.assertGreater(_cosine(orig_core.embedding, rt_core.embedding), min_cos)
        self.assertLess(float(np.max(np.abs(orig_core.embedding - rt_core.embedding))), max_diff)

        assert orig_core.final_norm is not None and rt_core.final_norm is not None
        np.testing.assert_allclose(orig_core.final_norm, rt_core.final_norm, rtol=1e-5, atol=1e-5)

        assert orig_core.lm_head is not None and rt_core.lm_head is not None
        self.assertEqual(orig_core.lm_head.shape, rt_core.lm_head.shape)
        self.assertGreater(_cosine(orig_core.lm_head, rt_core.lm_head), min_cos)

        for l_orig, l_rt in zip(orig_core.layers, rt_core.layers):
            for attr in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
                a = getattr(l_orig, attr)
                b = getattr(l_rt, attr)
                self.assertEqual(a.shape, b.shape)
                self.assertGreater(_cosine(a, b), min_cos, msg=f"{quant} {attr}")
                self.assertLess(float(np.max(np.abs(a - b))), max_diff, msg=f"{quant} {attr}")

    def test_gguf_export_roundtrip_f32_q8_0_q4_0_and_cli(self) -> None:
        self._assert_gguf_roundtrip(self.v4_f32, "f32", min_cos=0.999999, max_diff=1e-5)
        self._assert_gguf_roundtrip(self.v4_q8, "q8_0", min_cos=0.9995, max_diff=0.01)
        self._assert_gguf_roundtrip(self.v4_q4, "q4_0", min_cos=0.99, max_diff=0.05)

        cli_gguf = self.tmp / "cli_exported.gguf"
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            rc = cli_main(["export-gguf", str(self.v4_q4), "-o", str(cli_gguf), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(stdout_buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["version"], 3)
        self.assertTrue(cli_gguf.is_file())

    def test_source_date_epoch_reproducible_builds_across_different_dirs(self) -> None:
        dir_a = self.tmp / "repro_dir_alpha"
        dir_b = self.tmp / "repro_dir_beta"
        src_a = build_tiny_hf(dir_a / "model_src", seed=42)
        src_b = build_tiny_hf(dir_b / "model_src", seed=42)
        out_a = dir_a / "pkg_a.exyllm"
        out_b = dir_b / "pkg_b.exyllm"
        plan_a = dir_a / "npu_plan.json"
        plan_b = dir_b / "npu_plan.json"

        old = os.environ.get("SOURCE_DATE_EPOCH")
        os.environ["SOURCE_DATE_EPOCH"] = "1700000000"
        try:
            ra = compile_model(src_a, out_a, quant="q4_0", npu_plan=plan_a)
            rb = compile_model(src_b, out_b, quant="q4_0", npu_plan=plan_b)
        finally:
            if old is None:
                os.environ.pop("SOURCE_DATE_EPOCH", None)
            else:
                os.environ["SOURCE_DATE_EPOCH"] = old

        self.assertEqual(ra.manifest["created_utc"], rb.manifest["created_utc"])
        self.assertEqual(ra.manifest["source"]["path"], "model_src")
        self.assertEqual(rb.manifest["source"]["path"], "model_src")
        self.assertEqual(ra.manifest["npu_lowering"]["plan"], "npu_plan.json")
        self.assertEqual(rb.manifest["npu_lowering"]["plan"], "npu_plan.json")
        self.assertEqual(ra.stats["sha256"], rb.stats["sha256"])
        self.assertEqual(ra.stats["file_sha256"], rb.stats["file_sha256"])
        self.assertEqual(out_a.read_bytes(), out_b.read_bytes())

    def test_ncp_v26_weight_section_and_s5e8855_cmdq_codec(self) -> None:
        w_payload = b"\x11\x22\x33\x44" * 128  # 512 bytes
        framed_body = encode_s5e8855_cmdq_nop_stream(num_packets=8, include_framing_header=True)
        self.assertEqual(len(framed_body), 48)
        decoded = decode_s5e8855_cmdq_stream(framed_body)
        self.assertEqual(len(decoded), 8)
        self.assertEqual([d["opcode_class"] for d in decoded[:3]], ["REG_WRITE_44", "REG_WRITE_84", "REG_WRITE_C4"])
        self.assertTrue(all(d["is_nop"] for d in decoded[3:]))

        ncp_bytes, ncp_meta = build_ncp_v26_binary(
            None,
            model_name="weighted_probe",
            input_shapes=[[1, 4, 288, 288]],
            output_shapes=[[1, 2, 288, 288]],
            body_bytes=framed_body,
            weight_bytes=w_payload,
        )
        self.assertIs(ncp_meta["isa_verified"], False)
        self.assertIs(ncp_meta["layout_v26_matched"], True)
        self.assertEqual(ncp_meta["weight_offset"], 4096)
        self.assertEqual(ncp_meta["weight_bytes"], 512)
        self.assertEqual(len(ncp_bytes), 4096 + 512)
        self.assertEqual(ncp_bytes[4096 : 4096 + 512], w_payload)
        self.assertEqual(struct.unpack_from("<4I", ncp_bytes, 200 + 6 * 16), (6, 4096, 0, 512))
        self.assertEqual(ncp_meta["rq_vec_offset"], len(ncp_bytes))

        # Clean-room disassembly of real S5E8855 cmdq stream when sample artifact is present
        sample_nnc = Path("local_artifacts/nnc_samples/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc")
        if sample_nnc.is_file():
            info = parse_nnc(sample_nnc)
            sec = info["ncp_sections"][0]
            raw = sample_nnc.read_bytes()
            body = raw[sec["file_offset"] + sec["body_offset"] : sec["file_offset"] + sec["body_offset"] + sec["body_size"]]
            summary = summarize_s5e8855_cmdq_stream(body)
            self.assertTrue(summary["aligned_48b"])
            self.assertGreater(summary["packet_count"], 1000)
            self.assertIn("0xc4", summary["reg_write_low8_counts"])
            self.assertIn("0x84", summary["reg_write_low8_counts"])
            self.assertIn("0x44", summary["reg_write_low8_counts"])

    def test_build_enn_standard_op_nnc_cpu_and_gpu(self) -> None:
        expected_bopt = {
            TFLITE_OP_ADD: 11,
            TFLITE_OP_MUL: 21,
            TFLITE_OP_FULLY_CONNECTED: 8,
            TFLITE_OP_CONV_2D: 1,
        }
        for op_code, bopt_type in expected_bopt.items():
            for thw in (1, 2):
                out_path = self.tmp / f"std_op_{op_code}_hw{thw}.nnc"
                raw = build_enn_standard_op_nnc(
                    op_code=op_code,
                    target_hw=thw,
                    shape=(1, 1, 1, 16),
                    out_path=out_path,
                )
                self.assertEqual(raw[4:8], b"ENNC")
                parsed = parse_nnc(out_path)
                self.assertEqual(parsed["schema_version"], 211)
                self.assertEqual(parsed["ncp_sections"], [])
                op_rec = parsed["subgraphs"][0]["operators"][0]
                self.assertEqual(op_rec["builtin_code"], op_code)
                self.assertEqual(op_rec["builtin_options_type"], f"OPT_{bopt_type}" if bopt_type != 1 else "OPT_1")

                # Verify Operator slot 9 (TargetHw) directly in FlatBuffer
                fb = FlatBufferReader(raw)
                root = fb.u32(0)
                rf = fb.vtable(root)
                sg = fb.deref(fb.deref(fb.field_off(root, rf, 2)) + 4)
                sf = fb.vtable(sg)
                op0 = fb.deref(fb.deref(fb.field_off(sg, sf, 3)) + 4)
                of = fb.vtable(op0)
                self.assertEqual(fb.i8(fb.field_off(op0, of, 9)), thw)


if __name__ == "__main__":
    unittest.main()
