"""Tests for pure-Python NPU TFLite subgraph emission and hybrid .exyllm v4 bundling."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from compiler.exynova_compile.cli import main as cli_main
from compiler.exynova_compile.container import read_container
from compiler.exynova_compile.ir import Graph, Op, Tensor
from compiler.exynova_compile.npu_lowering import TFLITE_OPS, plan_npu_lowering
from compiler.exynova_compile.npu_tflite import (
    emit_npu_tflite_subgraph,
    inspect_npu_bundle_segment,
)
from compiler.exynova_compile.pipeline import CompileError, bundle_npu_hybrid, compile_model, inspect
from tests.test_compiler_compile import build_tiny_hf
from tools.nnc_inspect import FlatBufferReader
from windows.controllers.tflite_builder import build_minimal_tflite_or_ennc


def _build_full_decomposed_plan():
    g = Graph("tiny_npu")
    g.add_tensor(Tensor("token_ids", (1,)))
    g.add_tensor(Tensor("tok_embeddings.weight", (16, 8), role="weight"))
    g.add_tensor(Tensor("blk.0.attn_norm.weight", (8,), role="norm"))
    g.add_tensor(Tensor("x", (1, 8)))
    g.add_tensor(Tensor("xa", (1, 8)))
    g.add_tensor(Tensor("q", (1, 8)))
    g.add_tensor(Tensor("q_rot", (1, 8)))
    g.add_tensor(Tensor("gate", (1, 16)))
    g.add_tensor(Tensor("up", (1, 16)))
    g.add_tensor(Tensor("gu", (1, 16)))
    g.add_tensor(Tensor("res", (1, 8)))
    g.add_tensor(Tensor("logits", (1, 16)))
    g.add_node(Op.EMBED, "embed", ("token_ids", "tok_embeddings.weight"), ("x",), layer=-1)
    g.add_node(Op.RMSNORM, "L0.attn_norm", ("x", "blk.0.attn_norm.weight"), ("xa",), layer=0)
    g.add_node(Op.LINEAR, "L0.q_proj", ("xa",), ("q",), layer=0)
    g.add_node(Op.ROPE, "L0.rope_q", ("q",), ("q_rot",), layer=0)
    g.add_node(Op.SILU_MUL, "L0.swiglu", ("gate", "up"), ("gu",), layer=0)
    g.add_node(Op.ADD, "L0.res1", ("x", "q_rot"), ("res",), layer=0)
    g.add_node(Op.LM_HEAD, "lm_head", ("res",), ("logits",), layer=-1)
    return g, plan_npu_lowering(g, model="tiny-npu-test")


class NpuCompilerBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_npu_bundle_test_"))
        cls.hf_dir = build_tiny_hf(cls.tmp / "tiny_hf")
        cls.base_v4 = cls.tmp / "tiny_base.exyllm"
        cls.base_result = compile_model(cls.hf_dir, cls.base_v4, quant="q4_0", target="sm-a566b")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_emit_npu_tflite_subgraph_valid_flatbuffer(self) -> None:
        graph, plan = _build_full_decomposed_plan()
        out_tflite = self.tmp / "decomposed.tflite"
        meta = emit_npu_tflite_subgraph(plan, out_tflite, graph=graph)

        self.assertFalse(meta["executable"])
        self.assertEqual(meta["decomposed_ops"], 5)
        self.assertEqual(meta["vendor_required_ops"], 2)
        # 1 (GATHER) + 6 (RMSNorm) + 6 (RoPE) + 3 (SwiGLU) + 1 (ADD) = 17 ops
        self.assertEqual(meta["op_count"], 17)

        raw = out_tflite.read_bytes()
        self.assertEqual(len(raw), meta["bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["sha256"])
        self.assertEqual(raw[4:8], b"TFL3")

        # Parse and validate root vtable, opcodes, tensors, subgraph I/O, and operators.
        fb = FlatBufferReader(raw)
        root = fb.u32(0)
        self.assertGreaterEqual(root, 8)
        self.assertLess(root, len(raw))
        rfields = fb.vtable(root)
        self.assertGreaterEqual(len(rfields), 5)

        version = fb.u32(fb.field_off(root, rfields, 0))
        self.assertEqual(version, 3)

        ocvec = fb.deref(fb.field_off(root, rfields, 1))
        noc = fb.u32(ocvec)
        opcode_ids: list[int] = []
        for i in range(noc):
            ot = fb.deref(ocvec + 4 + 4 * i)
            of = fb.vtable(ot)
            bcode = fb.i32(fb.field_off(ot, of, 3))
            opcode_ids.append(bcode)
        expected_ids = sorted(
            {
                TFLITE_OPS["ADD"],
                TFLITE_OPS["CONCATENATION"],
                TFLITE_OPS["LOGISTIC"],
                TFLITE_OPS["MUL"],
                TFLITE_OPS["GATHER"],
                TFLITE_OPS["MEAN"],
                TFLITE_OPS["NEG"],
                TFLITE_OPS["SLICE"],
                TFLITE_OPS["RSQRT"],
            }
        )
        self.assertEqual(opcode_ids, expected_ids)
        self.assertNotIn(TFLITE_OPS["FULLY_CONNECTED"], opcode_ids)

        sgvec = fb.deref(fb.field_off(root, rfields, 2))
        self.assertEqual(fb.u32(sgvec), 1)
        sg = fb.deref(sgvec + 4)
        sf = fb.vtable(sg)

        tvec = fb.deref(fb.field_off(sg, sf, 0))
        ntensors = fb.u32(tvec)
        self.assertGreater(ntensors, 0)
        tensor_names: dict[str, list[int]] = {}
        for ti in range(ntensors):
            tt = fb.deref(tvec + 4 + 4 * ti)
            tf = fb.vtable(tt)
            tname = fb.read_str(fb.field_off(tt, tf, 3))
            tshape = fb.read_i32_vec(fb.field_off(tt, tf, 0))
            self.assertTrue(tname)
            self.assertTrue(tshape)
            tensor_names[tname] = tshape
        self.assertEqual(tensor_names["token_ids"], [1])
        self.assertEqual(tensor_names["tok_embeddings.weight"], [16, 8])
        self.assertEqual(tensor_names["xa"], [1, 8])

        sg_in = fb.read_i32_vec(fb.field_off(sg, sf, 1))
        sg_out = fb.read_i32_vec(fb.field_off(sg, sf, 2))
        self.assertTrue(sg_in)
        self.assertTrue(sg_out)
        self.assertTrue(all(0 <= idx < ntensors for idx in sg_in + sg_out))

        opvec = fb.deref(fb.field_off(sg, sf, 3))
        nop = fb.u32(opvec)
        self.assertEqual(nop, meta["op_count"])
        for oi in range(nop):
            op = fb.deref(opvec + 4 + 4 * oi)
            of = fb.vtable(op)
            oc_idx = fb.u32(fb.field_off(op, of, 0))
            self.assertLess(oc_idx, noc)
            op_in = fb.read_i32_vec(fb.field_off(op, of, 1))
            op_out = fb.read_i32_vec(fb.field_off(op, of, 2))
            self.assertTrue(op_in)
            self.assertTrue(op_out)

    def test_emit_npu_tflite_standalone_without_graph(self) -> None:
        _, plan = _build_full_decomposed_plan()
        out_tflite = self.tmp / "standalone.tflite"
        meta = emit_npu_tflite_subgraph(plan, out_tflite)
        self.assertFalse(meta["executable"])
        self.assertEqual(out_tflite.read_bytes()[4:8], b"TFL3")
        seg = inspect_npu_bundle_segment(out_tflite)
        self.assertEqual(seg["magic"], "TFL3")
        self.assertEqual(seg["sha256"], meta["sha256"])

    def test_compile_model_with_npu_tflite_records_manifest(self) -> None:
        out_model = self.tmp / "compiled_with_tflite.exyllm"
        tflite_path = self.tmp / "sub" / "model_npu.tflite"
        res = compile_model(
            self.hf_dir,
            out_model,
            quant="q4_0",
            target="sm-a566b",
            npu_tflite=tflite_path,
        )
        self.assertTrue(tflite_path.is_file())
        raw = tflite_path.read_bytes()
        self.assertEqual(raw[4:8], b"TFL3")

        lowering = res.manifest["npu_lowering"]
        self.assertFalse(lowering["executable"])
        tf_meta = lowering["tflite"]
        self.assertEqual(tf_meta["path"], str(tflite_path))
        self.assertEqual(tf_meta["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertGreater(tf_meta["op_count"], 0)
        self.assertFalse(tf_meta["executable"])
        # BLK-05 remains honestly blocked when no .nnc payloads are bundled.
        self.assertEqual(res.manifest["plan"]["npu"]["status"], "blocked")

    def test_bundle_npu_hybrid_packages_ennc_preserves_core_and_detects_tamper(self) -> None:
        ennc_path = self.tmp / "encoder_npu.nnc"
        ennc_bytes = build_minimal_tflite_or_ennc(b"ENNC", "Test ENNC Segment")
        ennc_path.write_bytes(ennc_bytes)

        tflite_path = self.tmp / "elementwise.tflite"
        _, plan = _build_full_decomposed_plan()
        emit_npu_tflite_subgraph(plan, tflite_path)

        bundled = self.tmp / "tiny_hybrid.exyllm"
        res = bundle_npu_hybrid(self.base_v4, [ennc_path, tflite_path], bundled)
        self.assertTrue(res["verified"])
        self.assertEqual(res["npu_status"], "packaged")

        inspected = inspect(bundled)
        self.assertTrue(inspected["verified"])
        self.assertEqual(inspected["plan"]["npu"]["status"], "packaged")
        sec_names = [s["name"] for s in inspected["sections"]]
        self.assertIn("NPU0", sec_names)
        self.assertIn("NPU1", sec_names)
        self.assertEqual(sec_names[-1], "CORE")

        # Verify CORE and TOK are preserved byte-for-byte.
        base_info = read_container(self.base_v4, verify=True)
        hybrid_info = read_container(bundled, verify=True)
        self.assertTrue(hybrid_info.verified)
        self.assertEqual(hybrid_info.read_section("CORE"), base_info.read_section("CORE"))
        self.assertEqual(hybrid_info.read_section("TOK"), base_info.read_section("TOK"))
        self.assertEqual(hybrid_info.read_section("NPU0"), ennc_bytes)
        self.assertEqual(hybrid_info.read_section("NPU1"), tflite_path.read_bytes())

        hp = hybrid_info.manifest["hybrid_pipeline"]
        self.assertEqual(hp["llm_npu_codegen"], "BLOCKED")
        self.assertEqual(len(hp["stage_order"]), 2)
        self.assertEqual(hp["stage_order"][0]["sections"], ["NPU0", "NPU1"])
        self.assertEqual(hp["npu_segments"][0]["magic"], "ENNC")
        self.assertEqual(
            hp["npu_segments"][0]["sha256"],
            hashlib.sha256(ennc_bytes).hexdigest(),
        )
        self.assertEqual(hp["npu_segments"][1]["magic"], "TFL3")
        self.assertTrue(hp["gpu_llm_core"]["gpu_available"])
        self.assertEqual(
            hp["gpu_llm_core"]["core_sha256"],
            base_info.manifest["integrity"]["core_sha256"],
        )

        # 1-byte tamper inside NPU0 must fail verify().
        tampered = self.tmp / "tiny_hybrid_tampered.exyllm"
        raw = bytearray(bundled.read_bytes())
        npu0_sec = hybrid_info.section("NPU0")
        assert npu0_sec is not None
        raw[npu0_sec.offset + min(12, npu0_sec.length - 1)] ^= 0x01
        tampered.write_bytes(bytes(raw))
        tampered_info = read_container(tampered, verify=True)
        self.assertFalse(tampered_info.verified)
        self.assertTrue(any("NPU0" in p or "SHA-256" in p for p in tampered_info.problems))

    def test_bundle_npu_hybrid_rejects_invalid_and_corrupt_segments(self) -> None:
        bad_magic = self.tmp / "bad_magic.nnc"
        bad_magic.write_bytes(b"\x00\x00\x00\x00XXXX" + b"\x00" * 64)
        with self.assertRaises(ValueError):
            inspect_npu_bundle_segment(bad_magic)
        with self.assertRaises(ValueError):
            bundle_npu_hybrid(self.base_v4, [bad_magic], self.tmp / "fail1.exyllm")

        empty_file = self.tmp / "empty.nnc"
        empty_file.write_bytes(b"")
        with self.assertRaises(ValueError):
            bundle_npu_hybrid(self.base_v4, [empty_file], self.tmp / "fail2.exyllm")

        corrupt_root = self.tmp / "corrupt_root.tflite"
        corrupt_root.write_bytes(struct.pack("<I4s", 0x0FFFFFFF, b"TFL3") + b"\x00" * 32)
        with self.assertRaises(ValueError):
            bundle_npu_hybrid(self.base_v4, [corrupt_root], self.tmp / "fail3.exyllm")

        with self.assertRaises(CompileError):
            bundle_npu_hybrid(self.base_v4, [], self.tmp / "fail4.exyllm")

    def test_cli_compile_npu_tflite_and_npu_bundle(self) -> None:
        cli_model = self.tmp / "cli_base.exyllm"
        cli_tflite = self.tmp / "cli_sub.tflite"
        rc = cli_main(
            [
                "compile",
                str(self.hf_dir),
                "-o",
                str(cli_model),
                "--quant",
                "q4_0",
                "--npu-tflite",
                str(cli_tflite),
                "--quiet",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(cli_tflite.is_file())

        ennc_path = self.tmp / "cli_seg.nnc"
        ennc_path.write_bytes(build_minimal_tflite_or_ennc(b"ENNC", "CLI ENNC"))
        cli_hybrid = self.tmp / "cli_hybrid.exyllm"
        rc_bundle = cli_main(
            [
                "npu-bundle",
                str(cli_model),
                str(ennc_path),
                "-o",
                str(cli_hybrid),
                "--quiet",
            ]
        )
        self.assertEqual(rc_bundle, 0)
        info = read_container(cli_hybrid, verify=True)
        self.assertTrue(info.verified)
        self.assertEqual(info.manifest["plan"]["npu"]["status"], "packaged")
        self.assertEqual(info.manifest["hybrid_pipeline"]["llm_npu_codegen"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
