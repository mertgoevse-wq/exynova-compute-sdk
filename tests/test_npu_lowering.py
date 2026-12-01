"""Tests for the honest NPU lowering plan.

The plan must never claim an executable ENN_NPU model: matrix multiplications
and attention stay ``vendor_required`` until a licensed ``nncontainer-gen`` run
exists, while the decomposable ops carry exact TFLite operator ids.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from compiler.exynova_compile.ir import Graph, Op, Tensor
from compiler.exynova_compile.npu_lowering import (
    TFLITE_OPS,
    NpuLoweringError,
    plan_npu_lowering,
    read_npu_plan,
    write_npu_plan,
)


def _tiny_graph() -> Graph:
    g = Graph("tiny")
    g.add_tensor(Tensor("x", (1, 8)))
    g.add_node(Op.EMBED, "embed", ("tok",), ("x",), layer=-1)
    g.add_node(Op.RMSNORM, "L0.rmsnorm", ("x",), ("n",), layer=0)
    g.add_node(Op.LINEAR, "L0.wq", ("n",), ("q",), layer=0)
    g.add_node(Op.ROPE, "L0.rope", ("q",), ("qr",), layer=0)
    g.add_node(Op.SILU_MUL, "L0.swiglu", ("n",), ("s",), layer=0)
    g.add_node(Op.LM_HEAD, "lm_head", ("n",), ("logits",), layer=-1)
    return g


class NpuLoweringTests(unittest.TestCase):
    def test_rmsnorm_is_decomposed_into_standard_ops(self) -> None:
        plan = plan_npu_lowering(_tiny_graph())
        rms = next(op for op in plan.ops if op.op == "rmsnorm")
        self.assertEqual(rms.status, "decomposed")
        self.assertEqual([s["op"] for s in rms.steps], ["MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL"])
        self.assertEqual([s["op_id"] for s in rms.steps], [TFLITE_OPS[n] for n in ("MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL")])

    def test_swiglu_and_rope_are_decomposed(self) -> None:
        plan = plan_npu_lowering(_tiny_graph())
        swiglu = next(op for op in plan.ops if op.op == "silu_mul")
        self.assertEqual(swiglu.status, "decomposed")
        self.assertEqual([s["op"] for s in swiglu.steps], ["LOGISTIC", "MUL", "MUL"])
        rope = next(op for op in plan.ops if op.op == "rope")
        self.assertEqual(rope.status, "decomposed")
        self.assertEqual(
            [s["op"] for s in rope.steps],
            ["SLICE", "NEG", "CONCATENATION", "MUL", "MUL", "ADD"],
        )
        self.assertEqual(rope.inputs, ["q"])
        self.assertEqual(rope.outputs, ["qr"])

    def test_op_ids_match_the_samsung_translator_table(self) -> None:
        import importlib.util

        tool = Path(__file__).resolve().parents[1] / "tools" / "model_to_nnc.py"
        spec = importlib.util.spec_from_file_location("model_to_nnc", tool)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        reference = {name: op_id for op_id, name in module.TFLITE_BUILTIN_OPS.items() }
        for name, op_id in TFLITE_OPS.items():
            self.assertEqual(reference.get(name), op_id, msg=name)

    def test_matmuls_stay_vendor_required(self) -> None:
        plan = plan_npu_lowering(_tiny_graph(), model="qwen2.5-7b")
        linear = next(op for op in plan.ops if op.op == "linear")
        self.assertEqual(linear.status, "vendor_required")
        self.assertIn("nncontainer-gen", linear.reason)
        self.assertFalse(plan.executable)
        self.assertIn("vendor_required", plan.reason)

    def test_require_executable_fails_honestly(self) -> None:
        with self.assertRaises(NpuLoweringError) as ctx:
            plan_npu_lowering(_tiny_graph(), require_executable=True)
        self.assertIn("nncontainer-gen", str(ctx.exception))
        self.assertIn("refusing", str(ctx.exception))

    def test_plan_write_and_read_round_trip(self) -> None:
        plan = plan_npu_lowering(_tiny_graph(), model="qwen2.5-0.5b")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "npu_plan.json"
            written = write_npu_plan(plan, path)
            self.assertTrue(path.is_file())
            loaded = read_npu_plan(path)
            self.assertEqual(loaded["format"], "exynova-npu-plan-1")
            self.assertEqual(loaded["counts"]["vendor_required"], 2)
            self.assertEqual(loaded["model"], "qwen2.5-0.5b")
            self.assertEqual(written["ops"], loaded["ops"])

            path.write_text(json.dumps({"format": "wrong"}), encoding="utf-8")
            with self.assertRaises(NpuLoweringError):
                read_npu_plan(path)

            forged = dict(written, executable=True)
            path.write_text(json.dumps(forged), encoding="utf-8")
            with self.assertRaises(NpuLoweringError) as ctx:
                read_npu_plan(path)
            self.assertIn("cannot declare itself executable", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
