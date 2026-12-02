"""Tests for teacher -> student distillation and its NPU/ONNX export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.exynova_compile.onnx_bridge import read_onnx
from tools.training.distill_to_npu import (
    DistillConfig,
    load_teacher_jsonl,
    quantize_int8_per_row,
    run_distillation,
    synthetic_teacher,
    teacher_logits,
)


class QuantizationTests(unittest.TestCase):
    def test_per_row_int8_error_is_bounded_by_half_a_scale(self) -> None:
        rng = np.random.default_rng(3)
        weight = rng.normal(0.0, 0.05, size=(12, 20)).astype(np.float32)
        q, scales, count, max_err, mean_err = quantize_int8_per_row(weight)
        self.assertEqual(q.shape, weight.shape)
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(count, 240)
        self.assertEqual(scales.shape, (12,))
        # Rounding error can never exceed half a quantization step per element.
        bound = float(np.max(scales)) * 0.5 + 1e-7
        self.assertLessEqual(max_err, bound)
        self.assertLess(mean_err, max_err)

    def test_zero_rows_do_not_divide_by_zero(self) -> None:
        weight = np.zeros((3, 4), dtype=np.float32)
        _, scales, _, max_err, _ = quantize_int8_per_row(weight)
        self.assertTrue(np.all(np.isfinite(scales)))
        self.assertEqual(max_err, 0.0)


class DistillationTests(unittest.TestCase):
    def test_training_reduces_loss_and_agrees_with_teacher(self) -> None:
        cfg = DistillConfig(
            input_dim=12, hidden_dim=24, classes=5, samples=96,
            epochs=8, batch_size=16, learning_rate=5e-3, seed=11,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            bundle = run_distillation(cfg, out, verbose=False)
            report = bundle["report"]
            self.assertLess(report["final_loss"], report["initial_loss"])
            self.assertGreater(report["final_agreement"], 0.5)
            self.assertEqual(len(report["epochs"]), 8)
            self.assertTrue((out / "student.onnx").exists())
            self.assertTrue((out / "student_int8.npz").exists())
            self.assertTrue((out / "student.exynn").exists())
            self.assertEqual(report["onnx_opset"], 17)
            self.assertEqual(report["onnx_nodes"], 9)
            self.assertTrue(report["onnx_reparsed"])
            self.assertIn("not_run", report["onnxruntime_parity"])
            self.assertGreater(report["exynn_npu_structural_share"], 0.9)
            self.assertLess(report["quant_max_abs_err"], 0.02)

    def test_exported_onnx_has_exact_shapes_and_initializers(self) -> None:
        cfg = DistillConfig(input_dim=7, hidden_dim=9, classes=3, samples=32,
                            epochs=1, batch_size=8, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_distillation(cfg, out, verbose=False)
            model = read_onnx(out / "student.onnx")
            self.assertEqual(
                [n.op_type for n in model.nodes],
                ["MatMul", "Add", "Relu", "MatMul", "Add", "Relu", "MatMul", "Add", "Softmax"],
            )
            self.assertEqual(sorted(model.initializers), ["W1", "W2", "W3", "b1", "b2", "b3"])
            self.assertEqual(list(model.initializers["W1"].dims), [7, 9])
            self.assertEqual(list(model.initializers["W3"].dims), [9, 3])
            self.assertEqual(model.inputs[0].shape, [1, 7])
            self.assertEqual(model.outputs[0].shape, [1, 3])
            quant = json.loads((out / "student_quant.json").read_text(encoding="utf-8"))
            self.assertEqual(quant["W1"]["shape"], [7, 9])
            self.assertIn("max_abs_err", quant)

    def test_jsonl_teacher_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher.jsonl"
            lines = [
                {"x": [0.1, 0.2], "logits": [1.0, -1.0, 0.0]},
                {"x": [0.3, -0.4], "logits": [0.0, 2.0, -2.0]},
            ]
            path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
            x, logits = load_teacher_jsonl(path, input_dim=2, classes=3)
            self.assertEqual(x.shape, (2, 2))
            self.assertEqual(logits.shape, (2, 3))

    def test_jsonl_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps({"x": [1.0], "logits": [1.0, 2.0]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_teacher_jsonl(path, input_dim=4, classes=3)

    def test_synthetic_teacher_is_deterministic(self) -> None:
        weights = synthetic_teacher(9, 4)
        np.testing.assert_array_equal(weights, synthetic_teacher(9, 4))
        x = np.linspace(-1.0, 1.0, 18, dtype=np.float32).reshape(2, 9)
        first = teacher_logits(x, weights, 4)
        second = teacher_logits(x, weights, 4)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
