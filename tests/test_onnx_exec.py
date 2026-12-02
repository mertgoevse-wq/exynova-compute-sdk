"""Numerical tests for the host ONNX reference executor (no onnxruntime)."""

from __future__ import annotations

import unittest

import numpy as np

from compiler.exynova_compile.onnx_bridge import (
    encode_model,
    encode_node,
    encode_tensor,
    encode_value_info,
    read_onnx,
)
from compiler.exynova_compile.onnx_exec import (
    OnnxExecError,
    execute_onnx,
    unsupported_nodes,
)
from compiler.exynova_compile.device_plan import build_device_plan


class OnnxExecTest(unittest.TestCase):
    def test_mlp_matches_hand_computed_values(self) -> None:
        raw = encode_model(
            "mlp",
            [
                encode_node("MatMul", ["x", "w"], ["mm"]),
                encode_node("Add", ["mm", "b"], ["biased"]),
                encode_node("Relu", ["biased"], ["act"]),
                encode_node("Softmax", ["act"], ["probs"]),
            ],
            [
                encode_tensor("w", np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)),
                encode_tensor("b", np.asarray([1.0, -1.0], dtype=np.float32)),
            ],
            [encode_value_info("x", [2])],
            [encode_value_info("probs", [2])],
        )
        model = read_onnx(raw)
        out = execute_onnx(model, {"x": np.asarray([1.0, 1.0], dtype=np.float32)})
        # [1,1] @ [[1,2],[3,4]] = [4,6]; +[1,-1] = [5,5]; relu keeps; softmax = [0.5,0.5]
        np.testing.assert_allclose(out["probs"], np.asarray([0.5, 0.5]), atol=1e-6)

    def test_conv_2d_valid_matches_expected(self) -> None:
        raw = encode_model(
            "conv",
            [encode_node("Conv", ["x", "w"], ["y"])],
            [encode_tensor("w", np.ones((1, 1, 2, 2), dtype=np.float32))],
            [encode_value_info("x", [1, 1, 3, 3])],
            [encode_value_info("y", [1, 1, 2, 2])],
        )
        model = read_onnx(raw)
        out = execute_onnx(model, {"x": np.ones((1, 1, 3, 3), dtype=np.float32)})
        np.testing.assert_allclose(out["y"], np.full((1, 1, 2, 2), 4.0), atol=1e-6)

    def test_conv_with_padding_and_stride(self) -> None:
        raw = encode_model(
            "conv_pad",
            [encode_node("Conv", ["x", "w"], ["y"], attrs=None)],
            [encode_tensor("w", np.ones((1, 1, 2, 2), dtype=np.float32))],
            [encode_value_info("x", [1, 1, 2, 2])],
            [encode_value_info("y", [1, 1, 3, 3])],
        )
        model = read_onnx(raw)
        # Patch the pads attribute the way the decoder stores ints.
        model.nodes[0].attrs["pads"] = [1, 1, 1, 1]
        out = execute_onnx(model, {"x": np.ones((1, 1, 2, 2), dtype=np.float32)})
        # 4x4 zero-padded map, 2x2 ones kernel: edge windows sum 1-2, centre sums 4.
        expected = np.asarray([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]])
        np.testing.assert_allclose(out["y"], expected.reshape(1, 1, 3, 3), atol=1e-6)

    def test_gemm_transpose(self) -> None:
        raw = encode_model(
            "gemm",
            [encode_node("Gemm", ["x", "w"], ["y"], attrs=None)],
            [encode_tensor("w", np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))],
            [encode_value_info("x", [2])],
            [encode_value_info("y", [2])],
        )
        model = read_onnx(raw)
        model.nodes[0].attrs["transB"] = 1
        out = execute_onnx(model, {"x": np.asarray([1.0, 1.0], dtype=np.float32)})
        # x @ W^T = [1*1 + 1*2, 1*3 + 1*4] = [3, 7]
        np.testing.assert_allclose(out["y"], np.asarray([3.0, 7.0]), atol=1e-6)

    def test_unsupported_op_is_named_not_ignored(self) -> None:
        raw = encode_model(
            "odd",
            [encode_node("Einsum", ["x"], ["y"])],
            [],
            [encode_value_info("x", [2])],
            [encode_value_info("y", [2])],
        )
        model = read_onnx(raw)
        self.assertEqual(unsupported_nodes(model), [(0, "Einsum")])
        with self.assertRaises(OnnxExecError) as ctx:
            execute_onnx(model, {"x": np.asarray([1.0, 2.0], dtype=np.float32)})
        self.assertIn("Einsum", str(ctx.exception))

    def test_average_pool_excludes_padding_by_default(self) -> None:
        raw = encode_model(
            "avgpool",
            [encode_node("AveragePool", ["x"], ["y"], attrs=None)],
            [],
            [encode_value_info("x", [1, 1, 2, 2])],
            [encode_value_info("y", [1, 1, 3, 3])],
        )
        model = read_onnx(raw)
        model.nodes[0].attrs["kernel_shape"] = [2, 2]
        model.nodes[0].attrs["pads"] = [1, 1, 1, 1]
        out = execute_onnx(model, {"x": np.ones((1, 1, 2, 2), dtype=np.float32)})
        # Padding is excluded from the count, so every window averages to 1.0.
        np.testing.assert_allclose(out["y"], np.ones((1, 1, 3, 3)), atol=1e-6)
        model.nodes[0].attrs["count_include_pad"] = 1
        padded = execute_onnx(model, {"x": np.ones((1, 1, 2, 2), dtype=np.float32)})
        self.assertAlmostEqual(float(padded["y"][0, 0, 0, 0]), 0.25, places=6)

    def test_maxpool_ceil_mode_covers_the_last_window(self) -> None:
        raw = encode_model(
            "ceil",
            [encode_node("MaxPool", ["x"], ["y"], attrs=None)],
            [],
            [encode_value_info("x", [1, 1, 3, 3])],
            [encode_value_info("y", [1, 1, 2, 2])],
        )
        model = read_onnx(raw)
        model.nodes[0].attrs.update({"kernel_shape": [2, 2], "strides": [2, 2], "ceil_mode": 1})
        x = np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3)
        out = execute_onnx(model, {"x": x})
        self.assertEqual(out["y"].shape, (1, 1, 2, 2))
        np.testing.assert_allclose(out["y"].reshape(2, 2), [[5.0, 6.0], [8.0, 9.0]])
        self.assertEqual(out["y"].dtype, np.float32)

    def test_softmax_opset12_flattens_trailing_dims(self) -> None:
        raw = encode_model(
            "softmax_rank4",
            [encode_node("Softmax", ["x"], ["y"], attrs=None)],
            [],
            [encode_value_info("x", [1, 2, 3, 4])],
            [encode_value_info("y", [1, 2, 3, 4])],
        )
        model = read_onnx(raw)
        model.opset = {"": 12}
        x = np.zeros((1, 2, 3, 4), dtype=np.float32)
        out = execute_onnx(model, {"x": x})
        # opset <= 12: one flat distribution over all 24 elements from axis 1 on.
        self.assertAlmostEqual(float(out["y"].sum()), 1.0, places=5)

    def test_softmax_default_axis_follows_opset(self) -> None:
        raw = encode_model(
            "softmax_opset",
            [encode_node("Softmax", ["x"], ["y"], attrs=None)],
            [],
            [encode_value_info("x", [2, 2])],
            [encode_value_info("y", [2, 2])],
        )
        model = read_onnx(raw)
        # opset 12 default axis is 1 (per row); 13+ default is the last axis.
        model.opset = {"": 12}
        out = execute_onnx(model, {"x": np.asarray([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)})
        np.testing.assert_allclose(out["y"][0], [0.5, 0.5], atol=1e-6)
        self.assertGreater(float(out["y"][1, 0]), 0.99)
        model.opset = {"": 13}
        out13 = execute_onnx(model, {"x": np.asarray([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)})
        np.testing.assert_allclose(out13["y"][:, 0], [0.5, 0.99995], atol=1e-3)

    def test_constant_node_accepts_decoded_initializer(self) -> None:
        raw = encode_model(
            "const",
            [encode_node("Constant", [], ["c"], attrs=None), encode_node("Identity", ["c"], ["y"])],
            [encode_tensor("w", np.asarray([2.0, 3.0], dtype=np.float32))],
            [],
            [encode_value_info("y", [2])],
        )
        model = read_onnx(raw)
        model.nodes[0].attrs["value"] = model.initializers["w"]
        out = execute_onnx(model, {})
        np.testing.assert_allclose(out["y"], np.asarray([2.0, 3.0]), atol=1e-6)

    def test_missing_feed_is_rejected(self) -> None:
        raw = encode_model(
            "id",
            [encode_node("Identity", ["x"], ["y"])],
            [],
            [encode_value_info("x", [2])],
            [encode_value_info("y", [2])],
        )
        with self.assertRaises(OnnxExecError):
            execute_onnx(read_onnx(raw), {})

    def test_wrong_feed_shape_is_rejected(self) -> None:
        raw = encode_model(
            "id",
            [encode_node("Identity", ["x"], ["y"])],
            [],
            [encode_value_info("x", [2, 3])],
            [encode_value_info("y", [2, 3])],
        )
        with self.assertRaises(OnnxExecError):
            execute_onnx(read_onnx(raw), {"x": np.zeros((3, 2), dtype=np.float32)})


class DevicePlanBatchTest(unittest.TestCase):
    def test_reshape_zero_minus_one_survives_a_batch_override(self) -> None:
        # [0, -1] means "keep dim0, infer the rest". Resolving -1 against the
        # whole tensor instead of the already-resolved dims produced [8, 8000]
        # for a batched [8, 1000, 1, 1] flatten, and the device executor
        # rejected the plan. MobileNetV2's final Reshape is exactly this shape.
        raw = encode_model(
            "flat",
            [encode_node("Reshape", ["x", "shape"], ["y"])],
            [encode_tensor("shape", np.asarray([0, -1], dtype=np.int64))],
            [encode_value_info("x", [1, 2, 1, 1])],
            [encode_value_info("y", [1, 2])],
        )
        plan = build_device_plan(read_onnx(raw), batch=8)
        out = plan.tensors["y"]
        self.assertEqual(list(out.dims), [8, 2])


if __name__ == "__main__":
    unittest.main()
