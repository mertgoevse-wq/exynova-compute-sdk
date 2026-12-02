"""Tests for the dependency-free ONNX bridge.

The fixtures are written with the bridge's own protobuf encoder, then read back,
shape-inferred, partitioned and written as ``.exynn``. No ``onnx`` package and no
network are involved.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.exynova_compile.onnx_bridge import (
    OnnxError,
    build_plan,
    encode_model,
    encode_node,
    encode_tensor,
    encode_value_info,
    load_model_zoo,
    read_exynn_plan,
    read_onnx,
    validate_model_zoo,
    write_exynn_plan,
)


def _tiny_cnn(dynamic_hw: bool = False) -> bytes:
    hw = None if dynamic_hw else 32
    conv = encode_node(
        "Conv", ["input", "conv_w", "conv_b"], ["conv"],
        "conv0", {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1], "strides": [1, 1], "group": 1},
    )
    relu = encode_node("Relu", ["conv"], ["relu"], "relu0")
    pool = encode_node("MaxPool", ["relu"], ["pool"], "pool0", {"kernel_shape": [2, 2], "strides": [2, 2]})
    flat = encode_node("Flatten", ["pool"], ["flat"], "flat0", {"axis": 1})
    gemm = encode_node("Gemm", ["flat", "fc_w", "fc_b"], ["logits"], "fc0", {"transB": 0})
    softmax = encode_node("Softmax", ["logits"], ["probs"], "softmax0", {"axis": -1})
    return encode_model(
        "tiny_cnn",
        [conv, relu, pool, flat, gemm, softmax],
        [
            encode_tensor("conv_w", np.ones((8, 3, 3, 3), dtype=np.float32)),
            encode_tensor("conv_b", np.zeros((8,), dtype=np.float32)),
            encode_tensor("fc_w", np.ones((2048, 10), dtype=np.float32)),
            encode_tensor("fc_b", np.zeros((10,), dtype=np.float32)),
        ],
        [encode_value_info("input", [1, 3, hw, hw])],
        [encode_value_info("probs", [1, 10])],
    )


class OnnxReaderTests(unittest.TestCase):
    def test_reads_nodes_initializers_and_opset(self) -> None:
        model = read_onnx(_tiny_cnn())
        self.assertEqual(model.ir_version, 8)
        self.assertEqual(model.opset_version, 17)
        self.assertEqual([n.op_type for n in model.nodes],
                         ["Conv", "Relu", "MaxPool", "Flatten", "Gemm", "Softmax"])
        self.assertEqual(model.initializer_param_count(), 8 * 27 + 8 + 2048 * 10 + 10)
        self.assertEqual(model.inputs[0].shape, [1, 3, 32, 32])
        self.assertEqual(model.outputs[0].shape, [1, 10])
        self.assertEqual(model.nodes[0].attrs["kernel_shape"], [3, 3])
        self.assertEqual(model.nodes[4].attr_int("transB"), 0)

    def test_tensor_values_decode(self) -> None:
        model = read_onnx(_tiny_cnn())
        values = model.initializers["fc_w"].values()
        self.assertIsNotNone(values)
        self.assertEqual(values.shape, (2048, 10))
        self.assertEqual(float(values.sum()), 20480.0)

    def test_rejects_non_onnx_and_truncated_input(self) -> None:
        with self.assertRaises(OnnxError):
            read_onnx(b"ENNC\x00\x00\x00\x00" + b"\x00" * 32)
        with self.assertRaises(OnnxError):
            read_onnx(b"\x08")
        with self.assertRaises(OnnxError):
            read_onnx(b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff")

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(OnnxError):
            read_onnx(Path("does-not-exist-12345.onnx"))

    def test_unknown_dimension_keeps_rank(self) -> None:
        raw = encode_model(
            "dynamic",
            [encode_node("Relu", ["x"], ["y"])],
            [],
            [encode_value_info("x", [None, 3])],
            [encode_value_info("y", [None, 3])],
        )
        model = read_onnx(raw)
        self.assertEqual(model.inputs[0].shape, [None, 3])
        self.assertEqual(model.outputs[0].shape, [None, 3])


class ShapeAndPartitionTests(unittest.TestCase):
    def test_conv_pool_gemm_shapes_and_flops(self) -> None:
        plan = build_plan(read_onnx(_tiny_cnn()))
        shapes = [node["output_shapes"][0] for node in plan["nodes"]]
        self.assertEqual(shapes[0], [1, 8, 32, 32])
        self.assertEqual(shapes[2], [1, 8, 16, 16])
        self.assertEqual(shapes[3], [1, 2048])
        self.assertEqual(shapes[4], [1, 10])
        # Conv FLOPs = 2 * 1 * 8 * 32 * 32 * 3 * 3 * 3
        self.assertEqual(plan["nodes"][0]["flops"], 442368)
        self.assertEqual(plan["nodes"][4]["flops"], 40960)

    def test_nodes_are_device_executable_but_never_npu_executable(self) -> None:
        plan = build_plan(read_onnx(_tiny_cnn()))
        self.assertEqual(plan["summary"]["nodes_by_target_pu"], {"NPU": 6})
        self.assertGreater(plan["summary"]["npu_structural_flop_share"], 0.9)
        # The NPU stays structurally claimed and never executable (BLK-05).
        self.assertFalse(plan["status"]["npu_executable"])
        self.assertFalse(plan["status"]["isa_verified"])
        self.assertEqual(plan["status"]["blocker"], "BLK-05")
        self.assertNotIn("NPU_ENN", plan["summary"]["nodes_by_runtime_backend"])
        # Since the .exyndev executor exists, supported nodes really are runnable
        # today - on CPU/GPU only, and the status must say so explicitly.
        self.assertTrue(all(n["kernel_available"] for n in plan["nodes"]))
        self.assertTrue(all(n["runnable_today"] for n in plan["nodes"]))
        self.assertTrue(plan["status"]["device_executable"])
        self.assertTrue(plan["status"]["cpu_executable"])
        self.assertTrue(plan["status"]["gpu_executable"])
        self.assertEqual(plan["status"]["device_unsupported_ops"], [])
        self.assertEqual(plan["status"]["executor"], "runtime/onnx_runtime.cpp")
        # NPU partitioning as a whole is still infeasible; the structural split
        # remains complete so the report distinguishes intent from execution.
        self.assertFalse(plan["summary"]["partition_feasible"])
        self.assertTrue(plan["summary"]["structural_partition_complete"])

    def test_dynamic_shape_rejects_npu_assignment(self) -> None:
        plan = build_plan(read_onnx(_tiny_cnn(dynamic_hw=True)))
        conv = plan["nodes"][0]
        self.assertEqual(conv["target_pu"], "GPU")
        self.assertIn("static shape unknown", conv["reason"])
        self.assertEqual(conv["runtime_backend"], "GPU_VULKAN")

    def test_vector_matrix_matmul_keeps_rank(self) -> None:
        raw = encode_model(
            "vecmat",
            [encode_node("MatMul", ["v", "w"], ["y"])],
            [encode_tensor("w", np.ones((4, 3), dtype=np.float32))],
            [encode_value_info("v", [4])],
            [encode_value_info("y", [3])],
        )
        plan = build_plan(read_onnx(raw))
        self.assertEqual(plan["nodes"][0]["output_shapes"][0], [3])

    def test_unknown_op_falls_back_to_cpu(self) -> None:
        raw = encode_model(
            "odd",
            [encode_node("Einsum", ["a", "b"], ["c"], "einsum")],
            [encode_tensor("a", np.ones((2, 2), dtype=np.float32)),
             encode_tensor("b", np.ones((2, 2), dtype=np.float32))],
            [encode_value_info("a", [2, 2])],
            [encode_value_info("c", [2, 2])],
        )
        node = build_plan(read_onnx(raw))["nodes"][0]
        self.assertEqual(node["target_pu"], "CPU")
        self.assertEqual(node["runtime_backend"], "CPU_NEON")

    def test_plan_is_deterministic(self) -> None:
        raw = _tiny_cnn()
        first = build_plan(read_onnx(raw))
        second = build_plan(read_onnx(raw))
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))


class ExynnContainerTests(unittest.TestCase):
    def test_roundtrip_and_honesty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tiny.exynn"
            plan = build_plan(read_onnx(_tiny_cnn()))
            write_exynn_plan(plan, out)
            loaded = read_exynn_plan(out)
            self.assertEqual(loaded["format"], "exynn-plan")
            self.assertEqual(loaded["version"], 1)
            self.assertEqual(len(loaded["nodes"]), 6)
            self.assertEqual(loaded["graph"]["parameters"], 8 * 27 + 8 + 2048 * 10 + 10)
            self.assertEqual(
                loaded["summary"]["estimated_peak_bytes"],
                loaded["weights"]["total_bytes"] + loaded["summary"]["estimated_activation_bytes"],
            )
            self.assertFalse(loaded["status"]["npu_executable"])
            self.assertEqual(loaded["source"]["opset"], {"ai.onnx": 17})
            # Weight manifest keeps a real SHA-256 and source byte range.
            weight = next(w for w in loaded["weights"]["tensors"] if w["name"] == "fc_w")
            self.assertEqual(len(weight["sha256"]), 64)
            self.assertGreater(weight["source_offset"], 0)
            self.assertEqual(weight["source_length"], 2048 * 10 * 4)

    def test_rejects_plan_that_claims_npu_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.exynn"
            path.write_text(json.dumps({
                "format": "exynn-plan", "version": 1,
                "status": {"npu_executable": True},
            }), encoding="utf-8")
            with self.assertRaises(OnnxError):
                read_exynn_plan(path)


class ModelZooTests(unittest.TestCase):
    def test_zoo_is_valid_and_permissive(self) -> None:
        models = load_model_zoo()
        self.assertGreaterEqual(len(models), 10)
        self.assertEqual(validate_model_zoo(models), [])
        ids = {entry["id"] for entry in models}
        self.assertIn("mobilenetv3-small", ids)
        self.assertIn("whisper-tiny-encoder", ids)
        self.assertIn("yolox-nano", ids)
        self.assertNotIn("yolov8n", ids, "YOLOv8 is AGPL and must stay out of the zoo")
        for entry in models:
            self.assertNotIn("gpl", entry["license"].lower(), entry["id"])
        humanseg = next(entry for entry in models if entry["id"] == "humanseg-ex8845")
        self.assertFalse(humanseg["redistributable"])

    def test_numpy_executor_table_matches_the_executor(self) -> None:
        # Two hand-maintained tables describe the same truth; this is the test
        # that keeps them from drifting silently.
        from compiler.exynova_compile import onnx_exec, onnx_ops

        self.assertEqual(set(onnx_ops.NUMPY_EXECUTOR_OPS), set(onnx_exec._OPS))

    def test_validator_catches_duplicates_and_gpl(self) -> None:
        models = [
            {"id": "a", "display_name": "a", "family": "f", "format": "onnx",
             "source_url": "https://example.com", "license": "GPL-3.0", "opset": 17,
             "input": {}, "target_pu": {"npu": []}, "why_it_fits_a56": "x"},
            {"id": "a", "display_name": "a", "family": "f", "format": "onnx",
             "source_url": "http://example.com", "license": "MIT", "opset": 17,
             "input": {}, "target_pu": {}, "why_it_fits_a56": "x"},
        ]
        errors = validate_model_zoo(models)
        self.assertTrue(any("duplicate" in e for e in errors))
        self.assertTrue(any("GPL" in e for e in errors))
        self.assertTrue(any("https" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
