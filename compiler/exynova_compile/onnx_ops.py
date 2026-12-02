# Licensed under the Apache License, Version 2.0
"""Single source of truth for the ONNX op subset across compiler and runtime.

Three consumers used to keep their own table: the host planner's
``HOST_EXECUTOR_OPS``, the numpy executor's ``_OPS`` and the device-plan op ids.
They are now defined once here; ``tests/test_device_plan.py`` asserts that the
numpy executor, the device plan writer and ``runtime/include/exynova/onnx_runtime.h``
still agree, so a new kernel cannot be added to one side only.

``DEVICE_OPS`` is ordered by op id. The ids are written into ``.exyndev`` files
and must never be renumbered; append new ops at the end.
"""

from __future__ import annotations

#: Op name -> wire id used in .exyndev plans (mirrored in onnx_runtime.h).
DEVICE_OPS: dict[str, int] = {
    "Conv": 1,
    "Add": 2,
    "Relu": 3,
    "MaxPool": 4,
    "Reshape": 5,
    "MatMul": 6,
    "Gemm": 7,
    "Softmax": 8,
    "BatchNormalization": 9,
    "GlobalAveragePool": 10,
    "AveragePool": 11,
    "Clip": 12,
    "Flatten": 13,
    "Identity": 14,
    "Mul": 15,
    "Sub": 16,
    "Div": 17,
    "Sigmoid": 18,
    "Tanh": 19,
    "Transpose": 20,
    "Concat": 21,
}

DEVICE_OP_NAMES = frozenset(DEVICE_OPS)

#: Attributes written into .exyndev plans (mirrored in onnx_runtime.h).
ATTR_IDS: dict[str, int] = {
    "pads": 1,
    "strides": 2,
    "dilations": 3,
    "group": 4,
    "kernel_shape": 5,
    "axis": 6,
    "alpha": 7,
    "beta": 8,
    "transA": 9,
    "transB": 10,
    "shape": 11,
    "min": 12,
    "max": 13,
    "ceil_mode": 14,
    "count_include_pad": 15,
    "epsilon": 16,
    "perm": 17,
}

#: Ops implemented by the numpy reference executor (compiler/exynova_compile/onnx_exec.py).
#: A superset of the device ops: host-side validation may use ops the phone has no
#: kernel for, but the planner never reports those as device-runnable.
NUMPY_EXECUTOR_OPS = frozenset({
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Relu", "LeakyRelu",
    "Sigmoid", "Tanh", "Softmax", "Clip", "Reshape", "Flatten", "Identity",
    "Transpose", "Concat", "Squeeze", "Unsqueeze", "Cast", "Conv", "MaxPool",
    "AveragePool", "GlobalAveragePool", "Constant", "BatchNormalization",
})

#: Ops with a Vulkan compute kernel in backends/vulkan (the rest run on CPU
#: inside the same plan; a plan is never reported as fully GPU-executable).
GPU_KERNEL_OPS = frozenset({"Conv", "MatMul", "Relu", "Add", "Softmax"})


def op_name(op_id: int) -> str:
    for name, value in DEVICE_OPS.items():
        if value == op_id:
            return name
    return f"op_{op_id}"
