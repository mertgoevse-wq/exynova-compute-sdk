# Licensed under the Apache License, Version 2.0
"""Emit an executable ``.exyndev`` plan for the ExyNova C++ ONNX runtime.

The host planner (:mod:`onnx_bridge`) describes *where* an ONNX graph could run.
This module produces the artifact the phone actually executes: a flat,
dependency-free binary plan with float32 weights embedded, static shapes, folded
BatchNorm layers and pre-resolved Reshape targets.

Format v1 (all integers little-endian, strings u16 length + UTF-8 bytes)::

    "EXYNDEV1" | u32 version
    u32 input_count      { str name, u32 dtype, u32 rank, u32 dims[rank] }
    u32 tensor_count     { str name, u32 dtype, u32 rank, u32 dims[rank],
                           u64 data_len, u64 data_offset }   # UINT64_MAX = activation
    u32 node_count       { u32 op, u32 n_in, str in[n_in],
                           u32 n_out, str out[n_out],
                           u32 n_attrs, { u16 key, u32 count, f32 value[count] } }
    u32 output_count     { str name }
    u64 data_len         raw float32 tensor data

The op and attribute ids are mirrored in ``runtime/include/exynova/onnx_runtime.h``;
``tests/test_device_plan.py`` parses that header so the two cannot drift silently.
"""

from __future__ import annotations

import struct
import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .onnx_bridge import Initializer, OnnxModel, OnnxNode, infer_shapes
from .onnx_ops import ATTR_IDS, DEVICE_OP_NAMES, DEVICE_OPS as OP_IDS

MAGIC = b"EXYNDEV1"
VERSION = 1
NO_DATA = 0xFFFFFFFFFFFFFFFF

# Ops the C++ runtime implements with a real kernel (single registry: onnx_ops).
DEVICE_OPS: frozenset[str] = DEVICE_OP_NAMES

# Constant-foldable ops are evaluated at compile time and never reach the phone.
CONST_FOLD_OPS = frozenset({"Reshape", "Identity", "Flatten", "Transpose", "Squeeze", "Unsqueeze"})


class DevicePlanError(ValueError):
    """Raised when a graph cannot be represented by the device executor."""


@dataclass
class DeviceNode:
    op: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class DeviceTensor:
    name: str
    dims: list[int]
    data: np.ndarray | None = None
    dtype: str = "float32"


@dataclass
class DevicePlan:
    source: str
    tensors: dict[str, DeviceTensor]
    nodes: list[DeviceNode]
    inputs: list[str]
    outputs: list[str]
    folded_batchnorm: int = 0
    folded_constants: int = 0

    def summary(self) -> dict[str, Any]:
        weights = sum(int(t.data.nbytes) for t in self.tensors.values() if t.data is not None)
        return {
            "format": "exyndev",
            "version": VERSION,
            "source": self.source,
            "nodes": len(self.nodes),
            "tensors": len(self.tensors),
            "inputs": self.inputs,
            "outputs": self.outputs,
            "weight_bytes": weights,
            "ops": sorted({n.op for n in self.nodes}),
            "folded_batchnorm": self.folded_batchnorm,
            "folded_constants": self.folded_constants,
        }


# ---------------------------------------------------------------------------
# Graph passes
# ---------------------------------------------------------------------------


def _const_array(init: Initializer) -> np.ndarray | None:
    values = init.values()
    if values is None:
        return None
    return np.asarray(values)


def _copy_nodes(nodes: Sequence[OnnxNode]) -> list[OnnxNode]:
    """Compile passes mutate nodes; never mutate the caller's model in place."""
    return [
        replace(n, inputs=list(n.inputs), outputs=list(n.outputs), attrs=copy.deepcopy(n.attrs))
        for n in nodes
    ]


def fold_batch_norm(model: OnnxModel) -> tuple[OnnxModel, int]:
    """Fold ``Conv -> BatchNormalization`` into the convolution weights.

    Only fires when the conv output feeds exactly one BatchNorm and is not a
    graph output. The arithmetic matches inference-mode BatchNorm exactly:
    ``s = gamma / sqrt(var + eps)``, ``W' = W * s[o]``, ``b' = (b - mean) * s + beta``.
    """
    work_nodes = _copy_nodes(model.nodes)
    consumers: dict[str, list[int]] = {}
    for node in work_nodes:
        for name in node.inputs:
            if name:
                consumers.setdefault(name, []).append(node.index)
    graph_outputs = {info.name for info in model.outputs}

    by_index = {n.index: n for n in work_nodes}
    drop: set[int] = set()
    replace_output: dict[str, str] = {}
    new_initializers = dict(model.initializers)
    folded = 0

    for node in work_nodes:
        if node.op_type != "BatchNormalization" or len(node.inputs) < 5:
            continue
        producer = _producer_of(node.inputs[0], by_index)
        if producer is None or producer.op_type != "Conv":
            continue
        prev_out = producer.outputs[0]
        if len(consumers.get(prev_out, [])) != 1 or prev_out in graph_outputs:
            continue
        if prev_out in replace_output:
            continue
        names = node.inputs
        params = [model.initializers.get(n) for n in names[1:5]]
        if any(p is None for p in params):
            continue
        arrays = [_const_array(p) for p in params if p is not None]
        if any(a is None for a in arrays):
            continue
        gamma, beta, mean, var = (np.asarray(a, dtype=np.float32).reshape(-1) for a in arrays)
        conv_w = model.initializers.get(producer.inputs[1])
        if conv_w is None:
            continue
        weight = _const_array(conv_w)
        if weight is None or weight.ndim != 4:
            continue
        out_channels = weight.shape[0]
        if not (gamma.size == beta.size == mean.size == var.size == out_channels):
            continue
        eps = float(node.attr_float("epsilon", 1e-5))
        scale = (gamma / np.sqrt(var + np.float32(eps))).astype(np.float32)
        bias = np.zeros(out_channels, dtype=np.float32)
        if len(producer.inputs) > 2 and producer.inputs[2] in model.initializers:
            conv_b = _const_array(model.initializers[producer.inputs[2]])
            if conv_b is not None and conv_b.size == out_channels:
                bias = np.asarray(conv_b, dtype=np.float32).reshape(-1)
        new_w = (weight.astype(np.float32) * scale.reshape(-1, 1, 1, 1)).astype(np.float32)
        new_b = ((bias - mean.astype(np.float32)) * scale + beta.astype(np.float32)).astype(np.float32)

        w_name = producer.inputs[1]
        new_initializers[w_name] = Initializer(
            name=w_name,
            dims=list(conv_w.dims),
            data_type=1,
            _values=new_w,
        )
        b_name = producer.inputs[2] if len(producer.inputs) > 2 and producer.inputs[2] else f"{w_name}__bn_bias"
        new_initializers[b_name] = Initializer(
            name=b_name, dims=[out_channels], data_type=1, _values=new_b
        )
        if len(producer.inputs) > 2:
            producer.inputs[2] = b_name
        else:
            producer.inputs.append(b_name)
        drop.add(node.index)
        # Downstream nodes read the BatchNorm output, so point them at the conv.
        replace_output[node.outputs[0]] = prev_out
        folded += 1

    if not folded:
        return model, 0

    nodes: list[OnnxNode] = []
    for node in work_nodes:
        if node.index in drop:
            continue
        node.inputs = [replace_output.get(n, n) for n in node.inputs]
        nodes.append(node)
    new_outputs = [replace(info, name=replace_output.get(info.name, info.name)) for info in model.outputs]
    folded_model = OnnxModel(
        source_name=model.source_name,
        size_bytes=model.size_bytes,
        sha256=model.sha256,
        ir_version=model.ir_version,
        producer=model.producer,
        opset=dict(model.opset),
        graph_name=model.graph_name,
        nodes=nodes,
        initializers=new_initializers,
        inputs=model.inputs,
        outputs=new_outputs,
        value_info=dict(model.value_info),
    )
    return folded_model, folded


def _producer_of(name: str, by_index: dict[int, OnnxNode]) -> OnnxNode | None:
    for node in by_index.values():
        if name in node.outputs:
            return node
    return None


def _fold_constants(model: OnnxModel) -> tuple[OnnxModel, int, dict[str, np.ndarray]]:
    """Evaluate pure shape ops over initializers once, at compile time."""
    consts: dict[str, np.ndarray] = {}
    for name, init in model.initializers.items():
        values = init.values()
        if values is not None:
            consts[name] = np.asarray(values)
    alias: dict[str, str] = {}
    nodes: list[OnnxNode] = []
    folded = 0
    work_nodes = _copy_nodes(model.nodes)
    for node in work_nodes:
        inputs = [alias.get(n, n) for n in node.inputs]
        node.inputs = inputs
        if node.op_type in CONST_FOLD_OPS and node.inputs and all(
            (not n) or n in consts for n in node.inputs
        ):
            try:
                value = _eval_const_node(node, [consts.get(n) for n in node.inputs])
            except Exception:  # noqa: BLE001 - keep the node if folding is not exact
                value = None
            if value is not None and len(node.outputs) == 1:
                out = node.outputs[0]
                consts[out] = value
                alias[out] = out
                folded += 1
                continue
        nodes.append(node)
    if not folded:
        return model, 0, consts
    folded_model = OnnxModel(
        source_name=model.source_name,
        size_bytes=model.size_bytes,
        sha256=model.sha256,
        ir_version=model.ir_version,
        producer=model.producer,
        opset=dict(model.opset),
        graph_name=model.graph_name,
        nodes=nodes,
        initializers=model.initializers,
        inputs=model.inputs,
        outputs=model.outputs,
        value_info=dict(model.value_info),
    )
    return folded_model, folded, consts


def _eval_const_node(node: OnnxNode, values: Sequence[np.ndarray | None]) -> np.ndarray | None:
    x = values[0]
    if x is None:
        return None
    if node.op_type == "Identity":
        return x
    if node.op_type == "Reshape":
        target = values[1] if len(values) > 1 and values[1] is not None else None
        if target is None:
            return None
        return x.reshape(_resolve_reshape(list(np.asarray(target).astype(np.int64).reshape(-1)), x.shape))
    if node.op_type == "Flatten":
        axis = node.attr_int("axis", 1)
        axis = axis + x.ndim if axis < 0 else axis
        return x.reshape(int(np.prod(x.shape[:axis])), -1)
    if node.op_type == "Transpose":
        return np.transpose(x, axes=node.attr_ints("perm") or None)
    if node.op_type == "Squeeze":
        axes = node.attr_ints("axes") or [i for i, d in enumerate(x.shape) if d == 1]
        return np.squeeze(x, axis=tuple(axes))
    if node.op_type == "Unsqueeze":
        axes = node.attr_ints("axes") or [0]
        out = x
        for ax in sorted(axes):
            out = np.expand_dims(out, ax)
        return out
    return None


def _resolve_reshape(target: Sequence[int], shape: Sequence[int]) -> list[int]:
    total = int(np.prod(shape))
    resolved: list[int] = []
    for value in target:
        if value == 0:
            resolved.append(int(shape[len(resolved)]))
        else:
            resolved.append(int(value))
    if -1 in resolved:
        known = int(np.prod([d for d in resolved if d != -1]))
        if known == 0 or total % known:
            raise DevicePlanError(f"cannot resolve reshape {list(target)} for {list(shape)}")
        resolved[resolved.index(-1)] = total // known
    if int(np.prod(resolved)) != total:
        raise DevicePlanError(f"reshape {list(target)} does not conserve elements of {list(shape)}")
    return resolved


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------


def _attrs_for(node: OnnxNode, shapes: dict[str, list[int] | None], consts: dict[str, np.ndarray], opset: int) -> dict[str, list[float]]:
    attrs: dict[str, list[float]] = {}

    def put(key: str, values: Iterable[float]) -> None:
        vals = [float(v) for v in values]
        if vals:
            attrs[key] = vals

    if node.op_type == "Conv":
        put("pads", node.attr_ints("pads", [0, 0, 0, 0]))
        put("strides", node.attr_ints("strides", [1, 1]))
        put("dilations", node.attr_ints("dilations", [1, 1]))
        put("group", [node.attr_int("group", 1)])
        w_shape = _shape_of(node.inputs[1], shapes, consts)
        put("kernel_shape", node.attr_ints("kernel_shape") or (w_shape[2:] if w_shape else []))
        auto = node.attr_str("auto_pad", "NOTSET")
        if auto in ("SAME_UPPER", "SAME_LOWER"):
            # Compile the SAME_* pads to explicit values using the real input shape.
            x_shape = _shape_of(node.inputs[0], shapes, consts)
            w_shape = _shape_of(node.inputs[1], shapes, consts)
            if x_shape and w_shape:
                strides = node.attr_ints("strides", [1, 1])
                dil = node.attr_ints("dilations", [1, 1])
                pads = []
                for axis in range(2):
                    out = -(-x_shape[2 + axis] // strides[axis])
                    total = max(0, (out - 1) * strides[axis] + dil[axis] * (w_shape[2 + axis] - 1) + 1 - x_shape[2 + axis])
                    if auto == "SAME_UPPER":
                        pads.extend([total // 2, total - total // 2])
                    else:
                        pads.extend([total - total // 2, total // 2])
                put("pads", pads)
    elif node.op_type in ("MaxPool", "AveragePool"):
        put("kernel_shape", node.attr_ints("kernel_shape"))
        put("strides", node.attr_ints("strides", [1, 1]))
        put("dilations", node.attr_ints("dilations", [1, 1]))
        put("pads", node.attr_ints("pads", [0, 0, 0, 0]))
        put("ceil_mode", [node.attr_int("ceil_mode", 0)])
        put("count_include_pad", [node.attr_int("count_include_pad", 0)])
    elif node.op_type == "Reshape":
        out_shape = shapes.get(node.outputs[0])
        if out_shape is None:
            raise DevicePlanError(f"Reshape at node {node.index} has no static output shape")
        put("shape", out_shape)
    elif node.op_type == "Gemm":
        put("transA", [node.attr_int("transA", 0)])
        put("transB", [node.attr_int("transB", 0)])
        put("alpha", [node.attr_float("alpha", 1.0)])
        put("beta", [node.attr_float("beta", 1.0)])
    elif node.op_type == "Softmax":
        axis = node.attrs.get("axis")
        put("axis", [int(axis) if isinstance(axis, int) else (-1 if opset >= 13 else 1)])
    elif node.op_type == "BatchNormalization":
        put("epsilon", [node.attr_float("epsilon", 1e-5)])
    elif node.op_type == "Clip":
        lo = node.attrs.get("min")
        hi = node.attrs.get("max")
        if isinstance(lo, (int, float)):
            put("min", [float(lo)])
        elif len(node.inputs) > 1 and node.inputs[1] in consts:
            put("min", [float(np.asarray(consts[node.inputs[1]]).reshape(-1)[0])])
        if isinstance(hi, (int, float)):
            put("max", [float(hi)])
        elif len(node.inputs) > 2 and node.inputs[2] in consts:
            put("max", [float(np.asarray(consts[node.inputs[2]]).reshape(-1)[0])])
        if "min" not in attrs:
            put("min", [-3.4028234663852886e38])
        if "max" not in attrs:
            put("max", [3.4028234663852886e38])
    elif node.op_type == "Flatten":
        put("axis", [node.attr_int("axis", 1)])
    elif node.op_type == "Transpose":
        put("perm", node.attr_ints("perm"))
    elif node.op_type == "Concat":
        put("axis", [node.attr_int("axis", 0)])
    return attrs


def _shape_of(name: str, shapes: dict[str, list[int] | None], consts: dict[str, np.ndarray]) -> list[int] | None:
    if name in shapes and shapes[name] is not None:
        return [int(v) for v in shapes[name]]  # type: ignore[arg-type]
    if name in consts:
        return [int(v) for v in np.asarray(consts[name]).shape]
    return None


def build_device_plan(model: OnnxModel, *, batch: int | None = None) -> DevicePlan:
    """Compile ``model`` into an executable device plan."""
    work, folded_constants, consts = _fold_constants(model)
    work, folded_bn = fold_batch_norm(work)

    if batch is not None:
        if batch < 1:
            raise DevicePlanError("batch must be >= 1")
        if not work.inputs:
            raise DevicePlanError("graph has no inputs")
        shape = work.inputs[0].shape
        if not shape:
            raise DevicePlanError("graph input has no static shape")
        work.inputs = [replace(work.inputs[0], shape=[int(batch)] + [int(v) for v in shape[1:]])] + list(work.inputs[1:])

    opset = work.opset_version
    shapes, _, _ = infer_shapes(work)

    # Map input tensor shapes onto the (possibly batch-overridden) graph inputs.
    for info in work.inputs:
        if info.shape is not None:
            shapes[info.name] = [int(v) for v in info.shape]

    if batch is not None and batch > 1:
        # Static Reshape targets carry the source batch (usually 1) and are often
        # [1, -1] or [1, N]. Copying only the leading digit leaves a -1 the
        # emitter resolves against the unbatched element count, which produced
        # [8, 8000] for MobileNet's final flatten and failed the shape check.
        # Recompute the whole target from the real batched input count instead.
        for node in work.nodes:
            if node.op_type != "Reshape" or len(node.inputs) < 2:
                continue
            init = work.initializers.get(node.inputs[1])
            if init is None:
                continue
            values = init.values()
            if values is None:
                continue
            target = [int(v) for v in np.asarray(values).reshape(-1)]
            src_shape = shapes.get(node.inputs[0])
            if not target or not src_shape:
                continue
            count = 1
            for v in src_shape:
                count *= int(v)
            if target[0] not in (1, -1, int(batch)) or count % int(batch) != 0:
                continue
            flat = [int(batch), count // int(batch)]
            work.initializers[node.inputs[1]] = Initializer(
                name=init.name,
                dims=[len(flat)],
                data_type=init.data_type,
                _values=np.asarray(flat, dtype=np.int64),
            )

    unsupported = sorted({n.op_type for n in work.nodes if n.op_type not in DEVICE_OPS})
    if unsupported:
        raise DevicePlanError(f"unsupported op(s) for the device executor: {', '.join(unsupported)}")

    tensors: dict[str, DeviceTensor] = {}
    for name, init in work.initializers.items():
        values = consts.get(name)
        if values is None:
            values = init.values()
        if values is None:
            raise DevicePlanError(f"initializer {name!r} has no decodable value")
        array = np.asarray(values)
        if array.dtype != np.float32:
            if array.dtype.kind in "iu" and name.endswith("_shape"):
                continue
            try:
                array = array.astype(np.float32)
            except (TypeError, ValueError) as exc:
                raise DevicePlanError(f"initializer {name!r} cannot be converted to float32") from exc
        tensors[name] = DeviceTensor(name=name, dims=[int(v) for v in array.shape], data=array.reshape(-1))

    for name, array in consts.items():
        if name in tensors:
            continue
        if np.asarray(array).dtype.kind in "iu":
            continue
        arr = np.asarray(array)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        tensors[name] = DeviceTensor(name=name, dims=[int(v) for v in arr.shape], data=arr.reshape(-1))

    graph_inputs = [i.name for i in work.inputs if i.name not in work.initializers]
    for name in graph_inputs:
        if name in tensors:
            continue
        shape = shapes.get(name)
        if shape is None:
            raise DevicePlanError(f"graph input {name!r} has no static shape")
        tensors[name] = DeviceTensor(name=name, dims=[int(v) for v in shape])

    nodes: list[DeviceNode] = []
    referenced: set[str] = set()
    for node in work.nodes:
        out = node.outputs[0]
        shape = shapes.get(out)
        if shape is None:
            raise DevicePlanError(f"node {node.index} ({node.op_type}) output {out!r} has no static shape")
        if node.outputs and node.outputs[0] not in tensors:
            tensors[node.outputs[0]] = DeviceTensor(name=out, dims=[int(v) for v in shape])
        # Reshape/Flatten targets are baked into the tensor dims, so the int64
        # shape input is compile-time only and must not reach the device.
        node_inputs = [n for n in node.inputs if n]
        if node.op_type in ("Reshape", "Flatten"):
            node_inputs = node_inputs[:1]
        for name in node_inputs:
            referenced.add(name)
        nodes.append(
            DeviceNode(
                op=node.op_type,
                inputs=node_inputs,
                outputs=[n for n in node.outputs if n],
                attrs=_attrs_for(node, shapes, consts, opset),
            )
        )

    # Drop initializers that no node reads (for example folded shape tensors).
    for name in list(tensors):
        if tensors[name].data is not None and name not in referenced:
            del tensors[name]

    outputs = [info.name for info in work.outputs if info.name in tensors]
    if len(outputs) != len(work.outputs):
        missing = [i.name for i in work.outputs if i.name not in tensors]
        raise DevicePlanError(f"graph output(s) without a tensor: {missing}")

    return DevicePlan(
        source=model.source_name,
        tensors=tensors,
        nodes=nodes,
        inputs=graph_inputs,
        outputs=outputs,
        folded_batchnorm=folded_bn,
        folded_constants=folded_constants,
    )


# ---------------------------------------------------------------------------
# Binary writer
# ---------------------------------------------------------------------------


def _w_str(out: bytearray, value: str) -> None:
    raw = value.encode("utf-8")
    if len(raw) > 0xFFFF:
        raise DevicePlanError(f"name too long ({len(raw)} bytes)")
    out += struct.pack("<H", len(raw)) + raw


def _w_u32(out: bytearray, value: int) -> None:
    out += struct.pack("<I", int(value))


def _w_u64(out: bytearray, value: int) -> None:
    out += struct.pack("<Q", int(value))


def encode_device_plan(plan: DevicePlan) -> bytes:
    out = bytearray()
    out += MAGIC
    _w_u32(out, VERSION)

    _w_u32(out, len(plan.inputs))
    for name in plan.inputs:
        tensor = plan.tensors[name]
        _w_str(out, name)
        _w_u32(out, 0 if tensor.dtype == "float32" else 1)
        _w_u32(out, len(tensor.dims))
        for dim in tensor.dims:
            _w_u32(out, dim)

    _w_u32(out, len(plan.tensors))
    data = bytearray()
    for tensor in plan.tensors.values():
        _w_str(out, tensor.name)
        _w_u32(out, 0 if tensor.dtype == "float32" else 1)
        _w_u32(out, len(tensor.dims))
        for dim in tensor.dims:
            _w_u32(out, dim)
        if tensor.data is None:
            _w_u64(out, 0)
            _w_u64(out, NO_DATA)
        else:
            raw = np.ascontiguousarray(tensor.data, dtype=np.float32).tobytes()
            _w_u64(out, len(raw))
            _w_u64(out, len(data))
            data += raw

    _w_u32(out, len(plan.nodes))
    for node in plan.nodes:
        if node.op not in OP_IDS:
            raise DevicePlanError(f"no op id for {node.op}")
        _w_u32(out, OP_IDS[node.op])
        _w_u32(out, len(node.inputs))
        for name in node.inputs:
            _w_str(out, name)
        _w_u32(out, len(node.outputs))
        for name in node.outputs:
            _w_str(out, name)
        _w_u32(out, len(node.attrs))
        for key, values in node.attrs.items():
            if key not in ATTR_IDS:
                raise DevicePlanError(f"no attribute id for {key}")
            out += struct.pack("<H", ATTR_IDS[key])
            _w_u32(out, len(values))
            out += struct.pack(f"<{len(values)}f", *[float(v) for v in values])

    _w_u32(out, len(plan.outputs))
    for name in plan.outputs:
        _w_str(out, name)

    _w_u64(out, len(data))
    out += data
    return bytes(out)


def write_device_plan(plan: DevicePlan, path: str | Path) -> Path:
    payload = encode_device_plan(plan)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return target


# ---------------------------------------------------------------------------
# Python mirror of the executor, used to verify a plan before it ships
# ---------------------------------------------------------------------------


@dataclass
class PlanRun:
    outputs: dict[str, np.ndarray]
    # Per-op floating point work, used to sanity-check the emitted graph.
    flops: int


def execute_device_plan(plan: DevicePlan, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Execute the emitted plan with numpy, mirroring the C++ kernels' semantics."""
    env: dict[str, np.ndarray] = {}
    for name, tensor in plan.tensors.items():
        if tensor.data is None:
            env[name] = np.zeros(tensor.dims, dtype=np.float32)
        else:
            env[name] = np.asarray(tensor.data, dtype=np.float32).reshape(tensor.dims)
    env.update({k: np.asarray(v, dtype=np.float32) for k, v in feeds.items()})

    for node in plan.nodes:
        a = [env[n] if n in env else None for n in node.inputs]
        attrs = node.attrs
        if node.op == "Conv":
            env[node.outputs[0]] = _exec_conv(a, attrs)
        elif node.op == "Add":
            env[node.outputs[0]] = (a[0] + a[1]).astype(np.float32)
        elif node.op == "Sub":
            env[node.outputs[0]] = (a[0] - a[1]).astype(np.float32)
        elif node.op == "Mul":
            env[node.outputs[0]] = (a[0] * a[1]).astype(np.float32)
        elif node.op == "Div":
            env[node.outputs[0]] = (a[0] / a[1]).astype(np.float32)
        elif node.op == "Relu":
            env[node.outputs[0]] = np.maximum(a[0], 0.0).astype(np.float32)
        elif node.op == "Sigmoid":
            env[node.outputs[0]] = (1.0 / (1.0 + np.exp(-a[0]))).astype(np.float32)
        elif node.op == "Tanh":
            env[node.outputs[0]] = np.tanh(a[0]).astype(np.float32)
        elif node.op == "MaxPool":
            env[node.outputs[0]] = _exec_pool(a[0], attrs, "max")
        elif node.op == "AveragePool":
            env[node.outputs[0]] = _exec_pool(a[0], attrs, "avg")
        elif node.op == "GlobalAveragePool":
            env[node.outputs[0]] = np.mean(a[0], axis=(2, 3), keepdims=True).astype(np.float32)
        elif node.op == "Reshape":
            env[node.outputs[0]] = a[0].reshape([int(v) for v in attrs["shape"]]).astype(np.float32)
        elif node.op == "Flatten":
            axis = int(attrs["axis"][0])
            axis = axis + a[0].ndim if axis < 0 else axis
            env[node.outputs[0]] = a[0].reshape(int(np.prod(a[0].shape[:axis])), -1).astype(np.float32)
        elif node.op == "MatMul":
            env[node.outputs[0]] = np.matmul(a[0], a[1]).astype(np.float32)
        elif node.op == "Gemm":
            aa = a[0].T if int(attrs.get("transA", [0])[0]) else a[0]
            bb = a[1].T if int(attrs.get("transB", [0])[0]) else a[1]
            out = float(attrs.get("alpha", [1.0])[0]) * (aa @ bb)
            if len(a) > 2 and a[2] is not None:
                out = out + float(attrs.get("beta", [1.0])[0]) * a[2]
            env[node.outputs[0]] = np.asarray(out, dtype=np.float32)
        elif node.op == "BatchNormalization":
            eps = float(attrs.get("epsilon", [1e-5])[0])
            shape = [1, -1] + [1] * (a[0].ndim - 2)
            scale = a[1].reshape(shape)
            bias = a[2].reshape(shape)
            mean = a[3].reshape(shape)
            var = a[4].reshape(shape)
            env[node.outputs[0]] = ((a[0] - mean) / np.sqrt(var + eps) * scale + bias).astype(np.float32)
        elif node.op == "Softmax":
            x = a[0]
            axis = int(attrs.get("axis", [-1])[0])
            shifted = x - np.max(x, axis=axis, keepdims=True)
            exp = np.exp(shifted)
            env[node.outputs[0]] = (exp / np.sum(exp, axis=axis, keepdims=True)).astype(np.float32)
        elif node.op == "Clip":
            lo = float(attrs.get("min", [-3.4e38])[0])
            hi = float(attrs.get("max", [3.4e38])[0])
            env[node.outputs[0]] = np.clip(a[0], lo, hi).astype(np.float32)
        elif node.op == "Transpose":
            env[node.outputs[0]] = np.transpose(a[0], axes=[int(v) for v in attrs["perm"]]).astype(np.float32)
        elif node.op == "Concat":
            env[node.outputs[0]] = np.concatenate(a, axis=int(attrs["axis"][0])).astype(np.float32)
        elif node.op == "Identity":
            env[node.outputs[0]] = a[0]
        else:  # pragma: no cover - guarded by DEVICE_OPS
            raise DevicePlanError(f"python mirror has no kernel for {node.op}")
    return {name: env[name] for name in plan.outputs}


def _exec_conv(inputs: Sequence[np.ndarray | None], attrs: dict[str, list[float]]) -> np.ndarray:
    x = np.asarray(inputs[0], dtype=np.float32)
    w = np.asarray(inputs[1], dtype=np.float32)
    b = np.asarray(inputs[2], dtype=np.float32) if len(inputs) > 2 and inputs[2] is not None else None
    pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
    strides = [int(v) for v in attrs.get("strides", [1, 1])]
    dil = [int(v) for v in attrs.get("dilations", [1, 1])]
    group = int(attrs.get("group", [1])[0])
    n, c_in, h, wd = x.shape
    m, cg, kh, kw = w.shape
    per_group = m // group
    pad = ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3]))
    padded = np.pad(x, pad)
    out_h = (h + pads[0] + pads[2] - (dil[0] * (kh - 1) + 1)) // strides[0] + 1
    out_w = (wd + pads[1] + pads[3] - (dil[1] * (kw - 1) + 1)) // strides[1] + 1
    out = np.zeros((n, m, out_h, out_w), dtype=np.float32)
    for g in range(group):
        c0 = g * cg
        for oy in range(out_h):
            ys = oy * strides[0]
            for ox in range(out_w):
                xs = ox * strides[1]
                patch = padded[:, c0:c0 + cg,
                              ys:ys + dil[0] * (kh - 1) + 1:dil[0],
                              xs:xs + dil[1] * (kw - 1) + 1:dil[1]]
                out[:, g * per_group:(g + 1) * per_group, oy, ox] = np.tensordot(
                    patch, w[g * per_group:(g + 1) * per_group], axes=([1, 2, 3], [1, 2, 3])
                )
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out


def _exec_pool(x: np.ndarray, attrs: dict[str, list[float]], mode: str) -> np.ndarray:
    kernel = [int(v) for v in attrs["kernel_shape"]]
    strides = [int(v) for v in attrs.get("strides", [1, 1])]
    dil = [int(v) for v in attrs.get("dilations", [1, 1])]
    pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
    ceil_mode = int(attrs.get("ceil_mode", [0])[0])
    n, c, h, w = x.shape
    if ceil_mode:
        span_h = h + pads[0] + pads[2] - (dil[0] * (kernel[0] - 1) + 1)
        span_w = w + pads[1] + pads[3] - (dil[1] * (kernel[1] - 1) + 1)
        out_h = -(-span_h // strides[0]) + 1
        out_w = -(-span_w // strides[1]) + 1
        extra_h = max(0, (out_h - 1) * strides[0] + dil[0] * (kernel[0] - 1) + 1 - (h + pads[0] + pads[2]))
        extra_w = max(0, (out_w - 1) * strides[1] + dil[1] * (kernel[1] - 1) + 1 - (w + pads[1] + pads[3]))
        pads = [pads[0], pads[1], pads[2] + extra_h, pads[3] + extra_w]
    else:
        out_h = (h + pads[0] + pads[2] - (dil[0] * (kernel[0] - 1) + 1)) // strides[0] + 1
        out_w = (w + pads[1] + pads[3] - (dil[1] * (kernel[1] - 1) + 1)) // strides[1] + 1
    fill = -np.inf if mode == "max" else 0.0
    padded = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])), constant_values=fill)
    out = np.zeros((n, c, out_h, out_w), dtype=np.float32)
    for oy in range(out_h):
        for ox in range(out_w):
            patch = padded[:, :,
                           oy * strides[0]:oy * strides[0] + dil[0] * (kernel[0] - 1) + 1:dil[0],
                           ox * strides[1]:ox * strides[1] + dil[1] * (kernel[1] - 1) + 1:dil[1]]
            if mode == "max":
                out[:, :, oy, ox] = np.max(patch, axis=(2, 3))
            else:
                out[:, :, oy, ox] = np.mean(patch, axis=(2, 3))
    return out


def compile_onnx_to_device(
    model: OnnxModel,
    out_path: str | Path,
    *,
    batch: int | None = None,
    verify: bool = True,
    feed: np.ndarray | None = None,
    max_verify_flops: int = 60_000_000,
) -> dict[str, Any]:
    """Compile, optionally verify against the numpy mirror, and write the plan."""
    plan = build_device_plan(model, batch=batch)
    report: dict[str, Any] = {"plan": plan.summary(), "verified": False}
    _, _, flops = infer_shapes(model)
    total_flops = int(sum(flops.values()))
    if verify and total_flops > max_verify_flops:
        report["verify_skipped"] = (
            f"graph has {total_flops:,} FLOPs; the numpy mirror is only used up to "
            f"{max_verify_flops:,} FLOPs"
        )
        verify = False
    if verify:
        if feed is None:
            first = plan.tensors[plan.inputs[0]]
            total = int(np.prod(first.dims))
            feed = (np.arange(total, dtype=np.float32) % 17.0 - 8.0).reshape(first.dims) / 8.0
        outputs = execute_device_plan(plan, {plan.inputs[0]: np.asarray(feed, dtype=np.float32)})
        main = outputs[plan.outputs[0]]
        flat = main.reshape(-1).astype(np.float64)
        report.update(
            {
                "verified": True,
                "output_shape": list(main.shape),
                "output_argmax": int(np.argmax(flat)),
                "output_sum": float(np.sum(flat)),
                "output_abs_sum": float(np.sum(np.abs(flat))),
                "output_sha256": _sha256_float32(main),
            }
        )
    path = write_device_plan(plan, out_path)
    report["path"] = str(path)
    report["bytes"] = path.stat().st_size
    return report


def _sha256_float32(array: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()
