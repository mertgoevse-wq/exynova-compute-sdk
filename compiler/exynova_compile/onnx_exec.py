# Licensed under the Apache License, Version 2.0
"""Small, honest ONNX reference executor for the ExyNova op subset.

The compiler can *plan* an ONNX graph for the S5E8855, but a plan is not an
execution. This module executes the supported subset with numpy so an exported
graph can be validated numerically on the host before it is ever described as
runnable on the phone.

Supported: MatMul, Gemm, Add, Sub, Mul, Div, Relu, LeakyRelu, Sigmoid, Tanh,
Softmax, Clip, Reshape, Flatten, Identity, Transpose, Concat, Squeeze,
Unsqueeze, Cast, Conv (NCHW, groups/strides/dilations/pads), MaxPool,
AveragePool, GlobalAveragePool, Constant.

Anything else raises :class:`OnnxExecError` with the node index and op name.
There is no silent fallback, and no claim that this executor runs on the NPU.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from compiler.exynova_compile.onnx_bridge import Initializer, OnnxModel, OnnxNode
from compiler.exynova_compile.onnx_ops import NUMPY_EXECUTOR_OPS


class OnnxExecError(RuntimeError):
    """Raised when a graph cannot be executed by the reference subset."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _attr_ints(node: OnnxNode, key: str, default: Iterable[int] = ()) -> list[int]:
    value = node.attrs.get(key)
    if isinstance(value, (list, tuple)) and all(isinstance(v, int) for v in value):
        return [int(v) for v in value]
    return list(default)


def _pads(node: OnnxNode, spatial: int) -> tuple[list[int], list[int]]:
    pads = _attr_ints(node, "pads")
    if len(pads) == 2 * spatial:
        return pads[:spatial], pads[spatial:]
    auto = node.attr_str("auto_pad", "NOTSET")
    if auto == "SAME_UPPER" or auto == "SAME_LOWER":
        return [0] * spatial, [0] * spatial  # computed per input size below
    return [0] * spatial, [0] * spatial


def _window_out(size: int, kernel: int, stride: int, dilation: int, pad0: int, pad1: int,
                ceil_mode: bool = False) -> int:
    effective = dilation * (kernel - 1) + 1
    span = size + pad0 + pad1 - effective
    if ceil_mode:
        return -(-span // stride) + 1
    return span // stride + 1


def _is_same_pad(node: OnnxNode) -> bool:
    return node.attr_str("auto_pad", "NOTSET") in ("SAME_UPPER", "SAME_LOWER")


def _same_pads(size: int, kernel: int, stride: int, dilation: int, upper: bool) -> tuple[int, int]:
    effective = dilation * (kernel - 1) + 1
    out = (size + stride - 1) // stride
    total = max(0, (out - 1) * stride + effective - size)
    if upper:
        return total // 2, total - total // 2
    return total - total // 2, total // 2


def _as_array(value: Any, what: str) -> np.ndarray:
    if value is None:
        raise OnnxExecError(f"missing input value for {what}")
    return np.asarray(value)


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _conv(node: OnnxNode, inputs: Sequence[Any], env: dict[str, np.ndarray]) -> np.ndarray:
    x = _as_array(inputs[0], "Conv data").astype(np.float64)
    w = _as_array(inputs[1], "Conv weight").astype(np.float64)
    b = _as_array(inputs[2], "Conv bias").astype(np.float64) if len(inputs) > 2 and inputs[2] else None
    if x.ndim != 4 or w.ndim != 4:
        raise OnnxExecError(f"Conv at node {node.index} expects NCHW input and OIHW weight")
    n, c_in, h, wd = x.shape
    m, c_per_group, kh, kw = w.shape
    groups = node.attr_int("group", 1)
    if groups < 1 or c_in != c_per_group * groups or m % groups:
        raise OnnxExecError(f"Conv at node {node.index} has inconsistent groups")
    stride = _attr_ints(node, "strides", [1, 1])
    dilation = _attr_ints(node, "dilations", [1, 1])
    pad_top, pad_left = _pads(node, 2)
    if _is_same_pad(node):
        pad_top, pad_bottom = _same_pads(h, kh, stride[0], dilation[0], node.attr_str("auto_pad") == "SAME_UPPER")
        pad_left, pad_right = _same_pads(wd, kw, stride[1], dilation[1], node.attr_str("auto_pad") == "SAME_UPPER")
    else:
        pads = _attr_ints(node, "pads", [0, 0, 0, 0])
        pad_top, pad_left, pad_bottom, pad_right = pads if len(pads) == 4 else (0, 0, 0, 0)
    out_h = _window_out(h, kh, stride[0], dilation[0], pad_top, pad_bottom)
    out_w = _window_out(wd, kw, stride[1], dilation[1], pad_left, pad_right)
    if out_h <= 0 or out_w <= 0:
        raise OnnxExecError(f"Conv at node {node.index} has an empty output")
    padded = np.pad(
        x,
        ((0, 0), (0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
    )
    out = np.zeros((n, m, out_h, out_w), dtype=np.float64)
    per_group = m // groups
    for g in range(groups):
        c0 = g * c_per_group
        for mi in range(per_group):
            wm = w[g * per_group + mi]
            for oy in range(out_h):
                for ox in range(out_w):
                    patch = padded[
                        :,
                        c0:c0 + c_per_group,
                        oy * stride[0]: oy * stride[0] + dilation[0] * (kh - 1) + 1: dilation[0],
                        ox * stride[1]: ox * stride[1] + dilation[1] * (kw - 1) + 1: dilation[1],
                    ]
                    out[:, g * per_group + mi, oy, ox] = np.sum(patch * wm, axis=(1, 2, 3))
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out.astype(x.dtype, copy=False)


def _softmax_node(node: OnnxNode, inputs: Sequence[Any], env: dict[str, Any]) -> np.ndarray:
    x = _as_array(inputs[0], "Softmax")
    opset = int(env.get("@opset", 13))
    axis = node.attrs.get("axis")
    if not isinstance(axis, int):
        # ONNX < 13 defaults to axis 1; 13+ defaults to the last axis.
        axis = -1 if opset >= 13 else 1
    if opset < 13:
        # ONNX <= 12 coerces to 2-D: softmax over all dims from `axis` onward.
        axis = axis + x.ndim if axis < 0 else axis
        flat = x.reshape(int(np.prod(x.shape[:axis])), -1)
        return _softmax(flat, 1).reshape(x.shape)
    return _softmax(x, axis)


def _pool(node: OnnxNode, x: np.ndarray, mode: str) -> np.ndarray:
    if x.ndim != 4:
        raise OnnxExecError(f"{node.op_type} at node {node.index} expects NCHW")
    kernel = _attr_ints(node, "kernel_shape")
    if len(kernel) != 2:
        raise OnnxExecError(f"{node.op_type} at node {node.index} needs kernel_shape")
    stride = _attr_ints(node, "strides", [1, 1])
    dilation = _attr_ints(node, "dilations", [1, 1])
    pads = _attr_ints(node, "pads", [0, 0, 0, 0])
    if len(pads) != 4:
        pads = [0, 0, 0, 0]
    n, c, h, w = x.shape
    ceil_mode = bool(node.attr_int("ceil_mode", 0))
    out_h = _window_out(h, kernel[0], stride[0], dilation[0], pads[0], pads[2], ceil_mode)
    out_w = _window_out(w, kernel[1], stride[1], dilation[1], pads[1], pads[3], ceil_mode)
    if ceil_mode:
        # The last window may extend past the padded input; pad the tail so the
        # ceil-mode window has full kernel extent instead of a short slice.
        extra_h = max(0, (out_h - 1) * stride[0] + dilation[0] * (kernel[0] - 1) + 1
                      - (h + pads[0] + pads[2]))
        extra_w = max(0, (out_w - 1) * stride[1] + dilation[1] * (kernel[1] - 1) + 1
                      - (w + pads[1] + pads[3]))
        pads = [pads[0], pads[1], pads[2] + extra_h, pads[3] + extra_w]
    fill = -np.inf if mode == "max" else 0.0
    padded = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])),
                    mode="constant", constant_values=fill)
    # AveragePool excludes padded cells by default (count_include_pad=0); a
    # mask makes that explicit instead of dividing by the full kernel area.
    mask = np.pad(np.ones((n, c, h, w), dtype=np.float64),
                  ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])),
                  mode="constant", constant_values=0.0)
    out = np.zeros((n, c, out_h, out_w), dtype=np.float64)
    for oy in range(out_h):
        for ox in range(out_w):
            sl = (
                slice(None), slice(None),
                slice(oy * stride[0], oy * stride[0] + dilation[0] * (kernel[0] - 1) + 1, dilation[0]),
                slice(ox * stride[1], ox * stride[1] + dilation[1] * (kernel[1] - 1) + 1, dilation[1]),
            )
            patch = padded[sl]
            if mode == "max":
                out[:, :, oy, ox] = np.max(patch, axis=(2, 3))
            else:
                total = np.sum(patch, axis=(2, 3))
                if node.attr_int("count_include_pad", 0):
                    denom = float(patch.shape[2] * patch.shape[3])
                else:
                    denom = np.sum(mask[sl], axis=(2, 3))
                out[:, :, oy, ox] = total / np.maximum(denom, 1.0)
    return out.astype(x.dtype, copy=False)


def _gemm(node: OnnxNode, inputs: Sequence[Any]) -> np.ndarray:
    a = _as_array(inputs[0], "Gemm A").astype(np.float64)
    b = _as_array(inputs[1], "Gemm B").astype(np.float64)
    if node.attr_int("transA", 0):
        a = a.T
    if node.attr_int("transB", 0):
        b = b.T
    out = node.attr_float("alpha", 1.0) * (a @ b)
    if len(inputs) > 2 and inputs[2] is not None:
        out = out + node.attr_float("beta", 1.0) * _as_array(inputs[2], "Gemm C")
    return out


def _reshape(node: OnnxNode, inputs: Sequence[Any]) -> np.ndarray:
    data = _as_array(inputs[0], "Reshape data")
    if len(inputs) > 1 and inputs[1] is not None:
        shape = [int(v) for v in np.asarray(inputs[1]).reshape(-1)]
    else:
        shape = _attr_ints(node, "shape")
    resolved: list[int] = []
    for i, dim in enumerate(shape):
        if dim == 0:
            resolved.append(int(data.shape[i]))
        else:
            resolved.append(dim)
    return data.reshape(resolved)


def _clip(node: OnnxNode, inputs: Sequence[Any]) -> np.ndarray:
    x = _as_array(inputs[0], "Clip data")
    lo = node.attrs.get("min")
    hi = node.attrs.get("max")
    lo = float(np.asarray(inputs[1]).reshape(-1)[0]) if len(inputs) > 1 and inputs[1] is not None else lo
    hi = float(np.asarray(inputs[2]).reshape(-1)[0]) if len(inputs) > 2 and inputs[2] is not None else hi
    if lo is not None:
        x = np.maximum(x, lo)
    if hi is not None:
        x = np.minimum(x, hi)
    return x


def _squeeze(node: OnnxNode, inputs: Sequence[Any]) -> np.ndarray:
    x = _as_array(inputs[0], "Squeeze data")
    axes = _attr_ints(node, "axes")
    if len(inputs) > 1 and inputs[1] is not None:
        axes = [int(v) for v in np.asarray(inputs[1]).reshape(-1)]
    return np.squeeze(x, axis=tuple(axes)) if axes else np.squeeze(x)


def _unsqueeze(node: OnnxNode, inputs: Sequence[Any]) -> np.ndarray:
    x = _as_array(inputs[0], "Unsqueeze data")
    axes = _attr_ints(node, "axes")
    if len(inputs) > 1 and inputs[1] is not None:
        axes = [int(v) for v in np.asarray(inputs[1]).reshape(-1)]
    out = x
    for axis in sorted(axes):
        out = np.expand_dims(out, axis)
    return out


def _constant(node: OnnxNode, _inputs: Sequence[Any]) -> np.ndarray:
    value = node.attrs.get("value")
    if isinstance(value, Initializer):
        decoded = value.values()
        if decoded is None:
            raise OnnxExecError(f"Constant at node {node.index} has an undecodable tensor")
        return np.asarray(decoded)
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    if isinstance(value, (int, float)):
        return np.asarray(value)
    for key in ("value_float", "value_int", "value_floats", "value_ints"):
        scalar = node.attrs.get(key)
        if isinstance(scalar, (int, float, list, tuple)):
            return np.asarray(scalar)
    raise OnnxExecError(f"Constant at node {node.index} has no usable value attribute")


def _cast(node: OnnxNode, inputs: Sequence[Any]) -> np.ndarray:
    x = _as_array(inputs[0], "Cast data")
    _MAP = {1: np.float32, 2: np.uint8, 3: np.int8, 6: np.int32, 7: np.int64,
            9: np.bool_, 10: np.float16, 11: np.float64}
    to = node.attr_int("to", 1)
    if to not in _MAP:
        raise OnnxExecError(f"Cast at node {node.index} to unsupported dtype {to}")
    return x.astype(_MAP[to])


def _batchnorm(node: OnnxNode, inputs: Sequence[Any]) -> np.ndarray:
    x = _as_array(inputs[0], "BatchNormalization data")
    if len(inputs) < 5 or any(v is None for v in inputs[1:5]):
        raise OnnxExecError(f"BatchNormalization at node {node.index} needs scale/bias/mean/var")
    scale, bias, mean, var = (_as_array(v, "BatchNormalization param").astype(np.float64) for v in inputs[1:5])
    eps = node.attr_float("epsilon", 1e-5)
    shape = [1, -1] + [1] * (x.ndim - 2)
    out = (x.astype(np.float64) - mean.reshape(shape)) / np.sqrt(var.reshape(shape) + eps)
    out = out * scale.reshape(shape) + bias.reshape(shape)
    return out.astype(x.dtype, copy=False)


_HANDLERS = {
    "BatchNormalization": lambda n, i, e: _batchnorm(n, i),
    "MatMul": lambda n, i, e: np.matmul(_as_array(i[0], "MatMul A"), _as_array(i[1], "MatMul B")),
    "Gemm": lambda n, i, e: _gemm(n, i),
    "Add": lambda n, i, e: _as_array(i[0], "Add A") + _as_array(i[1], "Add B"),
    "Sub": lambda n, i, e: _as_array(i[0], "Sub A") - _as_array(i[1], "Sub B"),
    "Mul": lambda n, i, e: _as_array(i[0], "Mul A") * _as_array(i[1], "Mul B"),
    "Div": lambda n, i, e: _as_array(i[0], "Div A") / _as_array(i[1], "Div B"),
    "Relu": lambda n, i, e: np.maximum(_as_array(i[0], "Relu"), 0.0),
    "LeakyRelu": lambda n, i, e: np.where(_as_array(i[0], "LeakyRelu") >= 0,
                                         _as_array(i[0], "LeakyRelu"),
                                         n.attr_float("alpha", 0.01) * _as_array(i[0], "LeakyRelu")),
    "Sigmoid": lambda n, i, e: 1.0 / (1.0 + np.exp(-_as_array(i[0], "Sigmoid"))),
    "Tanh": lambda n, i, e: np.tanh(_as_array(i[0], "Tanh")),
    "Softmax": lambda n, i, e: _softmax_node(n, i, e),
    "Clip": lambda n, i, e: _clip(n, i),
    "Reshape": lambda n, i, e: _reshape(n, i),
    "Flatten": lambda n, i, e: np.reshape(
        _as_array(i[0], "Flatten"),
        (int(np.prod(_as_array(i[0], "Flatten").shape[:(
            n.attr_int("axis", 1) if n.attr_int("axis", 1) >= 0
            else n.attr_int("axis", 1) + _as_array(i[0], "Flatten").ndim
        )])),
         -1),
    ),
    "Identity": lambda n, i, e: _as_array(i[0], "Identity"),
    "Transpose": lambda n, i, e: np.transpose(
        _as_array(i[0], "Transpose"),
        axes=_attr_ints(n, "perm") or None,
    ),
    "Concat": lambda n, i, e: np.concatenate(
        [_as_array(v, "Concat input") for v in i if v is not None],
        axis=n.attr_int("axis", 0),
    ),
    "Squeeze": lambda n, i, e: _squeeze(n, i),
    "Unsqueeze": lambda n, i, e: _unsqueeze(n, i),
    "Cast": lambda n, i, e: _cast(n, i),
    "Conv": lambda n, i, e: _conv(n, i, e),
    "MaxPool": lambda n, i, e: _pool(n, _as_array(i[0], "MaxPool"), "max"),
    "AveragePool": lambda n, i, e: _pool(n, _as_array(i[0], "AveragePool"), "avg"),
    "GlobalAveragePool": lambda n, i, e: np.mean(
        _as_array(i[0], "GlobalAveragePool"), axis=(2, 3), keepdims=True
    ),
    "Constant": lambda n, i, e: _constant(n, i),
}

# The executable op set lives in onnx_ops; this table may not drift from it.
_missing_handlers = NUMPY_EXECUTOR_OPS - set(_HANDLERS)
_extra_handlers = set(_HANDLERS) - NUMPY_EXECUTOR_OPS
if _missing_handlers or _extra_handlers:
    raise RuntimeError(
        "onnx_exec handlers disagree with onnx_ops.NUMPY_EXECUTOR_OPS: "
        f"missing={sorted(_missing_handlers)} extra={sorted(_extra_handlers)}"
    )
_OPS = {name: _HANDLERS[name] for name in sorted(NUMPY_EXECUTOR_OPS)}
SUPPORTED_OPS = frozenset(_OPS)


def unsupported_nodes(model: OnnxModel) -> list[tuple[int, str]]:
    return [(node.index, node.op_type) for node in model.nodes if node.op_type not in _OPS]


def execute_onnx(
    model: OnnxModel,
    feeds: dict[str, Any] | None = None,
    *,
    return_intermediates: bool = False,
) -> dict[str, np.ndarray]:
    """Execute ``model`` with numpy. Raises OnnxExecError on any unsupported op."""
    missing = unsupported_nodes(model)
    if missing:
        detail = ", ".join(f"#{i} {op}" for i, op in missing[:6])
        raise OnnxExecError(f"unsupported op(s): {detail}")

    env: dict[str, Any] = {}
    env["@opset"] = int(model.opset.get("", max(model.opset.values(), default=13)))
    for name, init in model.initializers.items():
        values = init.values()
        if values is None:
            raise OnnxExecError(f"initializer {name!r} could not be decoded (external or unsupported dtype)")
        env[name] = np.asarray(values)

    feeds = dict(feeds or {})
    for info in model.inputs:
        if info.name not in feeds:
            if info.name in env:
                continue
            raise OnnxExecError(f"missing feed for graph input {info.name!r}")
        array = np.asarray(feeds.pop(info.name))
        if info.shape and len(info.shape) == array.ndim:
            for got, want in zip(array.shape, info.shape):
                if want is not None and int(want) != int(got):
                    raise OnnxExecError(
                        f"input {info.name!r} has shape {array.shape}, graph expects {info.shape}"
                    )
        env[info.name] = array
    if feeds:
        raise OnnxExecError(f"unexpected feed(s) not in graph inputs: {sorted(feeds)}")

    for node in model.nodes:
        inputs = [env.get(name) if name else None for name in node.inputs]
        try:
            result = _OPS[node.op_type](node, inputs, env)
        except OnnxExecError:
            raise
        except Exception as exc:  # noqa: BLE001 - report the node, never swallow
            raise OnnxExecError(f"node {node.index} ({node.op_type}) failed: {exc}") from exc
        if isinstance(result, tuple):
            result = list(result)
        outputs = result if isinstance(result, list) else [result]
        if len(outputs) != len(node.outputs):
            raise OnnxExecError(
                f"node {node.index} ({node.op_type}) produced {len(outputs)} outputs, graph declares {len(node.outputs)}"
            )
        for name, value in zip(node.outputs, outputs):
            if name:
                env[name] = np.asarray(value)

    result = {}
    for info in model.outputs:
        if info.name not in env:
            raise OnnxExecError(f"graph output {info.name!r} was never computed")
        result[info.name] = env[info.name]
    if return_intermediates:
        return {"outputs": result, "env": env}
    return result
