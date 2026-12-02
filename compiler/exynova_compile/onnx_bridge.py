# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Pure-Python ONNX bridge for ExyNova (no ``onnx`` / ``onnxruntime`` dependency).

Why this module exists
----------------------
Phones with more mature AI stacks ship ONNX models (MobileNetV3, EfficientNet-Lite,
Whisper-Tiny encoder, MiniLM, ESRGAN, RIFE, BlazeFace, PP-OCR).  ExyNova needs to
*reuse* those graphs on the Galaxy A56 (Exynos 1580 / S5E8855, Xclipse 540) instead
of retraining anything.  The bridge therefore:

1. decodes the ONNX protobuf wire format itself (reader **and** writer, so tests
   and the distillation exporter never need the ``onnx`` package),
2. runs a conservative static shape/FLOP pass over the graph,
3. assigns every node to an intended processing unit (NPU / GPU / CPU) **and** to an
   honestly runnable backend today,
4. emits a deterministic ``.exynn`` plan container (JSON, version 1).

Honesty contract (BLK-05)
-------------------------
S5E8855's ``NCP v26`` ``cmdq`` ISA is proprietary and there is no public
``nncontainer-gen`` for it.  A node may *target* the NPU structurally (ENN HW1 op
set, NCHW INT8/FP16 fixed raster), but ``npu_executable`` and ``isa_verified`` are
always ``False`` and the plan records the reason.  No GPU work is ever labelled
NPU.  Every plan carries ``runtime_backend`` (what can run today) next to
``target_pu`` (what the hardware would do with a licensed compiler).

ONNX has no magic header; files are validated structurally (``ir_version`` +
``graph`` + at least one node/initializer/input).  Samsung containers are rejected
with a clear message instead of being misparsed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

try:  # numpy is a hard dependency of the rest of the compiler, but keep the error clear
    import numpy as np

    _HAS_NUMPY = True
except Exception:  # pragma: no cover - exercised only on stripped installs
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False


class OnnxError(ValueError):
    """Raised for malformed or unsupported ONNX input."""


# ---------------------------------------------------------------------------
# Protobuf wire format (reader)
# ---------------------------------------------------------------------------

_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_LEN = 2
_WIRE_FIXED32 = 5


@dataclass(frozen=True)
class _Field:
    wire: int
    value: Any  # int | float | memoryview
    offset: int  # absolute offset into the source buffer (payload start for LEN)
    length: int


def _read_uvarint(buf: Any, pos: int, end: int) -> tuple[int, int]:
    shift = 0
    value = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift >= 70:
            raise OnnxError("varint is longer than 10 bytes")
    raise OnnxError("truncated varint")


def _to_signed64(value: int) -> int:
    if value >= (1 << 63):
        value -= 1 << 64
    return value


def _parse_fields(buf: Any, start: int = 0, end: int | None = None) -> dict[int, list[_Field]]:
    """Decode one protobuf message into ``{field_number: [Field, ...]}``."""
    end = len(buf) if end is None else end
    fields: dict[int, list[_Field]] = {}
    pos = start
    while pos < end:
        key, pos = _read_uvarint(buf, pos, end)
        field_no = key >> 3
        wire = key & 0x07
        if field_no <= 0:
            raise OnnxError(f"invalid protobuf field number {field_no}")
        if wire == _WIRE_VARINT:
            payload_start = pos
            raw, pos = _read_uvarint(buf, pos, end)
            fields.setdefault(field_no, []).append(
                _Field(wire, _to_signed64(raw), payload_start, pos - payload_start)
            )
        elif wire == _WIRE_FIXED64:
            if pos + 8 > end:
                raise OnnxError("truncated fixed64 field")
            fields.setdefault(field_no, []).append(
                _Field(wire, struct.unpack_from("<d", buf, pos)[0], pos, 8)
            )
            pos += 8
        elif wire == _WIRE_LEN:
            length, pos = _read_uvarint(buf, pos, end)
            if length < 0 or pos + length > end:
                raise OnnxError("truncated length-delimited field")
            payload_start = pos
            fields.setdefault(field_no, []).append(
                _Field(wire, memoryview(buf)[payload_start : payload_start + length], payload_start, length)
            )
            pos += length
        elif wire == _WIRE_FIXED32:
            if pos + 4 > end:
                raise OnnxError("truncated fixed32 field")
            fields.setdefault(field_no, []).append(
                _Field(wire, struct.unpack_from("<f", buf, pos)[0], pos, 4)
            )
            pos += 4
        else:
            raise OnnxError(f"unsupported protobuf wire type {wire} for field {field_no}")
    return fields


def _first(fields: dict[int, list[_Field]], number: int) -> _Field | None:
    entries = fields.get(number)
    return entries[0] if entries else None


def _as_int(fields: dict[int, list[_Field]], number: int, default: int = 0) -> int:
    entry = _first(fields, number)
    return int(entry.value) if entry is not None else default


def _as_float(fields: dict[int, list[_Field]], number: int, default: float = 0.0) -> float:
    entry = _first(fields, number)
    return float(entry.value) if entry is not None else default


def _as_bytes(fields: dict[int, list[_Field]], number: int, default: bytes = b"") -> bytes:
    entry = _first(fields, number)
    if entry is None:
        return default
    return bytes(entry.value)


def _as_str(fields: dict[int, list[_Field]], number: int, default: str = "") -> str:
    raw = _as_bytes(fields, number, default.encode("utf-8"))
    return raw.decode("utf-8", errors="replace")


def _repeated_int(fields: dict[int, list[_Field]], number: int) -> list[int]:
    out: list[int] = []
    for entry in fields.get(number, []):
        if entry.wire == _WIRE_VARINT:
            out.append(int(entry.value))
        elif entry.wire == _WIRE_LEN:
            view = entry.value
            pos = 0
            while pos < len(view):
                value, pos = _read_uvarint(view, pos, len(view))
                out.append(_to_signed64(value))
        else:
            raise OnnxError(f"field {number} is not a repeated int64")
    return out


def _repeated_float(fields: dict[int, list[_Field]], number: int) -> list[float]:
    out: list[float] = []
    for entry in fields.get(number, []):
        if entry.wire == _WIRE_FIXED32:
            out.append(float(entry.value))
        elif entry.wire == _WIRE_LEN:
            view = entry.value
            count = len(view) // 4
            if count * 4 != len(view):
                raise OnnxError(f"packed float field {number} has a non-multiple-of-4 length")
            out.extend(struct.unpack_from(f"<{count}f", view, 0) if count else ())
        else:
            raise OnnxError(f"field {number} is not a repeated float")
    return out


def _repeated_str(fields: dict[int, list[_Field]], number: int) -> list[str]:
    return [bytes(entry.value).decode("utf-8", errors="replace") for entry in fields.get(number, [])]


# ---------------------------------------------------------------------------
# ONNX type metadata
# ---------------------------------------------------------------------------

ELEM_TYPE_NAMES: dict[int, str] = {
    0: "undefined",
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16",
}

ELEM_TYPE_BYTES: dict[int, int] = {
    1: 4,
    2: 1,
    3: 1,
    4: 2,
    5: 2,
    6: 4,
    7: 8,
    8: 1,
    9: 1,
    10: 2,
    11: 8,
    12: 4,
    13: 8,
    14: 8,
    15: 16,
    16: 2,
}

_NP_DTYPES: dict[int, str] = {
    1: "<f4",
    2: "u1",
    3: "i1",
    4: "<u2",
    5: "<i2",
    6: "<i4",
    7: "<i8",
    9: "?",
    10: "<f2",
    11: "<f8",
    12: "<u4",
    13: "<u8",
}


def _dtype_name(elem_type: int) -> str:
    return ELEM_TYPE_NAMES.get(elem_type, f"unknown({elem_type})")


def _dtype_bytes(elem_type: int) -> int:
    return ELEM_TYPE_BYTES.get(elem_type, 4)


# ---------------------------------------------------------------------------
# ONNX messages
# ---------------------------------------------------------------------------

@dataclass
class TensorInfo:
    name: str
    elem_type: int
    shape: list[int | None] | None
    dim_params: list[str] = field(default_factory=list)

    @property
    def dtype(self) -> str:
        return _dtype_name(self.elem_type)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype, "elem_type": self.elem_type, "shape": self.shape}


@dataclass
class Initializer:
    name: str
    dims: list[int]
    data_type: int
    raw: memoryview | None = None
    float_data: list[float] = field(default_factory=list)
    int_data: list[int] = field(default_factory=list)
    double_data: list[float] = field(default_factory=list)
    raw_offset: int = -1
    raw_length: int = 0
    data_location: int = 0
    external: dict[str, str] = field(default_factory=dict)
    _values: Any = None

    @property
    def dtype(self) -> str:
        return _dtype_name(self.data_type)

    @property
    def elem_count(self) -> int:
        n = 1
        for dim in self.dims:
            n *= int(dim)
        return n

    @property
    def nbytes(self) -> int:
        if self.raw_length:
            return self.raw_length
        return self.elem_count * _dtype_bytes(self.data_type)

    @property
    def sha256(self) -> str:
        if self.raw is not None:
            return hashlib.sha256(self.raw).hexdigest()
        digest = hashlib.sha256()
        digest.update(",".join(str(v) for v in self.dims).encode("ascii"))
        digest.update(self.dtype.encode("ascii"))
        return digest.hexdigest()

    def values(self) -> Any:
        """Decode the tensor to a numpy array (cached). ``None`` if unsupported."""
        if self._values is not None:
            return self._values
        if not _HAS_NUMPY:
            return None
        if self.data_location != 0 or self.external:
            return None
        dtype = _NP_DTYPES.get(self.data_type)
        if dtype is None:
            return None
        try:
            if self.raw is not None and self.raw_length:
                array = np.frombuffer(self.raw, dtype=np.dtype(dtype))
            elif self.float_data:
                array = np.asarray(self.float_data, dtype=np.dtype(dtype))
            elif self.double_data:
                array = np.asarray(self.double_data, dtype=np.dtype(dtype))
            elif self.int_data:
                array = np.asarray(self.int_data, dtype=np.dtype(dtype))
            else:
                array = np.zeros((0,), dtype=np.dtype(dtype))
            if self.dims:
                array = array.reshape([int(d) for d in self.dims])
            self._values = array
        except (ValueError, TypeError, BufferError):
            return None
        return self._values


@dataclass
class OnnxNode:
    index: int
    op_type: str
    name: str
    inputs: list[str]
    outputs: list[str]
    domain: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)

    def attr_ints(self, key: str, default: Sequence[int] | None = None) -> list[int]:
        value = self.attrs.get(key)
        if isinstance(value, list) and all(isinstance(v, int) for v in value):
            return list(value)
        return list(default or [])

    def attr_int(self, key: str, default: int = 0) -> int:
        value = self.attrs.get(key)
        return int(value) if isinstance(value, int) else default

    def attr_float(self, key: str, default: float = 0.0) -> float:
        value = self.attrs.get(key)
        return float(value) if isinstance(value, (int, float)) else default

    def attr_str(self, key: str, default: str = "") -> str:
        value = self.attrs.get(key)
        return str(value) if isinstance(value, str) else default


@dataclass
class OnnxModel:
    source_name: str
    size_bytes: int
    sha256: str
    ir_version: int
    producer: str
    opset: dict[str, int]
    graph_name: str
    nodes: list[OnnxNode]
    initializers: dict[str, Initializer]
    inputs: list[TensorInfo]
    outputs: list[TensorInfo]
    value_info: dict[str, TensorInfo] = field(default_factory=dict)

    @property
    def opset_version(self) -> int:
        return max(self.opset.values()) if self.opset else 0

    def initializer_param_count(self) -> int:
        return sum(init.elem_count for init in self.initializers.values())

    def initializer_bytes(self) -> int:
        return sum(init.nbytes for init in self.initializers.values())

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for node in self.nodes:
            counts[node.op_type] = counts.get(node.op_type, 0) + 1
        return {
            "file": self.source_name,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "ir_version": self.ir_version,
            "producer": self.producer,
            "opset": dict(sorted(self.opset.items())),
            "graph": self.graph_name,
            "nodes": len(self.nodes),
            "node_types": dict(sorted(counts.items())),
            "initializers": len(self.initializers),
            "parameters": self.initializer_param_count(),
            "weight_bytes": self.initializer_bytes(),
            "inputs": [t.to_json() for t in self.inputs],
            "outputs": [t.to_json() for t in self.outputs],
        }


def _decode_tensor(buf: Any, entry: _Field) -> Initializer:
    fields = _parse_fields(buf, entry.offset, entry.offset + entry.length)
    dims = _repeated_int(fields, 1)
    data_type = _as_int(fields, 2, 0)
    name = _as_str(fields, 8)
    data_location = _as_int(fields, 14, 0)
    external: dict[str, str] = {}
    ext_entry = _first(fields, 13)
    if ext_entry is not None:
        ext_fields = _parse_fields(buf, ext_entry.offset, ext_entry.offset + ext_entry.length)
        for item in ext_fields.get(1, []):
            pair = _parse_fields(buf, item.offset, item.offset + item.length)
            key = _as_str(pair, 1)
            value = _as_str(pair, 2)
            if key:
                external[key] = value
    raw_entry = _first(fields, 9)
    int_data = _repeated_int(fields, 5) + _repeated_int(fields, 7)
    return Initializer(
        name=name,
        dims=dims,
        data_type=data_type,
        raw=raw_entry.value if raw_entry is not None else None,
        float_data=_repeated_float(fields, 4),
        int_data=int_data,
        double_data=_repeated_float(fields, 10),
        raw_offset=raw_entry.offset if raw_entry is not None else -1,
        raw_length=raw_entry.length if raw_entry is not None else 0,
        data_location=data_location,
        external=external,
    )


def _decode_attribute(buf: Any, entry: _Field) -> tuple[str, Any]:
    fields = _parse_fields(buf, entry.offset, entry.offset + entry.length)
    name = _as_str(fields, 1)
    declared = _as_int(fields, 20, 0)
    if declared == 1:
        return name, _as_float(fields, 2)
    if declared == 2:
        return name, _as_int(fields, 3)
    if declared == 3:
        return name, _as_bytes(fields, 4).decode("utf-8", errors="replace")
    if declared == 4:
        tensor_entry = _first(fields, 5)
        return name, _decode_tensor(buf, tensor_entry) if tensor_entry is not None else None
    if declared == 6:
        return name, _repeated_float(fields, 7)
    if declared == 7:
        return name, _repeated_int(fields, 8)
    if declared == 8:
        return name, _repeated_str(fields, 9)
    if declared == 9:
        return name, [_decode_tensor(buf, item) for item in fields.get(10, [])]
    # Undeclared type: infer from the populated field.
    if 2 in fields:
        return name, _as_float(fields, 2)
    if 3 in fields:
        return name, _as_int(fields, 3)
    if 4 in fields:
        return name, _as_bytes(fields, 4).decode("utf-8", errors="replace")
    if 7 in fields:
        return name, _repeated_float(fields, 7)
    if 8 in fields:
        return name, _repeated_int(fields, 8)
    if 5 in fields:
        tensor_entry = _first(fields, 5)
        return name, _decode_tensor(buf, tensor_entry) if tensor_entry is not None else None
    return name, None


def _decode_type(buf: Any, entry: _Field) -> TensorInfo:
    fields = _parse_fields(buf, entry.offset, entry.offset + entry.length)
    tensor_entry = _first(fields, 1)
    if tensor_entry is None:
        return TensorInfo("", 0, None)
    tensor_fields = _parse_fields(buf, tensor_entry.offset, tensor_entry.offset + tensor_entry.length)
    elem_type = _as_int(tensor_fields, 1, 0)
    shape_entry = _first(tensor_fields, 2)
    if shape_entry is None:
        return TensorInfo("", elem_type, None)
    shape_fields = _parse_fields(buf, shape_entry.offset, shape_entry.offset + shape_entry.length)
    dims: list[int | None] = []
    params: list[str] = []
    for dim_entry in shape_fields.get(1, []):
        dim_fields = _parse_fields(buf, dim_entry.offset, dim_entry.offset + dim_entry.length)
        if 1 in dim_fields:
            dims.append(_as_int(dim_fields, 1, 0))
        else:
            dims.append(None)
            params.append(_as_str(dim_fields, 2))
    return TensorInfo("", elem_type, dims, params)


def _decode_value_info(buf: Any, entry: _Field) -> TensorInfo:
    fields = _parse_fields(buf, entry.offset, entry.offset + entry.length)
    name = _as_str(fields, 1)
    type_entry = _first(fields, 2)
    if type_entry is None:
        return TensorInfo(name, 0, None)
    info = _decode_type(buf, type_entry)
    info.name = name
    return info


def _decode_node(buf: Any, entry: _Field, index: int) -> OnnxNode:
    fields = _parse_fields(buf, entry.offset, entry.offset + entry.length)
    attrs: dict[str, Any] = {}
    for attr_entry in fields.get(5, []):
        name, value = _decode_attribute(buf, attr_entry)
        if name:
            attrs[name] = value
    return OnnxNode(
        index=index,
        op_type=_as_str(fields, 4),
        name=_as_str(fields, 3),
        inputs=_repeated_str(fields, 1),
        outputs=_repeated_str(fields, 2),
        domain=_as_str(fields, 7),
        attrs=attrs,
    )


def read_onnx(source: str | Path | bytes | bytearray | memoryview) -> OnnxModel:
    """Parse an ONNX ModelProto without the ``onnx`` package."""
    if isinstance(source, (str, os.PathLike, Path)):
        path = Path(source)
        if not path.exists():
            raise OnnxError(f"ONNX file not found: {path}")
        raw = path.read_bytes()
        source_name = path.name
    else:
        raw = bytes(source)
        source_name = "<memory>"
    if len(raw) < 8:
        raise OnnxError(f"{source_name}: too small to be an ONNX ModelProto")
    head = bytes(raw[:4])
    if head in (b"ENNC", b"TFL3", b"GGUF"):
        raise OnnxError(f"{source_name}: this is a {head.decode('ascii')} container, not ONNX")
    buf = memoryview(raw)
    try:
        fields = _parse_fields(buf, 0, len(buf))
    except OnnxError as exc:
        raise OnnxError(f"{source_name}: not a valid protobuf message ({exc})") from exc
    ir_version = _as_int(fields, 1, 0)
    graph_entry = _first(fields, 7)
    if ir_version <= 0 or graph_entry is None:
        raise OnnxError(
            f"{source_name}: no ONNX ModelProto (ir_version={ir_version}, graph={'yes' if graph_entry else 'no'})"
        )
    graph_fields = _parse_fields(buf, graph_entry.offset, graph_entry.offset + graph_entry.length)
    nodes: list[OnnxNode] = []
    for index, node_entry in enumerate(graph_fields.get(1, [])):
        nodes.append(_decode_node(buf, node_entry, index))
    initializers: dict[str, Initializer] = {}
    for init_entry in graph_fields.get(5, []):
        init = _decode_tensor(buf, init_entry)
        if init.name:
            initializers[init.name] = init
    inputs = [_decode_value_info(buf, entry) for entry in graph_fields.get(11, [])]
    outputs = [_decode_value_info(buf, entry) for entry in graph_fields.get(12, [])]
    value_info: dict[str, TensorInfo] = {}
    for entry in graph_fields.get(13, []):
        info = _decode_value_info(buf, entry)
        if info.name:
            value_info[info.name] = info
    opset: dict[str, int] = {}
    for opset_entry in fields.get(8, []):
        opset_fields = _parse_fields(buf, opset_entry.offset, opset_entry.offset + opset_entry.length)
        domain = _as_str(opset_fields, 1) or "ai.onnx"
        opset[domain] = _as_int(opset_fields, 2, 0)
    if not nodes and not initializers and not inputs:
        raise OnnxError(f"{source_name}: ONNX graph is empty")
    if any(not node.op_type for node in nodes):
        raise OnnxError(f"{source_name}: graph contains a node without op_type")
    return OnnxModel(
        source_name=source_name,
        size_bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        ir_version=ir_version,
        producer=_as_str(fields, 2),
        opset=opset,
        graph_name=_as_str(graph_fields, 2),
        nodes=nodes,
        initializers=initializers,
        inputs=inputs,
        outputs=outputs,
        value_info=value_info,
    )


# ---------------------------------------------------------------------------
# Protobuf writer (used by the distillation exporter and tests)
# ---------------------------------------------------------------------------

def _enc_varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _enc_tag(field_no: int, wire: int) -> bytes:
    return _enc_varint((field_no << 3) | wire)


def _enc_int(field_no: int, value: int) -> bytes:
    return _enc_tag(field_no, _WIRE_VARINT) + _enc_varint(int(value))


def _enc_bytes(field_no: int, payload: bytes | memoryview) -> bytes:
    data = bytes(payload)
    return _enc_tag(field_no, _WIRE_LEN) + _enc_varint(len(data)) + data


def _enc_str(field_no: int, value: str) -> bytes:
    return _enc_bytes(field_no, value.encode("utf-8"))


def _enc_packed_ints(field_no: int, values: Iterable[int]) -> bytes:
    payload = b"".join(_enc_varint(int(v)) for v in values)
    return _enc_tag(field_no, _WIRE_LEN) + _enc_varint(len(payload)) + payload


def encode_tensor(name: str, array: Any, elem_type: int = 1) -> bytes:
    """Encode a float32/int64 numpy array (or nested list) as a TensorProto."""
    if _HAS_NUMPY:
        arr = np.asarray(array)
        dims = list(arr.shape)
        if elem_type == 1:
            payload = np.asarray(arr, dtype="<f4").tobytes()
        elif elem_type == 7:
            payload = np.asarray(arr, dtype="<i8").tobytes()
        elif elem_type == 6:
            payload = np.asarray(arr, dtype="<i4").tobytes()
        else:
            raise OnnxError(f"encode_tensor: unsupported elem_type {elem_type}")
    else:  # pragma: no cover
        raise OnnxError("encode_tensor requires numpy")
    out = bytearray()
    out += _enc_packed_ints(1, dims)
    out += _enc_int(2, elem_type)
    out += _enc_str(8, name)
    out += _enc_bytes(9, payload)
    return bytes(out)


def encode_value_info(name: str, shape: Sequence[int | None], elem_type: int = 1) -> bytes:
    # TensorShapeProto.dim is a repeated *message*. An unknown dim is an empty
    # Dimension message, not a dropped dim: dropping it would change the rank.
    dims = b"".join(
        _enc_bytes(1, _enc_int(1, int(d))) if d is not None else _enc_bytes(1, b"")
        for d in shape
    )
    tensor_type = _enc_int(1, elem_type) + _enc_bytes(2, dims)
    type_proto = _enc_bytes(1, tensor_type)
    return _enc_str(1, name) + _enc_bytes(2, type_proto)


def encode_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str = "",
    attrs: dict[str, Any] | None = None,
) -> bytes:
    out = bytearray()
    for item in inputs:
        out += _enc_str(1, item)
    for item in outputs:
        out += _enc_str(2, item)
    if name:
        out += _enc_str(3, name)
    out += _enc_str(4, op_type)
    for attr_name, attr_value in (attrs or {}).items():
        payload = _enc_str(1, attr_name)
        if isinstance(attr_value, bool):
            payload += _enc_int(3, int(attr_value)) + _enc_int(20, 2)
        elif isinstance(attr_value, int):
            payload += _enc_int(3, attr_value) + _enc_int(20, 2)
        elif isinstance(attr_value, float):
            payload += _enc_tag(2, _WIRE_FIXED32) + struct.pack("<f", attr_value) + _enc_int(20, 1)
        elif isinstance(attr_value, str):
            payload += _enc_bytes(4, attr_value.encode("utf-8")) + _enc_int(20, 3)
        elif isinstance(attr_value, (list, tuple)) and all(isinstance(v, int) for v in attr_value):
            payload += _enc_packed_ints(8, attr_value) + _enc_int(20, 7)
        else:
            raise OnnxError(f"encode_node: unsupported attribute {attr_name}={attr_value!r}")
        out += _enc_bytes(5, payload)
    return bytes(out)


def encode_model(
    graph_name: str,
    nodes: Sequence[bytes],
    initializers: Sequence[bytes],
    inputs: Sequence[bytes],
    outputs: Sequence[bytes],
    *,
    opset: int = 17,
    ir_version: int = 8,
    producer: str = "exynova-onnx-bridge",
) -> bytes:
    """Assemble a valid ONNX ModelProto from encoded parts."""
    graph = bytearray()
    for node in nodes:
        graph += _enc_bytes(1, node)
    graph += _enc_str(2, graph_name)
    for init in initializers:
        graph += _enc_bytes(5, init)
    for item in inputs:
        graph += _enc_bytes(11, item)
    for item in outputs:
        graph += _enc_bytes(12, item)
    model = bytearray()
    model += _enc_int(1, ir_version)
    model += _enc_str(2, producer)
    model += _enc_bytes(7, bytes(graph))
    model += _enc_bytes(8, _enc_str(1, "") + _enc_int(2, opset))
    return bytes(model)


# ---------------------------------------------------------------------------
# Static shape inference
# ---------------------------------------------------------------------------

Shape = list[int | None]


def _prod(values: Iterable[int | None]) -> int | None:
    total = 1
    for value in values:
        if value is None:
            return None
        total *= int(value)
    return total


def _broadcast(a: Shape | None, b: Shape | None) -> Shape | None:
    if a is None or b is None:
        return None
    out: Shape = []
    for left, right in zip(reversed(a), reversed(b), strict=False):
        if left == right or right == 1:
            out.append(left)
        elif left == 1 or left is None:
            out.append(right)
        elif right is None:
            out.append(left)
        else:
            return None
    longer = a if len(a) > len(b) else b
    out.extend(reversed(longer[: abs(len(a) - len(b))]))
    return list(reversed(out))


def _conv_out(size: int | None, kernel: int, stride: int, dilation: int, pad0: int, pad1: int) -> int | None:
    if size is None:
        return None
    effective = (kernel - 1) * dilation + 1
    value = (size + pad0 + pad1 - effective) // max(stride, 1) + 1
    return max(value, 0)


def _pads_for(node: OnnxNode, spatial: int) -> tuple[list[int], list[int]]:
    pads = node.attr_ints("pads")
    if len(pads) == 2 * spatial:
        return pads[:spatial], pads[spatial:]
    auto_pad = node.attr_str("auto_pad", "NOTSET")
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        return [0] * spatial, [0] * spatial  # filled by the caller using the formula
    return [0] * spatial, [0] * spatial


@dataclass
class _Inference:
    shapes: dict[str, Shape | None] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)
    consts: dict[str, Any] = field(default_factory=dict)

    def shape(self, name: str) -> Shape | None:
        return self.shapes.get(name)

    def dtype(self, name: str) -> str:
        return self.dtypes.get(name, "float32")

    def const(self, name: str) -> Any:
        return self.consts.get(name)


def _shape_from_const(value: Any) -> Shape | None:
    if value is None or not _HAS_NUMPY:
        return None
    try:
        return [int(v) for v in np.asarray(value).reshape(-1).tolist()]
    except Exception:
        return None


def _infer_node(node: OnnxNode, env: _Inference) -> tuple[list[Shape | None], int]:
    """Return (output shapes, estimated FLOPs) for one node."""
    op = node.op_type
    ins = [env.shape(name) if name else None for name in node.inputs]
    out_shapes: list[Shape | None] = [None] * max(len(node.outputs), 1)
    flops = 0

    def passthrough(index: int = 0) -> None:
        for out_index in range(len(out_shapes)):
            out_shapes[out_index] = ins[index] if index < len(ins) else None

    if op == "Constant":
        tensor = node.attrs.get("value")
        if isinstance(tensor, Initializer):
            out_shapes[0] = list(tensor.dims)
            env.consts[node.outputs[0]] = tensor.values()
        elif "value_int" in node.attrs:
            out_shapes[0] = []
            env.consts[node.outputs[0]] = node.attr_int("value_int")
        elif "value_float" in node.attrs:
            out_shapes[0] = []
            env.consts[node.outputs[0]] = node.attr_float("value_float")
        elif "value_ints" in node.attrs:
            out_shapes[0] = [len(node.attr_ints("value_ints"))]
            env.consts[node.outputs[0]] = node.attr_ints("value_ints")
    elif op in ("Relu", "Relu6", "LeakyRelu", "PRelu", "Elu", "Selu", "Sigmoid", "Tanh",
                "HardSwish", "HardSigmoid", "Mish", "Softplus", "Softsign", "Abs", "Neg",
                "Exp", "Log", "Sqrt", "Ceil", "Floor", "Round", "Cast", "Dropout",
                "Identity", "BatchNormalization", "InstanceNormalization", "LayerNormalization",
                "LRN", "QuantizeLinear", "DequantizeLinear", "Erf", "Clip", "Gelu"):
        passthrough()
        elements = _prod(ins[0]) if ins and ins[0] is not None else None
        if op in ("Relu", "Abs", "Neg", "Ceil", "Floor", "Round", "Identity", "Dropout", "Cast"):
            flops = elements or 0
        elif op in ("Clip", "LeakyRelu", "Elu", "Sigmoid", "Tanh", "HardSigmoid", "Softsign",
                    "Exp", "Log", "Sqrt", "Erf", "Gelu", "HardSwish", "Mish"):
            flops = 4 * (elements or 0)
        elif op in ("LayerNormalization", "InstanceNormalization", "BatchNormalization", "LRN"):
            flops = 5 * (elements or 0)
    elif op in ("Add", "Sub", "Mul", "Div", "Pow", "Min", "Max", "And", "Or", "Equal",
                "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Where"):
        if op == "Where":
            out_shapes[0] = _broadcast(_broadcast(ins[0], ins[1]) if len(ins) > 1 else ins[0],
                                       ins[2] if len(ins) > 2 else None)
        else:
            out_shapes[0] = _broadcast(ins[0] if ins else None, ins[1] if len(ins) > 1 else None)
        flops = _prod(out_shapes[0]) or 0
    elif op == "Gemm":
        a = ins[0] if ins else None
        b = ins[1] if len(ins) > 1 else None
        trans_a = node.attr_int("transA", 0)
        trans_b = node.attr_int("transB", 0)
        if a is not None and b is not None and len(a) == 2 and len(b) == 2:
            m = a[1] if trans_a else a[0]
            k = a[0] if trans_a else a[1]
            n = b[0] if trans_b else b[1]
            out_shapes[0] = [m, n]
            if m is not None and k is not None and n is not None:
                flops = 2 * m * k * n
        else:
            out_shapes[0] = None
    elif op == "MatMul":
        a = ins[0] if ins else None
        b = ins[1] if len(ins) > 1 else None
        if a is not None and b is not None and a and b:
            batch = _broadcast(a[:-2], b[:-2])
            if len(a) == 1 and len(b) == 1:
                out_shapes[0] = []
            elif len(a) == 1:
                out_shapes[0] = None if batch is None else batch + [b[-1]]
            elif len(b) == 1:
                out_shapes[0] = None if batch is None else batch + [a[-2]]
            else:
                out_shapes[0] = None if batch is None else batch + [a[-2], b[-1]]
            k = a[-1] if len(a) >= 1 else None
            m = a[-2] if len(a) >= 2 else 1
            n = b[-1] if len(b) >= 1 else (b[-2] if len(b) >= 2 else None)
            batch_count = _prod(out_shapes[0][:-2]) if out_shapes[0] is not None and len(out_shapes[0]) >= 2 else 1
            if None not in (k, m, n, batch_count):
                flops = 2 * int(batch_count) * int(m) * int(k) * int(n)
    elif op == "Conv":
        x = ins[0] if ins else None
        w = ins[1] if len(ins) > 1 else None
        out_shapes[0] = None
        if x is not None and w is not None and len(x) == 4 and len(w) == 4:
            spatial = 2
            strides = node.attr_ints("strides", [1] * spatial)
            dilations = node.attr_ints("dilations", [1] * spatial)
            pads = node.attr_ints("pads", [0] * (2 * spatial))
            pad_begin, pad_end = (pads[:spatial], pads[spatial:]) if len(pads) == 2 * spatial else ([0] * spatial, [0] * spatial)
            if node.attr_str("auto_pad", "NOTSET") in ("SAME_UPPER", "SAME_LOWER") and x[2] is not None and x[3] is not None:
                out_h = math.ceil(x[2] / strides[0])
                out_w = math.ceil(x[3] / strides[1])
            else:
                out_h = _conv_out(x[2], w[2] or 0, strides[0], dilations[0], pad_begin[0], pad_end[0])
                out_w = _conv_out(x[3], w[3] or 0, strides[1], dilations[1], pad_begin[1], pad_end[1])
            out_shapes[0] = [x[0], w[0], out_h, out_w]
            group = node.attr_int("group", 1)
            cin_per_group = (x[1] // group) if x[1] is not None else None
            if None not in (x[0], w[0], out_h, out_w, w[2], w[3], cin_per_group):
                flops = int(2 * int(x[0]) * int(w[0]) * int(out_h) * int(out_w) *
                            int(w[2]) * int(w[3]) * int(cin_per_group))
    elif op == "ConvTranspose":
        x = ins[0] if ins else None
        w = ins[1] if len(ins) > 1 else None
        if x is not None and w is not None and len(x) == 4 and len(w) == 4:
            strides = node.attr_ints("strides", [1, 1])
            out_shapes[0] = [x[0], (w[0] if w else None),
                             (x[2] * strides[0] if x[2] is not None else None),
                             (x[3] * strides[1] if x[3] is not None else None)]
            flops = 2 * (_prod(out_shapes[0]) or 0) * (w[2] or 1) * (w[3] or 1)
    elif op in ("MaxPool", "AveragePool", "LpPool"):
        x = ins[0] if ins else None
        if x is not None and len(x) == 4:
            kernel = node.attr_ints("kernel_shape", [1, 1])
            strides = node.attr_ints("strides", [1, 1])
            pads = node.attr_ints("pads", [0, 0, 0, 0])
            out_h = _conv_out(x[2], kernel[0], strides[0], 1, pads[0], pads[2])
            out_w = _conv_out(x[3], kernel[1], strides[1], 1, pads[1], pads[3])
            out_shapes[0] = [x[0], x[1], out_h, out_w]
            flops = (_prod(out_shapes[0]) or 0) * kernel[0] * kernel[1]
    elif op in ("GlobalAveragePool", "GlobalMaxPool"):
        x = ins[0] if ins else None
        if x is not None and len(x) >= 2:
            out_shapes[0] = [x[0], x[1]] + [1] * (len(x) - 2)
            flops = _prod(x) or 0
    elif op == "Softmax" or op == "LogSoftmax":
        passthrough()
        flops = 4 * (_prod(ins[0]) or 0) if ins and ins[0] is not None else 0
    elif op == "Reshape":
        x = ins[0] if ins else None
        target = _shape_from_const(env.const(node.inputs[1] if len(node.inputs) > 1 else ""))
        if x is not None and target is not None:
            resolved: Shape = []
            for i, dim in enumerate(target):
                if dim == 0 and i < len(x):
                    resolved.append(x[i])
                elif dim == -1:
                    # 0 means "copy from the input", so it contributes to the
                    # known product too. Ignoring it made [0, -1] resolve -1
                    # against the whole tensor, e.g. [8, 8000] for a batched
                    # [8, 1000, 1, 1] flatten.
                    known = _prod([d for d in resolved if d])
                    total = _prod(x)
                    resolved.append(int(total // known) if total is not None and known else None)
                else:
                    resolved.append(dim)
            out_shapes[0] = resolved
        elif x is not None:
            out_shapes[0] = None
    elif op == "Flatten":
        x = ins[0] if ins else None
        if x is not None:
            axis = node.attr_int("axis", 1)
            axis = axis + len(x) if axis < 0 else axis
            out_shapes[0] = [_prod(x[:axis]), _prod(x[axis:])]
    elif op == "Transpose":
        x = ins[0] if ins else None
        perm = node.attr_ints("perm")
        if x is not None:
            perm = perm or list(reversed(range(len(x))))
            out_shapes[0] = [x[i] if 0 <= i < len(x) else None for i in perm]
    elif op == "Concat":
        axis = node.attr_int("axis", 0)
        valid = [s for s in ins if s is not None]
        if valid:
            rank = len(valid[0])
            axis = axis + rank if axis < 0 else axis
            out: Shape = []
            for dim_index in range(rank):
                if dim_index == axis:
                    total = 0
                    for shape in valid:
                        if dim_index < len(shape) and shape[dim_index] is not None:
                            total += int(shape[dim_index])  # type: ignore[arg-type]
                        else:
                            total = None  # type: ignore[assignment]
                            break
                    out.append(total)
                else:
                    out.append(valid[0][dim_index])
            out_shapes[0] = out
    elif op == "Split":
        x = ins[0] if ins else None
        if x is not None:
            axis = node.attr_int("axis", 0)
            axis = axis + len(x) if axis < 0 else axis
            if not (0 <= axis < len(x)):
                return out_shapes, 0
            splits = node.attr_ints("split")
            if not splits:
                splits = _shape_from_const(env.const(node.inputs[1] if len(node.inputs) > 1 else "")) or []
            if not splits and x[axis] is not None:
                count = max(len(node.outputs), 1)
                base = int(x[axis]) // count  # type: ignore[arg-type]
                splits = [base] * count
            if splits:
                for index, size in enumerate(splits[: len(out_shapes)]):
                    shape = list(x)
                    shape[axis] = size
                    out_shapes[index] = shape
    elif op == "Slice":
        x = ins[0] if ins else None
        if x is not None:
            starts = _shape_from_const(env.const(node.inputs[1] if len(node.inputs) > 1 else "")) or node.attr_ints("starts")
            ends = _shape_from_const(env.const(node.inputs[2] if len(node.inputs) > 2 else "")) or node.attr_ints("ends")
            axes = _shape_from_const(env.const(node.inputs[3] if len(node.inputs) > 3 else "")) or node.attr_ints("axes") or list(range(len(starts)))
            steps = _shape_from_const(env.const(node.inputs[4] if len(node.inputs) > 4 else "")) or node.attr_ints("steps") or [1] * len(starts)
            out = list(x)
            for start, end, axis, step in zip(starts, ends, axes, steps, strict=False):
                axis = axis + len(x) if axis < 0 else axis
                if axis < 0 or axis >= len(out):
                    continue
                dim = out[axis]
                if dim is None:
                    continue
                try:
                    out[axis] = len(range(*slice(int(start), int(end), int(step) or 1).indices(int(dim))))
                except (ValueError, TypeError):
                    out[axis] = None
            out_shapes[0] = out
    elif op == "Squeeze":
        x = ins[0] if ins else None
        if x is not None:
            axes = node.attr_ints("axes")
            if not axes and len(node.inputs) > 1:
                axes = _shape_from_const(env.const(node.inputs[1])) or []
            out_shapes[0] = [d for i, d in enumerate(x) if i not in axes and not (axes == [] and d == 1)]
    elif op == "Unsqueeze":
        x = ins[0] if ins else None
        if x is not None:
            axes = node.attr_ints("axes")
            if not axes and len(node.inputs) > 1:
                axes = _shape_from_const(env.const(node.inputs[1])) or []
            out = list(x)
            for axis in sorted((a + len(out) + 1 if a < 0 else a for a in axes)):
                out.insert(min(axis, len(out)), 1)
            out_shapes[0] = out
    elif op == "Pad":
        x = ins[0] if ins else None
        pads = _shape_from_const(env.const(node.inputs[1] if len(node.inputs) > 1 else "")) or node.attr_ints("pads")
        if x is not None and len(pads) == 2 * len(x):
            rank = len(x)
            out_shapes[0] = [
                (x[i] + pads[i] + pads[i + rank]) if x[i] is not None else None for i in range(rank)
            ]
    elif op == "Resize":
        x = ins[0] if ins else None
        if x is not None:
            sizes = _shape_from_const(env.const(node.inputs[3] if len(node.inputs) > 3 else ""))
            if sizes:
                out_shapes[0] = sizes
            else:
                scales = None
                for input_name in node.inputs[1:]:
                    candidate = env.const(input_name)
                    if candidate is not None and _HAS_NUMPY:
                        arr = np.asarray(candidate, dtype="float64").reshape(-1)
                        if arr.size == len(x):
                            scales = [float(v) for v in arr.tolist()]
                            break
                out_shapes[0] = [int(math.floor(d * s)) if d is not None else None for d, s in zip(x, scales)] if scales else None
    elif op == "Gather":
        data = ins[0] if ins else None
        indices = ins[1] if len(ins) > 1 else None
        if data is not None:
            axis = node.attr_int("axis", 0)
            axis = axis + len(data) if axis < 0 else axis
            out_shapes[0] = list(data[:axis]) + list(indices or []) + list(data[axis + 1 :])
    elif op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd"):
        x = ins[0] if ins else None
        axes = node.attr_ints("axes")
        if not axes and len(node.inputs) > 1:
            axes = _shape_from_const(env.const(node.inputs[1])) or []
        keep = node.attr_int("keepdims", 1)
        if x is not None:
            if keep:
                out_shapes[0] = [1 if i in axes else d for i, d in enumerate(x)]
            else:
                out_shapes[0] = [d for i, d in enumerate(x) if i not in axes]
        flops = _prod(x) or 0 if x is not None else 0
    elif op == "ArgMax" or op == "ArgMin":
        x = ins[0] if ins else None
        if x is not None:
            axis = node.attr_int("axis", 0)
            axis = axis + len(x) if axis < 0 else axis
            keep = node.attr_int("keepdims", 1)
            out_shapes[0] = [1 if i == axis else d for i, d in enumerate(x)] if keep else [d for i, d in enumerate(x) if i != axis]
    elif op == "DepthToSpace":
        x = ins[0] if ins else None
        block = node.attr_int("blocksize", 1)
        if x is not None and len(x) == 4:
            out_shapes[0] = [x[0], (x[1] // (block * block)) if x[1] is not None else None,
                             (x[2] * block) if x[2] is not None else None,
                             (x[3] * block) if x[3] is not None else None]
    elif op == "SpaceToDepth":
        x = ins[0] if ins else None
        block = node.attr_int("blocksize", 1)
        if x is not None and len(x) == 4:
            out_shapes[0] = [x[0], (x[1] * block * block) if x[1] is not None else None,
                             (x[2] // block) if x[2] is not None else None,
                             (x[3] // block) if x[3] is not None else None]
    elif op == "Shape":
        out_shapes[0] = [len(ins[0])] if ins and ins[0] is not None else None
    elif op == "Expand":
        x = ins[0] if ins else None
        target = _shape_from_const(env.const(node.inputs[1] if len(node.inputs) > 1 else ""))
        out_shapes[0] = _broadcast(x, target) if target is not None else None
    elif op == "Tile":
        x = ins[0] if ins else None
        repeats = _shape_from_const(env.const(node.inputs[1] if len(node.inputs) > 1 else ""))
        out_shapes[0] = [d * r if d is not None else None for d, r in zip(x, repeats)] if x and repeats else None
    elif op == "ConstantOfShape":
        target = _shape_from_const(env.const(node.inputs[0] if node.inputs else ""))
        out_shapes[0] = target
    elif op in ("TopK", "NonZero", "Unique", "LSTM", "GRU", "RNN", "Attention", "MultiHeadAttention"):
        out_shapes[0] = None
    else:
        if ins and ins[0] is not None:
            out_shapes[0] = ins[0]
        flops = 0

    # Propagate a single output shape / dtype when the node has one output.
    if len(node.outputs) == 1:
        env.shapes[node.outputs[0]] = out_shapes[0]
    else:
        for name, shape in zip(node.outputs, out_shapes, strict=False):
            env.shapes[name] = shape
    dtype = env.dtype(node.inputs[0]) if node.inputs else "float32"
    for name in node.outputs:
        env.dtypes[name] = dtype
    return out_shapes, int(flops)


def infer_shapes(model: OnnxModel) -> tuple[dict[str, Shape | None], dict[str, list[Shape | None]], dict[str, int]]:
    """Run the static pass. Returns (tensor shapes, per-node output shapes, per-node FLOPs)."""
    env = _Inference()
    for info in model.inputs:
        env.shapes[info.name] = list(info.shape) if info.shape is not None else None
        env.dtypes[info.name] = info.dtype
    for name, init in model.initializers.items():
        env.shapes[name] = list(init.dims)
        env.dtypes[name] = init.dtype
        if init.elem_count <= 65536:
            value = init.values()
            if value is not None:
                env.consts[name] = value
    for info in model.value_info.values():
        if info.shape is not None and info.name not in env.shapes:
            env.shapes[info.name] = list(info.shape)
        env.dtypes.setdefault(info.name, info.dtype)
    node_shapes: dict[str, list[Shape | None]] = {}
    node_flops: dict[str, int] = {}
    for node in model.nodes:
        shapes, flops = _infer_node(node, env)
        node_shapes[str(node.index)] = shapes
        node_flops[str(node.index)] = flops
    return env.shapes, node_shapes, node_flops


# ---------------------------------------------------------------------------
# S5E8855 op support and partitioning
# ---------------------------------------------------------------------------

#: ENN HW1 (S5E8855 NPU) structurally supported operators.  "Structurally" is
#: the honest word: the ENN runtime accepts these op kinds, but no public
#: ``nncontainer-gen``/NCP v26 compiler can produce an executable binary for
#: this SoC (BLK-05), so nothing in this set is claimed to have executed.
NPU_OPS: dict[str, str] = {
    "Conv": "ENN HW1 2D convolution, NCHW, fixed raster",
    "Relu": "ENN HW1 activation",
    "Clip": "ENN HW1 activation (Relu6 = Clip 0..6)",
    "LeakyRelu": "ENN HW1 activation",
    "PRelu": "ENN HW1 activation",
    "HardSwish": "ENN HW1 activation",
    "HardSigmoid": "ENN HW1 activation",
    "Sigmoid": "ENN HW1 activation",
    "Tanh": "ENN HW1 activation",
    "Add": "ENN HW1 elementwise (broadcast, fixed shape)",
    "Mul": "ENN HW1 elementwise (broadcast, fixed shape)",
    "MaxPool": "ENN HW1 pooling",
    "AveragePool": "ENN HW1 pooling",
    "GlobalAveragePool": "ENN HW1 global pooling",
    "GlobalMaxPool": "ENN HW1 global pooling",
    "Concat": "ENN HW1 concat along channel axis",
    "MatMul": "ENN HW1 fixed-shape matrix multiply",
    "Gemm": "ENN HW1 fully-connected (fixed batch)",
    "Softmax": "ENN HW1 softmax (short fixed axis)",
    "Reshape": "ENN HW1 shape-only op",
    "Flatten": "ENN HW1 shape-only op",
    "Pad": "ENN HW1 zero padding",
    "BatchNormalization": "ENN HW1 inference-time batchnorm (folded)",
    "LayerNormalization": "ENN HW1 layer norm",
    "Transpose": "ENN HW1 layout permute",
    "Slice": "ENN HW1 static slice",
    "Squeeze": "ENN HW1 shape-only op",
    "Unsqueeze": "ENN HW1 shape-only op",
    "Resize": "ENN HW1 nearest/bilinear resize",
    "Split": "ENN HW1 static split",
    "DepthToSpace": "ENN HW1 pixel shuffle",
    "SpaceToDepth": "ENN HW1 space-to-depth",
    "Identity": "ENN HW1 no-op",
    "Constant": "ENN HW1 constant",
    "Dropout": "ENN HW1 inference no-op",
    "Cast": "ENN HW1 dtype cast",
}

#: Operators our Vulkan compute kernels cover today (matmul/gemv, conv, elementwise,
#: softmax, norms).  Kept conservative: anything not listed is CPU.
GPU_OPS: dict[str, str] = {
    "MatMul": "Vulkan matmul/GEMV kernel",
    "Gemm": "Vulkan matmul/GEMV kernel",
    "Conv": "Vulkan conv kernel",
    "ConvTranspose": "Vulkan conv-transpose kernel",
    "Add": "Vulkan elementwise kernel",
    "Sub": "Vulkan elementwise kernel",
    "Mul": "Vulkan elementwise kernel",
    "Div": "Vulkan elementwise kernel",
    "Relu": "Vulkan activation kernel",
    "Clip": "Vulkan activation kernel",
    "Gelu": "Vulkan activation kernel",
    "Sigmoid": "Vulkan activation kernel",
    "Tanh": "Vulkan activation kernel",
    "PRelu": "Vulkan activation kernel",
    "LeakyRelu": "Vulkan activation kernel",
    "Softmax": "Vulkan softmax kernel",
    "LayerNormalization": "Vulkan norm kernel",
    "BatchNormalization": "Vulkan norm kernel",
    "Reshape": "Vulkan shape-only op",
    "Flatten": "Vulkan shape-only op",
    "Transpose": "Vulkan layout op",
    "Concat": "Vulkan concat kernel",
    "Split": "Vulkan split kernel",
    "Slice": "Vulkan slice kernel",
    "Squeeze": "Vulkan shape-only op",
    "Unsqueeze": "Vulkan shape-only op",
    "Identity": "Vulkan no-op",
    "Cast": "Vulkan dtype cast",
    "Constant": "Vulkan constant",
    "Dropout": "Vulkan inference no-op",
}

#: NPU raster limits (documented, conservative).
NPU_MAX_RANK = 4
NPU_MAX_DIM = 8192
NPU_MAX_KERNEL = 7
NPU_MAX_SOFTMAX_AXIS = 4096

_NPU_DTYPES = {"float32", "float16", "int8", "uint8"}

_BLOCKER_REASON = (
    "BLK-05: the S5E8855 NCP v26 cmdq ISA is proprietary and no public "
    "nncontainer-gen/NCP compiler exists, so NPU node assignments are structural "
    "intent only and were never executed on hardware. GPU assignments use the "
    "Vulkan kernels in this repository; CPU uses the NEON reference path."
)


def _classify(node: OnnxNode, shapes: list[Shape | None], flops: int, dtype: str) -> tuple[str, str, str]:
    """Return (target_pu, runtime_backend, reason)."""
    op = node.op_type
    known_shapes = [s for s in shapes if s is not None]
    shape_ok = len(known_shapes) == len(shapes) and all(
        all(d is not None for d in s) for s in known_shapes
    )
    rank_ok = all(len(s) <= NPU_MAX_RANK for s in known_shapes)
    dim_ok = all(all(d is not None and int(d) <= NPU_MAX_DIM for d in s) for s in known_shapes)
    softmax_ok = True
    if op in ("Softmax", "LogSoftmax") and known_shapes and known_shapes[0]:
        axis = node.attr_int("axis", -1)
        size = known_shapes[0][axis] if -len(known_shapes[0]) <= axis < len(known_shapes[0]) else None
        softmax_ok = size is None or int(size) <= NPU_MAX_SOFTMAX_AXIS
    dtype_ok = dtype in _NPU_DTYPES

    if op in NPU_OPS and shape_ok and rank_ok and dim_ok and softmax_ok and dtype_ok:
        note = NPU_OPS[op]
        if dtype == "float32":
            note += " (INT8/FP16 calibration recommended)"
        # The NPU path is blocked; keep the best runnable backend today instead of
        # pretending the op executed on NPU.
        fallback = "GPU_VULKAN" if op in GPU_OPS else "CPU_NEON"
        return "NPU", fallback, (
            f"structurally NPU-capable: {note}; not runnable today because {_BLOCKER_REASON}; "
            f"runtime falls back to {fallback}, never reported as NPU"
        )
    if op in NPU_OPS:
        problems = []
        if not shape_ok:
            problems.append("static shape unknown")
        if not rank_ok:
            problems.append(f"rank > {NPU_MAX_RANK}")
        if not dim_ok:
            problems.append(f"dim > {NPU_MAX_DIM}")
        if not softmax_ok:
            problems.append(f"softmax axis > {NPU_MAX_SOFTMAX_AXIS}")
        if not dtype_ok:
            problems.append(f"dtype {dtype} outside NPU raster")
        reason_suffix = ", ".join(problems)
    else:
        reason_suffix = f"{op} is outside the ENN HW1 op set"

    if op in GPU_OPS:
        return "GPU", "GPU_VULKAN", f"{GPU_OPS[op]}; NPU rejected: {reason_suffix}"
    return "CPU", "CPU_NEON", f"no GPU kernel for {op}; NPU rejected: {reason_suffix}"


# Op subsets come from compiler/exynova_compile/onnx_ops.py, the single
# registry shared with onnx_exec.py, device_plan.py and onnx_runtime.h.
from .onnx_ops import DEVICE_OP_NAMES, GPU_KERNEL_OPS, NUMPY_EXECUTOR_OPS  # noqa: E402

HOST_EXECUTOR_OPS = NUMPY_EXECUTOR_OPS


def host_reference_unsupported(model: OnnxModel) -> list[str]:
    """Ops the numpy reference executor cannot run, sorted."""
    return sorted({n.op_type for n in model.nodes if n.op_type not in HOST_EXECUTOR_OPS})


def host_reference_executable(model: OnnxModel) -> bool:
    return not host_reference_unsupported(model)


def build_plan(model: OnnxModel) -> dict[str, Any]:
    """Build the deterministic ``.exynn`` plan dictionary."""
    _, node_shapes, node_flops = infer_shapes(model)
    init_dtypes = {name: init.dtype for name, init in model.initializers.items()}
    input_dtypes = {info.name: info.dtype for info in model.inputs if info.elem_type}
    nodes: list[dict[str, Any]] = []
    by_target: dict[str, int] = {}
    by_runtime: dict[str, int] = {}
    flops_by_target: dict[str, int] = {}
    flops_by_runtime: dict[str, int] = {}
    npu_ops_structural: list[int] = []

    for node in model.nodes:
        shapes = node_shapes.get(str(node.index), [])
        flops = node_flops.get(str(node.index), 0)
        dtype = input_dtypes.get(node.inputs[0]) if node.inputs else None
        if dtype is None and node.inputs:
            dtype = init_dtypes.get(node.inputs[0], "float32")
        dtype = dtype or "float32"
        target, runtime, reason = _classify(node, shapes, flops, dtype)
        by_target[target] = by_target.get(target, 0) + 1
        by_runtime[runtime] = by_runtime.get(runtime, 0) + 1
        flops_by_target[target] = flops_by_target.get(target, 0) + flops
        flops_by_runtime[runtime] = flops_by_runtime.get(runtime, 0) + flops
        if target == "NPU":
            npu_ops_structural.append(node.index)
        nodes.append(
            {
                "index": node.index,
                "name": node.name or f"{node.op_type}_{node.index}",
                "op": node.op_type,
                "inputs": list(node.inputs),
                "outputs": list(node.outputs),
                "input_dtype": dtype,
                "target_pu": target,
                "runtime_backend": runtime,
                # A kernel exists for this op, but no ONNX graph executor is wired
                # into the runtime yet. Do not claim it runs.
                "kernel_available": node.op_type in NPU_OPS or node.op_type in GPU_OPS,
                "runnable_today": False,
                "reason_execution": "structural plan only: no ONNX graph executor is wired into the runtime in this build",
                "flops": flops,
                "output_shapes": [s for s in shapes],
                "reason": reason,
            }
        )

    # Device executability is not a promise: it is derived from the same op
    # registry the C++ executor uses, plus a static shape for every node output.
    device_unsupported = sorted({n.op_type for n in model.nodes if n.op_type not in DEVICE_OP_NAMES})
    device_missing_shapes = sorted({
        n.index for n in model.nodes
        if not node_shapes.get(str(n.index)) or any(s is None for s in node_shapes.get(str(n.index), []))
    })
    device_runnable = bool(model.nodes) and not device_unsupported and not device_missing_shapes
    gpu_kernel_nodes = sum(1 for n in model.nodes if n.op_type in GPU_KERNEL_OPS)
    executor_reason = (
        "executed by runtime/onnx_runtime.cpp (.exyndev) on CPU/GPU/hybrid"
        if device_runnable
        else "graph cannot be lowered to the .exyndev executor"
    )
    for entry in nodes:
        entry["runnable_today"] = device_runnable
        entry["reason_execution"] = executor_reason

    activation_bytes = 0
    seen: set[str] = set()
    for entry in nodes:
        for output_name, shape in zip(entry["outputs"], entry["output_shapes"], strict=False):
            if output_name in seen or output_name in model.initializers:
                continue
            seen.add(output_name)
            if shape is None:
                continue
            count = _prod(shape)
            if count is None:
                continue
            activation_bytes += int(count) * _dtype_bytes(1)
    total_flops = sum(flops_by_target.values())
    npu_flops = flops_by_target.get("NPU", 0)
    total_nodes = len(nodes)
    npu_nodes = by_target.get("NPU", 0)
    weights = [
        {
            "name": name,
            "dtype": init.dtype,
            "dims": list(init.dims),
            "elements": init.elem_count,
            "bytes": init.nbytes,
            "sha256": init.sha256,
            "source_offset": init.raw_offset,
            "source_length": init.raw_length,
            "external": bool(init.external),
        }
        for name, init in sorted(model.initializers.items())
    ]
    plan: dict[str, Any] = {
        "format": "exynn-plan",
        "version": 1,
        "created_by": "exynova_compile.onnx_bridge",
        "source": {
            "file": model.source_name,
            "size_bytes": model.size_bytes,
            "sha256": model.sha256,
            "ir_version": model.ir_version,
            "producer": model.producer,
            "opset": dict(sorted(model.opset.items())),
            "graph": model.graph_name,
        },
        "graph": {
            "nodes": total_nodes,
            "initializers": len(model.initializers),
            "parameters": model.initializer_param_count(),
            "weight_bytes": model.initializer_bytes(),
            "inputs": [t.to_json() for t in model.inputs],
            "outputs": [t.to_json() for t in model.outputs],
        },
        "weights": {"total_bytes": model.initializer_bytes(), "tensors": weights},
        "nodes": nodes,
        "summary": {
            "nodes_by_target_pu": dict(sorted(by_target.items())),
            "nodes_by_runtime_backend": dict(sorted(by_runtime.items())),
            "flops_by_target_pu": dict(sorted(flops_by_target.items())),
            "flops_by_runtime_backend": dict(sorted(flops_by_runtime.items())),
            "total_flops": total_flops,
            "npu_structural_node_share": round(npu_nodes / total_nodes, 4) if total_nodes else 0.0,
            "npu_structural_flop_share": round(npu_flops / total_flops, 4) if total_flops else 0.0,
            "estimated_activation_bytes": activation_bytes,
            "estimated_peak_bytes": model.initializer_bytes() + activation_bytes,
            "structural_partition_complete": bool(total_nodes),
            "partition_feasible": False,
            "full_npu_partition": bool(total_nodes) and npu_nodes == total_nodes,
        },
        "status": {
            "npu_executable": False,
            "isa_verified": False,
            # The device executor exists and is exercised by the JNI/CLI path.
            # NPU stays false: no NCP v26 compiler (BLK-05), so no ONNX node is
            # assigned to the NPU as a runnable claim.
            "device_executable": device_runnable,
            "gpu_executable": bool(device_runnable and gpu_kernel_nodes),
            "cpu_executable": device_runnable,
            "host_reference_executable": host_reference_executable(model),
            "host_unsupported_ops": host_reference_unsupported(model),
            "device_unsupported_ops": device_unsupported,
            "device_missing_shapes": device_missing_shapes,
            "gpu_kernel_nodes": gpu_kernel_nodes,
            "executor": "runtime/onnx_runtime.cpp" if device_runnable else "none",
            "executor_reason": executor_reason,
            "blocker": "BLK-05",
            "reason": _BLOCKER_REASON,
            "npu_structural_nodes": npu_nodes,
            "honest_labels": True,
        },
    }
    return plan


def write_exynn_plan(plan: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    path.write_text(payload, encoding="utf-8")
    return path


def read_exynn_plan(path: str | Path) -> dict[str, Any]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("format") != "exynn-plan" or spec.get("version") != 1:
        raise OnnxError(f"{path}: not an .exynn v1 plan")
    if spec.get("status", {}).get("npu_executable") is not False:
        raise OnnxError(f"{path}: plan must keep npu_executable=false (BLK-05 honesty)")
    return spec


def compile_onnx(source: str | Path | bytes, out_path: str | Path) -> dict[str, Any]:
    """Read an ONNX graph, partition it and write an ``.exynn`` plan."""
    model = read_onnx(source)
    plan = build_plan(model)
    write_exynn_plan(plan, out_path)
    return plan


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------

ZOO_PATH = Path(__file__).resolve().parents[2] / "tools" / "model_zoo" / "known_models.json"

ZOO_REQUIRED_KEYS = (
    "id",
    "display_name",
    "family",
    "format",
    "source_url",
    "license",
    "opset",
    "input",
    "target_pu",
    "why_it_fits_a56",
)


def load_model_zoo(path: str | Path | None = None) -> list[dict[str, Any]]:
    zoo_path = Path(path) if path is not None else ZOO_PATH
    data = json.loads(zoo_path.read_text(encoding="utf-8"))
    models = data.get("models")
    if not isinstance(models, list):
        raise OnnxError(f"{zoo_path}: missing 'models' list")
    return models


def validate_model_zoo(models: Sequence[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(models):
        tag = entry.get("id", f"#{index}")
        for key in ZOO_REQUIRED_KEYS:
            if key not in entry:
                errors.append(f"{tag}: missing key {key}")
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            errors.append(f"{tag}: id must be a non-empty string")
        elif model_id in seen:
            errors.append(f"{tag}: duplicate id")
        else:
            seen.add(model_id)
        license_name = str(entry.get("license", ""))
        if "gpl" in license_name.lower():
            errors.append(f"{tag}: GPL/AGPL is forbidden ({license_name})")
        url = str(entry.get("source_url", ""))
        if not url.startswith("https://"):
            errors.append(f"{tag}: source_url must be https")
        target = entry.get("target_pu")
        if not isinstance(target, dict) or not target:
            errors.append(f"{tag}: target_pu must be a non-empty object")
    return errors


__all__ = [
    "ELEM_TYPE_NAMES",
    "GPU_OPS",
    "NPU_OPS",
    "OnnxError",
    "OnnxModel",
    "OnnxNode",
    "Initializer",
    "TensorInfo",
    "build_plan",
    "compile_onnx",
    "encode_model",
    "encode_node",
    "encode_tensor",
    "encode_value_info",
    "infer_shapes",
    "load_model_zoo",
    "read_exynn_plan",
    "read_onnx",
    "validate_model_zoo",
    "write_exynn_plan",
]
