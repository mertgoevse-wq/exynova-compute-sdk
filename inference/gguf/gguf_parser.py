"""Pure-Python binary GGUF v2/v3 metadata parser and test fixture builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import os
from pathlib import Path
import struct
from typing import Any, BinaryIO, Mapping

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian u32
SUPPORTED_GGUF_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32


class GgufParseError(ValueError):
    """Raised when binary GGUF headers or metadata cannot be parsed."""


class GgufValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


_SCALAR_STRUCTS: dict[GgufValueType, struct.Struct] = {
    GgufValueType.UINT8: struct.Struct("<B"),
    GgufValueType.INT8: struct.Struct("<b"),
    GgufValueType.UINT16: struct.Struct("<H"),
    GgufValueType.INT16: struct.Struct("<h"),
    GgufValueType.UINT32: struct.Struct("<I"),
    GgufValueType.INT32: struct.Struct("<i"),
    GgufValueType.FLOAT32: struct.Struct("<f"),
    GgufValueType.BOOL: struct.Struct("<B"),
    GgufValueType.UINT64: struct.Struct("<Q"),
    GgufValueType.INT64: struct.Struct("<q"),
    GgufValueType.FLOAT64: struct.Struct("<d"),
}

_U32_STRUCT = struct.Struct("<I")
_U64_STRUCT = struct.Struct("<Q")
_HEADER_STRUCT = struct.Struct("<IIQQ")


@dataclass(frozen=True)
class GgufTensorInfo:
    """Tensor descriptor parsed from a GGUF file header."""

    name: str
    dimensions: tuple[int, ...]
    ggml_type: int
    offset: int


@dataclass(frozen=True)
class GgufMetadata:
    """Structured GGUF v2/v3 header, KV metadata, and extracted architecture fields."""

    version: int
    tensor_count: int
    kv_count: int
    architecture: str | None
    name: str | None
    context_length: int | None
    alignment: int
    file_type: int | None
    block_count: int | None
    embedding_length: int | None
    rope_dimension_sections: tuple[int, ...] | None
    mrope_section: tuple[int, ...] | None
    kv: dict[str, Any] = field(default_factory=dict)
    tensors: tuple[GgufTensorInfo, ...] = ()
    data_offset: int | None = None


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    buf = stream.read(size)
    if len(buf) != size:
        raise GgufParseError(f"Unexpected EOF: expected {size} bytes, got {len(buf)}")
    return buf


def _read_u32(stream: BinaryIO) -> int:
    return _U32_STRUCT.unpack(_read_exact(stream, 4))[0]


def _read_u64(stream: BinaryIO) -> int:
    return _U64_STRUCT.unpack(_read_exact(stream, 8))[0]


def _read_string(stream: BinaryIO) -> str:
    length = _read_u64(stream)
    if length > 64 * 1024 * 1024:
        raise GgufParseError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(stream, length)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GgufParseError(f"Invalid UTF-8 in GGUF string: {exc}") from exc


def _read_value(stream: BinaryIO, value_type: GgufValueType) -> Any:
    if value_type == GgufValueType.BOOL:
        return _SCALAR_STRUCTS[value_type].unpack(_read_exact(stream, 1))[0] != 0
    if value_type in _SCALAR_STRUCTS:
        st = _SCALAR_STRUCTS[value_type]
        return st.unpack(_read_exact(stream, st.size))[0]
    if value_type == GgufValueType.STRING:
        return _read_string(stream)
    if value_type == GgufValueType.ARRAY:
        elem_type_raw = _read_u32(stream)
        try:
            elem_type = GgufValueType(elem_type_raw)
        except ValueError as exc:
            raise GgufParseError(f"Unsupported GGUF array element type: {elem_type_raw}") from exc
        count = _read_u64(stream)
        if count > 10_000_000:
            raise GgufParseError(f"Unreasonable GGUF array length: {count}")
        return [_read_value(stream, elem_type) for _ in range(count)]
    raise GgufParseError(f"Unsupported GGUF value type: {value_type}")


def _align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _as_int_tuple(val: Any) -> tuple[int, ...] | None:
    if isinstance(val, (list, tuple)) and all(
        isinstance(x, int) and not isinstance(x, bool) for x in val
    ):
        return tuple(int(x) for x in val)
    return None


def parse_gguf_stream(stream: BinaryIO, parse_tensors: bool = True) -> GgufMetadata:
    """Parse a binary GGUF v2/v3 stream into GgufMetadata."""
    magic, version, tensor_count, kv_count = _HEADER_STRUCT.unpack(_read_exact(stream, _HEADER_STRUCT.size))
    if magic != GGUF_MAGIC:
        raise GgufParseError(f"Invalid GGUF magic 0x{magic:08X}; expected 0x{GGUF_MAGIC:08X}")
    if version not in SUPPORTED_GGUF_VERSIONS:
        raise GgufParseError(f"Unsupported GGUF version {version}; expected {SUPPORTED_GGUF_VERSIONS}")
    if kv_count > 1_000_000:
        raise GgufParseError(f"Unreasonable GGUF kv_count: {kv_count}")
    if tensor_count > 1_000_000:
        raise GgufParseError(f"Unreasonable GGUF tensor_count: {tensor_count}")

    kv: dict[str, Any] = {}
    for _ in range(kv_count):
        key = _read_string(stream)
        raw_type = _read_u32(stream)
        try:
            value_type = GgufValueType(raw_type)
        except ValueError as exc:
            raise GgufParseError(f"Unknown GGUF value type {raw_type} for key {key!r}") from exc
        kv[key] = _read_value(stream, value_type)

    raw_align = kv.get("general.alignment", DEFAULT_ALIGNMENT)
    alignment = int(raw_align) if isinstance(raw_align, int) and raw_align > 0 else DEFAULT_ALIGNMENT

    tensors: list[GgufTensorInfo] = []
    if parse_tensors and tensor_count > 0:
        for _ in range(tensor_count):
            t_name = _read_string(stream)
            n_dims = _read_u32(stream)
            if n_dims > 16:
                raise GgufParseError(f"Unreasonable tensor n_dims={n_dims} for {t_name!r}")
            dims = tuple(_read_u64(stream) for _ in range(n_dims))
            ggml_type = _read_u32(stream)
            offset = _read_u64(stream)
            tensors.append(
                GgufTensorInfo(
                    name=t_name,
                    dimensions=dims,
                    ggml_type=ggml_type,
                    offset=offset,
                )
            )

    pos = stream.tell() if hasattr(stream, "tell") else None
    data_offset = _align_up(pos, alignment) if isinstance(pos, int) else None

    arch = kv.get("general.architecture")
    arch_str = str(arch) if isinstance(arch, str) and arch else None

    def _arch_get(suffix: str) -> Any:
        if arch_str and f"{arch_str}.{suffix}" in kv:
            return kv[f"{arch_str}.{suffix}"]
        return None

    context_length = _arch_get("context_length")
    if context_length is None:
        context_length = kv.get("general.context_length")
    if isinstance(context_length, bool) or not isinstance(context_length, int):
        context_length = None

    rope_sections_raw = (
        _arch_get("rope.dimension_sections")
        or kv.get("qwen35.rope.dimension_sections")
        or _arch_get("rope.mrope_section")
        or kv.get("mrope_section")
    )
    rope_sections = _as_int_tuple(rope_sections_raw)

    block_count = _arch_get("block_count")
    if isinstance(block_count, bool) or not isinstance(block_count, int):
        block_count = None

    embedding_length = _arch_get("embedding_length")
    if isinstance(embedding_length, bool) or not isinstance(embedding_length, int):
        embedding_length = None

    file_type = kv.get("general.file_type")
    if isinstance(file_type, bool) or not isinstance(file_type, int):
        file_type = None

    name_val = kv.get("general.name")
    name_str = str(name_val) if isinstance(name_val, str) else None

    return GgufMetadata(
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        architecture=arch_str,
        name=name_str,
        context_length=context_length,
        alignment=alignment,
        file_type=file_type,
        block_count=block_count,
        embedding_length=embedding_length,
        rope_dimension_sections=rope_sections,
        mrope_section=rope_sections,
        kv=kv,
        tensors=tuple(tensors),
        data_offset=data_offset,
    )


def parse_gguf_bytes(data: bytes, parse_tensors: bool = True) -> GgufMetadata:
    """Parse in-memory GGUF v2/v3 bytes."""
    import io

    return parse_gguf_stream(io.BytesIO(data), parse_tensors=parse_tensors)


def parse_gguf_file(path: str | os.PathLike[str], parse_tensors: bool = True) -> GgufMetadata:
    """Parse a GGUF v2/v3 file from disk without loading tensor weights into memory."""
    file_path = Path(path)
    with file_path.open("rb") as handle:
        return parse_gguf_stream(handle, parse_tensors=parse_tensors)


def _encode_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return _U64_STRUCT.pack(len(encoded)) + encoded


def _infer_value_type(value: Any) -> tuple[GgufValueType, Any]:
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], GgufValueType):
        return value[0], value[1]
    if isinstance(value, bool):
        return GgufValueType.BOOL, value
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return GgufValueType.UINT32, value
        if -0x80000000 <= value <= 0x7FFFFFFF:
            return GgufValueType.INT32, value
        if 0 <= value <= 0xFFFFFFFFFFFFFFFF:
            return GgufValueType.UINT64, value
        return GgufValueType.INT64, value
    if isinstance(value, float):
        return GgufValueType.FLOAT32, value
    if isinstance(value, str):
        return GgufValueType.STRING, value
    if isinstance(value, (list, tuple)):
        return GgufValueType.ARRAY, list(value)
    raise TypeError(f"Unsupported GGUF KV value type: {type(value).__name__}")


def _encode_value(value_type: GgufValueType, value: Any) -> bytes:
    if value_type == GgufValueType.BOOL:
        return _SCALAR_STRUCTS[value_type].pack(1 if value else 0)
    if value_type in _SCALAR_STRUCTS:
        return _SCALAR_STRUCTS[value_type].pack(value)
    if value_type == GgufValueType.STRING:
        return _encode_string(str(value))
    if value_type == GgufValueType.ARRAY:
        items = list(value)
        if not items:
            elem_type = GgufValueType.UINT32
        else:
            elem_type, _ = _infer_value_type(items[0])
        out = bytearray(_U32_STRUCT.pack(int(elem_type)) + _U64_STRUCT.pack(len(items)))
        for item in items:
            item_type, normalized = _infer_value_type(item)
            if item_type != elem_type and elem_type in (GgufValueType.INT32, GgufValueType.INT64) and isinstance(normalized, int):
                pass
            elif item_type != elem_type and elem_type == GgufValueType.UINT32 and isinstance(normalized, int) and normalized < 0:
                elem_type = GgufValueType.INT32
                return _encode_typed_array(GgufValueType.INT32, items)
            out.extend(_encode_value(elem_type, normalized))
        return bytes(out)
    raise TypeError(f"Cannot encode GGUF value type {value_type}")


def _encode_typed_array(elem_type: GgufValueType, items: list[Any]) -> bytes:
    out = bytearray(_U32_STRUCT.pack(int(elem_type)) + _U64_STRUCT.pack(len(items)))
    for item in items:
        _, normalized = _infer_value_type(item)
        out.extend(_encode_value(elem_type, normalized))
    return bytes(out)


def build_minimal_gguf_bytes(
    arch: str,
    kv_extra: Mapping[str, Any] | None = None,
    *,
    version: int = 3,
    alignment: int = DEFAULT_ALIGNMENT,
    tensors: list[Mapping[str, Any]] | None = None,
) -> bytes:
    """Build valid GGUF v2/v3 bytes for deterministic unit tests.

    ``tensors`` entries are ``{"name": str, "dims": tuple[int, ...],
    "ggml_type": int, "data": bytes}`` in GGUF orientation (``dims[0]`` is the
    innermost dimension).  Offsets and the data section are aligned exactly as
    the parser expects, so the result can be fed to ``load_gguf`` end-to-end.
    """
    if version not in SUPPORTED_GGUF_VERSIONS:
        raise ValueError(f"Unsupported GGUF version {version}; expected {SUPPORTED_GGUF_VERSIONS}")

    kv_pairs: dict[str, Any] = {
        "general.architecture": arch,
        "general.alignment": (GgufValueType.UINT32, int(alignment)),
    }
    if kv_extra:
        kv_pairs.update(kv_extra)

    body = bytearray()
    for key, raw_val in kv_pairs.items():
        val_type, val = _infer_value_type(raw_val)
        body.extend(_encode_string(str(key)))
        body.extend(_U32_STRUCT.pack(int(val_type)))
        body.extend(_encode_value(val_type, val))

    tensor_entries = list(tensors or [])
    infos: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    data_offset = 0
    for entry in tensor_entries:
        name = str(entry["name"])
        dims = tuple(int(d) for d in entry["dims"])
        ggml_type = int(entry["ggml_type"])
        data = bytes(entry["data"])
        data_offset = _align_up(data_offset, alignment)
        infos.append((name, dims, ggml_type, data_offset, data))
        data_offset += len(data)

    header = _HEADER_STRUCT.pack(GGUF_MAGIC, version, len(infos), len(kv_pairs))
    raw = bytearray(header + body)
    for name, dims, ggml_type, offset, _data in infos:
        raw.extend(_encode_string(name))
        raw.extend(_U32_STRUCT.pack(len(dims)))
        for dim in dims:
            raw.extend(_U64_STRUCT.pack(dim))
        raw.extend(_U32_STRUCT.pack(ggml_type))
        raw.extend(_U64_STRUCT.pack(offset))
    pad = _align_up(len(raw), alignment) - len(raw)
    if pad > 0:
        raw.extend(b"\x00" * pad)
    data_start = len(raw)
    for _name, _dims, _type, offset, data in infos:
        raw.extend(b"\x00" * (data_start + offset - len(raw)))
        raw.extend(data)
    return bytes(raw)
