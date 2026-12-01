"""Quantization primitives for the ExyNova model compiler.

The byte layout produced here is the exact layout consumed by
``runtime/src/llm_engine.cpp`` (``read_matrix`` / ``read_f32_vec``):

* every matrix is row-major ``[rows, cols]``;
* rows are padded to a multiple of 32 columns;
* Q8_0 stores all packed ``int8`` values first (32 values per block),
  followed by one ``float32`` scale per block;
* Q4_0 stores 8 nibbles per ``uint32`` (4 words per 32-value block),
  followed by one ``float32`` scale per block;
* FP16 stores two IEEE-754 half floats per ``uint32``.

Only numpy is required (already a project dependency for the model tools).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

QUANT_IDS: dict[str, int] = {
    "f32": 0,
    "q8_0": 1,
    "q4_0": 2,
    "f16": 3,
}

QUANT_BLOCK = 32


class QuantKind(str, Enum):
    F32 = "f32"
    Q8_0 = "q8_0"
    Q4_0 = "q4_0"
    F16 = "f16"


@dataclass(frozen=True)
class QuantPolicy:
    """Per-tensor quantization policy of the compiled model."""

    body: QuantKind = QuantKind.Q4_0
    embedding: QuantKind = QuantKind.F16
    lm_head: QuantKind = QuantKind.Q8_0
    norms: QuantKind = QuantKind.F32

    @staticmethod
    def parse(name: str) -> "QuantPolicy":
        name = name.strip().lower()
        if name in ("mixed", "auto"):
            return QuantPolicy()
        if name == "q4_0":
            # Body Q4_0 with FP16 embedding and a cleaner Q8_0 output head, the
            # configuration already validated on the A56.
            return QuantPolicy(body=QuantKind.Q4_0, embedding=QuantKind.F16,
                               lm_head=QuantKind.Q8_0, norms=QuantKind.F32)
        if name == "q8_0":
            return QuantPolicy(body=QuantKind.Q8_0, embedding=QuantKind.F16,
                               lm_head=QuantKind.Q8_0, norms=QuantKind.F32)
        if name == "f16":
            return QuantPolicy(body=QuantKind.F16, embedding=QuantKind.F16,
                               lm_head=QuantKind.F16, norms=QuantKind.F32)
        if name == "f32":
            return QuantPolicy(body=QuantKind.F32, embedding=QuantKind.F32,
                               lm_head=QuantKind.F32, norms=QuantKind.F32)
        raise ValueError(f"unknown quantization {name!r} (expected mixed|q4_0|q8_0|f16|f32)")

    def describe(self) -> dict[str, str]:
        return {
            "body": self.body.value,
            "embedding": self.embedding.value,
            "lm_head": self.lm_head.value,
            "norms": self.norms.value,
        }


def padded_cols(cols: int) -> int:
    return ((cols + QUANT_BLOCK - 1) // QUANT_BLOCK) * QUANT_BLOCK


def _pad(mat: np.ndarray, pad_cols: int) -> np.ndarray:
    rows, cols = mat.shape
    if pad_cols == cols:
        return np.ascontiguousarray(mat, dtype=np.float32)
    padded = np.zeros((rows, pad_cols), dtype=np.float32)
    padded[:, :cols] = mat
    return padded


def quantize_q8_0(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (packed int8 bytes, scales float32 bytes) exactly as the runtime reads them."""
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    rows, cols = mat.shape
    pad = _pad(mat, padded_cols(cols))
    blocks = pad.reshape(rows, pad.shape[1] // QUANT_BLOCK, QUANT_BLOCK)
    amax = np.max(np.abs(blocks), axis=2)
    scales = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0)[:, :, None]
    q = np.clip(np.rint(blocks * inv), -127, 127).astype(np.int8)
    return q.reshape(-1).tobytes(), scales.reshape(-1).tobytes()


def dequantize_q8_0(packed: bytes, scales: bytes, rows: int, cols: int) -> np.ndarray:
    pad = padded_cols(cols)
    q = np.frombuffer(packed, dtype=np.int8).reshape(rows, pad // QUANT_BLOCK, QUANT_BLOCK)
    s = np.frombuffer(scales, dtype="<f4").reshape(rows, pad // QUANT_BLOCK, 1)
    out = (q.astype(np.float32) * s.astype(np.float32)).reshape(rows, pad)
    return np.ascontiguousarray(out[:, :cols])


def quantize_q4_0(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (packed uint32 words, scales float32 bytes) exactly as the runtime reads them."""
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    rows, cols = mat.shape
    pad = _pad(mat, padded_cols(cols))
    blocks = pad.reshape(rows, pad.shape[1] // QUANT_BLOCK, QUANT_BLOCK)
    amax = np.max(np.abs(blocks), axis=2)
    scales = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0)[:, :, None]
    q = np.clip(np.rint(blocks * inv), -8, 7).astype(np.int32) + 8
    u4 = (q & 0xF).astype(np.uint32).reshape(-1, 8)
    words = np.zeros(u4.shape[0], dtype=np.uint32)
    for nib in range(8):
        words |= u4[:, nib] << (nib * 4)
    return words.tobytes(), scales.reshape(-1).tobytes()


def dequantize_q4_0(packed: bytes, scales: bytes, rows: int, cols: int) -> np.ndarray:
    pad = padded_cols(cols)
    words = np.frombuffer(packed, dtype="<u4").reshape(rows, pad // 8)
    blocks = np.empty((rows, pad // QUANT_BLOCK, QUANT_BLOCK), dtype=np.int32)
    for g in range(4):
        word = words[:, g::4].astype(np.uint32)
        for nib in range(8):
            blocks[:, :, g * 8 + nib] = ((word >> (nib * 4)) & 0xF).astype(np.int32) - 8
    s = np.frombuffer(scales, dtype="<f4").reshape(rows, pad // QUANT_BLOCK, 1)
    out = (blocks.astype(np.float32) * s.astype(np.float32)).reshape(rows, pad)
    return np.ascontiguousarray(out[:, :cols])


def quantize_f16(mat: np.ndarray) -> bytes:
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    rows, cols = mat.shape
    pad = ((cols + 1) // 2) * 2
    return _pad(mat, pad).astype("<f2").tobytes()


def dequantize_f16(packed: bytes, rows: int, cols: int) -> np.ndarray:
    pad = ((cols + 1) // 2) * 2
    arr = np.frombuffer(packed, dtype="<f2").reshape(rows, pad).astype(np.float32)
    return np.ascontiguousarray(arr[:, :cols])


def encode_matrix(mat: np.ndarray, quant: QuantKind) -> bytes:
    """Encode one matrix into the on-disk v3 object layout (packed data, then scales)."""
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    if quant is QuantKind.F32:
        return mat.tobytes()
    if quant is QuantKind.Q8_0:
        packed, scales = quantize_q8_0(mat)
        return packed + scales
    if quant is QuantKind.Q4_0:
        packed, scales = quantize_q4_0(mat)
        return packed + scales
    if quant is QuantKind.F16:
        return quantize_f16(mat)
    raise ValueError(f"unsupported quantization {quant}")


def decoded_matrix(mat: np.ndarray, quant: QuantKind) -> np.ndarray:
    """Encode then decode a matrix: the weights the runtime will actually see."""
    return decode_matrix(encode_matrix(mat, quant), mat.shape[0], mat.shape[1], quant)


def decode_matrix(data: bytes, rows: int, cols: int, quant: QuantKind) -> np.ndarray:
    if quant is QuantKind.F32:
        return np.frombuffer(data, dtype="<f4").reshape(rows, cols).astype(np.float32)
    if quant is QuantKind.Q8_0:
        pad = padded_cols(cols)
        n = rows * (pad // QUANT_BLOCK) * QUANT_BLOCK
        packed, scales = data[:n], data[n:]
        return dequantize_q8_0(packed, scales, rows, cols)
    if quant is QuantKind.Q4_0:
        pad = padded_cols(cols)
        n = rows * (pad // QUANT_BLOCK) * (QUANT_BLOCK // 8) * 4
        packed, scales = data[:n], data[n:]
        return dequantize_q4_0(packed, scales, rows, cols)
    if quant is QuantKind.F16:
        return dequantize_f16(data, rows, cols)
    raise ValueError(f"unsupported quantization {quant}")


def quantized_bytes(rows: int, cols: int, quant: QuantKind) -> int:
    pad = padded_cols(cols)
    if quant is QuantKind.F32:
        return rows * cols * 4
    if quant is QuantKind.Q8_0:
        return rows * pad + rows * (pad // QUANT_BLOCK) * 4
    if quant is QuantKind.Q4_0:
        return rows * (pad // QUANT_BLOCK) * (QUANT_BLOCK // 8) * 4 + rows * (pad // QUANT_BLOCK) * 4
    if quant is QuantKind.F16:
        return rows * ((cols + 1) // 2) * 2 * 2
    raise ValueError(f"unsupported quantization {quant}")
