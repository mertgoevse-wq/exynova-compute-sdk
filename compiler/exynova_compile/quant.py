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
import re
from typing import Sequence

import numpy as np

QUANT_IDS: dict[str, int] = {
    "f32": 0,
    "q8_0": 1,
    "q4_0": 2,
    "f16": 3,
}

QUANT_BLOCK = 32
FLAG_PER_MATRIX_QUANT = 8

LAYER_MATRIX_KEYS: tuple[str, ...] = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
_ATTN_MATRIX_KEYS: tuple[str, ...] = ("wq", "wk", "wv", "wo")
_MLP_MATRIX_KEYS: tuple[str, ...] = ("w1", "w2", "w3")
_CANONICAL_SUFFIX_TO_KEY: dict[str, str] = {
    "attn_q.weight": "wq",
    "attn_k.weight": "wk",
    "attn_v.weight": "wv",
    "attn_output.weight": "wo",
    "ffn_gate.weight": "w1",
    "ffn_down.weight": "w2",
    "ffn_up.weight": "w3",
}


class QuantKind(str, Enum):
    F32 = "f32"
    Q8_0 = "q8_0"
    Q4_0 = "q4_0"
    F16 = "f16"


def _parse_quant_kind(raw: str) -> QuantKind:
    val = raw.strip().lower()
    for kind in QuantKind:
        if kind.value == val:
            return kind
    raise ValueError(f"unknown quantization kind {raw!r} (expected f32|q8_0|q4_0|f16)")


def _parse_layer_indices(spec: str) -> list[int]:
    indices: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_str, b_str = part.split("-", 1)
            start, end = int(a_str), int(b_str)
            if start < 0 or end < start:
                raise ValueError(f"invalid layer range {part!r}")
            indices.extend(range(start, end + 1))
        else:
            idx = int(part)
            if idx < 0:
                raise ValueError(f"negative layer index {idx}")
            indices.append(idx)
    if not indices:
        raise ValueError(f"empty layer specification {spec!r}")
    return indices


def _expand_role_keys(role: str) -> tuple[str, ...]:
    r = role.strip().lower()
    if r in ("attn", "attention"):
        return _ATTN_MATRIX_KEYS
    if r in ("mlp", "ffn"):
        return _MLP_MATRIX_KEYS
    if r in LAYER_MATRIX_KEYS:
        return (r,)
    raise ValueError(f"unknown matrix/role override {role!r}")


_LAYER_RANGE_RE = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*(?:\.[a-z0-9_]+)?$")


@dataclass(frozen=True)
class QuantPolicy:
    """Per-tensor quantization policy of the compiled model."""

    body: QuantKind = QuantKind.Q4_0
    embedding: QuantKind = QuantKind.F16
    lm_head: QuantKind = QuantKind.Q8_0
    norms: QuantKind = QuantKind.F32
    layer_overrides: tuple[tuple[int, QuantKind], ...] = ()
    matrix_overrides: tuple[tuple[int | None, str, QuantKind], ...] = ()

    @property
    def has_per_matrix_overrides(self) -> bool:
        if self.layer_overrides or self.matrix_overrides:
            return True
        if self.lm_head is not self.body and self.lm_head is not QuantKind.Q8_0:
            return True
        return False

    def quant_for_matrix(self, layer_idx: int, matrix_key: str) -> QuantKind:
        if matrix_key == "lm_head":
            return self.lm_head
        if matrix_key == "embedding":
            return self.embedding
        if matrix_key in ("norm", "bias"):
            return self.norms
        layer_map = dict(self.layer_overrides)
        global_mat: dict[str, QuantKind] = {}
        exact_mat: dict[tuple[int, str], QuantKind] = {}
        for l_idx, key, q in self.matrix_overrides:
            if l_idx is None:
                global_mat[key] = q
            else:
                exact_mat[(l_idx, key)] = q
        if (layer_idx, matrix_key) in exact_mat:
            return exact_mat[(layer_idx, matrix_key)]
        if layer_idx in layer_map:
            return layer_map[layer_idx]
        if matrix_key in global_mat:
            return global_mat[matrix_key]
        return self.body

    def quant_for_tensor(self, tensor_name: str, role: str = "weight") -> QuantKind:
        if role == "embedding":
            return self.embedding
        if role == "lm_head":
            return self.lm_head
        if role in ("norm", "bias"):
            return self.norms
        if tensor_name.startswith("blk."):
            parts = tensor_name.split(".", 2)
            if len(parts) == 3:
                try:
                    idx = int(parts[1])
                except ValueError:
                    return self.body
                key = _CANONICAL_SUFFIX_TO_KEY.get(parts[2])
                if key is not None:
                    return self.quant_for_matrix(idx, key)
                return dict(self.layer_overrides).get(idx, self.body)
        return self.body

    def with_layer_quant(self, layer_quant: str | Sequence[str] | None) -> "QuantPolicy":
        if not layer_quant:
            return self
        clauses = [layer_quant] if isinstance(layer_quant, str) else list(layer_quant)
        return _apply_override_clauses(self, ";".join(c for c in clauses if c))

    @staticmethod
    def parse(name: str, *, layer_quant: str | Sequence[str] | None = None) -> "QuantPolicy":
        raw = name.strip().lower()
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        if not parts:
            raise ValueError(f"unknown quantization {name!r} (expected mixed|q4_0|q8_0|f16|f32)")
        first = parts[0]
        extra_clauses = parts[1:]
        if "=" in first or ":" in first:
            base = QuantPolicy()
            extra_clauses = [first, *extra_clauses]
        elif first in ("mixed", "auto"):
            base = QuantPolicy()
        elif first == "q4_0":
            # Body Q4_0 with FP16 embedding and a cleaner Q8_0 output head, the
            # configuration already validated on the A56.
            base = QuantPolicy(
                body=QuantKind.Q4_0,
                embedding=QuantKind.F16,
                lm_head=QuantKind.Q8_0,
                norms=QuantKind.F32,
            )
        elif first == "q8_0":
            base = QuantPolicy(
                body=QuantKind.Q8_0,
                embedding=QuantKind.F16,
                lm_head=QuantKind.Q8_0,
                norms=QuantKind.F32,
            )
        elif first == "f16":
            base = QuantPolicy(
                body=QuantKind.F16,
                embedding=QuantKind.F16,
                lm_head=QuantKind.F16,
                norms=QuantKind.F32,
            )
        elif first == "f32":
            base = QuantPolicy(
                body=QuantKind.F32,
                embedding=QuantKind.F32,
                lm_head=QuantKind.F32,
                norms=QuantKind.F32,
            )
        else:
            raise ValueError(f"unknown quantization {name!r} (expected mixed|q4_0|q8_0|f16|f32)")

        if extra_clauses:
            base = _apply_override_clauses(base, ";".join(extra_clauses))
        if layer_quant:
            base = base.with_layer_quant(layer_quant)
        return base

    def describe(self) -> dict[str, object]:
        out: dict[str, object] = {
            "body": self.body.value,
            "embedding": self.embedding.value,
            "lm_head": self.lm_head.value,
            "norms": self.norms.value,
        }
        if self.has_per_matrix_overrides:
            out["per_matrix_overrides"] = True
            if self.layer_overrides:
                out["layer_overrides"] = {str(k): v.value for k, v in self.layer_overrides}
            if self.matrix_overrides:
                out["matrix_overrides"] = [
                    {"layer": l_idx, "matrix": key, "quant": q.value}
                    for l_idx, key, q in self.matrix_overrides
                ]
        return out


def _apply_override_clauses(policy: QuantPolicy, spec: str) -> QuantPolicy:
    body = policy.body
    embedding = policy.embedding
    lm_head = policy.lm_head
    norms = policy.norms
    layer_map: dict[int, QuantKind] = dict(policy.layer_overrides)
    matrix_list: list[tuple[int | None, str, QuantKind]] = list(policy.matrix_overrides)

    for raw_clause in spec.split(";"):
        clause = raw_clause.strip().lower()
        if not clause:
            continue
        if clause.startswith(("layers=", "layer=")):
            _, rhs = clause.split("=", 1)
            if ":" not in rhs:
                raise ValueError(f"invalid layers override {raw_clause!r} (expected layers=0-1:q8_0)")
            target_spec, q_str = rhs.rsplit(":", 1)
            q = _parse_quant_kind(q_str)
            if "." in target_spec:
                l_spec, role = target_spec.split(".", 1)
                keys = _expand_role_keys(role)
                for idx in _parse_layer_indices(l_spec):
                    for key in keys:
                        matrix_list.append((idx, key, q))
            else:
                for idx in _parse_layer_indices(target_spec):
                    layer_map[idx] = q
            continue

        if ":" in clause and "=" not in clause:
            target_spec, q_str = clause.rsplit(":", 1)
            q = _parse_quant_kind(q_str)
            if _LAYER_RANGE_RE.match(target_spec):
                if "." in target_spec:
                    l_spec, role = target_spec.split(".", 1)
                    keys = _expand_role_keys(role)
                    for idx in _parse_layer_indices(l_spec):
                        for key in keys:
                            matrix_list.append((idx, key, q))
                else:
                    for idx in _parse_layer_indices(target_spec):
                        layer_map[idx] = q
                continue
            lhs, val = target_spec, q_str
        elif "=" in clause:
            lhs, val = clause.split("=", 1)
        else:
            raise ValueError(f"invalid quantization override clause {raw_clause!r}")

        lhs = lhs.strip()
        q = _parse_quant_kind(val)
        if lhs in ("lm_head", "head"):
            lm_head = q
        elif lhs in ("embedding", "emb", "tok_embeddings"):
            embedding = q
        elif lhs in ("norms", "norm"):
            norms = q
        elif lhs == "body":
            body = q
        else:
            for key in _expand_role_keys(lhs):
                matrix_list.append((None, key, q))

    return QuantPolicy(
        body=body,
        embedding=embedding,
        lm_head=lm_head,
        norms=norms,
        layer_overrides=tuple(sorted(layer_map.items())),
        matrix_overrides=tuple(matrix_list),
    )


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
