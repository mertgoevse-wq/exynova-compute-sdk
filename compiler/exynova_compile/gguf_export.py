# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Export an ``.exyllm`` v4 container back into a standard GGUF v3 file."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .container import ContainerError, read_container
from .core_reader import CoreFormatError, read_core
from .frontends.gguf import GGML_F16, GGML_F32, GGML_Q4_0, GGML_Q8_0, _ARCH_KEYS
from .quant import QuantKind
from .tokenizer import _gpt2_unicode_to_bytes

GGUF_MAGIC = 0x46554747  # "GGUF" LE
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF value types (ggml specification)
_TYPE_UINT32 = 4
_TYPE_FLOAT32 = 6
_TYPE_STRING = 8
_TYPE_ARRAY = 9

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_F32 = struct.Struct("<f")
_HEADER = struct.Struct("<IIQQ")


def _align_up(offset: int, alignment: int = GGUF_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _encode_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _U64.pack(len(raw)) + raw


def _encode_kv_entry(key: str, value_type: int, payload: bytes) -> bytes:
    return _encode_str(key) + _U32.pack(value_type) + payload


def _encode_str_array(items: list[str]) -> bytes:
    out = bytearray(_U32.pack(_TYPE_STRING) + _U64.pack(len(items)))
    for item in items:
        out.extend(_encode_str(item))
    return bytes(out)


def _encode_f32_array(items: list[float]) -> bytes:
    out = bytearray(_U32.pack(_TYPE_FLOAT32) + _U64.pack(len(items)))
    for item in items:
        out.extend(_F32.pack(float(item)))
    return bytes(out)


def _decode_etok_to_gguf_vocab(tok_bytes: bytes) -> tuple[str, list[str], list[float], int, int]:
    if len(tok_bytes) < 24 or tok_bytes[:4] != b"ETOK":
        raise CoreFormatError("TOK section is missing ETOK magic")
    _ver, count, bos_id, eos_id, style = struct.unpack_from("<5I", tok_bytes, 4)
    pos = 24
    pieces: list[bytes] = []
    scores: list[float] = []
    for _ in range(count):
        if pos + 8 > len(tok_bytes):
            raise CoreFormatError("truncated ETOK vocabulary entry")
        score, plen = struct.unpack_from("<fI", tok_bytes, pos)
        pos += 8
        if pos + plen > len(tok_bytes):
            raise CoreFormatError("truncated ETOK piece payload")
        pieces.append(tok_bytes[pos : pos + plen])
        scores.append(float(score))
        pos += plen

    if style == 0:
        gguf_model = "llama"
        tokens = [p.decode("utf-8", "replace") for p in pieces]
    else:
        gguf_model = "gpt2"
        b2u = {v[0]: k for k, v in _gpt2_unicode_to_bytes().items()}
        tokens = ["".join(b2u[b] for b in p) for p in pieces]
    return gguf_model, tokens, scores, int(bos_id), int(eos_id)


def _pack_ggml_tensor(arr: np.ndarray, quant: QuantKind) -> tuple[int, bytes]:
    """Pack a row-major float32 array into GGML layout (F32, F16, Q8_0, or Q4_0)."""
    mat = np.ascontiguousarray(arr, dtype=np.float32)
    if mat.ndim == 1 or quant is QuantKind.F32:
        return GGML_F32, mat.astype("<f4").tobytes()
    if quant is QuantKind.F16:
        return GGML_F16, mat.astype("<f2").tobytes()

    rows, cols = mat.shape
    if cols % 32 != 0:
        # GGML block quants require ne[0] divisible by 32; preserve accuracy as F16.
        return GGML_F16, mat.astype("<f2").tobytes()

    nblocks = rows * (cols // 32)
    blocks = mat.reshape(nblocks, 32)
    amax = np.max(np.abs(blocks), axis=1)

    if quant is QuantKind.Q8_0:
        d = np.where(amax > 0.0, amax / 127.0, 0.0).astype("<f2")
        d_f32 = d.astype(np.float32)
        inv = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)[:, None]
        q = np.clip(np.rint(blocks * inv), -127, 127).astype(np.int8)
        packed = np.concatenate(
            [d.view(np.uint8).reshape(nblocks, 2), q.view(np.uint8).reshape(nblocks, 32)],
            axis=1,
        )
        return GGML_Q8_0, packed.tobytes()

    if quant is QuantKind.Q4_0:
        d = np.where(amax > 0.0, amax / 7.0, 0.0).astype("<f2")
        d_f32 = d.astype(np.float32)
        inv = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)[:, None]
        q = (np.clip(np.rint(blocks * inv), -8, 7).astype(np.int32) + 8).astype(np.uint8)
        # GGML Q4_0 layout: byte j packs low nibble elem[j] (0..15) and high nibble elem[j+16] (16..31)
        qs = (q[:, :16] | (q[:, 16:] << 4)).reshape(nblocks, 16)
        packed = np.concatenate([d.view(np.uint8).reshape(nblocks, 2), qs], axis=1)
        return GGML_Q4_0, packed.tobytes()

    raise ValueError(f"unsupported quant kind for GGUF export: {quant}")


def _gguf_file_type(quant: QuantKind) -> int:
    return {
        QuantKind.F32: 0,
        QuantKind.F16: 1,
        QuantKind.Q4_0: 2,
        QuantKind.Q8_0: 7,
    }.get(quant, 0)


def export_exyllm_to_gguf(
    exyllm_path: str | Path,
    out_gguf_path: str | Path,
) -> dict[str, Any]:
    """Export an ``.exyllm`` v4 package to a standard 32-byte aligned GGUF v3 file."""
    src_path = Path(exyllm_path)
    info = read_container(src_path, verify=True)
    if not info.verified:
        raise ContainerError(f"{src_path}: container verification failed: {info.problems}")

    core_bytes = info.read_section("CORE")
    core = read_core(core_bytes)
    cfg = core.config

    tok_bytes = info.read_section("TOK")
    tok_model, tok_strings, tok_scores, tok_bos, tok_eos = _decode_etok_to_gguf_vocab(tok_bytes)

    model_meta = info.manifest.get("model") or {}
    arch = str(model_meta.get("architecture") or "llama").lower()
    if arch not in _ARCH_KEYS:
        arch = "llama"
    model_name = str(model_meta.get("name") or src_path.stem)

    body_quant = cfg.quant
    emb_quant = QuantKind.F16 if cfg.fp16_embedding else QuantKind.F32
    head_quant = core.lm_head_quant if (cfg.per_matrix_quant and core.lm_head_quant is not None) else (
        QuantKind.Q8_0 if cfg.q8_head else cfg.quant
    )

    kv_entries: list[bytes] = [
        _encode_kv_entry("general.architecture", _TYPE_STRING, _encode_str(arch)),
        _encode_kv_entry("general.name", _TYPE_STRING, _encode_str(model_name)),
        _encode_kv_entry("general.alignment", _TYPE_UINT32, _U32.pack(GGUF_ALIGNMENT)),
        _encode_kv_entry("general.file_type", _TYPE_UINT32, _U32.pack(_gguf_file_type(body_quant))),
        _encode_kv_entry("general.quantization_version", _TYPE_UINT32, _U32.pack(2)),
        _encode_kv_entry(f"{arch}.embedding_length", _TYPE_UINT32, _U32.pack(cfg.dim)),
        _encode_kv_entry(f"{arch}.block_count", _TYPE_UINT32, _U32.pack(cfg.n_layers)),
        _encode_kv_entry(f"{arch}.attention.head_count", _TYPE_UINT32, _U32.pack(cfg.n_heads)),
        _encode_kv_entry(f"{arch}.attention.head_count_kv", _TYPE_UINT32, _U32.pack(cfg.n_kv_heads)),
        _encode_kv_entry(f"{arch}.feed_forward_length", _TYPE_UINT32, _U32.pack(cfg.hidden_dim)),
        _encode_kv_entry(f"{arch}.context_length", _TYPE_UINT32, _U32.pack(cfg.max_seq_len)),
        _encode_kv_entry(f"{arch}.attention.layer_norm_rms_epsilon", _TYPE_FLOAT32, _F32.pack(float(cfg.rms_eps))),
        _encode_kv_entry(f"{arch}.rope.freq_base", _TYPE_FLOAT32, _F32.pack(float(cfg.rope_theta))),
        _encode_kv_entry(f"{arch}.rope.dimension_count", _TYPE_UINT32, _U32.pack(cfg.head_dim)),
        _encode_kv_entry("tokenizer.ggml.model", _TYPE_STRING, _encode_str(tok_model)),
        _encode_kv_entry("tokenizer.ggml.tokens", _TYPE_ARRAY, _encode_str_array(tok_strings)),
        _encode_kv_entry("tokenizer.ggml.scores", _TYPE_ARRAY, _encode_f32_array(tok_scores)),
        _encode_kv_entry("tokenizer.ggml.bos_token_id", _TYPE_UINT32, _U32.pack(tok_bos)),
        _encode_kv_entry("tokenizer.ggml.eos_token_id", _TYPE_UINT32, _U32.pack(tok_eos)),
    ]
    if cfg.alt_eos_id > 0:
        kv_entries.append(
            _encode_kv_entry("tokenizer.ggml.eot_token_id", _TYPE_UINT32, _U32.pack(cfg.alt_eos_id))
        )

    raw_tensors: list[tuple[str, np.ndarray, QuantKind]] = [
        ("token_embd.weight", core.embedding, emb_quant),
    ]
    for i, layer in enumerate(core.layers):
        p = f"blk.{i}"
        mq = layer.matrix_quants if cfg.per_matrix_quant else {}
        raw_tensors.extend(
            [
                (f"{p}.attn_norm.weight", layer.attn_norm, QuantKind.F32),
                (f"{p}.attn_q.weight", layer.wq, mq.get("wq", body_quant)),
                (f"{p}.attn_k.weight", layer.wk, mq.get("wk", body_quant)),
                (f"{p}.attn_v.weight", layer.wv, mq.get("wv", body_quant)),
            ]
        )
        if cfg.has_qkv_bias and layer.bq is not None and layer.bk is not None and layer.bv is not None:
            raw_tensors.extend(
                [
                    (f"{p}.attn_q.bias", layer.bq, QuantKind.F32),
                    (f"{p}.attn_k.bias", layer.bk, QuantKind.F32),
                    (f"{p}.attn_v.bias", layer.bv, QuantKind.F32),
                ]
            )
        raw_tensors.extend(
            [
                (f"{p}.attn_output.weight", layer.wo, mq.get("wo", body_quant)),
                (f"{p}.ffn_norm.weight", layer.ffn_norm, QuantKind.F32),
                (f"{p}.ffn_gate.weight", layer.w1, mq.get("w1", body_quant)),
                (f"{p}.ffn_down.weight", layer.w2, mq.get("w2", body_quant)),
                (f"{p}.ffn_up.weight", layer.w3, mq.get("w3", body_quant)),
            ]
        )
    if core.final_norm is not None:
        raw_tensors.append(("output_norm.weight", core.final_norm, QuantKind.F32))
    if core.lm_head is not None:
        raw_tensors.append(("output.weight", core.lm_head, head_quant))

    packed_infos: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    rel_offset = 0
    for t_name, arr, qkind in raw_tensors:
        ggml_type, payload = _pack_ggml_tensor(arr, qkind)
        dims = tuple(reversed(arr.shape))
        rel_offset = _align_up(rel_offset, GGUF_ALIGNMENT)
        packed_infos.append((t_name, dims, ggml_type, rel_offset, payload))
        rel_offset += len(payload)

    header_and_kv = bytearray(_HEADER.pack(GGUF_MAGIC, GGUF_VERSION, len(packed_infos), len(kv_entries)))
    for entry in kv_entries:
        header_and_kv.extend(entry)

    tensor_table = bytearray()
    for t_name, dims, ggml_type, off, _payload in packed_infos:
        tensor_table.extend(_encode_str(t_name))
        tensor_table.extend(_U32.pack(len(dims)))
        for d in dims:
            tensor_table.extend(_U64.pack(int(d)))
        tensor_table.extend(_U32.pack(ggml_type))
        tensor_table.extend(_U64.pack(off))

    meta_len = len(header_and_kv) + len(tensor_table)
    data_start = _align_up(meta_len, GGUF_ALIGNMENT)
    pad_bytes = b"\x00" * (data_start - meta_len)

    out_path = Path(out_gguf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    hasher = hashlib.sha256()
    written_bytes = 0

    def _write(handle, chunk: bytes) -> None:
        nonlocal written_bytes
        if not chunk:
            return
        handle.write(chunk)
        hasher.update(chunk)
        written_bytes += len(chunk)

    try:
        with tmp_path.open("wb") as handle:
            _write(handle, bytes(header_and_kv))
            _write(handle, bytes(tensor_table))
            _write(handle, pad_bytes)
            for _t_name, _dims, _ggml_type, off, payload in packed_infos:
                expected_pos = data_start + off
                if written_bytes < expected_pos:
                    _write(handle, b"\x00" * (expected_pos - written_bytes))
                _write(handle, payload)
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "path": str(out_path),
        "bytes": written_bytes,
        "sha256": hasher.hexdigest(),
        "version": GGUF_VERSION,
        "alignment": GGUF_ALIGNMENT,
        "architecture": arch,
        "model_name": model_name,
        "tensor_count": len(packed_infos),
        "quant": body_quant.value,
        "embedding_quant": emb_quant.value,
        "lm_head_quant": head_quant.value,
    }
