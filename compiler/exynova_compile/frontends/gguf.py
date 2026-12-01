"""GGUF v2/v3 frontend for the ExyNova compiler.

Reads tensor metadata with ``inference.gguf.gguf_parser`` and dequantizes the
subset of ggml types the compiler can represent exactly.  K-quants (Q4_K, Q6_K,
...) are intentionally rejected with a precise message instead of being
approximated, because a wrong dequantization would silently corrupt the model.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inference.gguf.gguf_parser import GgufMetadata, GgufParseError, parse_gguf_file

from ..frontends.hf import FrontendError, HfModel, RemappedSource
from ..spec import EMBED, OUTPUT, OUTPUT_NORM, ModelSpec, TensorSource, layer_names
from ..tokenizer import Vocabulary, from_gguf_metadata

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_BF16 = 30

_TYPE_NAMES = {
    GGML_F32: "F32",
    GGML_F16: "F16",
    GGML_Q4_0: "Q4_0",
    GGML_Q8_0: "Q8_0",
    GGML_BF16: "BF16",
}

_TYPE_BLOCK = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_BF16: (1, 2),
    GGML_Q4_0: (32, 18),
    GGML_Q8_0: (32, 34),
}


def _f16_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bits, dtype="<u2").view("<f2").astype(np.float32)


def dequant_ggml(raw: bytes, ggml_type: int, count: int) -> np.ndarray:
    block, block_bytes = _TYPE_BLOCK.get(ggml_type, (0, 0))
    if block == 0:
        name = _TYPE_NAMES.get(ggml_type, f"type_{ggml_type}")
        raise FrontendError(
            f"GGUF tensor uses {name}, which this compiler does not dequantize yet. "
            "Export the model as F16/BF16/F32 (or Q8_0/Q4_0) instead."
        )
    if count % block != 0:
        raise FrontendError(f"tensor element count {count} is not a multiple of block {block}")
    nblocks = count // block
    if len(raw) != nblocks * block_bytes:
        raise FrontendError(f"malformed GGUF tensor: {len(raw)} bytes for {count} values")
    if ggml_type == GGML_F32:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if ggml_type == GGML_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if ggml_type == GGML_BF16:
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).copy()
    if ggml_type == GGML_Q8_0:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, block_bytes)
        d = _f16_to_f32(arr[:, 0:2].copy().view("<u2").reshape(nblocks))
        q = arr[:, 2:].copy().view(np.int8).astype(np.float32)
        return (q * d[:, None]).reshape(-1)
    if ggml_type == GGML_Q4_0:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, block_bytes)
        d = _f16_to_f32(arr[:, 0:2].copy().view("<u2").reshape(nblocks)).astype(np.float32)
        qs = arr[:, 2:]
        lo = (qs & 0x0F).astype(np.int32) - 8
        hi = ((qs >> 4) & 0x0F).astype(np.int32) - 8
        vals = np.empty((nblocks, 32), dtype=np.float32)
        vals[:, :16] = lo
        vals[:, 16:] = hi
        return (vals * d[:, None]).reshape(-1)
    raise FrontendError(f"unhandled ggml type {ggml_type}")


@dataclass
class _GgufTensor:
    name: str
    dims: tuple[int, ...]  # GGUF order: ne[0] is the innermost/fastest dim
    ggml_type: int
    offset: int


class GgufSource(TensorSource):
    def __init__(self, path: Path, meta: GgufMetadata):
        self.path = path
        self.meta = meta
        if meta.data_offset is None:
            raise FrontendError("GGUF data offset could not be determined")
        self._tensors: dict[str, _GgufTensor] = {
            t.name: _GgufTensor(t.name, tuple(int(x) for x in t.dimensions), int(t.ggml_type), int(t.offset))
            for t in meta.tensors
        }

    def names(self) -> set[str]:
        return set(self._tensors)

    def shape(self, name: str) -> tuple[int, ...]:
        # Expose HF orientation: reverse GGUF dims (ne[0] = columns becomes last).
        return tuple(reversed(self._tensors[name].dims))

    def dtype(self, name: str) -> str:
        return _TYPE_NAMES.get(self._tensors[name].ggml_type, f"type_{self._tensors[name].ggml_type}")

    def load(self, name: str) -> np.ndarray:
        t = self._tensors[name]
        count = int(np.prod(t.dims)) if t.dims else 1
        block, block_bytes = _TYPE_BLOCK.get(t.ggml_type, (0, 0))
        if block == 0:
            dequant_ggml(b"", t.ggml_type, count)  # raises with a precise message
        nbytes = (count // block) * block_bytes
        with self.path.open("rb") as f:
            f.seek(int(self.meta.data_offset) + t.offset)
            raw = f.read(nbytes)
        flat = dequant_ggml(raw, t.ggml_type, count)
        # GGUF is [in, out]; the runtime wants [out, in] for matrices.
        arr = flat.reshape(t.dims)
        if len(t.dims) == 2:
            arr = arr.T
        return np.ascontiguousarray(arr, dtype=np.float32)


_GGUF_TO_CANONICAL = {
    "token_embd.weight": EMBED,
    "output_norm.weight": OUTPUT_NORM,
    "output.weight": OUTPUT,
}

_ARCH_KEYS = ("llama", "qwen2", "mistral", "smollm2")


def _arch_value(kv: dict[str, object], arch: str, suffix: str, default=None):
    key = f"{arch}.{suffix}"
    if key in kv:
        return kv[key]
    return default


def inspect_gguf(path: str | Path) -> dict[str, object]:
    meta = parse_gguf_file(path)
    return {
        "format": "gguf",
        "path": str(path),
        "version": meta.version,
        "architecture": meta.architecture,
        "tensors": meta.tensor_count,
        "context_length": meta.context_length,
        "block_count": meta.block_count,
        "embedding_length": meta.embedding_length,
    }


def load_gguf(path: str | Path, *, max_seq_len: int | None = None, name: str | None = None) -> HfModel:
    path = Path(path)
    try:
        meta = parse_gguf_file(path)
    except (GgufParseError, OSError) as exc:
        raise FrontendError(f"cannot parse GGUF {path}: {exc}") from exc
    arch = str(meta.architecture or "")
    if arch not in _ARCH_KEYS:
        raise FrontendError(
            f"unsupported GGUF architecture {arch!r}; supported: {', '.join(_ARCH_KEYS)}"
        )
    kv = meta.kv
    try:
        dim = int(_arch_value(kv, arch, "embedding_length"))
        n_layers = int(_arch_value(kv, arch, "block_count"))
        n_heads = int(_arch_value(kv, arch, "attention.head_count"))
        n_kv_heads = int(_arch_value(kv, arch, "attention.head_count_kv", n_heads))
        hidden_dim = int(_arch_value(kv, arch, "feed_forward_length"))
    except (TypeError, ValueError) as exc:
        raise FrontendError(f"GGUF metadata is missing required fields: {exc}") from exc
    head_dim = int(_arch_value(kv, arch, "attention.key_length", dim // n_heads))
    if head_dim * n_heads != dim:
        raise FrontendError(
            f"GGUF head_dim {head_dim} * heads {n_heads} != embedding {dim}; unsupported"
        )
    max_pos = int(meta.context_length or _arch_value(kv, arch, "context_length", 2048))
    max_seq = int(max_seq_len or min(max_pos, 2048))
    eps = float(_arch_value(kv, arch, "attention.layer_norm_rms_epsilon", 1e-5))
    rope_theta = float(_arch_value(kv, arch, "rope.freq_base", 10000.0))
    if _arch_value(kv, arch, "rope.scaling.type", "none") not in ("none", None):
        raise FrontendError("GGUF RoPE scaling is not implemented by the runtime")

    source = GgufSource(path, meta)
    names = source.names()
    embed_name = "token_embd.weight"
    if embed_name not in names:
        raise FrontendError("GGUF has no token_embd.weight")
    vocab_size = source.shape(embed_name)[0]
    remap: dict[str, str] = {}
    for src in names:
        if src in _GGUF_TO_CANONICAL:
            remap[_GGUF_TO_CANONICAL[src]] = src
            continue
        if not src.startswith("blk."):
            continue
        parts = src.split(".")
        try:
            idx = int(parts[1])
        except (IndexError, ValueError):
            continue
        rest = ".".join(parts[2:])
        lm = layer_names(idx)
        mapping = {
            "attn_norm.weight": "attn_norm",
            "attn_q.weight": "wq",
            "attn_k.weight": "wk",
            "attn_v.weight": "wv",
            "attn_q.bias": "bq",
            "attn_k.bias": "bk",
            "attn_v.bias": "bv",
            "attn_output.weight": "wo",
            "ffn_norm.weight": "ffn_norm",
            "ffn_gate.weight": "w1",
            "ffn_down.weight": "w2",
            "ffn_up.weight": "w3",
        }
        key = mapping.get(rest)
        if key:
            remap[lm[key]] = src

    aliases: dict[str, str] = {}
    if OUTPUT not in remap:
        aliases[OUTPUT] = EMBED
    has_qkv_bias = layer_names(0)["bq"] in remap

    bos_raw = kv.get("tokenizer.ggml.bos_token_id")
    eos_raw = kv.get("tokenizer.ggml.eos_token_id")
    # Token id 0 is valid; only a missing key falls back to the defaults.
    bos = int(bos_raw) if bos_raw is not None else 1
    eos = int(eos_raw) if eos_raw is not None else 2
    vocab = from_gguf_metadata(kv, vocab_size, bos, eos)

    notes = [f"GGUF {meta.version}, {meta.tensor_count} tensors, arch {arch}"]
    if "token_embd.weight" in names and source.dtype(embed_name).startswith("Q"):
        notes.append(f"embedding source dtype {source.dtype(embed_name)}")

    spec = ModelSpec(
        name=name or str(kv.get("general.name") or path.stem),
        architecture=arch,
        vocab_size=vocab_size,
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=max_seq,
        rms_eps=eps,
        rope_theta=rope_theta,
        rope_mode=1,
        bos_id=bos,
        eos_id=eos,
        alt_eos_id=0,
        tie_embeddings=OUTPUT in aliases,
        has_qkv_bias=has_qkv_bias,
        source_format="gguf",
    )
    return HfModel(spec=spec, source=RemappedSource(source, remap, aliases), vocabulary=vocab, notes=notes)
