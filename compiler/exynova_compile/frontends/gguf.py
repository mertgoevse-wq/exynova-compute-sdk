"""GGUF v2/v3 frontend for the ExyNova compiler.

Reads tensor metadata with ``inference.gguf.gguf_parser`` and dequantizes the
subset of ggml types the compiler can represent exactly.  Q4_K and Q6_K (the
building blocks of Q4_K_M) are implemented byte-for-byte against the ggml
reference layout; every other K-quant is rejected with a precise message
instead of being approximated, because a wrong dequantization would silently
corrupt the model.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from inference.gguf.gguf_parser import GgufMetadata, GgufParseError, parse_gguf_file

from ..frontends.hf import FrontendError, HfModel, RemappedSource
from ..spec import (
    EMBED,
    OUTPUT,
    OUTPUT_NORM,
    ModelSpec,
    TensorSource,
    layer_names,
    qwen35_layer_names,
)
from ..tokenizer import Vocabulary, from_gguf_metadata

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q5_0 = 6
GGML_Q8_0 = 8
GGML_Q2_K = 10
GGML_Q3_K = 11
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_Q8_K = 15
GGML_BF16 = 30

_TYPE_NAMES = {
    GGML_F32: "F32",
    GGML_F16: "F16",
    GGML_Q4_0: "Q4_0",
    GGML_Q5_0: "Q5_0",
    GGML_Q8_0: "Q8_0",
    GGML_Q2_K: "Q2_K",
    GGML_Q3_K: "Q3_K",
    GGML_Q4_K: "Q4_K",
    GGML_Q5_K: "Q5_K",
    GGML_Q6_K: "Q6_K",
    GGML_Q8_K: "Q8_K",
    GGML_BF16: "BF16",
}

_TYPE_BLOCK = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_BF16: (1, 2),
    GGML_Q4_0: (32, 18),
    GGML_Q5_0: (32, 22),
    GGML_Q8_0: (32, 34),
    GGML_Q4_K: (256, 144),
    GGML_Q6_K: (256, 210),
}


def _q4_k_scale_min(scales: np.ndarray, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the 6-bit scale/min pair ``index`` from the 12 scale bytes."""
    if index < 4:
        return scales[:, index] & 63, scales[:, index + 4] & 63
    return (
        (scales[:, index + 4] & 0x0F) | ((scales[:, index - 4] >> 6) << 4),
        (scales[:, index + 4] >> 4) | ((scales[:, index] >> 6) << 4),
    )


def _dequant_q4_k(raw: bytes, nblocks: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 144)
    d = _f16_to_f32(arr[:, 0:2].copy().view("<u2").reshape(nblocks))
    dmin = _f16_to_f32(arr[:, 2:4].copy().view("<u2").reshape(nblocks))
    scales = arr[:, 4:16]
    qs = arr[:, 16:144]
    out = np.empty((nblocks, 256), dtype=np.float32)
    for span in range(4):
        sc0, m0 = _q4_k_scale_min(scales, 2 * span)
        sc1, m1 = _q4_k_scale_min(scales, 2 * span + 1)
        q = qs[:, span * 32:(span + 1) * 32]
        out[:, span * 64:span * 64 + 32] = (
            d[:, None] * sc0[:, None] * (q & 0x0F) - dmin[:, None] * m0[:, None]
        )
        out[:, span * 64 + 32:span * 64 + 64] = (
            d[:, None] * sc1[:, None] * (q >> 4) - dmin[:, None] * m1[:, None]
        )
    return out.reshape(-1)


def _dequant_q6_k(raw: bytes, nblocks: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 210)
    ql = arr[:, 0:128]
    qh = arr[:, 128:192]
    scales = arr[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = _f16_to_f32(arr[:, 208:210].copy().view("<u2").reshape(nblocks))
    out = np.empty((nblocks, 256), dtype=np.float32)
    for half in range(2):
        off = half * 64
        qh_off = half * 32
        sc_off = half * 8
        for lane in range(32):
            is_ = lane // 16
            q1 = (ql[:, off + lane] & 0x0F) | (((qh[:, qh_off + lane] >> 0) & 3) << 4)
            q2 = (ql[:, off + 32 + lane] & 0x0F) | (((qh[:, qh_off + lane] >> 2) & 3) << 4)
            q3 = (ql[:, off + lane] >> 4) | (((qh[:, qh_off + lane] >> 4) & 3) << 4)
            q4 = (ql[:, off + 32 + lane] >> 4) | (((qh[:, qh_off + lane] >> 6) & 3) << 4)
            base = half * 128 + lane
            out[:, base] = d * scales[:, sc_off + is_] * (q1.astype(np.int8) - 32)
            out[:, base + 32] = d * scales[:, sc_off + is_ + 2] * (q2.astype(np.int8) - 32)
            out[:, base + 64] = d * scales[:, sc_off + is_ + 4] * (q3.astype(np.int8) - 32)
            out[:, base + 96] = d * scales[:, sc_off + is_ + 6] * (q4.astype(np.int8) - 32)
    return out.reshape(-1)


def _f16_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bits, dtype="<u2").view("<f2").astype(np.float32)


def dequant_ggml(raw: bytes, ggml_type: int, count: int) -> np.ndarray:
    block, block_bytes = _TYPE_BLOCK.get(ggml_type, (0, 0))
    if block == 0:
        name = _TYPE_NAMES.get(ggml_type, f"type_{ggml_type}")
        raise FrontendError(
            f"GGUF tensor uses {name}, which this compiler does not dequantize yet. "
            "Supported: F32/F16/BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K (Q4_K_M). "
            "Re-export with one of those types instead."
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
    if ggml_type == GGML_Q5_0:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, block_bytes)
        d = _f16_to_f32(arr[:, 0:2].copy().view("<u2").reshape(nblocks))
        qh = (
            arr[:, 2].astype(np.uint32)
            | (arr[:, 3].astype(np.uint32) << 8)
            | (arr[:, 4].astype(np.uint32) << 16)
            | (arr[:, 5].astype(np.uint32) << 24)
        )
        qs = arr[:, 6:22]
        vals = np.empty((nblocks, 32), dtype=np.float32)
        for j in range(16):
            lo = (qs[:, j] & 0x0F) | (((qh >> j) & 1) << 4)
            hi = (qs[:, j] >> 4) | (((qh >> (j + 16)) & 1) << 4)
            vals[:, j] = lo.astype(np.int32) - 16
            vals[:, j + 16] = hi.astype(np.int32) - 16
        return (vals * d[:, None]).reshape(-1)
    if ggml_type == GGML_Q4_K:
        return _dequant_q4_k(raw, nblocks)
    if ggml_type == GGML_Q6_K:
        return _dequant_q6_k(raw, nblocks)
    raise FrontendError(f"unhandled ggml type {ggml_type}")


_SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


@dataclass
class _GgufTensor:
    name: str
    dims: tuple[int, ...]  # GGUF order: ne[0] is the innermost/fastest dim
    ggml_type: int
    offset: int
    data_offset: int
    path: Path


class GgufSource(TensorSource):
    def __init__(
        self,
        path: Path,
        meta: GgufMetadata,
        shards: list[tuple[Path, GgufMetadata]] | None = None,
    ):
        self.path = path
        self.meta = meta
        self._shards = shards or [(path, meta)]
        self._tensors: dict[str, _GgufTensor] = {}
        for shard_path, shard_meta in self._shards:
            if shard_meta.data_offset is None:
                raise FrontendError(f"GGUF data offset could not be determined in {shard_path}")
            for t in shard_meta.tensors:
                if t.name in self._tensors:
                    raise FrontendError(f"duplicate tensor {t.name!r} in GGUF shards")
                self._tensors[t.name] = _GgufTensor(
                    t.name,
                    tuple(int(x) for x in t.dimensions),
                    int(t.ggml_type),
                    int(t.offset),
                    int(shard_meta.data_offset),
                    shard_path,
                )

    def names(self) -> set[str]:
        return set(self._tensors)

    def shape(self, name: str) -> tuple[int, ...]:
        # Expose HF orientation: reverse GGUF dims (ne[0] = columns becomes last).
        return tuple(reversed(self._tensors[name].dims))

    def dtype(self, name: str) -> str:
        return _TYPE_NAMES.get(self._tensors[name].ggml_type, f"type_{self._tensors[name].ggml_type}")

    def load_rows(self, name: str, rows: list[int]) -> np.ndarray:
        """Dequantize only selected output rows (cheap tied-weight probe)."""
        t = self._tensors[name]
        block, block_bytes = _TYPE_BLOCK.get(t.ggml_type, (0, 0))
        if block == 0:
            dequant_ggml(b"", t.ggml_type, 0)  # raises with a precise message
        row_width = int(t.dims[0])
        if row_width % block:
            raise FrontendError(f"{name}: row width {row_width} is not a multiple of {block}")
        blocks_per_row = row_width // block
        row_bytes = blocks_per_row * block_bytes
        row_count = int(np.prod(t.dims[1:])) if len(t.dims) > 1 else 1
        out: list[np.ndarray] = []
        with t.path.open("rb") as f:
            for row in rows:
                if row < 0 or row >= row_count:
                    raise FrontendError(f"{name}: row {row} out of range 0..{row_count - 1}")
                f.seek(t.data_offset + t.offset + row * row_bytes)
                raw = f.read(row_bytes)
                out.append(dequant_ggml(raw, t.ggml_type, blocks_per_row * block))
        return np.stack(out)

    def load(self, name: str) -> np.ndarray:
        t = self._tensors[name]
        count = int(np.prod(t.dims)) if t.dims else 1
        block, block_bytes = _TYPE_BLOCK.get(t.ggml_type, (0, 0))
        if block == 0:
            dequant_ggml(b"", t.ggml_type, count)  # raises with a precise message
        nbytes = (count // block) * block_bytes
        with t.path.open("rb") as f:
            f.seek(t.data_offset + t.offset)
            raw = f.read(nbytes)
        flat = dequant_ggml(raw, t.ggml_type, count)
        # ggml stores ne0 (the input dimension) fastest, so the flat bytes are
        # already row-major [out, in] for a linear layer.  Reshaping with the
        # reversed dims gives the HF orientation directly; an extra transpose
        # would permute every matrix (the Qwen2.5 regression).
        arr = flat.reshape(tuple(reversed(t.dims)))
        return np.ascontiguousarray(arr, dtype=np.float32)


_GGUF_TO_CANONICAL = {
    "token_embd.weight": EMBED,
    "output_norm.weight": OUTPUT_NORM,
    "output.weight": OUTPUT,
}

_ARCH_KEYS = ("llama", "qwen2", "mistral", "smollm2", "qwen35")


def _arch_value(kv: dict[str, object], arch: str, suffix: str, default=None):
    key = f"{arch}.{suffix}"
    if key in kv:
        return kv[key]
    return default


def _gguf_output_is_tied(source: GgufSource, embed_name: str, output_name: str) -> bool:
    """Return True when sampled output rows equal embedding rows.

    Quantization differs between the embedding and the output head, so exact
    bytes are not comparable; a tight absolute tolerance on whole rows is
    enough to distinguish a duplicated tied matrix from independently trained
    weights.  This only affects the reported parameter count and the
    ``tie_embeddings`` metadata, never tensor loading.
    """
    if source.shape(embed_name) != source.shape(output_name):
        return False
    rows_total = int(source.shape(embed_name)[0])
    if rows_total < 4:
        return False
    rows = sorted({0, 1, rows_total // 2, rows_total - 2, rows_total - 1})
    try:
        embed = source.load_rows(embed_name, rows)
        output = source.load_rows(output_name, rows)
    except (FrontendError, OSError):
        return False
    if embed.shape != output.shape:
        return False
    return bool(
        np.max(np.abs(embed - output)) < 0.01
        and np.corrcoef(embed.ravel(), output.ravel())[0, 1] > 0.99
    )


def _shard_paths(path: Path) -> list[Path]:
    """Resolve llama.cpp-style ``model-00001-of-00002.gguf`` shards.

    A directory containing exactly one numbered shard family is also accepted;
    passing a non-first shard works, but every sibling must be present.
    """
    if path.is_dir():
        candidates = sorted(path.glob("*-of-*.gguf"))
        families = {_SHARD_RE.match(p.name).group("base") for p in candidates if _SHARD_RE.match(p.name)}
        if len(families) != 1:
            raise FrontendError(
                f"{path}: expected one numbered GGUF shard family, found {len(families)}"
            )
        paths = candidates
    else:
        match = _SHARD_RE.match(path.name)
        if not match:
            return [path]
        base, count = match.group("base"), int(match.group("count"))
        paths = [path.parent / f"{base}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FrontendError(
            "GGUF split is incomplete; missing shard(s): " + ", ".join(missing[:8])
        )
    return paths


def resolve_gguf_shards(path: Path) -> list[Path]:
    """Public helper returning ordered shard paths for a single or split GGUF."""
    return _shard_paths(path)


def _parse_gguf_input(path: Path) -> tuple[GgufMetadata, list[tuple[Path, GgufMetadata]]]:
    paths = _shard_paths(path)
    metas: list[tuple[Path, GgufMetadata]] = []
    try:
        for shard in paths:
            metas.append((shard, parse_gguf_file(shard)))
    except (GgufParseError, OSError) as exc:
        raise FrontendError(f"cannot parse GGUF {path}: {exc}") from exc
    if len(metas) == 1:
        return metas[0][1], metas
    first = metas[0][1]
    split_counts = {int(meta.kv["split.count"]) for _, meta in metas if "split.count" in meta.kv}
    if len(split_counts) > 1:
        raise FrontendError(f"GGUF shards disagree on split.count: {sorted(split_counts)}")
    for index, (shard, meta) in enumerate(metas):
        # Only the first shard carries general.architecture and most KV metadata;
        # an absent architecture in a later shard is valid, a conflicting one is not.
        if meta.architecture is not None and first.architecture is not None and meta.architecture != first.architecture:
            raise FrontendError(f"GGUF shard {shard.name} has architecture {meta.architecture!r}, expected {first.architecture!r}")
        if meta.version != first.version:
            raise FrontendError(f"GGUF shard {shard.name} has version {meta.version}, expected {first.version}")
        if "split.no" in meta.kv and int(meta.kv["split.no"]) != index:
            raise FrontendError(
                f"GGUF shard {shard.name} has split.no={meta.kv['split.no']}, expected {index}"
            )
    total_tensors = sum(meta.tensor_count for _, meta in metas)
    declared = first.kv.get("split.tensors.count")
    if declared is not None and int(declared) != total_tensors:
        raise FrontendError(
            f"GGUF split declares {declared} tensors, found {total_tensors} across {len(metas)} shards"
        )
    combined = replace(
        first,
        tensor_count=total_tensors,
        tensors=tuple(t for _, meta in metas for t in meta.tensors),
        data_offset=first.data_offset,
    )
    return combined, metas


def inspect_gguf(path: str | Path) -> dict[str, object]:
    meta, shards = _parse_gguf_input(Path(path))
    return {
        "format": "gguf",
        "path": str(path),
        "version": meta.version,
        "architecture": meta.architecture,
        "tensors": meta.tensor_count,
        "shards": len(shards),
        "context_length": meta.context_length,
        "block_count": meta.block_count,
        "embedding_length": meta.embedding_length,
    }


def load_gguf(path: str | Path, *, max_seq_len: int | None = None, name: str | None = None) -> HfModel:
    path = Path(path)
    meta, shards = _parse_gguf_input(path)
    arch = str(meta.architecture or "")
    is_qwen35 = arch in ("qwen35", "qwen3_5")
    if arch not in _ARCH_KEYS and not is_qwen35:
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
    if not is_qwen35 and head_dim * n_heads != dim:
        raise FrontendError(
            f"GGUF head_dim {head_dim} * heads {n_heads} != embedding {dim}; unsupported"
        )
    max_pos = int(meta.context_length or _arch_value(kv, arch, "context_length", 2048))
    max_seq = int(max_seq_len or min(max_pos, 2048))
    eps = float(_arch_value(kv, arch, "attention.layer_norm_rms_epsilon", 1e-5))
    rope_theta = float(_arch_value(kv, arch, "rope.freq_base", 10000.0))
    if _arch_value(kv, arch, "rope.scaling.type", "none") not in ("none", None):
        raise FrontendError("GGUF RoPE scaling is not implemented by the runtime")

    source = GgufSource(path, meta, shards)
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
        lm = qwen35_layer_names(idx) if is_qwen35 else layer_names(idx)
        mapping = {
            "attn_norm.weight": "attn_norm",
            "attn_q.weight": "wq",
            "attn_k.weight": "wk",
            "attn_v.weight": "wv",
            "attn_q.bias": "bq",
            "attn_k.bias": "bk",
            "attn_v.bias": "bv",
            "attn_output.weight": "wo",
            "attn_q_norm.weight": "q_norm",
            "attn_k_norm.weight": "k_norm",
            "attn_q.norm.weight": "q_norm",
            "attn_k.norm.weight": "k_norm",
            "attn_qkv.weight": "in_proj_qkv",
            "attn_gate.weight": "in_proj_z",
            "ssm_beta.weight": "in_proj_b",
            "ssm_alpha.weight": "in_proj_a",
            "ssm_conv1d.weight": "conv1d",
            "ssm_dt.bias": "dt_bias",
            "ssm_a": "a_log",
            "ssm_norm.weight": "delta_norm",
            "ssm_out.weight": "out_proj",
            "linear_attn.in_proj_qkv.weight": "in_proj_qkv",
            "linear_attn.in_proj_z.weight": "in_proj_z",
            "linear_attn.in_proj_b.weight": "in_proj_b",
            "linear_attn.in_proj_a.weight": "in_proj_a",
            "linear_attn.conv1d.weight": "conv1d",
            "linear_attn.dt_bias": "dt_bias",
            "linear_attn.A_log": "a_log",
            "linear_attn.norm.weight": "delta_norm",
            "linear_attn.out_proj.weight": "out_proj",
            "ffn_norm.weight": "ffn_norm",
            "ffn_gate.weight": "w1",
            "ffn_down.weight": "w2",
            "ffn_up.weight": "w3",
        }
        key = mapping.get(rest)
        if key:
            remap[lm[key]] = src

    aliases: dict[str, str] = {}
    tied = OUTPUT not in remap
    if OUTPUT not in remap:
        aliases[OUTPUT] = EMBED
    elif isinstance(source, GgufSource):
        # GGUF often stores a separate output.weight even when the HF config
        # ties it to the embedding.  Probe a few whole rows so the parameter
        # count reflects unique weights, without aliasing the quantized head.
        tied = _gguf_output_is_tied(source, embed_name, remap[OUTPUT])
    has_qkv_bias = layer_names(0)["bq"] in remap

    bos_raw = kv.get("tokenizer.ggml.bos_token_id")
    eos_raw = kv.get("tokenizer.ggml.eos_token_id")
    # Token id 0 is valid; only a missing key falls back to the defaults.
    bos = int(bos_raw) if bos_raw is not None else 1
    eos = int(eos_raw) if eos_raw is not None else 2
    vocab = from_gguf_metadata(kv, vocab_size, bos, eos)

    notes = [f"GGUF {meta.version}, {meta.tensor_count} tensors, arch {arch}"]
    if len(shards) > 1:
        notes.append(f"GGUF split: {len(shards)} shards merged")
    if "token_embd.weight" in names and source.dtype(embed_name).startswith("Q"):
        notes.append(f"embedding source dtype {source.dtype(embed_name)}")

    layer_types: tuple[str, ...] = ()
    linear_conv_kernel_dim = 4
    linear_num_key_heads = 0
    linear_num_value_heads = 0
    linear_key_head_dim = 0
    linear_value_head_dim = 0
    attn_output_gate = False
    partial_rotary_factor = 1.0
    qk_norm = False

    if is_qwen35:
        raw_lt = _arch_value(kv, arch, "layer_types", None)
        if isinstance(raw_lt, list) and len(raw_lt) == n_layers:
            layer_types = tuple(str(x) for x in raw_lt)
        else:
            interval = int(_arch_value(kv, arch, "full_attention_interval", 4))
            lt_list: list[str] = []
            for li in range(n_layers):
                ln_i = qwen35_layer_names(li)
                if ln_i["conv1d"] in remap or ln_i["in_proj_qkv"] in remap:
                    lt_list.append("linear_attention")
                elif ln_i["wq"] in remap:
                    lt_list.append("full_attention")
                else:
                    lt_list.append("full_attention" if (li + 1) % interval == 0 else "linear_attention")
            layer_types = tuple(lt_list)

        linear_conv_kernel_dim = int(_arch_value(kv, arch, "ssm.conv_kernel", 4))
        linear_key_head_dim = int(_arch_value(kv, arch, "ssm.state_size", head_dim))
        linear_num_key_heads = int(_arch_value(kv, arch, "ssm.group_count", n_kv_heads))
        linear_num_value_heads = int(_arch_value(kv, arch, "ssm.time_step_rank", n_heads))
        ssm_inner = int(_arch_value(kv, arch, "ssm.inner_size", linear_num_value_heads * head_dim))
        linear_value_head_dim = int(
            _arch_value(kv, arch, "ssm.value_head_dim", ssm_inner // max(1, linear_num_value_heads))
        )
        rope_dim = _arch_value(kv, arch, "rope.dimension_count", None)
        if _arch_value(kv, arch, "rope.partial_rotary_factor", None) is not None:
            partial_rotary_factor = float(_arch_value(kv, arch, "rope.partial_rotary_factor"))
        elif rope_dim is not None and head_dim > 0:
            partial_rotary_factor = float(rope_dim) / float(head_dim)
        attn_output_gate = bool(_arch_value(kv, arch, "attention.output_gate", True))
        qk_norm = bool(_arch_value(kv, arch, "attention.qk_norm", True))

    spec = ModelSpec(
        name=name or str(kv.get("general.name") or path.stem),
        architecture="qwen3_5" if is_qwen35 else arch,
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
        tie_embeddings=tied,
        has_qkv_bias=has_qkv_bias,
        source_format="gguf",
        attn_head_dim=head_dim if is_qwen35 else 0,
        layer_types=layer_types,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        attn_output_gate=attn_output_gate,
        partial_rotary_factor=partial_rotary_factor,
        qk_norm=qk_norm,
    )
    return HfModel(spec=spec, source=RemappedSource(source, remap, aliases), vocabulary=vocab, notes=notes)
