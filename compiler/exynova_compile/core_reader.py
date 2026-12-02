"""Reader for the v3 object stream, used for verification and the numpy reference.

This mirrors ``LlmEngine::load_exyllm_file`` field by field.  It exists so the
compiler can verify its own output without trusting the C++ runtime, and so
parity tests can compare two independent implementations.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from .quant import FLAG_PER_MATRIX_QUANT, QuantKind, decode_matrix

_QUANT_BY_ID = {0: QuantKind.F32, 1: QuantKind.Q8_0, 2: QuantKind.Q4_0, 3: QuantKind.F16}


class CoreFormatError(ValueError):
    pass


@dataclass
class CoreConfig:
    version: int
    vocab_size: int
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    max_seq_len: int
    rms_eps: float
    rope_theta: float
    quant: QuantKind
    rope_mode: int
    bos_id: int
    eos_id: int
    flags: int
    alt_eos_id: int
    has_qkv_bias: bool = False
    fp16_embedding: bool = False
    q8_head: bool = False
    per_matrix_quant: bool = False

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim


@dataclass
class CoreLayer:
    attn_norm: np.ndarray
    wq: np.ndarray
    wk: np.ndarray
    wv: np.ndarray
    wo: np.ndarray
    ffn_norm: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    w3: np.ndarray
    bq: np.ndarray | None = None
    bk: np.ndarray | None = None
    bv: np.ndarray | None = None
    matrix_quants: dict[str, QuantKind] = field(default_factory=dict)


@dataclass
class CoreModel:
    config: CoreConfig
    embedding: np.ndarray
    layers: list[CoreLayer] = field(default_factory=list)
    final_norm: np.ndarray | None = None
    lm_head: np.ndarray | None = None
    lm_head_quant: QuantKind | None = None
    consumed: int = 0


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise CoreFormatError(f"unexpected EOF at {self.pos} (+{n} of {len(self.data)})")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]

    def f32_vec(self, n: int) -> np.ndarray:
        return np.frombuffer(self.take(n * 4), dtype="<f4").astype(np.float32).copy()


def _matrix(reader: _Reader, rows: int, cols: int, quant: QuantKind) -> np.ndarray:
    from .quant import padded_cols

    if quant is QuantKind.F32:
        return reader.f32_vec(rows * cols).reshape(rows, cols)
    if quant is QuantKind.F16:
        pad = ((cols + 1) // 2) * 2
        raw = reader.take(rows * pad * 2)
        return np.frombuffer(raw, dtype="<f2").reshape(rows, pad)[:, :cols].astype(np.float32)
    pad = padded_cols(cols)
    if quant is QuantKind.Q8_0:
        packed = reader.take(rows * pad)
        scales = reader.take(rows * (pad // 32) * 4)
        from .quant import dequantize_q8_0

        return dequantize_q8_0(packed, scales, rows, cols)
    if quant is QuantKind.Q4_0:
        packed = reader.take(rows * (pad // 32) * 16)
        scales = reader.take(rows * (pad // 32) * 4)
        from .quant import dequantize_q4_0

        return dequantize_q4_0(packed, scales, rows, cols)
    raise CoreFormatError(f"unsupported quantization {quant}")


def _read_config(r: "_Reader") -> CoreConfig:
    if r.take(4) != b"ELLM":
        raise CoreFormatError("bad CORE magic (expected ELLM)")
    version = r.u32()
    if version not in (1, 2, 3):
        raise CoreFormatError(f"unsupported core version {version}")
    vocab = r.u32()
    dim = r.u32()
    hidden = r.u32()
    layers = r.u32()
    heads = r.u32()
    kv_heads = r.u32()
    max_seq = r.u32()
    eps = r.f32()
    theta = r.f32()
    quant_id = r.u32()
    if quant_id not in _QUANT_BY_ID:
        raise CoreFormatError(f"unknown quant id {quant_id}")
    rope_mode = 0
    bos = 1
    eos = 2
    flags = 0
    alt_eos = 0
    if version >= 2:
        rope_mode = r.u32()
        bos = r.u32()
        eos = r.u32()
    if version >= 3:
        flags = r.u32()
        alt_eos = r.u32()
    cfg = CoreConfig(
        version=version,
        vocab_size=vocab,
        dim=dim,
        hidden_dim=hidden,
        n_layers=layers,
        n_heads=heads,
        n_kv_heads=kv_heads,
        max_seq_len=max_seq,
        rms_eps=eps,
        rope_theta=theta,
        quant=_QUANT_BY_ID[quant_id],
        rope_mode=rope_mode,
        bos_id=bos,
        eos_id=eos,
        flags=flags,
        alt_eos_id=alt_eos,
        has_qkv_bias=bool(flags & 1),
        fp16_embedding=bool(flags & 2),
        q8_head=bool(flags & 4),
        per_matrix_quant=bool(flags & FLAG_PER_MATRIX_QUANT),
    )
    if cfg.dim % cfg.n_heads or cfg.n_heads % cfg.n_kv_heads:
        raise CoreFormatError("invalid head configuration in core header")
    return cfg


def read_core_config(data: bytes) -> CoreConfig:
    """Parse only the object-stream header (cheap container verification)."""
    return _read_config(_Reader(data))


def _read_stream_matrix(r: _Reader, rows: int, cols: int, default_quant: QuantKind, per_matrix: bool) -> tuple[np.ndarray, QuantKind]:
    if per_matrix:
        qid = r.u32()
        if qid not in _QUANT_BY_ID:
            raise CoreFormatError(f"unknown per-matrix quant id {qid}")
        q = _QUANT_BY_ID[qid]
    else:
        q = default_quant
    return _matrix(r, rows, cols, q), q


def read_core(data: bytes) -> CoreModel:
    r = _Reader(data)
    cfg = _read_config(r)
    vocab = cfg.vocab_size
    dim = cfg.dim
    hidden = cfg.hidden_dim
    layers = cfg.n_layers
    pmq = cfg.per_matrix_quant

    if cfg.fp16_embedding:
        raw = r.take(vocab * dim * 2)
        emb = np.frombuffer(raw, dtype="<f2").reshape(vocab, dim).astype(np.float32)
    else:
        emb = r.f32_vec(vocab * dim).reshape(vocab, dim)

    out_layers: list[CoreLayer] = []
    for _ in range(layers):
        mquants: dict[str, QuantKind] = {}
        attn_norm = r.f32_vec(dim)
        wq, mquants["wq"] = _read_stream_matrix(r, dim, dim, cfg.quant, pmq)
        wk, mquants["wk"] = _read_stream_matrix(r, cfg.kv_dim, dim, cfg.quant, pmq)
        wv, mquants["wv"] = _read_stream_matrix(r, cfg.kv_dim, dim, cfg.quant, pmq)
        bq = bk = bv = None
        if cfg.has_qkv_bias:
            bq = r.f32_vec(dim)
            bk = r.f32_vec(cfg.kv_dim)
            bv = r.f32_vec(cfg.kv_dim)
        wo, mquants["wo"] = _read_stream_matrix(r, dim, dim, cfg.quant, pmq)
        ffn_norm = r.f32_vec(dim)
        w1, mquants["w1"] = _read_stream_matrix(r, hidden, dim, cfg.quant, pmq)
        w2, mquants["w2"] = _read_stream_matrix(r, dim, hidden, cfg.quant, pmq)
        w3, mquants["w3"] = _read_stream_matrix(r, hidden, dim, cfg.quant, pmq)
        out_layers.append(
            CoreLayer(attn_norm, wq, wk, wv, wo, ffn_norm, w1, w2, w3, bq, bk, bv, matrix_quants=mquants)
        )

    final_norm = r.f32_vec(dim)
    default_head_quant = QuantKind.Q8_0 if cfg.q8_head else cfg.quant
    head, head_quant = _read_stream_matrix(r, vocab, dim, default_head_quant, pmq)
    return CoreModel(cfg, emb, out_layers, final_norm, head, lm_head_quant=head_quant, consumed=r.pos)
