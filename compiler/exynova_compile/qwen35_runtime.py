"""Clean-room NumPy runtime, Q35H .exyllm v4 serialization, and host benchmark for Qwen3.5 Hybrid.

Supports Qwen3.5 3:1 hybrid architectures combining:
* ``linear_attention`` (**Gated DeltaNet**): in_proj -> causal depthwise Conv1d + SiLU ->
  L2-norm(q, k) -> recurrent delta rule ``S_t = alpha_t * S_{t-1} + beta_t * outer(...)`` ->
  gated RMSNorm * SiLU(z) -> out_proj + SwiGLU MLP.
* ``full_attention`` (**Gated Attention**): per-head q_norm/k_norm -> partial RoPE ->
  GQA softmax -> sigmoid attn_output_gate -> o_proj + SwiGLU MLP.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .container import read_container
from .quant import QUANT_IDS, QuantKind, QuantPolicy, decode_matrix, encode_matrix
from .spec import EMBED, OUTPUT, OUTPUT_NORM, ModelSpec, TensorSource, qwen35_layer_names

Q35H_MAGIC = b"Q35H"
Q35H_VERSION = 1
_Q35H_HEADER = struct.Struct("<8I3f9I")
_TENSOR_HDR = struct.Struct("<3I")
_QUANT_BY_ID = {0: QuantKind.F32, 1: QuantKind.Q8_0, 2: QuantKind.Q4_0, 3: QuantKind.F16}


class Q35HFormatError(ValueError):
    pass


@dataclass
class Qwen35LayerWeights:
    layer_type: str  # "linear_attention" | "full_attention"
    attn_norm: np.ndarray
    ffn_norm: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    w3: np.ndarray
    # linear_attention (Gated DeltaNet)
    in_proj_qkv: np.ndarray | None = None
    in_proj_z: np.ndarray | None = None
    in_proj_b: np.ndarray | None = None
    in_proj_a: np.ndarray | None = None
    conv1d: np.ndarray | None = None
    dt_bias: np.ndarray | None = None
    a_log: np.ndarray | None = None
    delta_norm: np.ndarray | None = None
    out_proj: np.ndarray | None = None
    # full_attention (Gated Attention)
    wq: np.ndarray | None = None
    wk: np.ndarray | None = None
    wv: np.ndarray | None = None
    wo: np.ndarray | None = None
    q_norm: np.ndarray | None = None
    k_norm: np.ndarray | None = None
    tensor_quants: dict[str, QuantKind] = field(default_factory=dict)


@dataclass
class Qwen35Model:
    spec: ModelSpec
    embedding: np.ndarray
    layers: list[Qwen35LayerWeights]
    final_norm: np.ndarray
    lm_head: np.ndarray
    lm_head_quant: QuantKind = QuantKind.F32


def _encode_tensor_record(arr: np.ndarray, qkind: QuantKind) -> bytes:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    shape = arr.shape
    if arr.ndim == 2:
        payload = encode_matrix(arr, qkind)
        qid = QUANT_IDS[qkind.value]
    else:
        payload = arr.astype("<f4").tobytes()
        qid = QUANT_IDS["f32"]
    out = bytearray(_TENSOR_HDR.pack(qid, len(shape), len(payload)))
    for dim in shape:
        out.extend(struct.pack("<I", int(dim)))
    out.extend(payload)
    return bytes(out)


def _decode_tensor_record(buf: bytes, pos: int) -> tuple[np.ndarray, QuantKind, int]:
    if pos + _TENSOR_HDR.size > len(buf):
        raise Q35HFormatError("truncated Q35H tensor header")
    qid, ndim, payload_len = _TENSOR_HDR.unpack_from(buf, pos)
    pos += _TENSOR_HDR.size
    if qid not in _QUANT_BY_ID:
        raise Q35HFormatError(f"unknown Q35H quant id {qid}")
    if ndim == 0 or ndim > 4:
        raise Q35HFormatError(f"invalid Q35H tensor ndim {ndim}")
    if pos + ndim * 4 > len(buf):
        raise Q35HFormatError("truncated Q35H tensor shape")
    shape = tuple(struct.unpack_from(f"<{ndim}I", buf, pos))
    pos += ndim * 4
    if pos + payload_len > len(buf):
        raise Q35HFormatError("truncated Q35H tensor payload")
    payload = buf[pos : pos + payload_len]
    pos += payload_len
    qkind = _QUANT_BY_ID[qid]
    if ndim == 2:
        arr = decode_matrix(payload, shape[0], shape[1], qkind)
    else:
        arr = np.frombuffer(payload, dtype="<f4").reshape(shape).astype(np.float32).copy()
    return arr, qkind, pos


def serialize_q35h_section(
    spec: ModelSpec,
    source: TensorSource,
    policy: QuantPolicy,
) -> tuple[bytes, dict[str, object]]:
    """Serialize a Qwen3.5 Hybrid checkpoint into the ``Q35H`` .exyllm v4 section."""
    if not spec.is_hybrid:
        raise ValueError("serialize_q35h_section requires a Qwen3.5 hybrid ModelSpec")

    layer_types = spec.resolved_layer_types
    flags = 0
    if spec.attn_output_gate:
        flags |= 1
    if spec.qk_norm:
        flags |= 2
    if spec.tie_embeddings:
        flags |= 4
    if policy.embedding is QuantKind.F16:
        flags |= 8
    if policy.has_per_matrix_overrides:
        flags |= 16

    out = bytearray(Q35H_MAGIC)
    out.extend(struct.pack("<I", Q35H_VERSION))
    out.extend(
        _Q35H_HEADER.pack(
            spec.vocab_size,
            spec.dim,
            spec.hidden_dim,
            spec.n_layers,
            spec.n_heads,
            spec.n_kv_heads,
            spec.head_dim,
            spec.max_seq_len,
            float(spec.rms_eps),
            float(spec.rope_theta),
            float(spec.partial_rotary_factor),
            spec.linear_conv_kernel_dim,
            spec.linear_num_key_heads,
            spec.linear_num_value_heads,
            spec.linear_key_head_dim,
            spec.linear_value_head_dim,
            spec.bos_id,
            spec.eos_id,
            spec.alt_eos_id,
            flags,
        )
    )
    out.extend(bytes(1 if lt == "linear_attention" else 0 for lt in layer_types))

    names = source.names()
    tensor_count = 0

    def load_required(tname: str) -> np.ndarray:
        if tname not in names:
            raise ValueError(f"missing Qwen3.5 tensor {tname!r}")
        return source.load(tname)

    def emit(tname: str, arr: np.ndarray, qkind: QuantKind) -> None:
        nonlocal tensor_count
        out.extend(_encode_tensor_record(arr, qkind))
        tensor_count += 1

    emit(EMBED, load_required(EMBED), policy.embedding)

    for i, lt in enumerate(layer_types):
        ln = qwen35_layer_names(i)
        emit(ln["attn_norm"], load_required(ln["attn_norm"]), QuantKind.F32)
        if lt == "linear_attention":
            for key in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                tname = ln[key]
                emit(tname, load_required(tname), policy.quant_for_tensor(tname, "weight"))
            conv = load_required(ln["conv1d"])
            if conv.ndim == 3 and conv.shape[1] == 1:
                conv = conv[:, 0, :]
            emit(ln["conv1d"], conv, QuantKind.F32)
            emit(ln["dt_bias"], load_required(ln["dt_bias"]), QuantKind.F32)
            emit(ln["a_log"], load_required(ln["a_log"]), QuantKind.F32)
            emit(ln["delta_norm"], load_required(ln["delta_norm"]), QuantKind.F32)
            emit(
                ln["out_proj"],
                load_required(ln["out_proj"]),
                policy.quant_for_tensor(ln["out_proj"], "weight"),
            )
        else:
            for key, mat_key in (("wq", "wq"), ("wk", "wk"), ("wv", "wv"), ("wo", "wo")):
                tname = ln[key]
                emit(tname, load_required(tname), policy.quant_for_matrix(i, mat_key))
            if spec.qk_norm:
                emit(ln["q_norm"], load_required(ln["q_norm"]), QuantKind.F32)
                emit(ln["k_norm"], load_required(ln["k_norm"]), QuantKind.F32)

        emit(ln["ffn_norm"], load_required(ln["ffn_norm"]), QuantKind.F32)
        for key in ("w1", "w2", "w3"):
            tname = ln[key]
            emit(tname, load_required(tname), policy.quant_for_matrix(i, key))

    emit(OUTPUT_NORM, load_required(OUTPUT_NORM), QuantKind.F32)
    emit(OUTPUT, load_required(OUTPUT), policy.lm_head)

    blob = bytes(out)
    stats: dict[str, object] = {
        "core_bytes": len(blob),
        "core_sha256": hashlib.sha256(blob).hexdigest(),
        "core_crc32": zlib.crc32(blob) & 0xFFFFFFFF,
        "body_quant": policy.body.value,
        "embedding_quant": policy.embedding.value,
        "lm_head_quant": policy.lm_head.value,
        "flags": flags,
        "tensor_count": tensor_count,
        "section": "Q35H",
    }
    return blob, stats


def parse_q35h_section(data: bytes, *, name: str = "qwen3_5") -> Qwen35Model:
    """Parse a ``Q35H`` section into a runnable :class:`Qwen35Model`."""
    if len(data) < 8 + _Q35H_HEADER.size or data[:4] != Q35H_MAGIC:
        raise Q35HFormatError("bad Q35H magic")
    version = struct.unpack_from("<I", data, 4)[0]
    if version != Q35H_VERSION:
        raise Q35HFormatError(f"unsupported Q35H version {version}")
    (
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        rms_eps,
        rope_theta,
        partial_rotary_factor,
        conv_k,
        lin_k_heads,
        lin_v_heads,
        lin_k_dim,
        lin_v_dim,
        bos_id,
        eos_id,
        alt_eos_id,
        flags,
    ) = _Q35H_HEADER.unpack_from(data, 8)
    pos = 8 + _Q35H_HEADER.size
    if pos + n_layers > len(data):
        raise Q35HFormatError("truncated Q35H layer_types table")
    layer_types = tuple("linear_attention" if b == 1 else "full_attention" for b in data[pos : pos + n_layers])
    pos += n_layers

    spec = ModelSpec(
        name=name,
        architecture="qwen3_5",
        vocab_size=vocab_size,
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=max_seq_len,
        rms_eps=rms_eps,
        rope_theta=rope_theta,
        rope_mode=1,
        bos_id=bos_id,
        eos_id=eos_id,
        alt_eos_id=alt_eos_id,
        tie_embeddings=bool(flags & 4),
        source_format="exyllm-v4-q35h",
        attn_head_dim=head_dim,
        layer_types=layer_types,
        linear_conv_kernel_dim=conv_k,
        linear_num_key_heads=lin_k_heads,
        linear_num_value_heads=lin_v_heads,
        linear_key_head_dim=lin_k_dim,
        linear_value_head_dim=lin_v_dim,
        attn_output_gate=bool(flags & 1),
        partial_rotary_factor=partial_rotary_factor,
        qk_norm=bool(flags & 2),
    )

    emb, _q, pos = _decode_tensor_record(data, pos)
    layers: list[Qwen35LayerWeights] = []
    for lt in layer_types:
        tquants: dict[str, QuantKind] = {}
        attn_norm, _q, pos = _decode_tensor_record(data, pos)
        if lt == "linear_attention":
            in_proj_qkv, tquants["in_proj_qkv"], pos = _decode_tensor_record(data, pos)
            in_proj_z, tquants["in_proj_z"], pos = _decode_tensor_record(data, pos)
            in_proj_b, tquants["in_proj_b"], pos = _decode_tensor_record(data, pos)
            in_proj_a, tquants["in_proj_a"], pos = _decode_tensor_record(data, pos)
            conv1d, _q, pos = _decode_tensor_record(data, pos)
            dt_bias, _q, pos = _decode_tensor_record(data, pos)
            a_log, _q, pos = _decode_tensor_record(data, pos)
            delta_norm, _q, pos = _decode_tensor_record(data, pos)
            out_proj, tquants["out_proj"], pos = _decode_tensor_record(data, pos)
            ffn_norm, _q, pos = _decode_tensor_record(data, pos)
            w1, tquants["w1"], pos = _decode_tensor_record(data, pos)
            w2, tquants["w2"], pos = _decode_tensor_record(data, pos)
            w3, tquants["w3"], pos = _decode_tensor_record(data, pos)
            layers.append(
                Qwen35LayerWeights(
                    layer_type=lt,
                    attn_norm=attn_norm,
                    ffn_norm=ffn_norm,
                    w1=w1,
                    w2=w2,
                    w3=w3,
                    in_proj_qkv=in_proj_qkv,
                    in_proj_z=in_proj_z,
                    in_proj_b=in_proj_b,
                    in_proj_a=in_proj_a,
                    conv1d=conv1d,
                    dt_bias=dt_bias,
                    a_log=a_log,
                    delta_norm=delta_norm,
                    out_proj=out_proj,
                    tensor_quants=tquants,
                )
            )
        else:
            wq, tquants["wq"], pos = _decode_tensor_record(data, pos)
            wk, tquants["wk"], pos = _decode_tensor_record(data, pos)
            wv, tquants["wv"], pos = _decode_tensor_record(data, pos)
            wo, tquants["wo"], pos = _decode_tensor_record(data, pos)
            q_norm = k_norm = None
            if spec.qk_norm:
                q_norm, _q, pos = _decode_tensor_record(data, pos)
                k_norm, _q, pos = _decode_tensor_record(data, pos)
            ffn_norm, _q, pos = _decode_tensor_record(data, pos)
            w1, tquants["w1"], pos = _decode_tensor_record(data, pos)
            w2, tquants["w2"], pos = _decode_tensor_record(data, pos)
            w3, tquants["w3"], pos = _decode_tensor_record(data, pos)
            layers.append(
                Qwen35LayerWeights(
                    layer_type=lt,
                    attn_norm=attn_norm,
                    ffn_norm=ffn_norm,
                    w1=w1,
                    w2=w2,
                    w3=w3,
                    wq=wq,
                    wk=wk,
                    wv=wv,
                    wo=wo,
                    q_norm=q_norm,
                    k_norm=k_norm,
                    tensor_quants=tquants,
                )
            )

    final_norm, _q, pos = _decode_tensor_record(data, pos)
    lm_head, lm_head_quant, pos = _decode_tensor_record(data, pos)
    if pos != len(data):
        raise Q35HFormatError(f"Q35H trailing unconsumed bytes: {len(data) - pos}")
    return Qwen35Model(
        spec=spec,
        embedding=emb,
        layers=layers,
        final_norm=final_norm,
        lm_head=lm_head,
        lm_head_quant=lm_head_quant,
    )


def load_qwen35_exyllm(path: str | Path) -> Qwen35Model:
    """Load a Qwen3.5 Hybrid ``.exyllm`` v4 container via its ``Q35H`` section."""
    info = read_container(path, verify=True)
    if not info.verified:
        raise Q35HFormatError(f"{path}: container verification failed: {info.problems}")
    sec = info.read_section("Q35H")
    model_name = str((info.manifest.get("model") or {}).get("name") or Path(path).stem)
    return parse_q35h_section(sec, name=model_name)


def _matvec(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (w.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    scale = np.float32(1.0) / np.sqrt(np.mean(x.astype(np.float32) ** 2) + np.float32(eps))
    return (x * scale * w).astype(np.float32)


def _rmsnorm_per_head(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    scale = np.float32(1.0) / np.sqrt(ms + np.float32(eps))
    return (x * scale * w[None, :]).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    c = np.clip(x.astype(np.float32), -60.0, 60.0)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-c))).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x * _sigmoid(x)).astype(np.float32)


def _softplus(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return (np.log1p(np.exp(-np.abs(xf))) + np.maximum(xf, np.float32(0.0))).astype(np.float32)


def _softmax(v: np.ndarray) -> np.ndarray:
    m = np.max(v)
    e = np.exp(v - m)
    return (e / np.sum(e)).astype(np.float32)


def _partial_rope(
    x: np.ndarray,
    pos: int,
    head_dim: int,
    theta: float,
    partial_factor: float,
) -> np.ndarray:
    """Apply NeoX half-split RoPE to the leading rotary slice of each head."""
    rot_dim = head_dim if partial_factor >= 1.0 else max(2, (int(head_dim * partial_factor) // 2) * 2)
    out = x.copy()
    half = rot_dim // 2
    j = np.arange(half, dtype=np.float64)
    inv = np.power(float(theta), -2.0 * j / float(rot_dim))
    angle = float(pos) * inv
    c = np.cos(angle).astype(np.float32)[None, :]
    s = np.sin(angle).astype(np.float32)[None, :]
    x0 = x[:, :half]
    x1 = x[:, half:rot_dim]
    out[:, :half] = x0 * c - x1 * s
    out[:, half:rot_dim] = x0 * s + x1 * c
    return out


class Qwen35State:
    """Stateful O(1)-DeltaNet + GQA-KV NumPy runtime for Qwen3.5 Hybrid models."""

    def __init__(self, model: Qwen35Model) -> None:
        self.model = model
        self.spec = model.spec
        spec = model.spec
        qkv_ch = 2 * spec.linear_key_dim + spec.linear_value_dim
        self.conv_states: dict[int, np.ndarray] = {}
        self.delta_states: dict[int, np.ndarray] = {}
        self.k_cache: dict[int, np.ndarray] = {}
        self.v_cache: dict[int, np.ndarray] = {}

        for li, layer in enumerate(model.layers):
            if layer.layer_type == "linear_attention":
                self.conv_states[li] = np.zeros(
                    (qkv_ch, max(0, spec.linear_conv_kernel_dim - 1)), dtype=np.float32
                )
                self.delta_states[li] = np.zeros(
                    (spec.linear_num_value_heads, spec.linear_value_head_dim, spec.linear_key_head_dim),
                    dtype=np.float32,
                )
            else:
                self.k_cache[li] = np.zeros(
                    (spec.max_seq_len, spec.n_kv_heads, spec.head_dim), dtype=np.float32
                )
                self.v_cache[li] = np.zeros(
                    (spec.max_seq_len, spec.n_kv_heads, spec.head_dim), dtype=np.float32
                )

    def state_memory_bytes(self, seq_len: int) -> dict[str, int]:
        conv_bytes = sum(arr.nbytes for arr in self.conv_states.values())
        delta_bytes = sum(arr.nbytes for arr in self.delta_states.values())
        kv_per_tok = sum(
            self.spec.n_kv_heads * self.spec.head_dim * 2 * 4
            for layer in self.model.layers
            if layer.layer_type != "linear_attention"
        )
        return {
            "deltanet_state_bytes": delta_bytes,
            "conv_state_bytes": conv_bytes,
            "recurrent_o1_bytes": delta_bytes + conv_bytes,
            "kv_cache_bytes_at_seq": kv_per_tok * seq_len,
            "total_bytes_at_seq": delta_bytes + conv_bytes + kv_per_tok * seq_len,
        }

    def forward(self, token_id: int, pos: int) -> np.ndarray:
        spec = self.spec
        if token_id < 0 or token_id >= spec.vocab_size:
            raise ValueError(f"token_id {token_id} out of range 0..{spec.vocab_size - 1}")
        if pos < 0 or pos >= spec.max_seq_len:
            raise ValueError(f"pos {pos} exceeds max_seq_len {spec.max_seq_len}")

        x = self.model.embedding[token_id].astype(np.float32).copy()
        for li, layer in enumerate(self.model.layers):
            xa = _rmsnorm(x, layer.attn_norm, spec.rms_eps)
            if layer.layer_type == "linear_attention":
                attn_out = self._step_deltanet(li, layer, xa)
            else:
                attn_out = self._step_full_attention(li, layer, xa, pos)
            x1 = (x + attn_out).astype(np.float32)
            xf = _rmsnorm(x1, layer.ffn_norm, spec.rms_eps)
            gate = _matvec(layer.w1, xf)
            up = _matvec(layer.w3, xf)
            act = _silu(gate) * up
            x = (x1 + _matvec(layer.w2, act)).astype(np.float32)

        xf = _rmsnorm(x, self.model.final_norm, spec.rms_eps)
        return _matvec(self.model.lm_head, xf)

    def _step_deltanet(self, li: int, layer: Qwen35LayerWeights, xa: np.ndarray) -> np.ndarray:
        spec = self.spec
        assert (
            layer.in_proj_qkv is not None
            and layer.in_proj_z is not None
            and layer.in_proj_b is not None
            and layer.in_proj_a is not None
            and layer.conv1d is not None
            and layer.dt_bias is not None
            and layer.a_log is not None
            and layer.delta_norm is not None
            and layer.out_proj is not None
        )
        k_heads = spec.linear_num_key_heads
        v_heads = spec.linear_num_value_heads
        k_dim = spec.linear_key_head_dim
        v_dim = spec.linear_value_head_dim
        key_total = k_heads * k_dim
        val_total = v_heads * v_dim

        qkv = _matvec(layer.in_proj_qkv, xa)
        z = _matvec(layer.in_proj_z, xa)
        b = _matvec(layer.in_proj_b, xa)
        a = _matvec(layer.in_proj_a, xa)

        cstate = self.conv_states[li]
        if cstate.shape[1] > 0:
            window = np.concatenate([cstate, qkv[:, None]], axis=1)
            cstate[:] = window[:, 1:]
        else:
            window = qkv[:, None]
        conv_out = np.sum(window * layer.conv1d, axis=1).astype(np.float32)
        qkv_act = _silu(conv_out)

        q = qkv_act[:key_total].reshape(k_heads, k_dim)
        k = qkv_act[key_total : 2 * key_total].reshape(k_heads, k_dim)
        v = qkv_act[2 * key_total :].reshape(v_heads, v_dim)

        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + np.float32(1e-6))
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + np.float32(1e-6))
        q = q * np.float32(1.0 / np.sqrt(float(k_dim)))

        if v_heads > k_heads:
            rep = v_heads // k_heads
            q = np.repeat(q, rep, axis=0)
            k = np.repeat(k, rep, axis=0)

        beta_t = _sigmoid(b)
        g_t = -np.exp(layer.a_log) * _softplus(a + layer.dt_bias)
        alpha_t = np.exp(g_t).astype(np.float32)

        S = self.delta_states[li]
        S_prev = alpha_t[:, None, None] * S
        kv_mem = np.einsum("hvk,hk->hv", S_prev, k)
        delta = beta_t[:, None] * (v - kv_mem)
        S_new = S_prev + np.einsum("hv,hk->hvk", delta, k)
        S[:] = S_new.astype(np.float32)
        o = np.einsum("hvk,hk->hv", S_new, q).astype(np.float32)

        o_norm = _rmsnorm_per_head(o, layer.delta_norm, spec.rms_eps)
        gated = (o_norm * _silu(z.reshape(v_heads, v_dim))).reshape(val_total)
        return _matvec(layer.out_proj, gated)

    def _step_full_attention(
        self, li: int, layer: Qwen35LayerWeights, xa: np.ndarray, pos: int
    ) -> np.ndarray:
        spec = self.spec
        assert (
            layer.wq is not None
            and layer.wk is not None
            and layer.wv is not None
            and layer.wo is not None
        )
        hd = spec.head_dim
        q_raw = _matvec(layer.wq, xa)
        if spec.attn_output_gate and q_raw.size == 2 * spec.n_heads * hd:
            qg = q_raw.reshape(spec.n_heads, 2 * hd)
            q = qg[:, :hd]
            gate = qg[:, hd:]
        else:
            q = q_raw.reshape(spec.n_heads, hd)
            gate = None

        k = _matvec(layer.wk, xa).reshape(spec.n_kv_heads, hd)
        v = _matvec(layer.wv, xa).reshape(spec.n_kv_heads, hd)

        if spec.qk_norm and layer.q_norm is not None and layer.k_norm is not None:
            q = _rmsnorm_per_head(q, layer.q_norm, spec.rms_eps)
            k = _rmsnorm_per_head(k, layer.k_norm, spec.rms_eps)

        q = _partial_rope(q, pos, hd, spec.rope_theta, spec.partial_rotary_factor)
        k = _partial_rope(k, pos, hd, spec.rope_theta, spec.partial_rotary_factor)

        kc = self.k_cache[li]
        vc = self.v_cache[li]
        kc[pos] = k
        vc[pos] = v

        seq = pos + 1
        kv_mul = spec.n_heads // spec.n_kv_heads
        inv_sqrt_hd = np.float32(1.0 / np.sqrt(float(hd)))
        attn = np.zeros((spec.n_heads, hd), dtype=np.float32)
        for h in range(spec.n_heads):
            kh = h // kv_mul
            qh = q[h].astype(np.float64)
            keys = kc[:seq, kh].astype(np.float64)
            scores = (keys @ qh).astype(np.float32) * inv_sqrt_hd
            probs = _softmax(scores)
            attn[h] = (probs @ vc[:seq, kh]).astype(np.float32)

        if gate is not None:
            attn = (attn * _sigmoid(gate)).astype(np.float32)
        return _matvec(layer.wo, attn.reshape(spec.n_heads * hd))


def qwen35_greedy_generate(
    model: Qwen35Model,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    stop_ids: tuple[int, ...] = (),
) -> dict[str, object]:
    """Run greedy generation on a :class:`Qwen35Model` and return tokens, logits, and timing."""
    state = Qwen35State(model)
    spec = model.spec
    logits = np.zeros(spec.vocab_size, dtype=np.float32)
    pos = 0
    t0 = time.perf_counter()
    for tid in prompt_ids:
        logits = state.forward(int(tid), pos)
        pos += 1
    prefill_logits = logits.copy()
    t_prefill = time.perf_counter() - t0

    out: list[int] = []
    t1 = time.perf_counter()
    for step in range(max_new_tokens):
        if pos >= spec.max_seq_len:
            break
        nxt = int(np.argmax(logits))
        if nxt in stop_ids or nxt == spec.eos_id or (spec.alt_eos_id and nxt == spec.alt_eos_id):
            break
        out.append(nxt)
        if step + 1 >= max_new_tokens:
            break
        logits = state.forward(nxt, pos)
        pos += 1
    t_decode = time.perf_counter() - t1

    total_tokens = len(prompt_ids) + len(out)
    total_time = max(1e-9, t_prefill + t_decode)
    return {
        "token_ids": out,
        "prefill_logits": prefill_logits,
        "last_logits": logits,
        "prefill_sec": t_prefill,
        "decode_sec": t_decode,
        "tok_per_sec": float(total_tokens / total_time),
        "decode_tok_per_sec": float(len(out) / max(1e-9, t_decode)) if out else 0.0,
    }


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    offset = 0
    blobs: list[bytes] = []
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        blobs.append(data)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for blob in blobs:
            f.write(blob)


def build_synthetic_qwen35_hf(
    directory: Path,
    *,
    seed: int = 2026,
    vocab_size: int = 256,
    dim: int = 128,
    hidden_dim: int = 256,
    n_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    linear_num_key_heads: int = 2,
    linear_num_value_heads: int = 4,
    linear_key_head_dim: int = 32,
    linear_value_head_dim: int = 32,
    linear_conv_kernel_dim: int = 4,
    partial_rotary_factor: float = 0.25,
    max_seq_len: int = 128,
    nested_text_config: bool = True,
) -> Path:
    """Create a synthetic Qwen3.5 3:1 hybrid HF directory for testing and benchmarking."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n_layers)
    ]
    k_total = linear_num_key_heads * linear_key_head_dim
    v_total = linear_num_value_heads * linear_value_head_dim
    qkv_total = 2 * k_total + v_total
    q_total = n_heads * head_dim
    kv_total = n_kv_heads * head_dim

    prefix = "model.language_model" if nested_text_config else "model"
    weights: dict[str, np.ndarray] = {
        f"{prefix}.embed_tokens.weight": rng.normal(0, 0.05, (vocab_size, dim)).astype(np.float32),
        f"{prefix}.norm.weight": np.ones(dim, dtype=np.float32),
        "lm_head.weight": rng.normal(0, 0.05, (vocab_size, dim)).astype(np.float32),
    }

    for i, lt in enumerate(layer_types):
        lp = f"{prefix}.layers.{i}"
        weights[f"{lp}.input_layernorm.weight"] = np.ones(dim, dtype=np.float32)
        weights[f"{lp}.post_attention_layernorm.weight"] = np.ones(dim, dtype=np.float32)
        weights[f"{lp}.mlp.gate_proj.weight"] = rng.normal(0, 0.05, (hidden_dim, dim)).astype(np.float32)
        weights[f"{lp}.mlp.up_proj.weight"] = rng.normal(0, 0.05, (hidden_dim, dim)).astype(np.float32)
        weights[f"{lp}.mlp.down_proj.weight"] = rng.normal(0, 0.05, (dim, hidden_dim)).astype(np.float32)
        if lt == "linear_attention":
            weights[f"{lp}.linear_attn.in_proj_qkv.weight"] = rng.normal(0, 0.05, (qkv_total, dim)).astype(np.float32)
            weights[f"{lp}.linear_attn.in_proj_z.weight"] = rng.normal(0, 0.05, (v_total, dim)).astype(np.float32)
            weights[f"{lp}.linear_attn.in_proj_b.weight"] = rng.normal(0, 0.05, (linear_num_value_heads, dim)).astype(np.float32)
            weights[f"{lp}.linear_attn.in_proj_a.weight"] = rng.normal(0, 0.05, (linear_num_value_heads, dim)).astype(np.float32)
            weights[f"{lp}.linear_attn.conv1d.weight"] = rng.normal(
                0, 0.1, (qkv_total, 1, linear_conv_kernel_dim)
            ).astype(np.float32)
            weights[f"{lp}.linear_attn.dt_bias"] = np.zeros(linear_num_value_heads, dtype=np.float32)
            weights[f"{lp}.linear_attn.A_log"] = np.full(linear_num_value_heads, -1.0, dtype=np.float32)
            weights[f"{lp}.linear_attn.norm.weight"] = np.ones(linear_value_head_dim, dtype=np.float32)
            weights[f"{lp}.linear_attn.out_proj.weight"] = rng.normal(0, 0.05, (dim, v_total)).astype(np.float32)
        else:
            weights[f"{lp}.self_attn.q_proj.weight"] = rng.normal(0, 0.05, (2 * q_total, dim)).astype(np.float32)
            weights[f"{lp}.self_attn.k_proj.weight"] = rng.normal(0, 0.05, (kv_total, dim)).astype(np.float32)
            weights[f"{lp}.self_attn.v_proj.weight"] = rng.normal(0, 0.05, (kv_total, dim)).astype(np.float32)
            weights[f"{lp}.self_attn.o_proj.weight"] = rng.normal(0, 0.05, (dim, q_total)).astype(np.float32)
            weights[f"{lp}.self_attn.q_norm.weight"] = np.ones(head_dim, dtype=np.float32)
            weights[f"{lp}.self_attn.k_norm.weight"] = np.ones(head_dim, dtype=np.float32)

    text_cfg = {
        "model_type": "qwen3_5_text",
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_seq_len,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "partial_rotary_factor": partial_rotary_factor,
            "rope_type": "default",
        },
        "hidden_act": "silu",
        "layer_types": layer_types,
        "linear_conv_kernel_dim": linear_conv_kernel_dim,
        "linear_num_key_heads": linear_num_key_heads,
        "linear_num_value_heads": linear_num_value_heads,
        "linear_key_head_dim": linear_key_head_dim,
        "linear_value_head_dim": linear_value_head_dim,
        "attn_output_gate": True,
        "qk_norm": True,
    }
    if nested_text_config:
        config: dict[str, object] = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": text_cfg,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": False,
        }
    else:
        config = {
            "architectures": ["Qwen3_5ForCausalLM"],
            **text_cfg,
            "model_type": "qwen3_5",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": False,
        }
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    vocab_map = {f"<{i}>": i for i in range(vocab_size)}
    (directory / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": vocab_map, "merges": []}}),
        encoding="utf-8",
    )
    _write_safetensors(directory / "model.safetensors", weights)
    return directory


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float64).ravel()
    fb = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom == 0.0:
        return 1.0 if np.allclose(fa, fb) else 0.0
    return float(np.dot(fa, fb) / denom)


def benchmark_qwen35_host(
    out_json_path: str | Path = "local_artifacts/evidence/host_qwen35_hybrid_bench.json",
) -> dict[str, Any]:
    """Generate a synthetic Qwen3.5 3:1 hybrid checkpoint, run FP32/Q8_0/Q4_0 parity + host tok/s."""
    from .pipeline import compile_model

    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="exynova_qwen35_bench_"))
    try:
        hf_dir = build_synthetic_qwen35_hf(tmp / "qwen35_3to1_hf")
        prompt = [1, 7, 19, 42]
        gen_steps = 12
        results: dict[str, dict[str, Any]] = {}
        loaded_models: dict[str, Qwen35Model] = {}

        for quant_name in ("f32", "q8_0", "q4_0"):
            pkg_path = tmp / f"qwen35_{quant_name}.exyllm"
            comp = compile_model(hf_dir, pkg_path, quant=quant_name, target="host")
            model = load_qwen35_exyllm(pkg_path)
            loaded_models[quant_name] = model
            run = qwen35_greedy_generate(model, prompt, gen_steps)
            results[quant_name] = {
                "exyllm_bytes": int(comp.stats["output_bytes"]),
                "q35h_bytes": int(comp.stats["core_bytes"]),
                "tok_per_sec": round(float(run["tok_per_sec"]), 3),
                "decode_tok_per_sec": round(float(run["decode_tok_per_sec"]), 3),
                "token_ids": run["token_ids"],
                "_prefill_logits": run["prefill_logits"],
                "_last_logits": run["last_logits"],
            }

        f32_prefill = results["f32"]["_prefill_logits"]
        # Teacher-forced multi-step parity across the full prompt sequence
        forced_logits: dict[str, list[np.ndarray]] = {}
        for qname, mod in loaded_models.items():
            st = Qwen35State(mod)
            forced_logits[qname] = [st.forward(tid, pos) for pos, tid in enumerate(prompt)]

        parity: dict[str, dict[str, Any]] = {}
        for qname in ("q8_0", "q4_0"):
            qp = results[qname]["_prefill_logits"]
            cos_steps = [
                _cosine(f32_step, q_step)
                for f32_step, q_step in zip(forced_logits["f32"], forced_logits[qname])
            ]
            diff_steps = [
                float(np.max(np.abs(f32_step - q_step)))
                for f32_step, q_step in zip(forced_logits["f32"], forced_logits[qname])
            ]
            parity[f"{qname}_vs_f32"] = {
                "prefill_cosine": round(_cosine(f32_prefill, qp), 6),
                "prefill_max_diff": round(float(np.max(np.abs(f32_prefill - qp))), 6),
                "mean_step_cosine": round(float(sum(cos_steps) / len(cos_steps)), 6),
                "max_step_diff": round(float(max(diff_steps)), 6),
                "greedy_match": bool(results[qname]["token_ids"] == results["f32"]["token_ids"]),
            }

        for r in results.values():
            r.pop("_prefill_logits", None)
            r.pop("_last_logits", None)

        spec = loaded_models["f32"].spec
        state = Qwen35State(loaded_models["f32"])
        full_equiv_kv_per_tok = spec.n_layers * spec.kv_dim * 2 * 4
        hybrid_kv_per_tok = spec.n_full_layers * spec.kv_dim * 2 * 4
        o1_state_bytes = state.state_memory_bytes(0)["recurrent_o1_bytes"]

        memory_comparison: dict[str, dict[str, Any]] = {}
        for ctx_len in (2048, 4096, 32768):
            full_bytes = full_equiv_kv_per_tok * ctx_len
            hybrid_bytes = o1_state_bytes + hybrid_kv_per_tok * ctx_len
            savings_pct = (1.0 - (hybrid_bytes / full_bytes)) * 100.0 if full_bytes else 0.0
            memory_comparison[f"ctx_{ctx_len}"] = {
                "all_full_attention_kv_bytes": full_bytes,
                "hybrid_3to1_total_state_bytes": hybrid_bytes,
                "recurrent_o1_bytes": o1_state_bytes,
                "hybrid_kv_bytes": hybrid_kv_per_tok * ctx_len,
                "memory_savings_pct": round(savings_pct, 2),
            }

        llama_cli = shutil.which("llama-cli")
        llama_server = shutil.which("llama-server")
        report: dict[str, Any] = {
            "benchmark": "qwen3_5_3to1_hybrid_host",
            "synthetic_checkpoint": True,
            "model": spec.as_dict(),
            "variants": results,
            "parity": parity,
            "memory_savings": memory_comparison,
            "llama_cpp_available": bool(llama_cli or llama_server),
            "llama_cli_path": llama_cli,
            "llama_server_path": llama_server,
        }
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
