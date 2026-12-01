"""Model specification, canonical weight naming, graph lowering and v3 object code.

The compiler lowers foreign checkpoints into the architecture the ExyNova runtime
executes (RMSNorm + RoPE + grouped-query attention + SwiGLU decoder).  Anything
that does not fit that contract is rejected with an explicit reason instead of
being silently approximated.
"""

from __future__ import annotations

import hashlib
import io
import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator, Protocol

import numpy as np

from .ir import DType, Graph, Op, Tensor
from .quant import QUANT_IDS, QuantKind, QuantPolicy, encode_matrix, quantized_bytes

class TensorSource(Protocol):
    """Random-access view over a checkpoint; reads one tensor at a time."""

    def names(self) -> set[str]: ...

    def shape(self, name: str) -> tuple[int, ...]: ...

    def dtype(self, name: str) -> str: ...

    def load(self, name: str) -> np.ndarray: ...


@dataclass
class ModelSpec:
    name: str
    architecture: str
    vocab_size: int
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    max_seq_len: int = 2048
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_mode: int = 1  # 1 = NeoX/half-split (Llama family)
    bos_id: int = 1
    eos_id: int = 2
    alt_eos_id: int = 0
    tie_embeddings: bool = False
    has_qkv_bias: bool = False
    source_format: str = "hf-safetensors"

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim {self.dim} is not divisible by heads {self.n_heads}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"heads {self.n_heads} is not divisible by kv_heads {self.n_kv_heads}")
        if self.dim <= 0 or self.hidden_dim <= 0 or self.n_layers <= 0 or self.vocab_size <= 0:
            raise ValueError("model dimensions must be positive")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "architecture": self.architecture,
            "vocab_size": self.vocab_size,
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "layers": self.n_layers,
            "heads": self.n_heads,
            "kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "kv_dim": self.kv_dim,
            "max_seq_len": self.max_seq_len,
            "rms_eps": self.rms_eps,
            "rope_theta": self.rope_theta,
            "rope_mode": self.rope_mode,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "alt_eos_id": self.alt_eos_id,
            "tie_embeddings": self.tie_embeddings,
            "has_qkv_bias": self.has_qkv_bias,
            "source_format": self.source_format,
        }


# Canonical tensor names (llama.cpp-style, stable across frontends).
EMBED = "tok_embeddings.weight"
OUTPUT_NORM = "output_norm.weight"
OUTPUT = "output.weight"


def layer_names(i: int) -> dict[str, str]:
    p = f"blk.{i}"
    return {
        "attn_norm": f"{p}.attn_norm.weight",
        "wq": f"{p}.attn_q.weight",
        "wk": f"{p}.attn_k.weight",
        "wv": f"{p}.attn_v.weight",
        "bq": f"{p}.attn_q.bias",
        "bk": f"{p}.attn_k.bias",
        "bv": f"{p}.attn_v.bias",
        "wo": f"{p}.attn_output.weight",
        "ffn_norm": f"{p}.ffn_norm.weight",
        "w1": f"{p}.ffn_gate.weight",
        "w2": f"{p}.ffn_down.weight",
        "w3": f"{p}.ffn_up.weight",
    }


def canonical_order(spec: ModelSpec) -> Iterator[tuple[str, tuple[int, ...], str]]:
    """Yield (name, shape, role) in the exact order the v3 object stream expects."""
    yield EMBED, (spec.vocab_size, spec.dim), "embedding"
    for i in range(spec.n_layers):
        n = layer_names(i)
        yield n["attn_norm"], (spec.dim,), "norm"
        yield n["wq"], (spec.dim, spec.dim), "weight"
        yield n["wk"], (spec.kv_dim, spec.dim), "weight"
        yield n["wv"], (spec.kv_dim, spec.dim), "weight"
        if spec.has_qkv_bias:
            yield n["bq"], (spec.dim,), "bias"
            yield n["bk"], (spec.kv_dim,), "bias"
            yield n["bv"], (spec.kv_dim,), "bias"
        yield n["wo"], (spec.dim, spec.dim), "weight"
        yield n["ffn_norm"], (spec.dim,), "norm"
        yield n["w1"], (spec.hidden_dim, spec.dim), "weight"
        yield n["w2"], (spec.dim, spec.hidden_dim), "weight"
        yield n["w3"], (spec.hidden_dim, spec.dim), "weight"
    yield OUTPUT_NORM, (spec.dim,), "norm"
    yield OUTPUT, (spec.vocab_size, spec.dim), "lm_head"


def weight_quant_policy(spec: ModelSpec, policy: QuantPolicy) -> dict[str, QuantKind]:
    out: dict[str, QuantKind] = {}
    for name, _shape, role in canonical_order(spec):
        if role == "embedding":
            out[name] = policy.embedding
        elif role == "lm_head":
            out[name] = policy.lm_head
        elif role in ("norm", "bias"):
            out[name] = QuantKind.F32
        else:
            out[name] = policy.body
    return out


def build_graph(spec: ModelSpec, policy: QuantPolicy) -> Graph:
    """Lower a decoder model into the typed ExyNova IR (one node graph per model)."""
    g = Graph(name=spec.name)
    qmap = weight_quant_policy(spec, policy)

    def act(name: str, shape: tuple[int, ...]) -> None:
        g.add_tensor(Tensor(name, shape, DType.F32, role="activation"))

    def weight(name: str, shape: tuple[int, ...], role: str = "weight") -> None:
        g.add_tensor(
            Tensor(
                name,
                shape,
                DType.QUANT,
                quant=qmap[name],
                role=role,
                nbytes=quantized_bytes(shape[0], shape[1], qmap[name]) if len(shape) == 2 else shape[0] * 4,
            )
        )

    def norm(name: str, shape: tuple[int, ...]) -> None:
        g.add_tensor(Tensor(name, shape, DType.F32, quant=QuantKind.F32, role="norm", nbytes=shape[0] * 4))

    act("token_ids", (1,))
    act("x", (1, spec.dim))
    weight(EMBED, (spec.vocab_size, spec.dim), "embedding")
    for i in range(spec.n_layers):
        n = layer_names(i)
        norm(n["attn_norm"], (spec.dim,))
        weight(n["wq"], (spec.dim, spec.dim))
        weight(n["wk"], (spec.kv_dim, spec.dim))
        weight(n["wv"], (spec.kv_dim, spec.dim))
        if spec.has_qkv_bias:
            for key, width_b in (("bq", spec.dim), ("bk", spec.kv_dim), ("bv", spec.kv_dim)):
                g.add_tensor(Tensor(n[key], (width_b,), DType.F32, QuantKind.F32, role="bias", nbytes=width_b * 4))
        weight(n["wo"], (spec.dim, spec.dim))
        norm(n["ffn_norm"], (spec.dim,))
        weight(n["w1"], (spec.hidden_dim, spec.dim))
        weight(n["w2"], (spec.dim, spec.hidden_dim))
        weight(n["w3"], (spec.hidden_dim, spec.dim))

    norm(OUTPUT_NORM, (spec.dim,))
    weight(OUTPUT, (spec.vocab_size, spec.dim), "lm_head")

    g.inputs = ("token_ids",)
    g.outputs = ("logits",)

    g.add_node(Op.EMBED, "embed", ("token_ids", EMBED), ("x",), layer=-1)
    for i in range(spec.n_layers):
        n = layer_names(i)
        p = f"L{i}"
        act(f"{p}.xa", (1, spec.dim))
        act(f"{p}.q", (1, spec.dim))
        act(f"{p}.k", (1, spec.kv_dim))
        act(f"{p}.v", (1, spec.kv_dim))
        act(f"{p}.q_rot", (1, spec.dim))
        act(f"{p}.k_rot", (1, spec.kv_dim))
        act(f"{p}.attn", (1, spec.dim))
        act(f"{p}.wo", (1, spec.dim))
        act(f"{p}.x1", (1, spec.dim))
        act(f"{p}.xf", (1, spec.dim))
        act(f"{p}.gate", (1, spec.hidden_dim))
        act(f"{p}.up", (1, spec.hidden_dim))
        act(f"{p}.gu", (1, spec.hidden_dim))
        act(f"{p}.down", (1, spec.dim))
        act(f"{p}.x_out", (1, spec.dim))

        g.add_node(Op.RMSNORM, f"{p}.attn_norm", ("x", n["attn_norm"]), (f"{p}.xa",), layer=i)
        q_inputs = [f"{p}.xa", n["wq"]]
        k_inputs = [f"{p}.xa", n["wk"]]
        v_inputs = [f"{p}.xa", n["wv"]]
        g.add_node(Op.LINEAR, f"{p}.q_proj", q_inputs, (f"{p}.q",), layer=i, attrs={"qkv": "q"})
        g.add_node(Op.LINEAR, f"{p}.k_proj", k_inputs, (f"{p}.k",), layer=i, attrs={"qkv": "k"})
        g.add_node(Op.LINEAR, f"{p}.v_proj", v_inputs, (f"{p}.v",), layer=i, attrs={"qkv": "v"})
        g.add_node(
            Op.ROPE,
            f"{p}.rope_q",
            (f"{p}.q",),
            (f"{p}.q_rot",),
            layer=i,
            attrs={"heads": spec.n_heads, "head_dim": spec.head_dim, "theta": spec.rope_theta},
        )
        g.add_node(
            Op.ROPE,
            f"{p}.rope_k",
            (f"{p}.k",),
            (f"{p}.k_rot",),
            layer=i,
            attrs={"heads": spec.n_kv_heads, "head_dim": spec.head_dim, "theta": spec.rope_theta},
        )
        g.add_node(
            Op.ATTENTION,
            f"{p}.attention",
            (f"{p}.q_rot",),
            (f"{p}.attn",),
            layer=i,
            attrs={
                "k": f"{p}.k_rot",
                "v": f"{p}.v",
                "heads": spec.n_heads,
                "kv_heads": spec.n_kv_heads,
                "head_dim": spec.head_dim,
                "kv_cache": True,
            },
        )
        g.add_node(Op.LINEAR, f"{p}.o_proj", (f"{p}.attn", n["wo"]), (f"{p}.wo",), layer=i)
        g.add_node(Op.ADD, f"{p}.residual_attn", ("x", f"{p}.wo"), (f"{p}.x1",), layer=i)
        g.add_node(Op.RMSNORM, f"{p}.ffn_norm", (f"{p}.x1", n["ffn_norm"]), (f"{p}.xf",), layer=i)
        g.add_node(Op.LINEAR, f"{p}.mlp_gate", (f"{p}.xf", n["w1"]), (f"{p}.gate",), layer=i)
        g.add_node(Op.LINEAR, f"{p}.mlp_up", (f"{p}.xf", n["w3"]), (f"{p}.up",), layer=i)
        g.add_node(Op.SILU_MUL, f"{p}.mlp_silu_mul", (f"{p}.gate", f"{p}.up"), (f"{p}.gu",), layer=i)
        g.add_node(
            Op.LINEAR,
            f"{p}.mlp_down",
            (f"{p}.gu", n["w2"]),
            (f"{p}.down",),
            layer=i,
            attrs={"activation": "silu_mul"},
        )
        # The residual output itself is the layer output; no synthetic carry node.
        g.add_node(Op.ADD, f"{p}.residual_ffn", (f"{p}.x1", f"{p}.down"), (f"{p}.x_out",), layer=i)

    # Link layers: rebind inputs sequentially, then final norm + head.
    for i in range(spec.n_layers):
        x_in = "x" if i == 0 else f"L{i - 1}.x_out"
        prefix = f"L{i}"
        remap = {"x": x_in}
        for node in g.nodes:
            if node.name.startswith(f"{prefix}.") and node.layer == i:
                node.inputs = tuple(remap.get(t, t) for t in node.inputs)
    act("x_final", (1, spec.dim))
    act("logits", (1, spec.vocab_size))
    g.add_node(Op.RMSNORM, "final_norm", (f"L{spec.n_layers - 1}.x_out", OUTPUT_NORM), ("x_final",), layer=-1)
    g.add_node(Op.LM_HEAD, "lm_head", ("x_final", OUTPUT), ("logits",), layer=-1)

    g.fuse_swiglu()
    g.annotate_quantization(policy)
    g.validate()
    g.estimate_flops()
    return g


def write_core_stream(
    handle: BinaryIO,
    spec: ModelSpec,
    source: TensorSource,
    policy: QuantPolicy,
    on_progress=None,
) -> dict[str, object]:
    """Stream the v3-compatible object stream directly to ``handle`` tensor-by-tensor."""
    flags = 0
    if spec.has_qkv_bias:
        flags |= 1
    if policy.embedding is QuantKind.F16:
        flags |= 2
    elif policy.embedding is not QuantKind.F32:
        raise ValueError("embedding quantization must be f16 or f32")
    if policy.lm_head is QuantKind.Q8_0 and policy.body is not QuantKind.Q8_0:
        flags |= 4
    head_quant = policy.lm_head
    if head_quant is not policy.body and head_quant is not QuantKind.Q8_0:
        raise ValueError(
            "the runtime can only mix a Q8_0 output head with a different body quantization; "
            f"got body={policy.body.value}, head={head_quant.value}"
        )

    body_quant = policy.body
    if body_quant is QuantKind.F16:
        body_id = QUANT_IDS["f16"]
    elif body_quant is QuantKind.Q4_0:
        body_id = QUANT_IDS["q4_0"]
    elif body_quant is QuantKind.Q8_0:
        body_id = QUANT_IDS["q8_0"]
    elif body_quant is QuantKind.F32:
        body_id = QUANT_IDS["f32"]
    else:
        raise ValueError(f"unsupported body quantization {body_quant}")

    sha = hashlib.sha256()
    crc = 0
    total_bytes = 0

    def emit(chunk: bytes) -> None:
        nonlocal crc, total_bytes
        if not chunk:
            return
        handle.write(chunk)
        sha.update(chunk)
        crc = zlib.crc32(chunk, crc)
        total_bytes += len(chunk)

    emit(b"ELLM")
    emit(
        struct.pack(
            "<8I2f6I",
            3,
            spec.vocab_size,
            spec.dim,
            spec.hidden_dim,
            spec.n_layers,
            spec.n_heads,
            spec.n_kv_heads,
            spec.max_seq_len,
            spec.rms_eps,
            spec.rope_theta,
            body_id,
            spec.rope_mode,
            spec.bos_id,
            spec.eos_id,
            flags,
            spec.alt_eos_id,
        )
    )

    names = source.names()
    written: list[tuple[str, int, str]] = []
    missing: list[str] = []
    for name, shape, role in canonical_order(spec):
        if name not in names:
            missing.append(name)
            continue
        arr = source.load(name)
        if tuple(arr.shape) != shape:
            raise ValueError(f"{name}: checkpoint shape {arr.shape} != expected {shape}")
        if role == "embedding":
            q = policy.embedding
            if q is QuantKind.F16:
                emit(np.ascontiguousarray(arr, dtype=np.float32).astype("<f2").tobytes())
            else:
                emit(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        elif role == "lm_head":
            emit(encode_matrix(arr, head_quant))
        elif role in ("norm", "bias"):
            emit(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        else:
            emit(encode_matrix(arr, body_quant))
        written.append((name, total_bytes, role))
        if on_progress:
            on_progress(name, len(written))

    if missing:
        raise ValueError(
            "checkpoint is missing required tensors: " + ", ".join(missing[:8])
            + (" ..." if len(missing) > 8 else "")
        )

    return {
        "core_bytes": total_bytes,
        "core_sha256": sha.hexdigest(),
        "core_crc32": crc & 0xFFFFFFFF,
        "body_quant": body_quant.value,
        "embedding_quant": policy.embedding.value,
        "lm_head_quant": head_quant.value,
        "flags": flags,
        "tensor_count": len(written),
    }


def build_core_stream(
    spec: ModelSpec,
    source: TensorSource,
    policy: QuantPolicy,
    on_progress=None,
) -> tuple[bytes, dict[str, object]]:
    """In-memory convenience wrapper around :func:`write_core_stream`."""
    out = io.BytesIO()
    stats = write_core_stream(out, spec, source, policy, on_progress=on_progress)
    return out.getvalue(), stats
