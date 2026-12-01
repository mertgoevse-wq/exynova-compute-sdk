"""HuggingFace safetensors frontend.

Supports the decoder architecture the ExyNova runtime executes: RMSNorm,
NeoX/half-split RoPE, grouped-query attention and SwiGLU (Llama 2/3, Qwen 2/2.5,
SmolLM2, Mistral).  Unsupported architectures (QK-norm, MoE, sliding-window
attention, non-SwiGLU activations, RoPE scaling) are rejected with a precise
reason rather than approximated.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..spec import (
    EMBED,
    OUTPUT,
    OUTPUT_NORM,
    ModelSpec,
    TensorSource,
    layer_names,
)
from ..tokenizer import Vocabulary, from_hf_tokenizer_json


class FrontendError(ValueError):
    """A checkpoint cannot be represented by the current runtime contract."""


@dataclass
class _TensorLoc:
    path: Path
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int
    data_base: int


class SafetensorsSource(TensorSource):
    """Lazy reader over one or more safetensors shards."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._tensors: dict[str, _TensorLoc] = {}
        index_path = directory / "model.safetensors.index.json"
        files: list[Path] = []
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            files = sorted({directory / f for f in index.get("weight_map", {}).values()})
        else:
            files = sorted(directory.glob("*.safetensors"))
        if not files:
            raise FrontendError(f"no .safetensors files found in {directory}")
        for path in files:
            self._index_shard(path)
        if not self._tensors:
            raise FrontendError(f"safetensors shards in {directory} contain no tensors")

    def _index_shard(self, path: Path) -> None:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise FrontendError(f"truncated safetensors header: {path}")
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 256 * 1024 * 1024:
                raise FrontendError(f"unreasonable safetensors header length {header_len}: {path}")
            header = json.loads(f.read(header_len))
        data_base = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            shape = tuple(int(x) for x in meta["shape"])
            start, end = (int(x) for x in meta["data_offsets"])
            self._tensors[name] = _TensorLoc(path, str(meta["dtype"]), shape, start, end, data_base)

    def names(self) -> set[str]:
        return set(self._tensors)

    def shape(self, name: str) -> tuple[int, ...]:
        return self._tensors[name].shape

    def dtype(self, name: str) -> str:
        return self._tensors[name].dtype

    def load(self, name: str) -> np.ndarray:
        loc = self._tensors[name]
        with loc.path.open("rb") as f:
            f.seek(loc.data_base + loc.start)
            raw = f.read(loc.end - loc.start)
        if loc.dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(loc.shape).astype(np.float32)
        if loc.dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(loc.shape).astype(np.float32)
        if loc.dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(loc.shape)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy()
        if loc.dtype == "F64":
            return np.frombuffer(raw, dtype="<f8").reshape(loc.shape).astype(np.float32)
        if loc.dtype in ("I8", "U8", "I16", "I32", "I64", "BOOL"):
            # Integer tensors are not valid model weights in this contract.
            raise FrontendError(f"{name}: integer tensor dtype {loc.dtype} is not a float weight")
        raise FrontendError(f"{name}: unsupported safetensors dtype {loc.dtype}")
        _ = expected


_HF_TO_CANONICAL = {
    "model.embed_tokens.weight": EMBED,
    "model.norm.weight": OUTPUT_NORM,
    "lm_head.weight": OUTPUT,
}


def _canonical_name(hf_name: str) -> str | None:
    if hf_name in _HF_TO_CANONICAL:
        return _HF_TO_CANONICAL[hf_name]
    if not hf_name.startswith("model.layers."):
        return None
    parts = hf_name.split(".")
    try:
        idx = int(parts[2])
    except (IndexError, ValueError):
        return None
    rest = ".".join(parts[3:])
    names = layer_names(idx)
    mapping = {
        "input_layernorm.weight": "attn_norm",
        "self_attn.q_proj.weight": "wq",
        "self_attn.k_proj.weight": "wk",
        "self_attn.v_proj.weight": "wv",
        "self_attn.q_proj.bias": "bq",
        "self_attn.k_proj.bias": "bk",
        "self_attn.v_proj.bias": "bv",
        "self_attn.o_proj.weight": "wo",
        "post_attention_layernorm.weight": "ffn_norm",
        "mlp.gate_proj.weight": "w1",
        "mlp.down_proj.weight": "w2",
        "mlp.up_proj.weight": "w3",
    }
    key = mapping.get(rest)
    return names[key] if key else None


class RemappedSource(TensorSource):
    """Adapter that exposes a checkpoint under canonical ExyNova names."""

    def __init__(self, inner: TensorSource, remap: dict[str, str], aliases: dict[str, str]):
        self.inner = inner
        self.remap = remap  # canonical -> source
        self.aliases = aliases  # canonical -> canonical (tied weights)

    def names(self) -> set[str]:
        return set(self.remap) | set(self.aliases)

    def shape(self, name: str) -> tuple[int, ...]:
        return self.inner.shape(self.remap.get(name, name))

    def dtype(self, name: str) -> str:
        return self.inner.dtype(self.remap.get(name, name))

    def load(self, name: str) -> np.ndarray:
        if name in self.aliases:
            return self.load(self.aliases[name])
        return self.inner.load(self.remap.get(name, name))


@dataclass
class HfModel:
    spec: ModelSpec
    source: TensorSource
    vocabulary: Vocabulary
    notes: list[str]


def _read_config(directory: Path) -> dict:
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        raise FrontendError(f"config.json not found in {directory}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def inspect_hf(directory: str | Path) -> dict[str, object]:
    directory = Path(directory)
    cfg = _read_config(directory)
    return {
        "format": "hf-safetensors",
        "directory": str(directory),
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "hidden_size": cfg.get("hidden_size"),
        "intermediate_size": cfg.get("intermediate_size"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "num_attention_heads": cfg.get("num_attention_heads"),
        "num_key_value_heads": cfg.get("num_key_value_heads", cfg.get("num_attention_heads")),
        "vocab_size": cfg.get("vocab_size"),
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "torch_dtype": cfg.get("torch_dtype"),
    }


def load_hf(
    directory: str | Path,
    *,
    max_seq_len: int | None = None,
    tokenizer_path: str | Path | None = None,
    name: str | None = None,
) -> HfModel:
    directory = Path(directory)
    cfg = _read_config(directory)
    notes: list[str] = []

    model_type = str(cfg.get("model_type", "")).lower()
    archs = [str(a).lower() for a in cfg.get("architectures") or []]
    if model_type not in ("llama", "qwen2", "mistral", "smollm2") and not any(
        a.startswith(("llamaforcausallm", "qwen2forcausallm", "mistralforcausallm")) for a in archs
    ):
        raise FrontendError(
            f"unsupported architecture {cfg.get('model_type')!r}: the runtime currently executes "
            "RMSNorm+RoPE+GQA+SwiGLU decoders only (llama, qwen2, mistral, smollm2)"
        )
    if model_type == "qwen3" or any("qwen3" in a for a in archs):
        raise FrontendError("Qwen3 QK-norm is not implemented by the runtime; refusing to drop it silently")

    act = str(cfg.get("hidden_act", "silu")).lower()
    if act != "silu":
        raise FrontendError(f"unsupported activation {act!r}: runtime implements SwiGLU (silu) only")

    rope_scaling = cfg.get("rope_scaling")
    if rope_scaling:
        raise FrontendError(
            f"unsupported rope_scaling {rope_scaling!r}: the runtime has fixed NeoX RoPE (no scaling)"
        )

    dim = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    if "head_dim" in cfg and int(cfg["head_dim"]) != dim // n_heads:
        raise FrontendError(
            f"head_dim {cfg['head_dim']} != hidden_size/heads ({dim}/{n_heads}); custom head_dim is unsupported"
        )
    n_layers = int(cfg["num_hidden_layers"])
    vocab_size = int(cfg["vocab_size"])
    hidden_dim = int(cfg["intermediate_size"])
    max_pos = int(cfg.get("max_position_embeddings", 2048))
    max_seq = int(max_seq_len or min(max_pos, 2048))
    if max_seq <= 0 or max_seq > 32768:
        raise FrontendError(f"unsupported max_seq_len {max_seq}")

    bos = int(cfg.get("bos_token_id") if cfg.get("bos_token_id") is not None else 1)
    eos_raw = cfg.get("eos_token_id")
    eos = int(eos_raw[0] if isinstance(eos_raw, list) else (eos_raw if eos_raw is not None else 2))
    alt_eos = 0
    if isinstance(eos_raw, list) and len(eos_raw) > 1:
        alt_eos = int(eos_raw[1])
    elif eos == 2 and vocab_size > 151645:
        alt_eos = 151645
    # HuggingFace's default is true; an omitted flag with no lm_head is tied.
    tie = bool(cfg.get("tie_word_embeddings", True))

    inner = SafetensorsSource(directory)
    remap: dict[str, str] = {}
    for src_name in inner.names():
        canonical = _canonical_name(src_name)
        if canonical:
            remap[canonical] = src_name
    aliases: dict[str, str] = {}
    if OUTPUT not in remap:
        if tie:
            aliases[OUTPUT] = EMBED
            notes.append("lm_head.weight absent: tied to token embeddings (config says tied)")
        else:
            raise FrontendError(
                "lm_head.weight missing but tie_word_embeddings is false; refusing to "
                "silently alias the output head to the token embeddings"
            )
    if EMBED not in remap:
        raise FrontendError("model.embed_tokens.weight missing")
    has_qkv_bias = layer_names(0)["bq"] in remap
    if has_qkv_bias:
        notes.append("QKV bias detected (Qwen2-style); encoded in v3 flag bit0")

    tok_json = Path(tokenizer_path) if tokenizer_path else directory / "tokenizer.json"
    if not tok_json.is_file():
        raise FrontendError(
            f"tokenizer.json not found ({tok_json}); a single-file package needs an embedded vocabulary. "
            "Pass --tokenizer <tokenizer.json>."
        )
    vocab = from_hf_tokenizer_json(tok_json, vocab_size, bos, eos)
    if vocab.style == 2 and not any(b"<|im_end|>" == p for p in vocab.pieces[:vocab_size]):
        notes.append("tokenizer has no <|im_end|> special token; eos id drives stopping")

    spec = ModelSpec(
        name=name or str(cfg.get("_name_or_path") or directory.name),
        architecture=model_type or "llama",
        vocab_size=vocab_size,
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=max_seq,
        rms_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        rope_mode=1,
        bos_id=bos,
        eos_id=eos,
        alt_eos_id=alt_eos,
        tie_embeddings=OUTPUT in aliases,
        has_qkv_bias=has_qkv_bias,
        source_format="hf-safetensors",
    )
    return HfModel(spec=spec, source=RemappedSource(inner, remap, aliases), vocabulary=vocab, notes=notes)
