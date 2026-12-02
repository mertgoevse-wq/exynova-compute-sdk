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
    qwen35_layer_names,
)
from ..tokenizer import Vocabulary, from_hf_tokenizer_json, from_sentencepiece_model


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
    "model.language_model.embed_tokens.weight": EMBED,
    "model.norm.weight": OUTPUT_NORM,
    "model.language_model.norm.weight": OUTPUT_NORM,
    "lm_head.weight": OUTPUT,
}


def _canonical_name(hf_name: str) -> str | None:
    if hf_name in _HF_TO_CANONICAL:
        return _HF_TO_CANONICAL[hf_name]
    if hf_name.startswith("model.language_model.layers."):
        parts = hf_name.split(".")
        idx_pos = 3
    elif hf_name.startswith("model.layers."):
        parts = hf_name.split(".")
        idx_pos = 2
    else:
        return None
    try:
        idx = int(parts[idx_pos])
    except (IndexError, ValueError):
        return None
    rest = ".".join(parts[idx_pos + 1 :])
    names = qwen35_layer_names(idx)
    mapping = {
        "input_layernorm.weight": "attn_norm",
        "self_attn.q_proj.weight": "wq",
        "self_attn.k_proj.weight": "wk",
        "self_attn.v_proj.weight": "wv",
        "self_attn.q_proj.bias": "bq",
        "self_attn.k_proj.bias": "bk",
        "self_attn.v_proj.bias": "bv",
        "self_attn.o_proj.weight": "wo",
        "self_attn.q_norm.weight": "q_norm",
        "self_attn.k_norm.weight": "k_norm",
        "linear_attn.in_proj_qkv.weight": "in_proj_qkv",
        "linear_attn.in_proj_z.weight": "in_proj_z",
        "linear_attn.in_proj_b.weight": "in_proj_b",
        "linear_attn.in_proj_a.weight": "in_proj_a",
        "linear_attn.conv1d.weight": "conv1d",
        "linear_attn.dt_bias": "dt_bias",
        "linear_attn.A_log": "a_log",
        "linear_attn.norm.weight": "delta_norm",
        "linear_attn.out_proj.weight": "out_proj",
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


def _flatten_hf_config(cfg: dict) -> dict:
    """Flatten multimodal wrapper configs such as Qwen3_5ForConditionalGeneration."""
    text_cfg = cfg.get("text_config")
    if not isinstance(text_cfg, dict):
        return dict(cfg)
    flat = dict(cfg)
    flat.update(text_cfg)
    for k in ("architectures", "_name_or_path", "tie_word_embeddings", "bos_token_id", "eos_token_id"):
        if k not in text_cfg and k in cfg:
            flat[k] = cfg[k]
    if str(cfg.get("model_type", "")).lower() == "qwen3_5":
        flat["model_type"] = "qwen3_5"
    return flat


def _is_qwen35_config(flat: dict) -> bool:
    model_type = str(flat.get("model_type", "")).lower()
    archs = [str(a).lower() for a in flat.get("architectures") or []]
    return model_type in ("qwen3_5", "qwen3_5_text", "qwen35") or any(
        "qwen3_5" in a or "qwen35" in a for a in archs
    )


def from_hf_config(
    cfg: dict,
    *,
    max_seq_len: int | None = None,
    name: str | None = None,
    has_qkv_bias: bool = False,
    tie_embeddings: bool | None = None,
) -> ModelSpec:
    """Parse an HF config.json dict (including nested ``text_config``) into ``ModelSpec``."""
    flat = _flatten_hf_config(cfg)
    model_type = str(flat.get("model_type", "")).lower()
    archs = [str(a).lower() for a in flat.get("architectures") or []]
    is_qwen35 = _is_qwen35_config(flat)

    if not is_qwen35:
        if model_type not in ("llama", "qwen2", "mistral", "smollm2") and not any(
            a.startswith(("llamaforcausallm", "qwen2forcausallm", "mistralforcausallm")) for a in archs
        ):
            raise FrontendError(
                f"unsupported architecture {flat.get('model_type')!r}: the runtime currently executes "
                "RMSNorm+RoPE+GQA+SwiGLU decoders only (llama, qwen2, mistral, smollm2, qwen3_5)"
            )
        if model_type == "qwen3" or any("qwen3" in a for a in archs):
            raise FrontendError("Qwen3 QK-norm is not implemented by the runtime; refusing to drop it silently")

    act = str(flat.get("hidden_act", "silu")).lower()
    if act != "silu":
        raise FrontendError(f"unsupported activation {act!r}: runtime implements SwiGLU (silu) only")

    rope_scaling = flat.get("rope_scaling")
    if rope_scaling and not is_qwen35:
        raise FrontendError(
            f"unsupported rope_scaling {rope_scaling!r}: the runtime has fixed NeoX RoPE (no scaling)"
        )

    dim = int(flat["hidden_size"])
    n_heads = int(flat["num_attention_heads"])
    n_kv_heads = int(flat.get("num_key_value_heads", n_heads))
    raw_head_dim = flat.get("head_dim")
    if not is_qwen35 and raw_head_dim is not None and int(raw_head_dim) != dim // n_heads:
        raise FrontendError(
            f"head_dim {raw_head_dim} != hidden_size/heads ({dim}/{n_heads}); custom head_dim is unsupported"
        )
    attn_head_dim = int(raw_head_dim) if raw_head_dim is not None else (dim // n_heads if is_qwen35 else 0)

    n_layers = int(flat["num_hidden_layers"])
    vocab_size = int(flat["vocab_size"])
    hidden_dim = int(flat["intermediate_size"])
    max_pos = int(flat.get("max_position_embeddings", 2048))
    max_seq = int(max_seq_len or min(max_pos, 2048))
    if max_seq <= 0 or max_seq > 32768:
        raise FrontendError(f"unsupported max_seq_len {max_seq}")

    bos = int(flat.get("bos_token_id") if flat.get("bos_token_id") is not None else 1)
    eos_raw = flat.get("eos_token_id")
    eos = int(eos_raw[0] if isinstance(eos_raw, list) else (eos_raw if eos_raw is not None else 2))
    alt_eos = 0
    if isinstance(eos_raw, list) and len(eos_raw) > 1:
        alt_eos = int(eos_raw[1])
    elif eos == 2 and vocab_size > 151645:
        alt_eos = 151645
    tie = bool(flat.get("tie_word_embeddings", True)) if tie_embeddings is None else tie_embeddings

    rope_params = flat.get("rope_parameters") if isinstance(flat.get("rope_parameters"), dict) else {}
    rope_theta = float(flat.get("rope_theta") or rope_params.get("rope_theta") or 10000.0)
    partial_rotary = float(
        flat["partial_rotary_factor"]
        if flat.get("partial_rotary_factor") is not None
        else rope_params.get("partial_rotary_factor", 1.0)
    )

    layer_types: tuple[str, ...] = ()
    linear_conv_kernel_dim = int(flat.get("linear_conv_kernel_dim", 4))
    linear_num_key_heads = int(flat.get("linear_num_key_heads", 0))
    linear_num_value_heads = int(flat.get("linear_num_value_heads", 0))
    linear_key_head_dim = int(flat.get("linear_key_head_dim", 0))
    linear_value_head_dim = int(flat.get("linear_value_head_dim", 0))
    attn_output_gate = bool(flat.get("attn_output_gate", is_qwen35))
    qk_norm = bool(flat.get("qk_norm", is_qwen35))

    if is_qwen35:
        raw_lt = flat.get("layer_types")
        if raw_lt is not None:
            if not isinstance(raw_lt, list) or len(raw_lt) != n_layers:
                raise FrontendError(f"layer_types must have length {n_layers}, got {raw_lt!r}")
            for lt in raw_lt:
                if lt not in ("linear_attention", "full_attention"):
                    raise FrontendError(f"unsupported Qwen3.5 layer_type {lt!r}")
            layer_types = tuple(str(lt) for lt in raw_lt)
        else:
            interval = int(flat.get("full_attention_interval", 4))
            layer_types = tuple(
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(n_layers)
            )
        eff_hd = attn_head_dim or (dim // n_heads)
        if linear_num_key_heads <= 0:
            linear_num_key_heads = n_kv_heads
        if linear_num_value_heads <= 0:
            linear_num_value_heads = n_heads
        if linear_key_head_dim <= 0:
            linear_key_head_dim = eff_hd
        if linear_value_head_dim <= 0:
            linear_value_head_dim = eff_hd

    return ModelSpec(
        name=name or str(flat.get("_name_or_path") or "model"),
        architecture="qwen3_5" if is_qwen35 else (model_type or "llama"),
        vocab_size=vocab_size,
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=max_seq,
        rms_eps=float(flat.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        rope_mode=1,
        bos_id=bos,
        eos_id=eos,
        alt_eos_id=alt_eos,
        tie_embeddings=tie,
        has_qkv_bias=has_qkv_bias,
        source_format="hf-safetensors",
        attn_head_dim=attn_head_dim if is_qwen35 else 0,
        layer_types=layer_types,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        attn_output_gate=attn_output_gate,
        partial_rotary_factor=partial_rotary,
        qk_norm=qk_norm,
    )


def inspect_hf(directory: str | Path) -> dict[str, object]:
    directory = Path(directory)
    cfg = _flatten_hf_config(_read_config(directory))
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
    flat = _flatten_hf_config(cfg)
    notes: list[str] = []

    spec = from_hf_config(
        flat,
        max_seq_len=max_seq_len,
        name=name or str(flat.get("_name_or_path") or directory.name),
    )
    tie = bool(flat.get("tie_word_embeddings", True))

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
    if spec.is_hybrid:
        notes.append(
            f"Qwen3.5 hybrid: {spec.n_linear_layers} linear_attention + "
            f"{spec.n_full_layers} full_attention layers"
        )

    tok_json = Path(tokenizer_path) if tokenizer_path else directory / "tokenizer.json"
    if tok_json.is_file() and tok_json.suffix.lower() == ".model":
        vocab = from_sentencepiece_model(tok_json, spec.vocab_size, spec.bos_id, spec.eos_id)
    elif tok_json.is_file():
        vocab = from_hf_tokenizer_json(tok_json, spec.vocab_size, spec.bos_id, spec.eos_id)
    elif tokenizer_path is None and (directory / "tokenizer.model").is_file():
        vocab = from_sentencepiece_model(directory / "tokenizer.model", spec.vocab_size, spec.bos_id, spec.eos_id)
    else:
        raise FrontendError(
            f"tokenizer.json not found ({tok_json}); a single-file package needs an embedded vocabulary. "
            "Pass --tokenizer <tokenizer.json>."
        )
    if vocab.style == 2 and not any(b"<|im_end|>" == p for p in vocab.pieces[: spec.vocab_size]):
        notes.append("tokenizer has no <|im_end|> special token; eos id drives stopping")

    spec = ModelSpec(
        name=spec.name,
        architecture=spec.architecture,
        vocab_size=spec.vocab_size,
        dim=spec.dim,
        hidden_dim=spec.hidden_dim,
        n_layers=spec.n_layers,
        n_heads=spec.n_heads,
        n_kv_heads=spec.n_kv_heads,
        max_seq_len=spec.max_seq_len,
        rms_eps=spec.rms_eps,
        rope_theta=spec.rope_theta,
        rope_mode=spec.rope_mode,
        bos_id=spec.bos_id,
        eos_id=spec.eos_id,
        alt_eos_id=spec.alt_eos_id,
        tie_embeddings=OUTPUT in aliases,
        has_qkv_bias=has_qkv_bias,
        source_format="hf-safetensors",
        attn_head_dim=spec.attn_head_dim,
        layer_types=spec.layer_types,
        linear_conv_kernel_dim=spec.linear_conv_kernel_dim,
        linear_num_key_heads=spec.linear_num_key_heads,
        linear_num_value_heads=spec.linear_num_value_heads,
        linear_key_head_dim=spec.linear_key_head_dim,
        linear_value_head_dim=spec.linear_value_head_dim,
        attn_output_gate=spec.attn_output_gate,
        partial_rotary_factor=spec.partial_rotary_factor,
        qk_norm=spec.qk_norm,
    )
    return HfModel(spec=spec, source=RemappedSource(inner, remap, aliases), vocabulary=vocab, notes=notes)
