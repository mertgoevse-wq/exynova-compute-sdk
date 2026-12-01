"""End-to-end compilation pipeline: checkpoint -> IR -> plan -> single-file package."""

from __future__ import annotations

import hashlib
import json
import os
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .container import (
    ContainerInfo,
    Section,
    describe,
    read_container,
    write_container,
)
from .core_reader import read_core_config
from .frontends.gguf import FrontendError, load_gguf, resolve_gguf_shards
from .frontends.hf import HfModel, load_hf
from .ir import Graph
from .npu_lowering import plan_npu_lowering, write_npu_plan
from .plan import ExecutionPlan, NpuSegment, TargetProfile, load_npu_segments, partition
from .quant import QuantKind, QuantPolicy
from .spec import ModelSpec, build_graph, write_core_stream

COMPILER_NAME = "exynova-compile"
COMPILER_VERSION = "1.0.0"


class CompileError(RuntimeError):
    pass


@dataclass
class CompileResult:
    path: Path
    info: ContainerInfo
    manifest: dict
    plan: ExecutionPlan
    graph: Graph
    spec: ModelSpec
    stats: dict[str, object]


def _result_stats(
    *,
    source_kind: str,
    spec: ModelSpec,
    quant: dict,
    core_bytes_len: int,
    tok_bytes: bytes,
    write_info: dict,
    plan: ExecutionPlan,
    npu_segments: list[NpuSegment],
    notes: list[str],
    compression_ratio: float | None,
) -> dict:
    return {
        "source_kind": source_kind,
        "architecture": spec.architecture,
        "parameters": _model_parameters(spec),
        "quant": quant,
        "core_bytes": core_bytes_len,
        "tokenizer_bytes": len(tok_bytes),
        "output_bytes": write_info["bytes"],
        "sha256": write_info["sha256"],
        "file_sha256": write_info["file_sha256"],
        "compression_ratio": compression_ratio,
        "npu_status": plan.npu_status,
        "npu_segments": len(npu_segments),
        "segments": len(plan.segments),
        "notes": notes,
    }


def _utc_now() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch:
        return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat()
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_and_crc32_file(path: Path) -> tuple[str, int, int]:
    h = hashlib.sha256()
    crc = 0
    total = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
            crc = zlib.crc32(chunk, crc)
            total += len(chunk)
    return h.hexdigest(), crc & 0xFFFFFFFF, total


def _fingerprint_path(path: Path) -> tuple[str, int]:
    if path.is_dir():
        if (path / "config.json").is_file():
            h = hashlib.sha256()
            total = 0
            for p in sorted(path.glob("*.safetensors")):
                total += p.stat().st_size
                h.update(p.name.encode())
                h.update(bytes.fromhex(_sha256_file(p)))
            for extra in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
                fp = path / extra
                if fp.is_file():
                    h.update(extra.encode())
                    h.update(bytes.fromhex(_sha256_file(fp)))
            return h.hexdigest(), total
        shards = resolve_gguf_shards(path)
        h = hashlib.sha256()
        total = 0
        for shard in shards:
            total += shard.stat().st_size
            h.update(shard.name.encode("utf-8"))
            h.update(bytes.fromhex(_sha256_file(shard)))
        return h.hexdigest(), total
    if path.is_file() and path.suffix.lower() == ".gguf":
        try:
            shards = resolve_gguf_shards(path)
        except FrontendError:
            shards = [path]
        if len(shards) > 1:
            h = hashlib.sha256()
            total = 0
            for shard in shards:
                total += shard.stat().st_size
                h.update(shard.name.encode("utf-8"))
                h.update(bytes.fromhex(_sha256_file(shard)))
            return h.hexdigest(), total
    return _sha256_file(path), path.stat().st_size


def detect_source(path: Path) -> str:
    if path.is_dir() and (path / "config.json").is_file():
        return "hf-safetensors"
    if path.is_dir() and any(path.glob("*-of-*.gguf")):
        return "gguf"
    if path.is_file() and path.suffix.lower() == ".gguf":
        return "gguf"
    if path.is_file() and path.suffix.lower() == ".exyllm":
        return "exyllm-v3"
    raise CompileError(
        f"cannot detect model format for {path}: expected a directory with config.json + *.safetensors, "
        "a .gguf file (or split shard directory), or an .exyllm file"
    )


def _model_parameters(spec: ModelSpec) -> int:
    """Stored parameter count; a tied output head is not counted twice."""
    n = spec.vocab_size * spec.dim
    per_layer = (
        spec.dim
        + spec.dim * spec.dim
        + 2 * spec.kv_dim * spec.dim
        + spec.dim * spec.dim
        + spec.dim
        + 3 * spec.hidden_dim * spec.dim
    )
    if spec.has_qkv_bias:
        per_layer += spec.dim + 2 * spec.kv_dim
    head = 0 if spec.tie_embeddings else spec.vocab_size * spec.dim
    return n + spec.n_layers * per_layer + spec.dim + head


def _policy_from_v3(cfg) -> QuantPolicy:
    """Derive the actual v3 quantization instead of assuming the default policy."""
    body = cfg.quant
    embedding = QuantKind.F16 if cfg.fp16_embedding else QuantKind.F32
    if cfg.q8_head:
        head = QuantKind.Q8_0
    else:
        head = body
    return QuantPolicy(body=body, embedding=embedding, lm_head=head, norms=QuantKind.F32)


def _build_manifest(
    *,
    source_kind: str,
    source_path: Path,
    source_sha: str,
    source_bytes: int,
    spec: ModelSpec,
    notes: list[str],
    policy: QuantPolicy,
    core_bytes_len: int,
    core_sha256: str,
    core_stats: dict,
    tok_bytes: bytes,
    tok_style: int,
    tok_model: str,
    tok_vocab: int,
    graph: Graph,
    plan: ExecutionPlan,
    npu_segments: list[NpuSegment],
) -> dict:
    """One manifest builder for both fresh compiles and v3 repacks."""
    quant: dict[str, object] = {
        **policy.describe(),
        "core_bytes": core_bytes_len,
        "tensor_count": core_stats.get("tensor_count", 0),
        "flags": core_stats.get("flags", 0),
    }
    for key in ("actual_body", "actual_head_q8", "actual_embedding_f16"):
        if key in core_stats:
            quant[key] = core_stats[key]
    return {
        "format": "exyllm-v4",
        "created_utc": _utc_now(),
        "compiler": {"name": COMPILER_NAME, "version": COMPILER_VERSION},
        "source": {
            "kind": source_kind,
            # basename only: packages are shareable and must not leak local user paths
            "path": source_path.name,
            "sha256": source_sha,
            "bytes": source_bytes,
        },
        "model": {
            **spec.as_dict(),
            "parameters": _model_parameters(spec),
            "kv_cache_bytes_per_token": spec.n_layers * spec.kv_dim * 2 * 4,
            "notes": notes,
        },
        "quant": quant,
        "tokenizer": {
            "embedded": True,
            "style": tok_style,
            "model": tok_model,
            "vocab_size": tok_vocab,
            "bos_id": spec.bos_id,
            "eos_id": spec.eos_id,
        },
        "graph": graph.summary(),
        "plan": plan.as_dict(),
        "integrity": {
            "core_sha256": core_sha256,
            "tokenizer_sha256": hashlib.sha256(tok_bytes).hexdigest(),
            "plan_sha256": hashlib.sha256(plan.to_binary()).hexdigest(),
            "npu_sha256": [hashlib.sha256(s.blob).hexdigest() for s in npu_segments],
        },
    }


def compile_model(
    source_path: str | Path,
    output_path: str | Path,
    *,
    quant: str = "mixed",
    target: str = "sm-a566b",
    mode: str = "auto",
    npu: str = "auto",
    npu_dir: str | Path | None = None,
    max_seq_len: int | None = None,
    tokenizer_path: str | Path | None = None,
    name: str | None = None,
    gpu: bool | None = None,
    progress: Callable[[str], None] | None = None,
    verify: bool = True,
    npu_plan: str | Path | None = None,
) -> CompileResult:
    log = progress or (lambda _msg: None)
    src = Path(source_path)
    kind = detect_source(src)
    if kind == "exyllm-v3":
        return repack_v3(
            src,
            output_path,
            quant=quant,
            target=target,
            mode=mode,
            npu=npu,
            npu_dir=npu_dir,
            tokenizer_path=tokenizer_path,
            name=name,
            gpu=gpu,
            progress=progress,
            verify=verify,
        )

    policy = QuantPolicy.parse(quant)
    log(f"reading {kind} model from {src}")
    model: HfModel
    if kind == "hf-safetensors":
        model = load_hf(src, max_seq_len=max_seq_len, tokenizer_path=tokenizer_path, name=name)
    else:
        model = load_gguf(src, max_seq_len=max_seq_len, name=name)
    spec = model.spec

    log(
        f"lowering {spec.architecture}: {spec.n_layers} layers, dim {spec.dim}, "
        f"heads {spec.n_heads}/{spec.n_kv_heads}, vocab {spec.vocab_size}"
    )
    graph = build_graph(spec, policy)
    graph.validate()
    lowering = plan_npu_lowering(graph, model=spec.name)
    if npu_plan:
        write_npu_plan(lowering, npu_plan)
        log(f"wrote NPU lowering plan to {npu_plan}: {lowering.counts()}")

    npu_segments: list[NpuSegment] = []
    if npu_dir and npu != "off":
        npu_segments = load_npu_segments(npu_dir)
        log(f"packaging {len(npu_segments)} vendor NPU segment(s)")

    profile = _target_profile(target, gpu)
    if npu == "require" and not npu_segments:
        raise CompileError(
            f"NPU compilation required, but no ENN segments were provided ({profile.npu_reason})"
        )
    plan = partition(
        graph,
        profile,
        mode,
        quant_body=policy.body,
        npu_segments=npu_segments,
    )
    if npu == "off":
        plan.npu_status = "none"
        plan.npu_reason = "NPU disabled by --npu off"

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    core_tmp = out.with_suffix(out.suffix + ".core.tmp")
    log("emitting file-backed object stream")
    try:
        with core_tmp.open("wb") as core_handle:
            core_stats = write_core_stream(core_handle, spec, model.source, policy)
        core_bytes_len = int(core_stats["core_bytes"])
        core_sha256 = str(core_stats["core_sha256"])
        core_crc32 = int(core_stats["core_crc32"])

        tok_bytes = model.vocabulary.to_etok()
        plan_bytes = plan.to_binary()

        source_sha, source_bytes = _fingerprint_path(src)
        manifest = _build_manifest(
            source_kind=kind,
            source_path=src,
            source_sha=source_sha,
            source_bytes=source_bytes,
            spec=spec,
            notes=model.notes,
            policy=policy,
            core_bytes_len=core_bytes_len,
            core_sha256=core_sha256,
            core_stats=core_stats,
            tok_bytes=tok_bytes,
            tok_style=model.vocabulary.style,
            tok_model=model.vocabulary.model,
            tok_vocab=len(model.vocabulary.pieces),
            graph=graph,
            plan=plan,
            npu_segments=npu_segments,
        )
        manifest["npu_lowering"] = {
            "plan": str(npu_plan) if npu_plan else None,
            "executable": False,
            "counts": lowering.counts(),
            "vendor_compiler": "nncontainer-gen (NCP v26)",
        }

        # CORE is written last so the runtime can seek straight to it without a copy.
        sections = [Section("TOK", tok_bytes), Section("PLAN", plan_bytes)]
        sections.extend(Section(f"NPU{i}", seg.blob) for i, seg in enumerate(npu_segments))
        sections.append(Section("CORE", path=core_tmp, byte_length=core_bytes_len, crc32=core_crc32))

        log(f"writing {out}")
        write_info = write_container(out, manifest, sections)
    finally:
        core_tmp.unlink(missing_ok=True)

    info = read_container(out, verify=verify)
    if verify:
        if not info.verified:
            raise CompileError(f"container verification failed: {info.problems}")
        core_info = info.section("CORE")
        if core_info is None:
            raise CompileError("container has no CORE section")
        with out.open("rb") as handle:
            handle.seek(core_info.offset)
            cfg = read_core_config(handle.read(128))
        if cfg.vocab_size != spec.vocab_size or cfg.n_layers != spec.n_layers:
            raise CompileError("CORE section does not match the compiled spec")
        tok = info.read_section("TOK")
        if tok[:4] != b"ETOK":
            raise CompileError("TOK section has no ETOK magic")

    stats = _result_stats(
        source_kind=kind,
        spec=spec,
        quant=policy.describe(),
        core_bytes_len=core_bytes_len,
        tok_bytes=tok_bytes,
        write_info=write_info,
        plan=plan,
        npu_segments=npu_segments,
        notes=model.notes,
        compression_ratio=(source_bytes / write_info["bytes"]) if source_bytes else None,
    )
    return CompileResult(out, info, manifest, plan, graph, spec, stats)


def _target_profile(target: str, gpu: bool | None) -> TargetProfile:
    """Host/generic targets are CPU-only unless GPU use is explicit.

    ``gpu=None`` means "target default": the A56 profile has Vulkan hardware,
    while a desktop host is not assumed to have a Vulkan device (this Windows
    host does not). Pass ``gpu=True`` to plan an explicitly GPU-capable host.
    """
    target = target.lower()
    if target in ("sm-a566b", "a56", "exynos1580", "s5e8855"):
        return TargetProfile.a56(gpu_available=True if gpu is None else gpu)
    if target in ("host", "windows", "pc"):
        return TargetProfile.host(gpu_available=bool(gpu))
    if target in ("generic", "generic-arm64"):
        return TargetProfile(
            name="generic-arm64",
            soc="generic",
            gpu="Vulkan" if gpu else "none",
            npu="none",
            has_gpu=bool(gpu),
            npu_status="none",
            npu_reason="generic target: no NPU backend selected",
        )
    raise CompileError(f"unknown target {target!r} (expected sm-a566b|host|generic-arm64)")


def repack_v3(
    v3_path: str | Path,
    output_path: str | Path,
    *,
    quant: str = "mixed",
    target: str = "sm-a566b",
    mode: str = "auto",
    npu: str = "auto",
    npu_dir: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    name: str | None = None,
    gpu: bool | None = None,
    progress: Callable[[str], None] | None = None,
    verify: bool = True,
) -> CompileResult:
    """Wrap an existing v3 object stream + tokenizer into the single-file v4 format.

    The object stream is copied byte-for-byte (no requantization), so numerical
    behaviour is identical to the source; this is the migration path for the
    models already verified on the A56.
    """
    log = progress or (lambda _msg: None)
    src = Path(v3_path)
    with src.open("rb") as handle:
        head_bytes = handle.read(128)
    cfg = read_core_config(head_bytes)
    core_sha, core_crc, core_len = _sha256_and_crc32_file(src)
    log(f"repacking {src.name}: v{cfg.version}, {cfg.n_layers} layers, vocab {cfg.vocab_size}")

    tok_path = Path(tokenizer_path) if tokenizer_path else Path(str(src) + ".tok")
    if not tok_path.is_file():
        raise CompileError(
            f"tokenizer sidecar {tok_path} not found; pass --tokenizer for the single-file package"
        )
    tok_bytes = tok_path.read_bytes()
    if tok_bytes[:4] != b"ETOK":
        raise CompileError(f"{tok_path} is not an ETOK vocabulary")

    spec = ModelSpec(
        name=name or src.stem,
        architecture="llama",
        vocab_size=cfg.vocab_size,
        dim=cfg.dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        max_seq_len=cfg.max_seq_len,
        rms_eps=cfg.rms_eps,
        rope_theta=cfg.rope_theta,
        rope_mode=cfg.rope_mode,
        bos_id=cfg.bos_id,
        eos_id=cfg.eos_id,
        alt_eos_id=cfg.alt_eos_id,
        has_qkv_bias=cfg.has_qkv_bias,
        source_format="exyllm-v3",
    )
    if quant not in ("mixed", "auto"):
        raise CompileError(
            "repack preserves the v3 object stream byte-for-byte and cannot requantize; "
            "omit --quant or recompile from the original checkpoint"
        )
    policy = _policy_from_v3(cfg)
    graph = build_graph(spec, policy)
    graph.validate()
    npu_segments = load_npu_segments(npu_dir) if (npu_dir and npu != "off") else []
    profile = _target_profile(target, gpu)
    if npu == "require" and not npu_segments:
        raise CompileError(f"NPU compilation required, but no ENN segments were provided ({profile.npu_reason})")
    plan = partition(graph, profile, mode, quant_body=cfg.quant, npu_segments=npu_segments)
    plan_bytes = plan.to_binary()
    manifest = _build_manifest(
        source_kind="exyllm-v3",
        source_path=src,
        source_sha=core_sha,
        source_bytes=core_len,
        spec=spec,
        notes=["repacked from v3 without requantization"],
        policy=policy,
        core_bytes_len=core_len,
        core_sha256=core_sha,
        core_stats={
            "tensor_count": 0,
            "flags": cfg.flags,
            "actual_body": cfg.quant.value,
            "actual_head_q8": cfg.q8_head,
            "actual_embedding_f16": cfg.fp16_embedding,
        },
        tok_bytes=tok_bytes,
        tok_style=int.from_bytes(tok_bytes[20:24], "little"),
        tok_model="embedded",
        tok_vocab=cfg.vocab_size,
        graph=graph,
        plan=plan,
        npu_segments=npu_segments,
    )
    sections = [Section("TOK", tok_bytes), Section("PLAN", plan_bytes)]
    sections.extend(Section(f"NPU{i}", seg.blob) for i, seg in enumerate(npu_segments))
    sections.append(Section("CORE", path=src, byte_length=core_len, crc32=core_crc))
    out = Path(output_path)
    write_info = write_container(out, manifest, sections)
    info = read_container(out, verify=verify)
    if verify and not info.verified:
        raise CompileError(f"container verification failed: {info.problems}")
    stats = _result_stats(
        source_kind="exyllm-v3",
        spec=spec,
        quant=policy.describe(),
        core_bytes_len=core_len,
        tok_bytes=tok_bytes,
        write_info=write_info,
        plan=plan,
        npu_segments=npu_segments,
        notes=["byte-identical object stream"],
        compression_ratio=None,
    )
    return CompileResult(out, info, manifest, plan, graph, spec, stats)


def inspect(path: str | Path) -> dict[str, object]:
    info = read_container(path, verify=True)
    return describe(info)
