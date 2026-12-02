"""End-to-end compilation pipeline: checkpoint -> IR -> plan -> single-file package."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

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
from .npu_tflite import emit_npu_tflite_subgraph, inspect_npu_bundle_segment
from .plan import (
    NPU_STATUS_ENUM,
    ExecutionPlan,
    NpuSegment,
    TargetProfile,
    load_npu_segments,
    partition,
)
from .quant import QuantKind, QuantPolicy
from .qwen35_runtime import Q35HFormatError, parse_q35h_section, serialize_q35h_section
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


def _source_date_epoch() -> int | None:
    raw = os.environ.get("SOURCE_DATE_EPOCH")
    if raw is None or not raw.strip():
        return None
    return int(raw.strip())


def _utc_now() -> str:
    epoch = _source_date_epoch()
    if epoch is not None:
        return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()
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
    if spec.is_hybrid:
        total = n + spec.dim + (0 if spec.tie_embeddings else spec.vocab_size * spec.dim)
        k_tot = spec.linear_key_dim
        v_tot = spec.linear_value_dim
        qkv_tot = 2 * k_tot + v_tot
        q_rows = 2 * spec.q_dim if spec.attn_output_gate else spec.q_dim
        for lt in spec.resolved_layer_types:
            mlp_and_norms = 2 * spec.dim + 3 * spec.hidden_dim * spec.dim
            if lt == "linear_attention":
                lin = (
                    qkv_tot * spec.dim
                    + v_tot * spec.dim
                    + 2 * spec.linear_num_value_heads * spec.dim
                    + qkv_tot * spec.linear_conv_kernel_dim
                    + 2 * spec.linear_num_value_heads
                    + spec.linear_value_head_dim
                    + spec.dim * v_tot
                )
                total += mlp_and_norms + lin
            else:
                attn = (
                    q_rows * spec.dim
                    + 2 * spec.kv_dim * spec.dim
                    + spec.dim * spec.q_dim
                    + (2 * spec.head_dim if spec.qk_norm else 0)
                )
                total += mlp_and_norms + attn
        return total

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
        # CORE never exists as one in-memory bytes object: fresh compiles stage it
        # tensor-by-tensor in *.core.tmp, repacks stream the v3 file directly, and
        # write_container() copies the section from that path into the container.
        "core_emitter": {"file_backed": True, "section_source": "path"},
        "created_utc": _utc_now(),
        "compiler": {"name": COMPILER_NAME, "version": COMPILER_VERSION},
        "source": {
            "kind": source_kind,
            # basename only: packages are shareable and must not leak local user paths
            "path": Path(source_path).name or str(source_path),
            "sha256": source_sha,
            "bytes": source_bytes,
        },
        "model": {
            **spec.as_dict(),
            "parameters": _model_parameters(spec),
            "kv_cache_bytes_per_token": spec.n_full_layers * spec.kv_dim * 2 * 4,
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


def _emit_npu_lowering_artifacts(
    graph: Graph,
    model_name: str,
    *,
    npu_plan: str | Path | None,
    npu_tflite: str | Path | None,
    log: Callable[[str], None],
) -> dict[str, object]:
    """Emit optional NPU lowering JSON plan / TFLite v3 subgraph (never executable)."""
    lowering = plan_npu_lowering(graph, model=model_name)
    if npu_plan:
        write_npu_plan(lowering, npu_plan)
        log(f"wrote NPU lowering plan to {npu_plan}: {lowering.counts()}")

    reproducible = _source_date_epoch() is not None
    entry: dict[str, object] = {
        "plan": (Path(npu_plan).name if reproducible else str(npu_plan)) if npu_plan else None,
        "executable": False,
        "counts": lowering.counts(),
        "vendor_compiler": "nncontainer-gen (NCP v26)",
    }
    if npu_tflite:
        tflite_info = emit_npu_tflite_subgraph(lowering, npu_tflite, graph=graph)
        log(
            f"wrote NPU TFLite subgraph to {npu_tflite}: "
            f"{tflite_info['op_count']} ops (executable=False)"
        )
        entry["tflite"] = {
            "path": Path(tflite_info["path"]).name if reproducible else tflite_info["path"],
            "sha256": tflite_info["sha256"],
            "op_count": tflite_info["op_count"],
            "executable": False,
        }
    return entry


def compile_model(
    source_path: str | Path,
    output_path: str | Path,
    *,
    quant: str = "mixed",
    layer_quant: str | Sequence[str] | None = None,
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
    npu_tflite: str | Path | None = None,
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
            npu_plan=npu_plan,
            npu_tflite=npu_tflite,
        )

    policy = QuantPolicy.parse(quant, layer_quant=layer_quant)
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
    npu_lowering_entry = _emit_npu_lowering_artifacts(
        graph,
        spec.name,
        npu_plan=npu_plan,
        npu_tflite=npu_tflite,
        log=log,
    )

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
        if spec.is_hybrid:
            q35h_blob, core_stats = serialize_q35h_section(spec, model.source, policy)
            core_tmp.write_bytes(q35h_blob)
            weight_section_name = "Q35H"
        else:
            with core_tmp.open("wb") as core_handle:
                core_stats = write_core_stream(core_handle, spec, model.source, policy)
            weight_section_name = "CORE"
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
        manifest["npu_lowering"] = npu_lowering_entry
        if spec.is_hybrid:
            manifest["integrity"]["q35h_sha256"] = core_sha256

        # Weight section is written last so the runtime can seek straight to it without a copy.
        sections = [Section("TOK", tok_bytes), Section("PLAN", plan_bytes)]
        sections.extend(Section(f"NPU{i}", seg.blob) for i, seg in enumerate(npu_segments))
        sections.append(Section(weight_section_name, path=core_tmp, byte_length=core_bytes_len, crc32=core_crc32))

        log(f"writing {out}")
        write_info = write_container(out, manifest, sections)
    finally:
        core_tmp.unlink(missing_ok=True)

    info = read_container(out, verify=verify)
    if verify:
        if not info.verified:
            raise CompileError(f"container verification failed: {info.problems}")
        if spec.is_hybrid:
            q35h_info = info.section("Q35H")
            if q35h_info is None:
                raise CompileError("hybrid container has no Q35H section")
            try:
                q35_model = parse_q35h_section(info.read_section("Q35H"), name=spec.name)
            except Q35HFormatError as exc:
                raise CompileError(f"Q35H verification failed: {exc}") from exc
            if q35_model.spec.vocab_size != spec.vocab_size or q35_model.spec.n_layers != spec.n_layers:
                raise CompileError("Q35H section does not match the compiled spec")
        else:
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
    npu_plan: str | Path | None = None,
    npu_tflite: str | Path | None = None,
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
    npu_lowering_entry = _emit_npu_lowering_artifacts(
        graph,
        spec.name,
        npu_plan=npu_plan,
        npu_tflite=npu_tflite,
        log=log,
    )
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
    manifest["npu_lowering"] = npu_lowering_entry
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


def bundle_npu_hybrid(
    v4_model_path: str | Path,
    npu_segments_paths: Sequence[str | Path] | str | Path,
    output_path: str | Path,
    *,
    verify: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Bundle 1..N validated ``.nnc``/``.tflite`` payloads into an existing ``.exyllm`` v4 container.

    Preserves ``CORE`` and ``TOK`` byte-for-byte (zero weight re-encoding or
    transpose), embeds validated segments as ``NPU0``..``NPU{k-1}``, sets
    ``plan.npu.status = "packaged"`` when verified ``ENNC`` payloads are
    present, and records ``manifest["hybrid_pipeline"]`` while keeping
    ``llm_npu_codegen: "BLOCKED"``.
    """
    log = progress or (lambda _msg: None)
    if isinstance(npu_segments_paths, (str, Path)):
        seg_paths = [Path(npu_segments_paths)]
    else:
        seg_paths = [Path(p) for p in npu_segments_paths]
    if not seg_paths:
        raise CompileError("at least one NPU segment (.nnc or .tflite) is required")
    if len(seg_paths) > 10:
        raise CompileError("at most 10 NPU segments can be bundled (sections NPU0..NPU9)")

    segment_records: list[dict[str, Any]] = []
    segment_blobs: list[bytes] = []
    for seg_path in seg_paths:
        seg_info = inspect_npu_bundle_segment(seg_path)
        segment_records.append(seg_info)
        segment_blobs.append(seg_path.read_bytes())
        log(f"validated {seg_info['magic']} segment {seg_path.name} ({seg_info['bytes']} B)")

    src_path = Path(v4_model_path)
    src_info = read_container(src_path, verify=True)
    if not src_info.verified:
        raise CompileError(f"{src_path}: source v4 container failed verification: {src_info.problems}")
    core_sec = src_info.section("CORE")
    if core_sec is None:
        raise CompileError(f"{src_path}: source container has no CORE section")
    tok_bytes = src_info.read_section("TOK")
    if tok_bytes[:4] != b"ETOK":
        raise CompileError(f"{src_path}: TOK section has no ETOK magic")
    plan_bytes = bytearray(src_info.read_section("PLAN"))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    core_tmp = out.with_suffix(out.suffix + ".core.tmp")
    try:
        core_crc = 0
        core_hasher = hashlib.sha256()
        remaining = core_sec.length
        with src_path.open("rb") as src_f, core_tmp.open("wb") as dst_f:
            src_f.seek(core_sec.offset)
            while remaining > 0:
                chunk = src_f.read(min(4 * 1024 * 1024, remaining))
                if not chunk:
                    raise CompileError(f"{src_path}: truncated CORE section")
                dst_f.write(chunk)
                core_hasher.update(chunk)
                core_crc = zlib.crc32(chunk, core_crc)
                remaining -= len(chunk)
        core_crc &= 0xFFFFFFFF
        if core_crc != core_sec.crc32:
            raise CompileError(f"{src_path}: CORE section CRC32 mismatch")
        core_sha256 = core_hasher.hexdigest()

        manifest = copy.deepcopy(src_info.manifest)
        if _source_date_epoch() is not None:
            manifest["created_utc"] = _utc_now()
            src_meta = manifest.get("source")
            if isinstance(src_meta, dict) and src_meta.get("path"):
                src_meta["path"] = Path(str(src_meta["path"])).name or str(src_meta["path"])
        plan_dict = manifest.setdefault("plan", {})
        npu_dict = plan_dict.setdefault("npu", {})
        has_ennc = any(seg["magic"] == "ENNC" for seg in segment_records)
        if has_ennc:
            npu_status = "packaged"
            npu_reason = (
                "NPU segments are vendor-compiled .nnc (ENNC) payloads embedded in this container. "
                "They are packaged alongside the GPU/CPU LLM core; arbitrary LLM NPU codegen "
                "(BLK-05) remains blocked without nncontainer-gen."
            )
        else:
            npu_status = "blocked"
            npu_reason = (
                "TFLite (TFL3) subgraph(s) embedded in this container; executable ENN_NPU .nnc "
                "compilation remains blocked without nncontainer-gen (NCP v26)."
            )
        npu_dict["status"] = npu_status
        npu_dict["reason"] = npu_reason
        npu_dict["packaged_segments"] = [
            {
                "name": seg["name"],
                "bytes": seg["bytes"],
                "layer": -1,
                "ops": seg["kind"],
                "magic": seg["magic"],
                "sha256": seg["sha256"],
            }
            for seg in segment_records
        ]

        if plan_bytes[:4] == b"EXEP" and len(plan_bytes) >= 56:
            struct.pack_into("<I", plan_bytes, 20, len(segment_records))
            struct.pack_into("<H", plan_bytes, 32, NPU_STATUS_ENUM.get(npu_status, 0))
        plan_blob = bytes(plan_bytes)

        integrity = manifest.setdefault("integrity", {})
        integrity["core_sha256"] = core_sha256
        integrity["tokenizer_sha256"] = hashlib.sha256(tok_bytes).hexdigest()
        integrity["plan_sha256"] = hashlib.sha256(plan_blob).hexdigest()
        integrity["npu_sha256"] = [seg["sha256"] for seg in segment_records]

        model_info = manifest.get("model", {})
        quant_info = manifest.get("quant", {})
        target_info = plan_dict.get("target", {})
        hybrid_pipeline = {
            "format": "exynova-hybrid-pipeline-1",
            "stage_order": [
                {
                    "stage": 0,
                    "name": "npu_segments",
                    "backend": "NPU_ENN",
                    "sections": [f"NPU{i}" for i in range(len(segment_records))],
                    "executable": has_ennc,
                },
                {
                    "stage": 1,
                    "name": "llm_core",
                    "backend": "GPU_VULKAN" if target_info.get("gpu_available") else "CPU_NEON",
                    "section": "CORE",
                    "executable": True,
                },
            ],
            "npu_segments": [
                {
                    "section": f"NPU{i}",
                    "name": seg["name"],
                    "filename": seg["filename"],
                    "magic": seg["magic"],
                    "kind": seg["kind"],
                    "bytes": seg["bytes"],
                    "sha256": seg["sha256"],
                }
                for i, seg in enumerate(segment_records)
            ],
            "gpu_llm_core": {
                "architecture": model_info.get("architecture"),
                "layers": model_info.get("layers"),
                "dim": model_info.get("dim"),
                "vocab_size": model_info.get("vocab_size"),
                "quant_body": quant_info.get("body"),
                "quant_lm_head": quant_info.get("lm_head"),
                "target": target_info.get("target"),
                "gpu": target_info.get("gpu"),
                "gpu_available": bool(target_info.get("gpu_available", False)),
                "core_sha256": core_sha256,
                "core_bytes": core_sec.length,
            },
            "llm_npu_codegen": "BLOCKED",
            "llm_npu_codegen_reason": (
                "BLK-05: arbitrary transformer matmul/attention NPU codegen requires closed "
                "nncontainer-gen (NCP v26)."
            ),
        }
        manifest["hybrid_pipeline"] = hybrid_pipeline

        sections = [Section("TOK", tok_bytes), Section("PLAN", plan_blob)]
        sections.extend(Section(f"NPU{i}", blob) for i, blob in enumerate(segment_blobs))
        sections.append(
            Section("CORE", path=core_tmp, byte_length=core_sec.length, crc32=core_crc)
        )

        log(f"writing hybrid bundle {out}")
        write_info = write_container(out, manifest, sections)
    finally:
        core_tmp.unlink(missing_ok=True)

    info = read_container(out, verify=verify)
    if verify:
        if not info.verified:
            raise CompileError(f"container verification failed: {info.problems}")
        if info.section("CORE") is None:
            raise CompileError("hybrid bundle has no CORE section")
        if info.read_section("TOK")[:4] != b"ETOK":
            raise CompileError("hybrid bundle TOK section has no ETOK magic")

    return {
        "ok": True,
        "path": str(out),
        "bytes": write_info["bytes"],
        "sha256": write_info["sha256"],
        "file_sha256": write_info["file_sha256"],
        "verified": info.verified,
        "sections": [s.name for s in info.sections],
        "npu_status": npu_status,
        "npu_segments": hybrid_pipeline["npu_segments"],
        "hybrid_pipeline": hybrid_pipeline,
        "manifest": info.manifest,
    }


def inspect(path: str | Path) -> dict[str, object]:
    info = read_container(path, verify=True)
    return describe(info)
