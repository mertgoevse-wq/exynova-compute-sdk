"""``exynova-compile`` command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .container import ContainerError, read_container, describe
from .core_reader import CoreFormatError, read_core_config
from .pipeline import CompileError, compile_model, inspect, repack_v3
from .plan import NPU_STATUS_ENUM


def _human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.2f} GiB"


def _print_compile(result, json_out: bool) -> None:
    s = result.stats
    if json_out:
        print(json.dumps({"ok": True, **s, "path": str(result.path), "manifest": result.manifest}, indent=2))
        return
    print(f"compiled {result.spec.name}")
    print(f"  architecture : {s['architecture']} ({s['parameters']:,} parameters)")
    print(f"  quantization : {s['quant']}")
    print(f"  source       : {s['source_kind']} ({_human_bytes(result.manifest['source']['bytes'])})")
    print(f"  output       : {result.path} ({_human_bytes(s['output_bytes'])})")
    if s.get("compression_ratio"):
        print(f"  compression  : {s['compression_ratio']:.2f}x vs source")
    print(f"  content sha  : {s['sha256']} (bytes before trailing digest)")
    print(f"  file sha256  : {s['file_sha256']}")
    lowering = result.manifest.get("npu_lowering") or {}
    if lowering.get("counts"):
        counts = lowering["counts"]
        print(
            f"  NPU lowering : {lowering.get('plan') or '(not written)'} — "
            f"{counts.get('decomposed', 0)} decomposed, "
            f"{counts.get('vendor_required', 0)} vendor_required"
        )
    plan = result.plan
    gpu_nodes = sum(seg.node_count for seg in plan.segments if seg.backend == "GPU_VULKAN")
    cpu_nodes = sum(seg.node_count for seg in plan.segments if seg.backend != "GPU_VULKAN")
    print(f"  graph        : {plan.node_count} nodes, {len(plan.segments)} segments "
          f"({gpu_nodes} GPU / {cpu_nodes} CPU), ~{plan.total_flops / 1e6:.1f} MFLOP/token")
    print(f"  NPU          : {plan.npu_status} — {plan.npu_reason}")
    for note in s.get("notes") or []:
        print(f"  note         : {note}")
    if result.info.problems:
        print(f"  WARNING      : {result.info.problems}")


def _print_inspect(info: dict, json_out: bool) -> None:
    if json_out:
        print(json.dumps(info, indent=2))
        return
    model = info["model"]
    plan = info.get("plan", {})
    print(f"{info['path']}")
    print(f"  format    : {info['format']} v{info['version']}  ({_human_bytes(info['bytes'])})")
    print(f"  content sha: {info['sha256']} (bytes before trailing digest)")
    print(f"  file sha256: {info.get('file_sha256', '')}  verified={info['verified']}")
    print(f"  model     : {model.get('name')} ({model.get('architecture')}, {model.get('layers')} layers, "
          f"dim {model.get('dim')}, vocab {model.get('vocab_size')}, "
          f"{model.get('parameters', 0):,} params)")
    print(f"  quant     : {info['quant']}")
    print(f"  tokenizer : embedded, {info.get('tokenizer', {}).get('vocab_size')} entries")
    print(f"  plan      : {plan.get('node_count', 0)} nodes, {len(plan.get('segments', []))} segments, "
          f"{plan.get('op_counts')}")
    npu = plan.get("npu", {})
    print(f"  NPU       : {npu.get('status')} — {npu.get('reason')}")
    print("  sections  : " + ", ".join(f"{s['name']}({_human_bytes(s['bytes'])})" for s in info["sections"]))
    if info.get("problems"):
        print("  problems  : " + "; ".join(info["problems"]))


def _run_compile(args, *, force_repack: bool) -> int:
    gpu = None if not (args.gpu or args.no_gpu) else bool(args.gpu)
    common = dict(
        target=args.target,
        mode=args.mode,
        npu=args.npu,
        npu_dir=args.npu_segments,
        tokenizer_path=args.tokenizer,
        name=args.name,
        gpu=gpu,
        progress=(None if args.quiet else (lambda m: print(f"  · {m}", file=sys.stderr))),
        verify=not args.no_verify,
        npu_plan=args.npu_plan,
    )
    if force_repack:
        result = repack_v3(args.source, args.output, **common)
    else:
        result = compile_model(
            args.source,
            args.output,
            quant=args.quant,
            max_seq_len=args.max_seq_len,
            **common,
        )
    _print_compile(result, args.json)
    return 0


def _cmd_compile(args) -> int:
    return _run_compile(args, force_repack=args.from_exyllm)


def _cmd_repack(args) -> int:
    return _run_compile(args, force_repack=True)


def _cmd_inspect(args) -> int:
    info = inspect(args.model)
    _print_inspect(info, args.json)
    return 0 if info.get("verified") else 2


def _cmd_verify(args) -> int:
    info = read_container(args.model, verify=True)
    problems = list(info.problems)
    try:
        core = info.read_section("CORE")
        cfg = read_core_config(core)
    except (ContainerError, CoreFormatError) as exc:
        problems.append(f"CORE: {exc}")
        cfg = None
    try:
        tok = info.read_section("TOK")
        if tok[:4] != b"ETOK":
            problems.append("TOK: missing ETOK magic")
    except ContainerError as exc:
        problems.append(f"TOK: {exc}")
    ok = not problems
    payload = {
        "ok": ok,
        "path": str(info.path),
        "sha256": info.sha256,
        "file_sha256": info.file_sha256,
        "bytes": info.file_size,
        "problems": problems,
        "core": None
        if cfg is None
        else {
            "version": cfg.version,
            "layers": cfg.n_layers,
            "dim": cfg.dim,
            "vocab": cfg.vocab_size,
            "quant": cfg.quant.value,
            "max_seq_len": cfg.max_seq_len,
        },
        "sections": [s.name for s in info.sections],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"{'OK' if ok else 'FAILED'}: {info.path}")
        print(f"  content sha {info.sha256}  (bytes before trailing digest)")
        print(f"  file sha256 {info.file_sha256}  ({_human_bytes(info.file_size)})")
        if cfg:
            print(f"  core   v{cfg.version} {cfg.n_layers}x{cfg.dim} vocab {cfg.vocab_size} quant {cfg.quant.value}")
        for p in problems:
            print(f"  problem: {p}")
    return 0 if ok else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="exynova-compile",
        description=(
            "Compile a HuggingFace/GGUF LLM into one ExyNova .exyllm v4 file "
            "(weights + tokenizer + execution plan + integrity) for GPU/NPU execution."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser, *, quant: bool = True) -> None:
        sp.add_argument("-o", "--output", required=True, type=Path)
        sp.add_argument("--target", default="sm-a566b", help="sm-a566b | host | generic-arm64")
        sp.add_argument("--mode", default="auto", choices=["auto", "cpu", "gpu", "hybrid"])
        sp.add_argument("--npu", default="auto", choices=["auto", "off", "require"])
        sp.add_argument("--npu-segments", type=Path, help="directory with npu_segments.json + .nnc payloads")
        sp.add_argument("--name", help="model name recorded in the manifest")
        gpu_group = sp.add_mutually_exclusive_group()
        gpu_group.add_argument(
            "--gpu", action="store_true", help="explicitly plan GPU for host/generic targets"
        )
        gpu_group.add_argument(
            "--no-gpu", action="store_true", help="plan for CPU-only execution"
        )
        sp.add_argument("--npu-plan", type=Path, help="write the honest NPU lowering plan JSON")
        sp.add_argument("--no-verify", action="store_true")
        sp.add_argument("--json", action="store_true")
        sp.add_argument("--quiet", action="store_true")
        if quant:
            sp.add_argument("--quant", default="mixed", choices=["mixed", "q4_0", "q8_0", "f16", "f32"])

    c = sub.add_parser("compile", help="compile an HF directory or GGUF file")
    c.add_argument("source", type=Path)
    add_common(c)
    c.add_argument("--max-seq-len", type=int, default=None)
    c.add_argument("--tokenizer", type=Path, help="tokenizer.json to embed")
    c.add_argument("--from-exyllm", action="store_true", help="source is a v3 .exyllm file")
    c.set_defaults(func=_cmd_compile)

    r = sub.add_parser("repack", help="wrap a v3 .exyllm + .tok into single-file v4")
    r.add_argument("source", type=Path)
    add_common(r, quant=False)
    r.add_argument("--tokenizer", type=Path, help="ETOK sidecar (default: <model>.exyllm.tok)")
    r.set_defaults(func=_cmd_repack)

    i = sub.add_parser("inspect", help="print the manifest, plan and NPU status")
    i.add_argument("model", type=Path)
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=_cmd_inspect)

    v = sub.add_parser("verify", help="verify hashes, sections and the embedded core")
    v.add_argument("model", type=Path)
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=_cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (CompileError, ContainerError, CoreFormatError, ValueError, OSError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
