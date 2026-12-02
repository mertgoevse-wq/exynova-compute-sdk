#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""ExyNova ONNX bridge CLI.

Commands
--------
inspect <model.onnx>   decode the graph and print a summary (+ static shapes)
plan    <model.onnx>   partition onto NPU / GPU / CPU and print the plan
compile <model.onnx>   write a deterministic ``.exynn`` plan container
zoo                    list the curated permissive ONNX model zoo

Examples
--------
    python tools/exynova_onnx.py inspect mobilenetv3.onnx --json
    python tools/exynova_onnx.py plan mobilenetv3.onnx --json --out plan.exynn
    python tools/exynova_onnx.py compile mobilenetv3.onnx -o mobilenetv3.exynn
    python tools/exynova_onnx.py zoo --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.exynova_compile.onnx_bridge import (  # noqa: E402
    OnnxError,
    build_plan,
    infer_shapes,
    load_model_zoo,
    read_onnx,
    validate_model_zoo,
    write_exynn_plan,
)


def _print(payload: dict, as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print("\n".join(lines))


def cmd_inspect(args: argparse.Namespace) -> int:
    model = read_onnx(args.model)
    shapes, _, _ = infer_shapes(model)
    summary = model.summary()
    summary["inferred_tensors"] = {
        name: shape for name, shape in sorted(shapes.items()) if shape is not None
    }
    lines = [
        f"ONNX {summary['file']}  ({summary['size_bytes']} bytes, sha256 {summary['sha256'][:16]}…)",
        f"  ir_version={summary['ir_version']} opset={summary['opset']} producer={summary['producer']!r}",
        f"  graph={summary['graph']!r} nodes={summary['nodes']} initializers={summary['initializers']}",
        f"  parameters={summary['parameters']:,} weight_bytes={summary['weight_bytes']:,}",
        f"  inputs={summary['inputs']}",
        f"  outputs={summary['outputs']}",
        "  ops: " + ", ".join(f"{k}×{v}" for k, v in summary["node_types"].items()),
    ]
    if args.verbose:
        for name, shape in sorted(shapes.items()):
            if shape is not None:
                lines.append(f"    {name}: {shape}")
    _print(summary, args.json, lines)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    model = read_onnx(args.model)
    plan = build_plan(model)
    if args.out:
        write_exynn_plan(plan, args.out)
    summary = plan["summary"]
    lines = [
        f"Plan for {plan['source']['file']}  ({plan['source']['sha256'][:16]}…)",
        f"  nodes: {plan['graph']['nodes']}  weights: {plan['graph']['weight_bytes']:,} B",
        f"  target PU: {summary['nodes_by_target_pu']}",
        f"  runtime today: {summary['nodes_by_runtime_backend']}",
        f"  FLOPs: {summary['total_flops']:,}  NPU structural share: {summary['npu_structural_flop_share']:.1%}",
        f"  NPU executable: {plan['status']['npu_executable']}  isa_verified: {plan['status']['isa_verified']}",
        f"  blocker: {plan['status']['blocker']} — {plan['status']['reason']}",
    ]
    if args.verbose:
        for node in plan["nodes"]:
            lines.append(
                f"    [{node['index']:>3}] {node['op']:<22} target={node['target_pu']:<3} "
                f"runtime={node['runtime_backend']:<10} flops={node['flops']:,}"
            )
    if args.out:
        lines.append(f"  wrote {args.out}")
    _print(plan, args.json, lines)
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    model = read_onnx(args.model)
    plan = build_plan(model)
    write_exynn_plan(plan, args.output)
    if args.json:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    else:
        print(
            f"wrote {args.output}  nodes={plan['graph']['nodes']} "
            f"target={plan['summary']['nodes_by_target_pu']} "
            f"npu_executable={plan['status']['npu_executable']}"
        )
    return 0


def cmd_zoo(args: argparse.Namespace) -> int:
    models = load_model_zoo()
    errors = validate_model_zoo(models)
    if errors:
        for error in errors:
            print(f"ZOO ERROR: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"models": models}, indent=2, ensure_ascii=False))
        return 0
    print(f"{len(models)} curated models (all permissive / on-device assets):")
    print(f"{'id':<32} {'format':<8} {'license':<22} {'target PU':<18} fits A56")
    for entry in models:
        target = entry["target_pu"]
        target_label = ",".join(
            f"{pu}:{len(ops)}" if isinstance(ops, list) else f"{pu}:{ops}"
            for pu, ops in target.items()
        )
        print(
            f"{entry['id']:<32} {entry['format']:<8} {entry['license']:<22} "
            f"{target_label:<18} {entry['why_it_fits_a56'][:54]}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ExyNova ONNX bridge (no onnx package required)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_json(subparser: argparse.ArgumentParser) -> None:
        # SUPPRESS keeps the global --json value when the flag is not repeated
        # after the subcommand, so both `--json plan` and `plan --json` work.
        subparser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                               help="machine-readable output")

    p_inspect = sub.add_parser("inspect", help="decode and summarize an ONNX graph")
    p_inspect.add_argument("model")
    p_inspect.add_argument("--verbose", "-v", action="store_true", help="print inferred tensor shapes")
    add_json(p_inspect)
    p_inspect.set_defaults(func=cmd_inspect)

    p_plan = sub.add_parser("plan", help="partition NPU/GPU/CPU and optionally write .exynn")
    p_plan.add_argument("model")
    p_plan.add_argument("--out", "-o", default="")
    p_plan.add_argument("--verbose", "-v", action="store_true", help="print every node assignment")
    add_json(p_plan)
    p_plan.set_defaults(func=cmd_plan)

    p_compile = sub.add_parser("compile", help="write a .exynn plan container")
    p_compile.add_argument("model")
    p_compile.add_argument("--output", "-o", required=True)
    add_json(p_compile)
    p_compile.set_defaults(func=cmd_compile)

    p_zoo = sub.add_parser("zoo", help="list the curated model zoo")
    add_json(p_zoo)
    p_zoo.set_defaults(func=cmd_zoo)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OnnxError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
