#!/usr/bin/env python3
"""Turn raw A56 attempt samples into an honest telemetry record.

The record never upgrades a failed run into a success: ``ok`` is true only when
the CLI itself produced an ``ok: true`` JSON with at least one generated token.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_KV_PAIR = re.compile(r"(\w+)=(-?\d+(?:\.\d+)?)")
_PSEUDO = re.compile(r'^\{"t":(\d+),"elapsed_s":(\d+),"alive":"([^"]+)",(.*)\}$')


def _load_samples(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
            continue
        except json.JSONDecodeError:
            pass
        # Early samplers emitted unquoted key=value tails; keep those runs
        # analyzable instead of silently reporting zero samples.
        match = _PSEUDO.match(line)
        if not match:
            continue
        row: dict[str, Any] = {
            "t": int(match.group(1)),
            "elapsed_s": int(match.group(2)),
            "alive": match.group(3),
        }
        for key, value in _KV_PAIR.findall(match.group(4)):
            row[key] = float(value) if "." in value else int(value)
        state_match = re.search(r"state=(\w+)", match.group(4))
        if state_match:
            row["state"] = state_match.group(1)
        rows.append(row)
    return rows


def _int(row: dict[str, Any], key: str) -> int:
    try:
        return int(row.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0


def _float(row: dict[str, Any], key: str) -> float:
    try:
        return float(row.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    samples = _load_samples(Path(args.samples))
    cli: dict[str, Any] | None = None
    raw_json = Path(args.json).read_text(encoding="utf-8", errors="replace").strip() if Path(args.json).is_file() else ""
    if raw_json:
        try:
            parsed = json.loads(raw_json.splitlines()[-1])
            if isinstance(parsed, dict):
                cli = parsed
        except json.JSONDecodeError:
            cli = None

    rss = [_int(s, "rss_kb") for s in samples]
    alive_rss = [_int(s, "rss_kb") for s in samples if s.get("state") != "gone"]
    avail = [_int(s, "memavail_kb") for s in samples]
    battery = [_float(s, "battery_tenths_c") / 10.0 for s in samples if _float(s, "battery_tenths_c") > 0]
    ap = [_float(s, "ap_c") for s in samples if _float(s, "ap_c") > 0]
    skin = [_float(s, "skin_c") for s in samples if _float(s, "skin_c") > 0]
    elapsed = [_int(s, "elapsed_s") for s in samples]
    states = sorted({str(s.get("state", "")) for s in samples if s.get("state")})

    completed = bool(cli and cli.get("ok") is True and int(cli.get("tokens_generated", 0) or 0) > 0)
    killed = args.terminated == "1" or args.exit_code == "137"
    if completed:
        status = "completed"
    elif killed:
        status = f"killed_by_agent_after_{max(elapsed) if elapsed else 0}_seconds"
    elif cli is not None:
        status = "cli_reported_failure"
    else:
        status = "no_json_output"

    summary: dict[str, Any] = {
        "ok": completed,
        "tag": args.tag,
        "status": status,
        "requested_backend": "gpu",
        "model_path": args.model,
        "tokens_requested": int(args.tokens),
        "tokens_generated": int(cli.get("tokens_generated", 0) or 0) if cli else 0,
        "max_seq_len": int(args.seq),
        "gpu_cache_cap_mb": float(args.gpu_cache_mb),
        "kv_cache_quant": (cli or {}).get("kv_cache_quant", "Q8_0"),
        "kv_cache_evidence": "cli_json" if cli and "kv_cache_quant" in cli else "command_line",
        "kv_cache_bytes": (cli or {}).get("kv_cache_bytes"),
        "exit_code": None if args.exit_code == "none" else args.exit_code,
        "terminated_by_agent": killed,
        "cap_seconds": int(args.cap_seconds),
        "samples": len(samples),
        "wall_seconds_observed": max(elapsed) if elapsed else 0,
        "observed": {
            "process_states": states,
            "vmrss_kb_first": rss[0] if rss else None,
            "vmrss_kb_last": alive_rss[-1] if alive_rss else None,
            "vmrss_kb_last_sample": rss[-1] if rss else None,
            "vmrss_kb_max": max(rss) if rss else None,
            "mem_available_kb_first": avail[0] if avail else None,
            "mem_available_kb_last": avail[-1] if avail else None,
            "mem_available_kb_min": min(avail) if avail else None,
            "battery_c_max": max(battery) if battery else None,
            "ap_c_max": max(ap) if ap else None,
            "skin_c_max": max(skin) if skin else None,
        },
        "command": (
            f"adb shell '/data/local/tmp/exynova_cli llm {args.model} "
            f"\"{args.prompt}\" {args.tokens} --backend gpu "
            f"--max-seq-len {args.seq} --gpu-cache-mb {args.gpu_cache_mb} --kv-q8 --json'"
        ),
        "artifacts": {
            "cli_json": args.json,
            "stderr": args.err,
            "samples_jsonl": args.samples,
        },
        "note": (
            "Honest telemetry of a bounded attempt. The summary is only ok=true when the CLI "
            "generated tokens; any killed run, empty JSON or non-zero exit stays a documented "
            "failure. Thermal samples come from dumpsys thermalservice (AP/SKIN) and the battery "
            "temperature from dumpsys battery."
        ),
    }
    if args.package:
        try:
            from compiler.exynova_compile.container import read_container

            info = read_container(args.package, verify=False)
            summary["package"] = {
                "path": Path(args.package).name,
                "file_sha256": info.file_sha256,
                "file_size": info.file_size,
                "core_emitter": info.manifest.get("core_emitter"),
                "quant": info.manifest.get("quant"),
                "model_name": (info.manifest.get("model") or {}).get("name"),
                "declared_max_seq_len": (info.manifest.get("model") or {}).get("max_seq_len"),
            }
        except Exception as exc:  # noqa: BLE001 - recorded, never hidden
            summary["package"] = {"path": Path(args.package).name, "error": str(exc)}
    if cli:
        for key in (
            "used_vulkan_gpu",
            "operator_placement",
            "mmap_weights",
            "mmap_advice",
            "max_seq_len",
            "gpu_cache_cap_mb",
            "gpu_cache_used_mb",
            "kv_cache_quant",
            "kv_cache_bytes",
            "tokens_per_sec",
            "package_v4",
            "load_ms",
            "ttft_ms",
            "prefill_ms",
            "decode_ms",
            "prefill_tok_s",
            "decode_tok_s",
            "peak_rss_mb",
            "gpu_cache_used_mb",
            "mem_avail_before_mb",
            "mem_avail_after_mb",
            "text",
        ):
            if key in cli:
                summary[key] = cli[key]
    else:
        summary["stderr_excerpt"] = (
            Path(args.err).read_text(encoding="utf-8", errors="replace").strip()[:2000]
            if Path(args.err).is_file()
            else ""
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize an A56 attempt into telemetry JSON")
    parser.add_argument("--samples", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--err", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--gpu-cache-mb", required=True)
    parser.add_argument("--exit-code", default="none")
    parser.add_argument("--terminated", default="0")
    parser.add_argument("--cap-seconds", default="0")
    parser.add_argument("--package", default="")
    args = parser.parse_args()

    summary = build_summary(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": summary["ok"], "status": summary["status"], "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
