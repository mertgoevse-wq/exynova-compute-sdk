#!/usr/bin/env python3
"""Single-source-of-truth sync for ExyNova benchmark tables.

``benchmarks/ssot_metrics.json`` holds every verified measurement. This tool
renders the Markdown tables between the ``<!-- ssot:...:begin -->`` /
``<!-- ssot:...:end -->`` markers in ``BENCHMARKS.md`` and ``README.md`` and
checks them for drift. It never invents a number: everything is read from the
SSOT, and entries backed by a JSON evidence file are cross-checked against it.

Usage::

    python tools/sync_benchmark_docs.py --check
    python tools/sync_benchmark_docs.py --write
    python tools/sync_benchmark_docs.py --check --require-evidence
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SSOT_PATH = Path("benchmarks/ssot_metrics.json")
EVIDENCE_DIR = Path("local_artifacts/evidence")

MODEL_ORDER = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"]
BACKENDS = ["a56-gpu", "a56-cpu", "host-cpu"]

# Fields that a JSON evidence file must report identically for the entry to be
# considered backed by that file.
EVIDENCE_FIELDS = (
    "requested_backend",
    "used_vulkan_gpu",
    "operator_placement",
    "quant",
    "model_mb",
    "prompt_tokens",
    "tokens_generated",
    "load_ms",
    "ttft_ms",
    "prefill_tok_s",
    "decode_tok_s",
    "peak_rss_mb",
)

DOC_TARGETS = (
    {
        "path": Path("BENCHMARKS.md"),
        "locale": "de",
        "blocks": ("runtime32", "runtime4", "games", "a56_gpu"),
    },
    {
        "path": Path("README.md"),
        "locale": "en",
        "blocks": ("runtime32", "games", "a56_gpu"),
    },
    {
        "path": Path("docs/i18n/README.de.md"),
        "locale": "de",
        "blocks": ("runtime32", "games"),
    },
    {
        "path": Path("docs/i18n/README.fr.md"),
        "locale": "en",
        "blocks": ("runtime32", "games"),
    },
    {
        "path": Path("docs/i18n/README.es.md"),
        "locale": "en",
        "blocks": ("runtime32", "games"),
    },
    {
        "path": Path("docs/i18n/README.zh-CN.md"),
        "locale": "en",
        "blocks": ("runtime32", "games"),
    },
    {
        "path": Path("docs/i18n/README.hi.md"),
        "locale": "en",
        "blocks": ("runtime32", "games"),
    },
)

LOCALE = {
    "de": {
        "model": "Modell",
        "file": "Datei",
        "gpu": "A56 GPU",
        "cpu": "A56 CPU",
        "host": "Host CPU",
        "ratio": "GPU/CPU",
        "tokens": "Tok.",
        "not_verified": "nicht verifiziert (Exit 255)",
        "missing": "—",
        "game_mode": "Modus",
        "game_hw": "Ausführung",
        "game_run": "Lauf",
        "game_avg": "Ø Zeit / Frame",
        "game_rate": "Rate",
        "game_npu": "NPU",
        "game_gpu": "Vulkan GPU",
        "gpu_model": "Modell",
        "gpu_tokens": "Tokens",
        "gpu_decode": "Decode",
        "gpu_rss": "Peak-RSS (CLI / Sampler)",
        "gpu_condition": "Bedingung",
    },
    "en": {
        "model": "Model",
        "file": "File",
        "gpu": "A56 GPU",
        "cpu": "A56 CPU",
        "host": "Host CPU",
        "ratio": "GPU/CPU",
        "tokens": "tokens",
        "not_verified": "not verified (exit 255)",
        "missing": "—",
        "game_mode": "Mode",
        "game_hw": "Executed hardware",
        "game_run": "Run",
        "game_avg": "Avg time / frame",
        "game_rate": "Rate",
        "game_npu": "NPU",
        "game_gpu": "Vulkan GPU",
        "gpu_model": "Model",
        "gpu_tokens": "Tokens",
        "gpu_decode": "Decode",
        "gpu_rss": "Peak RSS (CLI / sampler)",
        "gpu_condition": "Condition",
    },
}


class SsotError(RuntimeError):
    pass


def load_ssot(root: Path = ROOT) -> dict[str, Any]:
    path = root / SSOT_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SsotError(f"missing {SSOT_PATH}") from exc
    except json.JSONDecodeError as exc:
        raise SsotError(f"invalid JSON in {SSOT_PATH}: {exc}") from exc
    if not isinstance(data, dict):
        raise SsotError(f"{SSOT_PATH} must contain a JSON object")
    return data


def validate_ssot(ssot: dict[str, Any]) -> list[str]:
    """Return structural problems; an empty list means the SSOT is usable."""
    problems: list[str] = []
    if not ssot.get("schema_version"):
        problems.append("missing schema_version")
    artifacts = ssot.get("compiler_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        problems.append("compiler_artifacts must be a non-empty list")
        artifacts = []
    artifact_keys = set()
    for i, entry in enumerate(artifacts):
        key = entry.get("model_key")
        if not key:
            problems.append(f"compiler_artifacts[{i}] has no model_key")
            continue
        if key in artifact_keys:
            problems.append(f"duplicate compiler artifact model_key {key!r}")
        artifact_keys.add(key)
        for field in ("model", "source", "output_size", "parameters"):
            if entry.get(field) in (None, ""):
                problems.append(f"compiler_artifacts[{key}] missing {field}")
        if not isinstance(entry.get("parameters"), int):
            problems.append(f"compiler_artifacts[{key}] parameters must be int")
    runtime = ssot.get("runtime_measurements")
    if not isinstance(runtime, list) or not runtime:
        problems.append("runtime_measurements must be a non-empty list")
        runtime = []
    seen_ids = set()
    for i, entry in enumerate(runtime):
        rid = entry.get("id")
        if not rid:
            problems.append(f"runtime_measurements[{i}] has no id")
            continue
        if rid in seen_ids:
            problems.append(f"duplicate runtime id {rid!r}")
        seen_ids.add(rid)
        if entry.get("model_key") not in artifact_keys:
            problems.append(f"{rid}: model_key {entry.get('model_key')!r} is not in compiler_artifacts")
        if entry.get("backend") not in BACKENDS:
            problems.append(f"{rid}: unknown backend {entry.get('backend')!r}")
        if not isinstance(entry.get("tokens_generated"), int):
            problems.append(f"{rid}: tokens_generated must be int")
        failed = entry.get("status") == "failed"
        if failed and entry.get("decode_tok_s") is not None:
            problems.append(f"{rid}: failed run must not claim decode_tok_s")
        if failed and not isinstance(entry.get("token_budget"), int):
            problems.append(f"{rid}: failed run needs the requested token_budget")
        if failed and not entry.get("telemetry"):
            problems.append(f"{rid}: failed run needs a telemetry file, not just an empty JSON")
        if not failed:
            for field in ("load_ms", "ttft_ms", "decode_tok_s", "peak_rss_mb"):
                if not isinstance(entry.get(field), (int, float)):
                    problems.append(f"{rid}: missing numeric {field}")
        if entry.get("backend") == "a56-gpu" and not failed and entry.get("used_vulkan_gpu") is not True:
            problems.append(f"{rid}: a56-gpu run must set used_vulkan_gpu=true")
    # 0.5B/1.5B/3B have full 32-token runs; 7B was only executed with 4 tokens.
    required = {
        32: ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b"),
        4: tuple(MODEL_ORDER),
    }
    for tokens, keys in required.items():
        for key in keys:
            has = [
                e
                for e in runtime
                if e.get("model_key") == key
                and e.get("tokens_generated") == tokens
                and e.get("status") != "failed"
            ]
            if not has:
                problems.append(f"no verified {tokens}-token run for {key}")
    for i, kernel in enumerate(ssot.get("vulkan_kernels", [])):
        if not kernel.get("kernel"):
            problems.append(f"vulkan_kernels[{i}] has no kernel name")
        if not isinstance(kernel.get("tiled_us"), (int, float)):
            problems.append(f"vulkan_kernels[{i}] has no numeric tiled_us")
    games = ssot.get("games")
    if not isinstance(games, list) or not games:
        problems.append("games must be a non-empty list")
        games = []
    for i, entry in enumerate(games):
        for field in ("mode", "hardware", "run"):
            if not entry.get(field):
                problems.append(f"games[{i}] missing {field}")
        for field in ("avg_ms", "hz"):
            if not isinstance(entry.get(field), (int, float)):
                problems.append(f"games[{i}] missing numeric {field}")
        if entry.get("frames") is not None and not isinstance(entry["frames"], int):
            problems.append(f"games[{i}] frames must be int or null")
    gpu_runs = ssot.get("a56_gpu_runs")
    if not isinstance(gpu_runs, list) or not gpu_runs:
        problems.append("a56_gpu_runs must be a non-empty list")
        gpu_runs = []
    for i, entry in enumerate(gpu_runs):
        for field in ("id", "model", "condition", "evidence"):
            if not entry.get(field):
                problems.append(f"a56_gpu_runs[{i}] missing {field}")
        for field in ("tokens", "decode_tok_s", "peak_rss_mb"):
            if not isinstance(entry.get(field), (int, float)):
                problems.append(f"a56_gpu_runs[{i}] missing numeric {field}")
    apk = ssot.get("apk_ui_verification")
    if not isinstance(apk, dict):
        problems.append("apk_ui_verification must be an object")
    else:
        run = apk.get("npu_studio_run")
        if not isinstance(run, dict):
            problems.append("apk_ui_verification.npu_studio_run must be an object")
        else:
            for field in ("npu_ms", "cpu_reference_ms"):
                if not isinstance(run.get(field), (int, float)):
                    problems.append(f"apk_ui_verification.npu_studio_run missing numeric {field}")
        if apk.get("install") != "adb install -r -> Success":
            problems.append("apk_ui_verification.install must record the real install result")
    return problems


def _fmt(value: float | int | None, locale: str, digits: int = 2) -> str:
    if value is None:
        return LOCALE[locale]["missing"]
    if isinstance(value, int):
        return str(value)
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if locale == "de" else text


def _tok_s(value: float | int | None, locale: str) -> str:
    if value is None:
        return LOCALE[locale]["missing"]
    return f"{_fmt(value, locale)} tok/s"


def _ms(value: float | int | None, locale: str) -> str:
    """Milliseconds keep two decimals, but sub-millisecond kernels need three."""
    if value is None:
        return LOCALE[locale]["missing"]
    digits = 3 if 0 < abs(float(value)) < 1 else 2
    return f"{_fmt(value, locale, digits)} ms"


def _entry(ssot: dict[str, Any], model_key: str, backend: str, tokens: int) -> dict[str, Any] | None:
    for entry in ssot["runtime_measurements"]:
        if entry.get("model_key") != model_key:
            continue
        if entry.get("backend") != backend:
            continue
        budget = entry.get("token_budget", entry.get("tokens_generated"))
        if budget != tokens:
            continue
        return entry
    return None


def _ratio(ssot: dict[str, Any], model_key: str, tokens: int, locale: str) -> str:
    gpu = _entry(ssot, model_key, "a56-gpu", tokens)
    cpu = _entry(ssot, model_key, "a56-cpu", tokens)
    if not gpu or not cpu or gpu.get("status") == "failed":
        return LOCALE[locale]["missing"]
    gpu_speed = gpu.get("decode_tok_s")
    cpu_speed = cpu.get("decode_tok_s")
    if not gpu_speed or not cpu_speed:
        return LOCALE[locale]["missing"]
    return f"**{_fmt(gpu_speed / cpu_speed, locale, 1)}×**"


def _decode_cell(entry: dict[str, Any] | None, locale: str) -> str:
    words = LOCALE[locale]
    if entry is None:
        return words["missing"]
    if entry.get("status") == "failed":
        return f"**{words['not_verified']}**"
    speed = entry.get("decode_tok_s")
    if not isinstance(speed, (int, float)):
        return words["missing"]
    return _tok_s(speed, locale)


def render_runtime_table(ssot: dict[str, Any], tokens: int, locale: str) -> str:
    """Render one benchmark table for the given token budget."""
    words = LOCALE[locale]
    artifacts = {a["model_key"]: a for a in ssot["compiler_artifacts"]}
    header = (
        f"| {words['model']} | {words['file']} | {words['gpu']} ({tokens} {words['tokens']}) "
        f"| {words['cpu']} ({tokens} {words['tokens']}) | {words['ratio']} | {words['host']} |"
    )
    lines = [header, "|---|---:|---:|---:|---:|---:|"]
    for model_key in MODEL_ORDER:
        artifact = artifacts.get(model_key)
        if artifact is None:
            continue
        gpu = _entry(ssot, model_key, "a56-gpu", tokens)
        cpu = _entry(ssot, model_key, "a56-cpu", tokens)
        host = _entry(ssot, model_key, "host-cpu", tokens)
        # Only list a row in a token-budget table when that budget was measured
        # (or when the GPU run failed at exactly that budget, which is evidence too).
        measured = [e for e in (gpu, cpu, host) if e is not None]
        if not measured:
            continue
        model_name = artifact["model"].replace("-Instruct", "")
        gpu_cell = _decode_cell(gpu, locale)
        if gpu and gpu.get("status") != "failed" and gpu.get("decode_tok_s") is not None:
            gpu_cell = f"**{gpu_cell}**"
        host_cell = _decode_cell(host, locale)
        lines.append(
            f"| {model_name} | {artifact['output_size']} | {gpu_cell} | "
            f"{_decode_cell(cpu, locale)} | {_ratio(ssot, model_key, tokens, locale)} | {host_cell} |"
        )
    return "\n".join(lines)


def render_games_table(ssot: dict[str, Any], locale: str) -> str:
    """Render every game measurement with its run condition, never one value only."""
    words = LOCALE[locale]
    header = (
        f"| {words['game_mode']} | {words['game_hw']} | {words['game_run']} | "
        f"{words['game_avg']} | {words['game_rate']} | {words['game_npu']} | {words['game_gpu']} |"
    )
    lines = [header, "|---|---|---|---:|---:|---:|---:|"]
    for entry in ssot.get("games", []):
        mode = str(entry.get("mode", ""))
        rate = entry.get("hz")
        rate_cell = f"{rate} Hz" if isinstance(rate, (int, float)) else words["missing"]
        lines.append(
            f"| {mode} | {entry.get('hardware', '')} | {entry.get('run', '')} | "
            f"{_ms(entry.get('avg_ms'), locale)} | "
            f"{rate_cell} | {_ms(entry.get('npu_ms'), locale)} | "
            f"{_ms(entry.get('gpu_ms'), locale)} |"
        )
    return "\n".join(lines)


def _rss_cell(entry: dict[str, Any], locale: str) -> str:
    """Show the CLI peak and, when it differs, the sampler's peak.

    The 1 Hz sampler can miss a short malloc spike (0.5B) or see a peak the
    CLI's own accounting missed (3B); showing both keeps the table honest.
    """
    cli = entry.get("peak_rss_mb")
    sampled = entry.get("sampled_peak_rss_mb")
    if (
        isinstance(cli, (int, float))
        and isinstance(sampled, (int, float))
        and float(sampled) > float(cli) + 1.0
    ):
        return f"{_fmt(cli, locale)} / {_fmt(sampled, locale)} MB"
    return f"{_fmt(cli, locale)} MB"


def render_a56_gpu_table(ssot: dict[str, Any], locale: str) -> str:
    """Render the real A56 GPU runs (smaller models) with their conditions."""
    words = LOCALE[locale]
    header = (
        f"| {words['gpu_model']} | {words['gpu_tokens']} | {words['gpu_decode']} | "
        f"{words['gpu_rss']} | {words['gpu_condition']} |"
    )
    lines = [header, "|---|---:|---:|---:|---|"]
    for entry in ssot.get("a56_gpu_runs", []):
        lines.append(
            f"| {entry.get('model', '')} | {entry.get('tokens', '')} | "
            f"{_tok_s(entry.get('decode_tok_s'), locale)} | "
            f"{_rss_cell(entry, locale)} | {entry.get('condition', '')} |"
        )
    return "\n".join(lines)


def render_block(ssot: dict[str, Any], block: str, locale: str) -> str:
    if block == "runtime32":
        return render_runtime_table(ssot, 32, locale)
    if block == "runtime4":
        return render_runtime_table(ssot, 4, locale)
    if block == "games":
        return render_games_table(ssot, locale)
    if block == "a56_gpu":
        return render_a56_gpu_table(ssot, locale)
    raise SsotError(f"unknown block {block!r}")


def _begin(block: str) -> str:
    return f"<!-- ssot:{block}:begin -->"


def _end(block: str) -> str:
    return f"<!-- ssot:{block}:end -->"


def _replace_block(text: str, block: str, rendered: str, *, path: Path) -> str:
    begin, end = _begin(block), _end(block)
    start = text.find(begin)
    stop = text.find(end)
    if start < 0 or stop < 0 or stop < start:
        raise SsotError(f"{path}: missing markers {begin} / {end}")
    return text[: start + len(begin)] + "\n" + rendered + "\n" + text[stop:]


def check_docs(ssot: dict[str, Any], root: Path = ROOT) -> list[str]:
    """Return drift problems between the SSOT and the documented tables."""
    problems: list[str] = []
    for target in DOC_TARGETS:
        path = root / target["path"]
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            problems.append(f"{target['path']}: file missing")
            continue
        for block in target["blocks"]:
            rendered = render_block(ssot, block, target["locale"])
            begin, end = _begin(block), _end(block)
            start = text.find(begin)
            stop = text.find(end)
            if start < 0 or stop < start:
                problems.append(f"{target['path']}: missing markers for {block}")
                continue
            current = text[start + len(begin) : stop].strip()
            if current != rendered:
                problems.append(
                    f"{target['path']}: {block} table drifted from benchmarks/ssot_metrics.json"
                )
    return problems


def write_docs(ssot: dict[str, Any], root: Path = ROOT) -> list[Path]:
    """Rewrite every marked table from the SSOT; returns the touched files."""
    touched: list[Path] = []
    for target in DOC_TARGETS:
        path = root / target["path"]
        text = path.read_text(encoding="utf-8")
        for block in target["blocks"]:
            rendered = render_block(ssot, block, target["locale"])
            text = _replace_block(text, block, rendered, path=target["path"])
        path.write_text(text, encoding="utf-8", newline="\n")
        touched.append(path)
    return touched


def verify_evidence(
    ssot: dict[str, Any], root: Path = ROOT, evidence_dir: Path = EVIDENCE_DIR
) -> tuple[list[str], int]:
    """Cross-check SSOT entries against their JSON evidence files.

    Returns ``(problems, checked)``. Entries whose evidence file is absent are
    reported separately only when ``require_evidence`` is requested by the caller.
    """
    problems: list[str] = []
    checked = 0
    for entry in ssot["runtime_measurements"]:
        rel = entry.get("evidence")
        if not rel:
            continue
        path = root / rel
        if not path.is_file():
            continue
        checked += 1
        if entry.get("status") == "failed":
            # A failed run has no JSON body. Its evidence is the exit-code file
            # and/or the telemetry file; an empty JSON alone proves nothing.
            # Its recorded peak RSS must also agree with the telemetry sample.
            exit_path = path.with_suffix(".exit")
            code = entry.get("exit_code")
            telemetry = entry.get("telemetry")
            telemetry_path = root / telemetry if telemetry else None
            has_exit = exit_path.is_file()
            has_telemetry = bool(telemetry_path and telemetry_path.is_file())
            if path.stat().st_size:
                problems.append(f"{rel}: failed run unexpectedly has a JSON body")
            if code is not None:
                if not has_exit:
                    problems.append(f"{rel}: exit code {code} is claimed but {exit_path.name} is missing")
                else:
                    recorded = exit_path.read_text(encoding="utf-8").strip()
                    if recorded != str(code):
                        problems.append(f"{rel}: exit {recorded!r} != SSOT {code!r}")
            if not has_telemetry:
                problems.append(
                    f"{rel}: failed run has neither an exit-code nor a telemetry file; "
                    "a lost run must not pass silently"
                )
            if has_telemetry and telemetry_path is not None:
                try:
                    record = json.loads(telemetry_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    problems.append(f"{telemetry}: invalid JSON ({exc})")
                    continue
                if record.get("ok") is not False:
                    problems.append(f"{telemetry}: a failed run must record ok=false")
                if record.get("tokens_generated") not in (None, 0):
                    problems.append(f"{telemetry}: failed run must not claim generated tokens")
                observed = record.get("observed") or {}
                vmrss_kb = observed.get("vmrss_kb_last")
                peak_mb = entry.get("peak_rss_mb")
                if isinstance(vmrss_kb, (int, float)) and isinstance(peak_mb, (int, float)):
                    derived_mb = float(vmrss_kb) * 1024.0 / 1_000_000.0
                    if abs(derived_mb - float(peak_mb)) > 1.0:
                        problems.append(
                            f"{telemetry}: vmrss_kb_last implies {derived_mb:.2f} MB, "
                            f"SSOT says {peak_mb} MB"
                        )
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"{rel}: invalid JSON ({exc})")
            continue
        for field in EVIDENCE_FIELDS:
            expected = entry.get(field)
            actual = record.get(field)
            if expected is None and actual is None:
                continue
            if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
                if abs(float(expected) - float(actual)) > 5e-3:
                    problems.append(f"{rel}: {field} {actual!r} != SSOT {expected!r}")
                continue
            if expected != actual:
                problems.append(f"{rel}: {field} {actual!r} != SSOT {expected!r}")
    for entry in ssot.get("a56_gpu_runs", []):
        rel = entry.get("evidence")
        if not rel:
            continue
        path = root / rel
        if not path.is_file():
            continue
        checked += 1
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"{rel}: invalid JSON ({exc})")
            continue
        if record.get("ok") is not True:
            problems.append(f"{rel}: a listed GPU run must record ok=true")
        if record.get("used_vulkan_gpu") is not True:
            problems.append(f"{rel}: listed GPU run must record used_vulkan_gpu=true")
        for field in ("tokens", "decode_tok_s", "peak_rss_mb"):
            expected = entry.get(field)
            source = "tokens_generated" if field == "tokens" else field
            actual = record.get(source)
            if not isinstance(expected, (int, float)) or not isinstance(actual, (int, float)):
                problems.append(f"{rel}: missing comparable {field}")
                continue
            tolerance = 1e-2 if field == "peak_rss_mb" else 5e-3
            if abs(float(expected) - float(actual)) > tolerance:
                problems.append(f"{rel}: {field} {actual!r} != SSOT {expected!r}")
        sampled = entry.get("sampled_peak_rss_mb")
        telemetry = entry.get("telemetry")
        if sampled is not None:
            if not telemetry:
                problems.append(f"{rel}: sampled peak needs its telemetry link")
            else:
                telemetry_path = root / telemetry
                if not telemetry_path.is_file():
                    problems.append(f"{rel}: sampled peak telemetry {telemetry} is missing")
                else:
                    try:
                        telemetry_record = json.loads(telemetry_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        problems.append(f"{telemetry}: invalid JSON ({exc})")
                    else:
                        observed = telemetry_record.get("observed") or {}
                        vmrss_kb = observed.get("vmrss_kb_max")
                        if not isinstance(vmrss_kb, (int, float)) or not vmrss_kb:
                            problems.append(f"{telemetry}: sampled peak has no vmrss_kb_max")
                        else:
                            derived = float(vmrss_kb) * 1024.0 / 1_000_000.0
                            if abs(derived - float(sampled)) > 1.0:
                                problems.append(
                                    f"{rel}: sampled peak {sampled} MB != {derived:.2f} MB from {telemetry}"
                                )
    return problems, checked


def missing_evidence(ssot: dict[str, Any], root: Path = ROOT) -> list[str]:
    missing: list[str] = []
    entries = list(ssot["runtime_measurements"]) + list(ssot.get("a56_gpu_runs", []))
    for entry in entries:
        paths = [p for p in (entry.get("evidence"), entry.get("telemetry")) if p]
        if paths and not all((root / p).is_file() for p in paths):
            missing.append(entry["id"])
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="fail on drift, change nothing")
    mode.add_argument("--write", action="store_true", help="rewrite marked tables from the SSOT")
    parser.add_argument("--require-evidence", action="store_true", help="fail when an evidence file is missing")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args(argv)

    try:
        ssot = load_ssot(args.root)
        problems = validate_ssot(ssot)
        if problems:
            for problem in problems:
                print(f"ssot: {problem}", file=sys.stderr)
            return 1
        if args.write:
            for path in write_docs(ssot, args.root):
                print(f"updated {path.relative_to(args.root).as_posix()}")
            return 0
        problems = check_docs(ssot, args.root)
        evidence_problems, checked = verify_evidence(ssot, args.root)
        problems.extend(evidence_problems)
        missing = missing_evidence(ssot, args.root)
        if missing and args.require_evidence:
            problems.extend(f"missing evidence file for {rid}" for rid in missing)
        elif missing:
            print(
                f"note: {len(missing)} evidence/telemetry file(s) not present locally; "
                "the SSOT and docs were still checked. Use --require-evidence to fail instead.",
                file=sys.stderr,
            )
        elif checked == 0:
            print(
                "note: no local evidence directory; only the SSOT and docs were checked",
                file=sys.stderr,
            )
        if problems:
            for problem in problems:
                print(f"drift: {problem}", file=sys.stderr)
            return 1
        print(f"ok: SSOT, docs and {checked} evidence/telemetry file(s) agree")
        return 0
    except SsotError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
