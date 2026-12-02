"""Converter & inspector controller: TFLite/ENNC conversion and .nnc inspection."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from tools import nnc_inspect
from windows.controllers.tflite_builder import build_minimal_tflite_or_ennc


@dataclass
class ConverterServices:
    root_dir: Path
    local_artifacts: Path
    model_to_nnc_script: Path
    list_nnc_files: Callable[[], list[str]]
    resolve_path: Callable[[str], Path]
    python_executable: str = sys.executable
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run


def inspect_nnc_payload(raw_path: str | None, services: ConverterServices) -> dict[str, Any]:
    try:
        if not raw_path:
            candidates = services.list_nnc_files()
            if not candidates:
                return {"ok": False, "error": "No .nnc files found in local_artifacts/"}
            target = services.resolve_path(candidates[0])
        else:
            target = services.resolve_path(raw_path)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.is_file():
        return {"ok": False, "error": f"File not found: {target}"}
    try:
        parsed = nnc_inspect.parse_nnc(target)
        parsed["ok"] = True
        return parsed
    except Exception as exc:  # noqa: BLE001 - shown in the inspector panel
        return {"ok": False, "error": str(exc), "file": str(target)}


def convert_tflite_to_nnc(payload: dict[str, Any], services: ConverterServices) -> dict[str, Any]:
    services.local_artifacts.mkdir(parents=True, exist_ok=True)
    in_raw = str(payload.get("input_path", "")).strip()
    out_raw = str(payload.get("output_path", "")).strip() or "local_artifacts/converted_desktop.nnc"
    generate_test = bool(payload.get("generate_test", not bool(in_raw)))

    try:
        out_path = services.resolve_path(out_raw)
        if not (generate_test or not in_raw):
            in_path = services.resolve_path(in_raw)
        else:
            in_path = services.local_artifacts / "selftest_input.tflite"
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if generate_test or not in_raw:
        in_bytes = build_minimal_tflite_or_ennc(b"TFL3", "ExyNova Desktop Self-Test TFL3 Graph")
        in_path.write_bytes(in_bytes)
    else:
        if not in_path.is_file():
            return {"ok": False, "error": f"Input TFLite not found: {in_path}"}
        in_bytes = in_path.read_bytes()

    in_magic = in_bytes[4:8].decode("ascii", "replace") if len(in_bytes) >= 8 else "?"
    engine = "builtin_ennc_rewriter"

    if services.model_to_nnc_script.is_file():
        proc = services.run(
            [
                services.python_executable,
                str(services.model_to_nnc_script),
                "tflite2nnc",
                str(in_path),
                str(out_path),
            ],
            cwd=str(services.root_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and out_path.is_file():
            engine = "tools/model_to_nnc.py"
        else:
            return {
                "ok": False,
                "engine": "tools/model_to_nnc.py",
                "error": proc.stderr.strip() or proc.stdout.strip() or f"Exit code {proc.returncode}",
            }
    else:
        if len(in_bytes) >= 8 and in_bytes[4:8] in (b"TFL3", b"ENNC"):
            out_bytes = bytearray(in_bytes)
            out_bytes[4:8] = b"ENNC"
            out_path.write_bytes(bytes(out_bytes))
        else:
            out_path.write_bytes(
                build_minimal_tflite_or_ennc(b"ENNC", f"Converted from {in_path.name}")
            )

    inspected = nnc_inspect.parse_nnc(out_path)
    return {
        "ok": True,
        "engine": engine,
        "input_path": str(in_path),
        "output_path": str(out_path),
        "input_size": len(in_bytes),
        "output_size": out_path.stat().st_size,
        "input_magic": in_magic,
        "output_magic": inspected.get("magic", "ENNC"),
        "inspection": inspected,
    }
