"""Converter & inspector controller: TFLite/ENNC conversion, REA inspection, and compiler exports."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from compiler.exynova_compile import gguf_export, ncp_v26
from contracts.v1 import check_workspace_path_safe
from tools import nnc_inspect, rea_inspect
from windows.controllers.tflite_builder import build_minimal_tflite_or_ennc

_REA_ALLOWED_SUFFIXES = (".gguf", ".safetensors", ".exyllm", ".nnc")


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


def _contain_workspace_path(root_dir: Path, raw_path: str) -> tuple[Path | None, dict[str, Any] | None]:
    """Validate workspace containment using ``check_workspace_path_safe``."""
    ok, resolved = check_workspace_path_safe(root_dir, raw_path)
    if not ok:
        return None, {
            "ok": False,
            "status": 403,
            "error": f"Unsafe workspace path blocked ({resolved}): {raw_path}",
        }
    return Path(resolved), None


def inspect_rea_payload(payload: dict[str, Any], services: ConverterServices) -> dict[str, Any]:
    """Inspect a workspace `.gguf`, `.safetensors`, `.exyllm`, or `.nnc` artifact via REA."""
    raw_path = str(payload.get("path") or payload.get("target_path") or "").strip()
    if not raw_path:
        return {"ok": False, "status": 400, "error": "Missing path for REA inspection"}

    target, err = _contain_workspace_path(services.root_dir, raw_path)
    if err is not None:
        return err
    assert target is not None

    if not target.exists():
        return {"ok": False, "status": 400, "error": f"Artifact not found: {target}"}
    if target.is_file() and target.suffix.lower() not in _REA_ALLOWED_SUFFIXES:
        return {
            "ok": False,
            "status": 400,
            "error": f"Unsupported REA artifact extension {target.suffix!r}; expected one of {_REA_ALLOWED_SUFFIXES}",
        }

    verify = bool(payload.get("verify", False))
    try:
        report = rea_inspect.inspect_artifact(target, verify=verify)
        markdown = rea_inspect.format_rea_markdown(report)
    except Exception as exc:  # noqa: BLE001 - surfaced to caller cleanly
        return {"ok": False, "status": 400, "error": str(exc), "path": str(target)}

    return {
        "ok": True,
        "path": str(target),
        "report": report,
        "markdown": markdown,
    }


def emit_ncp_v26_payload(payload: dict[str, Any], services: ConverterServices) -> dict[str, Any]:
    """Emit a structural S5E8855 NCP v26 + ENNC package inside the workspace."""
    raw_src = str(
        payload.get("source_path") or payload.get("path") or payload.get("input_path") or ""
    ).strip()
    if not raw_src:
        return {"ok": False, "status": 400, "isa_verified": False, "error": "Missing source_path for NCP v26 emit"}

    src_path, err = _contain_workspace_path(services.root_dir, raw_src)
    if err is not None:
        err["isa_verified"] = False
        return err
    assert src_path is not None

    if not src_path.exists():
        return {"ok": False, "status": 400, "isa_verified": False, "error": f"Source not found: {src_path}"}

    raw_out = str(payload.get("output_path") or payload.get("out_nnc_path") or "").strip()
    if not raw_out:
        raw_out = f"local_artifacts/{src_path.stem}_ncp_v26.nnc"
    out_nnc_path, err = _contain_workspace_path(services.root_dir, raw_out)
    if err is not None:
        err["isa_verified"] = False
        return err
    assert out_nnc_path is not None

    raw_ncp_out = str(payload.get("ncp_out_path") or payload.get("out_ncp_path") or "").strip()
    out_ncp_path: Path | None = None
    if raw_ncp_out:
        out_ncp_path, err = _contain_workspace_path(services.root_dir, raw_ncp_out)
        if err is not None:
            err["isa_verified"] = False
            return err

    try:
        res = ncp_v26.emit_ncp_v26_package(src_path, out_nnc_path, out_ncp_path=out_ncp_path)
    except Exception as exc:  # noqa: BLE001 - surfaced to caller cleanly
        return {"ok": False, "status": 400, "isa_verified": False, "error": str(exc)}

    res.setdefault("isa_verified", False)
    return res


def export_gguf_payload(payload: dict[str, Any], services: ConverterServices) -> dict[str, Any]:
    """Export a verified workspace `.exyllm` v4 package to standard GGUF v3."""
    raw_src = str(
        payload.get("exyllm_path") or payload.get("source_path") or payload.get("path") or ""
    ).strip()
    if not raw_src:
        return {"ok": False, "status": 400, "error": "Missing exyllm_path for GGUF export"}

    src_path, err = _contain_workspace_path(services.root_dir, raw_src)
    if err is not None:
        return err
    assert src_path is not None

    if not src_path.is_file():
        return {"ok": False, "status": 400, "error": f".exyllm file not found: {src_path}"}

    raw_out = str(payload.get("output_path") or payload.get("out_gguf_path") or "").strip()
    if not raw_out:
        raw_out = f"local_artifacts/{src_path.stem}_exported.gguf"
    out_gguf_path, err = _contain_workspace_path(services.root_dir, raw_out)
    if err is not None:
        return err
    assert out_gguf_path is not None

    try:
        return gguf_export.export_exyllm_to_gguf(src_path, out_gguf_path)
    except Exception as exc:  # noqa: BLE001 - surfaced to caller cleanly
        return {"ok": False, "status": 400, "error": str(exc)}
