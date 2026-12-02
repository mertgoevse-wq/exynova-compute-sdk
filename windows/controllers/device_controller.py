"""Device controller: desktop status, bounded ADB actions and live A56 telemetry.

The desktop server owns the paths and the CLI/model discovery; every operation
that talks to the phone, reads the local report files or exposes the workspace
state lives here so it can be tested without an HTTP server or a real device.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from contracts.v1 import check_workspace_path_safe, read_json_safe


@dataclass
class DeviceServices:
    root_dir: Path
    local_artifacts: Path
    app_report_file: Path
    live_report_file: Path
    bench_results_file: Path
    device_profile_file: Path
    model_to_nnc_script: Path
    skills_state: Callable[[], dict[str, Any]]
    list_models: Callable[[], list[dict[str, Any]]]
    find_cli: Callable[[], Path | None]
    which: Callable[[str], str | None] = shutil.which
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run


def list_nnc_files(services: DeviceServices) -> list[str]:
    files: list[Path] = []
    if services.local_artifacts.is_dir():
        files.extend(sorted(services.local_artifacts.glob("*.nnc")))
        samples = services.local_artifacts / "nnc_samples"
        if samples.is_dir():
            files.extend(sorted(samples.glob("*.nnc")))
    return [str(p.relative_to(services.root_dir)).replace("\\", "/") for p in files]


def resolve_workspace_path(services: DeviceServices, raw_path: str) -> Path:
    ok, resolved = check_workspace_path_safe(services.root_dir, raw_path)
    if not ok:
        raise ValueError(f"Unsafe workspace path blocked ({resolved}): {raw_path}")
    return Path(resolved)


def collect_status(services: DeviceServices) -> dict[str, Any]:
    app_report = read_json_safe(services.app_report_file)
    live_report = read_json_safe(services.live_report_file)
    bench = read_json_safe(services.bench_results_file)
    profile = read_json_safe(services.device_profile_file)
    skills = services.skills_state()
    adb_exe = services.which("adb")
    cli_exe = services.find_cli()
    models = services.list_models()
    return {
        "ok": True,
        "workspace": str(services.root_dir),
        "has_model_to_nnc": services.model_to_nnc_script.is_file(),
        "has_adb": adb_exe is not None,
        "adb_path": adb_exe or "",
        "has_cli": cli_exe is not None,
        "cli_path": str(cli_exe) if cli_exe else "",
        "exyllm_models": models,
        "nnc_files": list_nnc_files(services),
        "active_skills": skills["active_count"],
        "total_skills": len(skills["skills"]),
        "app_report": app_report,
        "live_report": live_report,
        "bench_results": bench,
        "device_profile": profile,
    }


def run_adb_action(payload: dict[str, Any], services: DeviceServices) -> dict[str, Any]:
    adb_exe = services.which("adb")
    if not adb_exe:
        return {"ok": False, "error": "adb executable not found in PATH"}
    action = str(payload.get("action", "devices")).strip()

    try:
        if action == "devices":
            p = services.run([adb_exe, "devices", "-l"], capture_output=True, text=True, timeout=10)
            return {
                "ok": p.returncode == 0,
                "command": "adb devices -l",
                "stdout": p.stdout.strip(),
                "stderr": p.stderr.strip(),
            }
        if action == "pull_report":
            remote = "/sdcard/Android/data/com.exynova.lab/files/exynova_app_report.json"
            remote_live = "/sdcard/Android/data/com.exynova.lab/files/live_report.json"
            services.local_artifacts.mkdir(parents=True, exist_ok=True)
            p = services.run(
                [adb_exe, "pull", remote, str(services.app_report_file)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            p_live = services.run(
                [adb_exe, "pull", remote_live, str(services.live_report_file)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return {
                "ok": (p.returncode == 0) or (p_live.returncode == 0),
                "command": f"adb pull {remote} + live_report.json",
                "stdout": (p.stdout + "\n" + p_live.stdout).strip(),
                "stderr": (p.stderr + "\n" + p_live.stderr).strip(),
                "app_report": read_json_safe(services.app_report_file),
                "live_report": read_json_safe(services.live_report_file),
            }
        if action == "push_nnc":
            local_rel = str(payload.get("nnc_path", "")).strip()
            if not local_rel:
                nncs = list_nnc_files(services)
                if not nncs:
                    return {"ok": False, "error": "No .nnc file selected or found"}
                local_rel = nncs[0]
            try:
                local_file = resolve_workspace_path(services, local_rel)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            if not local_file.is_file():
                return {"ok": False, "error": f"Local .nnc not found: {local_file}"}
            remote = f"/data/local/tmp/{local_file.name}"
            p = services.run(
                [adb_exe, "push", str(local_file), remote],
                capture_output=True,
                text=True,
                timeout=20,
            )
            return {
                "ok": p.returncode == 0,
                "command": f"adb push {local_file.name} {remote}",
                "stdout": p.stdout.strip(),
                "stderr": p.stderr.strip(),
            }
        if action == "host_tests":
            build_host = services.root_dir / "build-host"
            if not build_host.is_dir():
                return {"ok": False, "error": "build-host directory not found"}
            p = services.run(
                ["ctest", "--test-dir", str(build_host), "--output-on-failure"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            return {
                "ok": p.returncode == 0,
                "command": "ctest --test-dir build-host --output-on-failure",
                "stdout": p.stdout.strip(),
                "stderr": p.stderr.strip(),
            }
        return {"ok": False, "error": f"Unknown ADB/Control action: {action}"}
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI verbatim
        return {"ok": False, "error": str(exc)}


_BATTERY_RE = re.compile(r"^[ \t]*(temperature|level|voltage|status):[ \t]*(-?\d+)[ \t]*$", re.MULTILINE)
_THERMAL_RE = re.compile(r"mValue=(-?[0-9.]+),\s*mType=\d+,\s*mName=([A-Z0-9_]+)")
_MEM_RE = re.compile(r"^(MemTotal|MemAvailable|MemFree):\s*(\d+)\s*kB", re.MULTILINE)


def parse_battery_output(text: str) -> dict[str, Any]:
    values = {key: int(value) for key, value in _BATTERY_RE.findall(text)}
    out: dict[str, Any] = {}
    if "temperature" in values:
        out["temperature_c"] = round(values["temperature"] / 10.0, 1)
    if "level" in values:
        out["level_percent"] = values["level"]
    if "voltage" in values:
        out["voltage_mv"] = values["voltage"]
    if "status" in values:
        out["status"] = values["status"]
    return out


def parse_thermal_output(text: str) -> dict[str, Any]:
    """Parse the *current* HAL temperatures only (not the cached block)."""
    marker = text.find("Current temperatures from HAL")
    section = text[marker:] if marker >= 0 else text
    temps: dict[str, float] = {}
    for value, name in _THERMAL_RE.findall(section):
        try:
            temp = float(value)
        except ValueError:
            continue
        if temp > 0.0:
            temps[name] = round(temp, 1)
    status = None
    status_match = re.search(r"Thermal Status:\s*(\d+)", text)
    if status_match:
        status = int(status_match.group(1))
    return {"temperatures": temps, "status": status}


def parse_meminfo_output(text: str) -> dict[str, int]:
    values = {key: int(value) for key, value in _MEM_RE.findall(text)}
    return {
        "total_kb": values.get("MemTotal", 0),
        "available_kb": values.get("MemAvailable", 0),
        "free_kb": values.get("MemFree", 0),
    }


def collect_device_telemetry(services: DeviceServices, *, timeout: int = 12) -> dict[str, Any]:
    """Return live A56 state from adb; honest ``available: false`` without a device."""
    adb_exe = services.which("adb")
    if not adb_exe:
        return {"ok": False, "available": False, "error": "adb executable not found in PATH"}
    command = (
        "echo __BATTERY__; dumpsys battery; "
        "echo __THERMAL__; dumpsys thermalservice; "
        "echo __MEM__; cat /proc/meminfo; "
        "echo __MODEL__; getprop ro.product.model"
    )
    try:
        proc = services.run(
            [adb_exe, "shell", command],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "available": False, "error": str(exc)}

    stdout = proc.stdout or ""
    if proc.returncode != 0 or "__BATTERY__" not in stdout:
        return {
            "ok": False,
            "available": False,
            "error": (proc.stderr or "").strip() or "adb shell telemetry failed",
        }

    def block(name: str, next_name: str | None) -> str:
        start = stdout.find(f"__{name}__")
        if start < 0:
            return ""
        end = stdout.find(f"__{next_name}__", start) if next_name else -1
        return stdout[start + len(name) + 4 : end if end >= 0 else None]

    battery = parse_battery_output(block("BATTERY", "THERMAL"))
    thermal = parse_thermal_output(block("THERMAL", "MEM"))
    memory = parse_meminfo_output(block("MEM", "MODEL"))
    model = block("MODEL", None).strip().splitlines()[0] if block("MODEL", None).strip() else ""
    return {
        "ok": True,
        "available": True,
        "source": "adb",
        "model": model,
        "battery": battery,
        "thermal": thermal,
        "memory": memory,
    }
