"""Phase 0 forensic Host & Galaxy A56 (SM-A566B) hardware-truth audit runner."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts.v1 import redact_secrets  # noqa: E402


def _run_cmd(args: list[str], timeout: int = 120) -> tuple[int, str, str]:
    proc = subprocess.run(
        args,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _parse_json_last_line(text: str) -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise ValueError(f"No JSON object found in output: {text[-300:]!r}")


def _get_adb_serials() -> list[str]:
    rc, out, _ = _run_cmd(["adb", "devices"], timeout=15)
    if rc != 0:
        return []
    serials: list[str] = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def _adb_shell(cmd: str, timeout: int = 180) -> tuple[int, str, str]:
    return _run_cmd(["adb", "shell", cmd], timeout=timeout)


def _read_battery_stats() -> dict[str, Any]:
    rc, out, _ = _adb_shell("dumpsys battery", timeout=15)
    if rc != 0:
        return {"error": f"rc={rc}"}
    level = None
    temp_c = None
    voltage_mv = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("level:"):
            level = int(s.split(":", 1)[1].strip())
        elif s.startswith("temperature:"):
            temp_c = int(s.split(":", 1)[1].strip()) / 10.0
        elif s.startswith("voltage:"):
            voltage_mv = int(s.split(":", 1)[1].strip())
    return {"level_pct": level, "temperature_c": temp_c, "voltage_mv": voltage_mv}


def _read_meminfo() -> dict[str, Any]:
    rc, out, _ = _adb_shell("cat /proc/meminfo | head -n 4", timeout=10)
    if rc != 0:
        return {}
    info: dict[str, Any] = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            nums = re.findall(r"\d+", v)
            if nums:
                info[k.strip()] = round(int(nums[0]) / 1024.0, 1)
    return info


def _run_device_llm(
    model_path: str,
    prompt_remote: str,
    max_tokens: int,
    backend: str,
    warmup: bool,
) -> dict[str, Any]:
    flag = "--warmup" if warmup else ""
    cmd = (
        f"/data/local/tmp/exynova_cli llm {model_path} "
        f"--prompt-file {prompt_remote} {max_tokens} --backend {backend} {flag} --json"
    )
    rc, out, err = _adb_shell(cmd, timeout=240)
    if rc != 0:
        return {"ok": False, "rc": rc, "stderr": err.strip(), "stdout": out.strip()}
    return _parse_json_last_line(out)


def _summarize_ablation(runs: list[dict[str, Any]]) -> dict[str, Any]:
    cpu_warm = next((r for r in runs if r.get("requested_backend") == "cpu" and r.get("warm_start")), None)
    gpu_warm = next((r for r in runs if r.get("requested_backend") == "gpu" and r.get("warm_start")), None)
    speedup = None
    exact_text_match = None
    if cpu_warm and gpu_warm and cpu_warm.get("ok") and gpu_warm.get("ok"):
        if cpu_warm.get("decode_tok_s", 0) > 0:
            speedup = round(gpu_warm["decode_tok_s"] / cpu_warm["decode_tok_s"], 3)
        exact_text_match = cpu_warm.get("text") == gpu_warm.get("text")
    return {
        "warm_decode_speedup_gpu_vs_cpu": speedup,
        "warm_greedy_output_exact_match": exact_text_match,
    }


def main() -> int:
    serials = _get_adb_serials()
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "adb_connected": bool(serials),
        "host": {},
        "device": {},
    }

    # 1. Host TinyStories CPU baseline
    host_cli = ROOT / "build-host" / "Release" / "exynova_cli.exe"
    host_model = ROOT / "local_artifacts" / "models" / "stories15m_q4_0.exyllm"
    if host_cli.exists() and host_model.exists():
        host_runs = []
        for warm in (False, True):
            args = [str(host_cli), "llm", str(host_model), "Once upon a time", "24", "--backend", "cpu", "--json"]
            if warm:
                args.append("--warmup")
            rc, out, err = _run_cmd(args, timeout=60)
            host_runs.append(_parse_json_last_line(out) if rc == 0 else {"ok": False, "err": err})
        report["host"]["stories15m_q4_0"] = host_runs

    if not serials:
        out_path = ROOT / ".exynova" / "benchmarks" / "phase0_hardware_audit.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("No ADB device connected; saved host-only report.")
        return 0

    # 2. Device props, memory, battery pre
    _, dev_model, _ = _adb_shell("getprop ro.product.model")
    _, dev_rel, _ = _adb_shell("getprop ro.build.version.release")
    _, dev_sdk, _ = _adb_shell("getprop ro.build.version.sdk")
    _, dev_kern, _ = _adb_shell("uname -r")
    _, probe_raw, _ = _adb_shell("/data/local/tmp/exynova_cli probe --json")

    battery_pre = _read_battery_stats()
    meminfo_mb = _read_meminfo()

    # 3. Vulkan compute suite verification
    _, vk_raw, _ = _adb_shell("/data/local/tmp/test_vulkan_compute", timeout=90)
    vk_pass = re.search(r"(\d+)\s+passed,\s+(\d+)\s+failed", vk_raw)
    vulkan_summary = {
        "passed": int(vk_pass.group(1)) if vk_pass else None,
        "failed": int(vk_pass.group(2)) if vk_pass else None,
        "key_lines": [
            ln.strip()
            for ln in vk_raw.splitlines()
            if any(k in ln for k in ("MatVec", "passed", "Shader", "PASS"))
        ][-12:],
    }

    # 4. Prepare shared greedy ablation prompt on device
    prompt_local = ROOT / ".exynova" / "benchmarks" / "_tmp_prompt.txt"
    prompt_local.parent.mkdir(parents=True, exist_ok=True)
    prompt_local.write_text(
        "<|im_start|>user\nExplain in two short sentences what a GPU does.<|im_end|>\n<|im_start|>assistant\n",
        encoding="utf-8",
    )
    _run_cmd(["adb", "push", str(prompt_local), "/data/local/tmp/phase0_prompt.txt"], timeout=15)
    prompt_local.unlink(missing_ok=True)

    # 5. SmolLM2-135M Q4_0 4-way CPU vs GPU (Cold & Warm) Ablation
    ablations: dict[str, Any] = {}
    rc_ls, ls_out, _ = _adb_shell("ls -1 /data/local/tmp", timeout=10)
    tmp_files = set(ls_out.splitlines())

    if "smollm2_135m_q4_0.exyllm" in tmp_files:
        smol_runs = []
        for backend in ("cpu", "gpu"):
            for warm in (False, True):
                smol_runs.append(
                    _run_device_llm(
                        "/data/local/tmp/smollm2_135m_q4_0.exyllm",
                        "/data/local/tmp/phase0_prompt.txt",
                        24,
                        backend,
                        warm,
                    )
                )
        ablations["smollm2_135m_q4_0"] = {
            "runs": smol_runs,
            "summary": _summarize_ablation(smol_runs),
        }

    # 6. Optional Qwen2.5-0.5B Q4_0 CPU vs GPU Warm Ablation if available locally
    qwen_remote = "/data/local/tmp/qwen25_05b_q4_0.exyllm"
    qwen_local = ROOT / "local_artifacts" / "models" / "qwen25_05b_q4_0.exyllm"
    qwen_tok_local = ROOT / "local_artifacts" / "models" / "qwen25_05b_q4_0.exyllm.tok"
    pushed_qwen = False
    if "qwen25_05b_q4_0.exyllm" not in tmp_files and qwen_local.exists() and qwen_tok_local.exists():
        _run_cmd(["adb", "push", str(qwen_local), qwen_remote], timeout=120)
        _run_cmd(["adb", "push", str(qwen_tok_local), qwen_remote + ".tok"], timeout=30)
        pushed_qwen = True

    rc_q, q_check, _ = _adb_shell(f"test -f {qwen_remote} && echo YES", timeout=10)
    if rc_q == 0 and "YES" in q_check:
        qwen_runs = []
        for backend in ("cpu", "gpu"):
            qwen_runs.append(_run_device_llm(qwen_remote, "/data/local/tmp/phase0_prompt.txt", 16, backend, True))
        ablations["qwen25_05b_q4_0"] = {
            "runs": qwen_runs,
            "summary": _summarize_ablation(qwen_runs),
        }
        if pushed_qwen:
            _adb_shell(f"rm -f {qwen_remote} {qwen_remote}.tok", timeout=15)

    battery_post = _read_battery_stats()
    temp_delta = None
    if battery_pre.get("temperature_c") is not None and battery_post.get("temperature_c") is not None:
        temp_delta = round(battery_post["temperature_c"] - battery_pre["temperature_c"], 2)

    report["device"] = {
        "model": dev_model.strip(),
        "android_release": dev_rel.strip(),
        "sdk_int": dev_sdk.strip(),
        "kernel_release": dev_kern.strip(),
        "meminfo_mb": meminfo_mb,
        "probe": _parse_json_last_line(probe_raw) if probe_raw.strip() else {},
        "test_vulkan_compute": vulkan_summary,
        "battery_pre": battery_pre,
        "battery_post": battery_post,
        "battery_temp_delta_c": temp_delta,
        "ablations": ablations,
    }

    sanitized_text = redact_secrets(
        json.dumps(report, indent=2, ensure_ascii=False),
        extra_literals=serials,
    )
    out_path = ROOT / ".exynova" / "benchmarks" / "phase0_hardware_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sanitized_text, encoding="utf-8")
    print(f"Saved sanitized Phase 0 hardware audit to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
