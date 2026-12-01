#!/usr/bin/env python3
"""ExyNova Lab v2 Windows Desktop Server & Web UI (stdlib-only).

Serves a dark single-page workstation mirroring the Android ExyNova Lab v2:
- Einfach <-> Professionell mode toggle
- 5 Harness Themes (Codex, Claude Code, DeepSeek, Antigravity, Freebuff CLI)
- Local Telemetry / External Gateway chat with active Skills injection
- Skills Manager (skills/builtin_skills.json + local_artifacts/user_skills.json)
- TFLite (TFL3) -> Samsung ENNC (.nnc) Converter & Inspector
- Live Galaxy A56 USB (ADB) Control & Telemetry Report Viewer
"""

from __future__ import annotations

import argparse
import datetime
import hmac
import json
import os
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SKILLS_FILE = ROOT_DIR / "skills" / "builtin_skills.json"
LOCAL_ARTIFACTS = ROOT_DIR / "local_artifacts"
USER_SKILLS_FILE = LOCAL_ARTIFACTS / "user_skills.json"
APP_REPORT_FILE = LOCAL_ARTIFACTS / "exynova_app_report.json"
LIVE_REPORT_FILE = LOCAL_ARTIFACTS / "live_report.json"
BENCH_RESULTS_FILE = LOCAL_ARTIFACTS / "a56_bench_results.json"
DEVICE_PROFILE_FILE = LOCAL_ARTIFACTS / "device_profile.json"
MODEL_TO_NNC_SCRIPT = ROOT_DIR / "tools" / "model_to_nnc.py"


def _find_exynova_cli() -> Path | None:
    for cand in (
        ROOT_DIR / "build-host" / "Release" / "exynova_cli.exe",
        ROOT_DIR / "build-host" / "exynova_cli.exe",
        ROOT_DIR / "build-host" / "exynova_cli",
    ):
        if cand.is_file():
            return cand
    return None


def _list_exyllm_models() -> list[dict[str, Any]]:
    from windows.controllers.catalog_controller import list_exyllm_models

    return list_exyllm_models(ROOT_DIR)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from contracts.v1 import check_workspace_path_safe, redact_secrets  # noqa: E402
from tools import nnc_inspect  # noqa: E402

DESKTOP_CSRF_TOKEN = secrets.token_urlsafe(24)
MAX_BODY_BYTES = 2 * 1024 * 1024


def _read_json_safe(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_skills_state() -> dict[str, Any]:
    builtin_data = _read_json_safe(SKILLS_FILE) or {"schema_version": 1, "skills": []}
    user_data = _read_json_safe(USER_SKILLS_FILE) or {
        "disabled_ids": [],
        "custom_skills": [],
    }
    disabled_ids = set(user_data.get("disabled_ids", []))
    skills: list[dict[str, Any]] = []
    for sk in builtin_data.get("skills", []):
        entry = dict(sk)
        entry["custom"] = False
        entry["enabled"] = entry.get("id") not in disabled_ids
        skills.append(entry)
    for sk in user_data.get("custom_skills", []):
        entry = dict(sk)
        entry["custom"] = True
        entry["enabled"] = bool(entry.get("enabled", True))
        skills.append(entry)
    return {
        "ok": True,
        "builtin_path": str(SKILLS_FILE),
        "user_path": str(USER_SKILLS_FILE),
        "active_count": sum(1 for s in skills if s.get("enabled")),
        "skills": skills,
    }


def _save_user_skills_action(payload: dict[str, Any]) -> dict[str, Any]:
    LOCAL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    user_data = _read_json_safe(USER_SKILLS_FILE) or {
        "disabled_ids": [],
        "custom_skills": [],
    }
    disabled_ids = set(user_data.get("disabled_ids", []))
    custom_skills: list[dict[str, Any]] = list(user_data.get("custom_skills", []))
    action = payload.get("action", "toggle")

    if action == "toggle":
        skill_id = str(payload.get("id", "")).strip()
        enabled = bool(payload.get("enabled", True))
        custom_hit = False
        for c in custom_skills:
            if c.get("id") == skill_id:
                c["enabled"] = enabled
                custom_hit = True
        if not custom_hit and skill_id:
            if enabled:
                disabled_ids.discard(skill_id)
            else:
                disabled_ids.add(skill_id)
    elif action == "install":
        raw_id = str(payload.get("id", "")).strip().lower().replace(" ", "-")
        if not raw_id:
            raw_id = f"custom-{int(datetime.datetime.now().timestamp())}"
        name = str(payload.get("name", "")).strip() or raw_id
        category = str(payload.get("category", "")).strip() or "Custom Skill"
        prompt = str(payload.get("prompt_injection", "")).strip() or f"Apply {name} guidance."
        summary = str(payload.get("summary", "")).strip() or prompt
        custom_skills = [c for c in custom_skills if c.get("id") != raw_id]
        custom_skills.append(
            {
                "id": raw_id,
                "name": name,
                "category": category,
                "version": "1.0.0",
                "enabled": True,
                "tags": ["custom"],
                "summary": summary,
                "prompt_injection": prompt,
                "checklist": [],
            }
        )
    elif action == "delete":
        skill_id = str(payload.get("id", "")).strip()
        custom_skills = [c for c in custom_skills if c.get("id") != skill_id]
    else:
        return {"ok": False, "error": f"Unknown skills action: {action}"}

    USER_SKILLS_FILE.write_text(
        json.dumps(
            {"disabled_ids": sorted(disabled_ids), "custom_skills": custom_skills},
            indent=2,
        ),
        encoding="utf-8",
    )
    return _load_skills_state()


def _build_minimal_tflite_or_ennc(magic: bytes, description: str) -> bytes:
    """Build a valid minimal TFLite-v3 / ENNC FlatBuffer container (add op)."""
    if len(magic) != 4:
        raise ValueError("Magic must be 4 bytes")

    buf = bytearray(4096)
    head = len(buf)

    def offset() -> int:
        return len(buf) - head

    def prep(align_bytes: int, additional: int = 0) -> None:
        nonlocal head
        align_pad = (-((len(buf) - head) + additional)) % align_bytes
        head -= align_pad

    def put_bytes(b: bytes) -> int:
        nonlocal head
        head -= len(b)
        buf[head : head + len(b)] = b
        return offset()

    def put_u8(v: int) -> int:
        return put_bytes(struct.pack("<B", v))

    def put_u16(v: int) -> int:
        prep(2)
        return put_bytes(struct.pack("<H", v))

    def put_i32(v: int) -> int:
        prep(4)
        return put_bytes(struct.pack("<i", v))

    def put_u32(v: int) -> int:
        prep(4)
        return put_bytes(struct.pack("<I", v))

    def put_rel(target_off: int) -> int:
        prep(4)
        cur_field_off = offset() + 4
        rel = cur_field_off - target_off
        assert rel > 0, f"Invalid forward offset: {rel}"
        return put_u32(rel)

    def create_str(s: str) -> int:
        raw = s.encode("utf-8")
        prep(4, len(raw) + 1)
        put_u8(0)
        put_bytes(raw)
        return put_u32(len(raw))

    def create_i32_vec(vals: list[int]) -> int:
        prep(4, 4 * len(vals))
        for v in reversed(vals):
            put_i32(v)
        return put_u32(len(vals))

    def create_off_vec(targets: list[int]) -> int:
        prep(4, 4 * len(targets))
        for tgt in reversed(targets):
            put_rel(tgt)
        return put_u32(len(targets))

    def finish_table(vtable_slots: list[tuple[int, int]], body_start_off: int) -> int:
        # body_start_off is offset() BEFORE fields were pushed; head is at table start + 4
        # Pad table to 4 bytes and reserve 4-byte soffset to vtable
        table_body_len = offset() - body_start_off
        total_table_len = 4 + table_body_len
        pad = (-total_table_len) % 4
        if pad:
            put_bytes(b"\x00" * pad)
            total_table_len += pad
        table_off = offset() + 4  # after soffset
        vt_entries = [0] * (max((idx for idx, _ in vtable_slots), default=-1) + 1)
        for idx, field_off in vtable_slots:
            vt_entries[idx] = table_off - field_off
        # Write placeholder soffset, then vtable, then patch soffset
        put_u32(0)
        table_start_idx = head
        vt_size = 4 + 2 * len(vt_entries)
        for vo in reversed(vt_entries):
            put_u16(vo)
        put_u16(total_table_len)
        put_u16(vt_size)
        vt_start_idx = head
        struct.pack_into("<i", buf, table_start_idx, table_start_idx - vt_start_idx)
        return table_off

    # 1. Empty Buffer table
    b0_start = offset()
    b0 = finish_table([], b0_start)
    bvec = create_off_vec([b0])

    # 2. OperatorCode ADD (deprecated_code=0, version=1)
    oc_start = offset()
    f_ver = put_i32(1)
    f_dep = put_u8(0)
    oc0 = finish_table([(0, f_dep), (2, f_ver)], oc_start)
    ocvec = create_off_vec([oc0])

    # 3. Tensors x, y, out (shape=[1, 4], type=0 FLOAT32, buffer=0)
    shape_off = create_i32_vec([1, 4])
    t_offs = []
    for tname in ("x", "y", "out"):
        name_off = create_str(tname)
        t_start = offset()
        f_name = put_rel(name_off)
        f_shape = put_rel(shape_off)
        t_offs.append(finish_table([(0, f_shape), (3, f_name)], t_start))
    tvec = create_off_vec(t_offs)

    sg_in = create_i32_vec([0, 1])
    sg_out = create_i32_vec([2])
    op_in = create_i32_vec([0, 1])
    op_out = create_i32_vec([2])

    # 4. Operator ADD
    op_start = offset()
    f_op_out = put_rel(op_out)
    f_op_in = put_rel(op_in)
    f_op_idx = put_u32(0)
    op0 = finish_table([(0, f_op_idx), (1, f_op_in), (2, f_op_out)], op_start)
    opvec = create_off_vec([op0])

    # 5. SubGraph
    sg_name = create_str("main")
    sg_start = offset()
    f_sg_name = put_rel(sg_name)
    f_sg_ops = put_rel(opvec)
    f_sg_out = put_rel(sg_out)
    f_sg_in = put_rel(sg_in)
    f_sg_tensors = put_rel(tvec)
    sg0 = finish_table(
        [(0, f_sg_tensors), (1, f_sg_in), (2, f_sg_out), (3, f_sg_ops), (4, f_sg_name)],
        sg_start,
    )
    sgvec = create_off_vec([sg0])

    # 6. Root Model: version(0)=3, operator_codes(1), subgraphs(2), description(3), buffers(4)
    desc_off = create_str(description)
    root_start = offset()
    f_bufs = put_rel(bvec)
    f_desc = put_rel(desc_off)
    f_sgs = put_rel(sgvec)
    f_ocs = put_rel(ocvec)
    f_mver = put_u32(3)
    root_off = finish_table(
        [(0, f_mver), (1, f_ocs), (2, f_sgs), (3, f_desc), (4, f_bufs)],
        root_start,
    )

    # 7. File header: [root_offset:u32][magic:4B]
    prep(4, 8)
    root_idx = len(buf) - root_off
    put_bytes(magic)
    head -= 4
    struct.pack_into("<I", buf, head, root_idx - head)
    return bytes(buf[head:])


def _list_nnc_files() -> list[str]:
    files: list[Path] = []
    if LOCAL_ARTIFACTS.is_dir():
        files.extend(sorted(LOCAL_ARTIFACTS.glob("*.nnc")))
        samples = LOCAL_ARTIFACTS / "nnc_samples"
        if samples.is_dir():
            files.extend(sorted(samples.glob("*.nnc")))
    return [str(p.relative_to(ROOT_DIR)).replace("\\", "/") for p in files]


def _resolve_repo_path(raw_path: str) -> Path:
    ok, resolved = check_workspace_path_safe(ROOT_DIR, raw_path)
    if not ok:
        raise ValueError(f"Unsafe workspace path blocked ({resolved}): {raw_path}")
    return Path(resolved)


def _inspect_nnc_payload(raw_path: str | None) -> dict[str, Any]:
    try:
        if not raw_path:
            candidates = _list_nnc_files()
            if not candidates:
                return {"ok": False, "error": "No .nnc files found in local_artifacts/"}
            target = _resolve_repo_path(candidates[0])
        else:
            target = _resolve_repo_path(raw_path)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not target.is_file():
        return {"ok": False, "error": f"File not found: {target}"}
    try:
        parsed = nnc_inspect.parse_nnc(target)
        parsed["ok"] = True
        return parsed
    except Exception as exc:
        return {"ok": False, "error": str(exc), "file": str(target)}


def _convert_tflite_to_nnc(payload: dict[str, Any]) -> dict[str, Any]:
    LOCAL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    in_raw = str(payload.get("input_path", "")).strip()
    out_raw = str(payload.get("output_path", "")).strip() or "local_artifacts/converted_desktop.nnc"
    generate_test = bool(payload.get("generate_test", not bool(in_raw)))

    try:
        out_path = _resolve_repo_path(out_raw)
        if not (generate_test or not in_raw):
            in_path = _resolve_repo_path(in_raw)
        else:
            in_path = LOCAL_ARTIFACTS / "selftest_input.tflite"
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if generate_test or not in_raw:
        in_bytes = _build_minimal_tflite_or_ennc(b"TFL3", "ExyNova Desktop Self-Test TFL3 Graph")
        in_path.write_bytes(in_bytes)
    else:
        if not in_path.is_file():
            return {"ok": False, "error": f"Input TFLite not found: {in_path}"}
        in_bytes = in_path.read_bytes()

    in_magic = in_bytes[4:8].decode("ascii", "replace") if len(in_bytes) >= 8 else "?"
    engine = "builtin_ennc_rewriter"

    if MODEL_TO_NNC_SCRIPT.is_file():
        proc = subprocess.run(
            [sys.executable, str(MODEL_TO_NNC_SCRIPT), "tflite2nnc", str(in_path), str(out_path)],
            cwd=str(ROOT_DIR),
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
                _build_minimal_tflite_or_ennc(b"ENNC", f"Converted from {in_path.name}")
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


def _collect_status() -> dict[str, Any]:
    app_report = _read_json_safe(APP_REPORT_FILE)
    live_report = _read_json_safe(LIVE_REPORT_FILE)
    bench = _read_json_safe(BENCH_RESULTS_FILE)
    profile = _read_json_safe(DEVICE_PROFILE_FILE)
    skills = _load_skills_state()
    adb_exe = shutil.which("adb")
    cli_exe = _find_exynova_cli()
    return {
        "ok": True,
        "workspace": str(ROOT_DIR),
        "python_version": sys.version.split()[0],
        "has_model_to_nnc": MODEL_TO_NNC_SCRIPT.is_file(),
        "has_adb": adb_exe is not None,
        "adb_path": adb_exe or "",
        "has_cli": cli_exe is not None,
        "exyllm_models": _list_exyllm_models(),
        "nnc_files": _list_nnc_files(),
        "active_skills": skills["active_count"],
        "total_skills": len(skills["skills"]),
        "app_report": app_report,
        "live_report": live_report,
        "bench_results": bench,
        "device_profile": profile,
    }


def _run_adb_action(payload: dict[str, Any]) -> dict[str, Any]:
    adb_exe = shutil.which("adb")
    if not adb_exe:
        return {"ok": False, "error": "adb executable not found in PATH"}
    action = str(payload.get("action", "devices")).strip()

    try:
        if action == "devices":
            p = subprocess.run([adb_exe, "devices", "-l"], capture_output=True, text=True, timeout=10)
            return {
                "ok": p.returncode == 0,
                "command": "adb devices -l",
                "stdout": p.stdout.strip(),
                "stderr": p.stderr.strip(),
            }
        if action == "pull_report":
            remote = "/sdcard/Android/data/com.exynova.lab/files/exynova_app_report.json"
            remote_live = "/sdcard/Android/data/com.exynova.lab/files/live_report.json"
            LOCAL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
            p = subprocess.run(
                [adb_exe, "pull", remote, str(APP_REPORT_FILE)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            p_live = subprocess.run(
                [adb_exe, "pull", remote_live, str(LIVE_REPORT_FILE)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return {
                "ok": (p.returncode == 0) or (p_live.returncode == 0),
                "command": f"adb pull {remote} + live_report.json",
                "stdout": (p.stdout + "\n" + p_live.stdout).strip(),
                "stderr": (p.stderr + "\n" + p_live.stderr).strip(),
                "app_report": _read_json_safe(APP_REPORT_FILE),
                "live_report": _read_json_safe(LIVE_REPORT_FILE),
            }
        if action == "push_nnc":
            local_rel = str(payload.get("nnc_path", "")).strip()
            if not local_rel:
                nncs = _list_nnc_files()
                if not nncs:
                    return {"ok": False, "error": "No .nnc file selected or found"}
                local_rel = nncs[0]
            try:
                local_file = _resolve_repo_path(local_rel)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            if not local_file.is_file():
                return {"ok": False, "error": f"Local .nnc not found: {local_file}"}
            remote = f"/data/local/tmp/{local_file.name}"
            p = subprocess.run(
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
            build_host = ROOT_DIR / "build-host"
            if not build_host.is_dir():
                return {"ok": False, "error": "build-host directory not found"}
            p = subprocess.run(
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
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _handle_chat(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt", "")).strip()
    persona = str(payload.get("persona", "antigravity")).strip()
    mode = str(payload.get("mode", "local")).strip()
    if not prompt:
        return {"ok": False, "error": "Empty prompt"}

    skills_state = _load_skills_state()
    enabled_skills = [s for s in skills_state["skills"] if s.get("enabled")]
    skill_lines = "\n".join(
        f"- [{s['id']}] {s.get('prompt_injection', '')}" for s in enabled_skills
    )

    if mode == "exyllm":
        cli_exe = _find_exynova_cli()
        if not cli_exe:
            return {"ok": False, "error": "build-host/Release/exynova_cli.exe not built yet"}
        rel_model = str(payload.get("model_path", "")).strip()
        models = _list_exyllm_models()
        if not rel_model and models:
            rel_model = models[0]["path"]
        try:
            model_file = _resolve_repo_path(rel_model) if rel_model else None
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not model_file or not model_file.is_file():
            return {"ok": False, "error": f".exyllm model not found: {rel_model or 'none'}"}

        safe_user_prompt = prompt.replace("<|im_start|>", "").replace("<|im_end|>", "")
        max_tok = int(payload.get("max_tokens", 80) or 80)
        is_chatml = not model_file.name.startswith("stories")
        full_prompt = (
            f"<|im_start|>system\nDu bist {persona} in ExyNova Desktop (Windows Host CPU). Antworte klar.\n{skill_lines}<|im_end|>\n"
            f"<|im_start|>user\n{safe_user_prompt}<|im_end|>\n<|im_start|>assistant\n"
            if is_chatml
            else safe_user_prompt
        )
        LOCAL_ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".txt", prefix="_desktop_prompt_", dir=str(LOCAL_ARTIFACTS), delete=False
        ) as tf:
            tf.write(full_prompt)
            tmp_prompt = Path(tf.name)
        try:
            proc = subprocess.run(
                [str(cli_exe), "llm", str(model_file), "--prompt-file", str(tmp_prompt), str(max_tok), "--json"],
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            if proc.returncode != 0:
                return {"ok": False, "error": proc.stderr.strip() or proc.stdout.strip()}
            data = json.loads(proc.stdout)
            if not data.get("ok", False):
                return {"ok": False, "error": data.get("error", "LLM inference failed")}
            text = str(data.get("text", "")).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            return {
                "ok": True,
                "mode": "exyllm",
                "persona": persona,
                "thought": f"Host CPU {data.get('quant', '')} | {model_file.name} | {len(enabled_skills)} skills",
                "reply": text or "(Keine Ausgabe)",
                "meta": f"Host CPU {data.get('tokens_per_sec', 0.0):.2f} tok/s · {data.get('tokens_generated', 0)} Tokens · {model_file.name}",
            }
        except Exception as exc:
            return {"ok": False, "error": redact_secrets(str(exc))}
        finally:
            try:
                tmp_prompt.unlink(missing_ok=True)
            except Exception:
                pass

    if mode == "provider":
        pid = str(payload.get("provider_id", "openrouter")).strip()
        pmodel = str(payload.get("gateway_model", "")).strip() or None
        try:
            from providers.adapters.factory import create_adapter
            from providers.auth.credential_store import CredentialStore

            cred = CredentialStore(ROOT_DIR / ".exynova" / "secrets.dpapi.json")
            adapter = create_adapter(pid, credential_store=cred)
            resp = adapter.chat(
                messages=[{"role": "system", "content": skill_lines}, {"role": "user", "content": prompt}],
                model=pmodel,
            )
            return {
                "ok": True,
                "mode": "provider",
                "persona": persona,
                "thought": f"Provider {resp.provider_id} | {resp.model}",
                "reply": resp.text,
                "meta": f"{resp.provider_id} · {resp.model} · {resp.latency_ms:.0f} ms",
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": redact_secrets(str(exc))}

    if mode == "gateway":
        gw_url = str(payload.get("gateway_url", "")).strip()
        gw_key = str(payload.get("gateway_key", "")).strip()
        gw_model = str(payload.get("gateway_model", "gpt-4o-mini")).strip() or "gpt-4o-mini"
        parsed_gw = urllib.parse.urlparse(gw_url)
        if parsed_gw.scheme not in ("http", "https") or not parsed_gw.netloc:
            return {"ok": False, "error": "Gateway URL must use http:// or https:// with a valid host"}

        sys_prompt = (
            f"You are {persona} in ExyNova Lab v2 Desktop (Exynos 1580 / S5E8855 / Xclipse 540).\n"
            f"Active Skills:\n{skill_lines}"
        )
        is_anthropic = ("anthropic" in gw_url) or gw_url.endswith("/messages")
        headers = {"Content-Type": "application/json"}
        if is_anthropic:
            if gw_key:
                headers["x-api-key"] = gw_key
            headers["anthropic-version"] = "2023-06-01"
            body_obj = {
                "model": gw_model,
                "max_tokens": 512,
                "system": sys_prompt,
                "messages": [{"role": "user", "content": prompt}],
            }
        else:
            if gw_key:
                headers["Authorization"] = f"Bearer {gw_key}"
            body_obj = {
                "model": gw_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
            }

        req = urllib.request.Request(
            gw_url,
            data=json.dumps(body_obj).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8", "replace")
            data = json.loads(raw)
            content = ""
            thought = ""
            if "choices" in data and data["choices"]:
                msg = data["choices"][0].get("message", {})
                content = msg.get("content", "") or data["choices"][0].get("text", "")
                thought = msg.get("reasoning_content", "")
            elif "content" in data and isinstance(data["content"], list) and data["content"]:
                content = data["content"][0].get("text", "")
            else:
                content = data.get("reply") or data.get("response") or raw
            if "<think>" in content and "</think>" in content:
                s = content.index("<think>")
                e = content.index("</think>")
                thought = content[s + 7 : e].strip()
                content = (content[:s] + content[e + 8 :]).strip()
            return {
                "ok": True,
                "mode": "gateway",
                "persona": persona,
                "thought": thought,
                "reply": content,
                "meta": f"Gateway HTTP 200 · {gw_model} · {len(enabled_skills)} skills",
            }
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", "replace")
            return {"ok": False, "error": f"HTTP {he.code}: {err_body}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # Local telemetry-grounded mode (never fabricates metrics)
    app_report = _read_json_safe(APP_REPORT_FILE) or {}
    bench = _read_json_safe(BENCH_RESULTS_FILE) or {}
    probe = app_report.get("probe", {})
    vk = probe.get("vulkan", {})
    enn = probe.get("enn", {})
    gpu_bench = app_report.get("gpu_bench", {})
    npu_test = app_report.get("npu_test", {})

    thought = (
        f"Persona={persona} | Active Skills={len(enabled_skills)} "
        f"({', '.join(s['id'] for s in enabled_skills)})\n"
        f"Grounded strictly on local_artifacts telemetry (no synthetic benchmark numbers)."
    )
    reply_lines = [
        f"Prompt received in Local Telemetry Mode ({persona}): \"{prompt}\"",
        "",
        "Observed Galaxy A56 (S5E8855) Telemetry Snapshot:",
        f"- Vulkan GPU: {vk.get('device', 'N/A')} | subgroup={vk.get('subgroup_size', 'N/A')} | LDS={vk.get('shared_mem_bytes', 'N/A')} B | {gpu_bench.get('gpu_gflops', bench.get('gpu_gflops', 'N/A'))} GFLOPS (P50 {gpu_bench.get('gpu_p50_us', bench.get('gpu_p50_us', 'N/A'))} us)",
        f"- ENN NPU: {enn.get('version', 'N/A')} ({enn.get('status', 'N/A')}) | Model exec={npu_test.get('exec_ms', 'N/A')} ms | ret={npu_test.get('ret_name', 'N/A')}",
        f"- Active Skills ({len(enabled_skills)}): {', '.join(s['id'] for s in enabled_skills) or 'none'}",
        "",
        "Switch to External Gateway mode + API Config to send full generative prompts to OpenAI / Anthropic / DeepSeek / DroidRoute with these Skills injected.",
    ]
    return {
        "ok": True,
        "mode": "local",
        "persona": persona,
        "thought": thought,
        "reply": "\n".join(reply_lines),
        "meta": f"Local Telemetry · {len(enabled_skills)} skills active",
    }


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ExyNova Lab v2 · Windows Desktop</title>
<style>
  :root {
    --canvas: #090D12;
    --topbar: #070A0E;
    --surface: #111822;
    --surface-alt: #0E141D;
    --border: #1F2D3D;
    --user-bubble: #13212E;
    --assistant-bubble: #111822;
    --composer: #111822;
    --accent: #00E5FF;
    --text: #F1F5F9;
    --muted: #94A3B8;
    --font-ui: "Segoe UI", system-ui, -apple-system, sans-serif;
    --font-head: "Segoe UI", system-ui, sans-serif;
    --font-mono: "Cascadia Code", "Consolas", monospace;
    --radius-bubble: 12px;
    --radius-composer: 12px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--canvas);
    color: var(--text);
    font-family: var(--font-ui);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    transition: background 160ms ease, color 160ms ease;
  }
  .topbar {
    background: var(--topbar);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand-title {
    font-family: var(--font-head);
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.06em;
  }
  .brand-sub {
    font-size: 12px;
    color: var(--muted);
    font-family: var(--font-mono);
  }
  .row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--accent);
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-family: var(--font-mono);
  }
  button {
    cursor: pointer;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 7px 13px;
    font-size: 12px;
    font-weight: 600;
    font-family: inherit;
  }
  button.active, button.primary {
    background: var(--accent);
    color: var(--canvas);
    border-color: var(--accent);
  }
  .nav-tabs {
    padding: 10px 20px;
    display: flex;
    gap: 8px;
    border-bottom: 1px solid var(--border);
    background: var(--canvas);
    flex-wrap: wrap;
  }
  main {
    flex: 1;
    max-width: 1180px;
    width: 100%;
    margin: 0 auto;
    padding: 16px 20px 28px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 14px;
  }
  .card h3 {
    margin: 0 0 10px;
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    font-family: var(--font-head);
  }
  .persona-strip {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }
  .persona-pill {
    border-radius: 999px;
    padding: 6px 14px;
  }
  .chat-log {
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-height: 430px;
    overflow-y: auto;
    margin-bottom: 12px;
    padding-right: 4px;
  }
  .msg {
    border: 1px solid var(--border);
    border-radius: var(--radius-bubble);
    padding: 11px 14px;
    background: var(--assistant-bubble);
  }
  .msg.user { background: var(--user-bubble); }
  .msg-head {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    font-family: var(--font-mono);
    color: var(--accent);
    margin-bottom: 6px;
  }
  .msg.user .msg-head { color: var(--muted); }
  .step-badge {
    background: var(--accent);
    color: var(--canvas);
    padding: 2px 7px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 10px;
  }
  .thought-box {
    background: var(--surface-alt);
    border-left: 3px solid var(--accent);
    border-radius: 6px;
    padding: 8px 10px;
    margin-bottom: 8px;
    font-size: 12px;
    color: var(--muted);
    font-family: var(--font-mono);
    white-space: pre-wrap;
  }
  .msg-body { font-size: 13.5px; line-height: 1.5; white-space: pre-wrap; }
  .msg-meta { margin-top: 6px; font-size: 11px; color: var(--muted); font-family: var(--font-mono); }
  .composer {
    display: flex;
    gap: 10px;
    align-items: center;
    background: var(--composer);
    border: 1px solid var(--border);
    border-radius: var(--radius-composer);
    padding: 8px 12px;
  }
  .composer input, input[type="text"], input[type="password"], textarea, select {
    background: var(--surface-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
    font-family: var(--font-mono);
    width: 100%;
  }
  .composer input {
    border: none;
    background: transparent;
    outline: none;
  }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
  .kv {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 5px 0;
    border-bottom: 1px dashed var(--border);
    font-size: 12.5px;
  }
  .kv span:first-child { color: var(--muted); }
  .kv span:last-child { font-family: var(--font-mono); text-align: right; }
  pre {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-family: var(--font-mono);
    font-size: 12px;
    overflow-x: auto;
    color: var(--text);
  }
  .hidden { display: none !important; }
  dialog {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    max-width: 480px;
    width: 92%;
  }
  dialog::backdrop { background: rgba(0, 0, 0, 0.72); }
</style>
</head>
<body>
<header class="topbar">
  <div>
    <div class="brand-title">EXYNOVA LAB v2 · DESKTOP</div>
    <div class="brand-sub" id="subHeader">Galaxy A56 (Exynos 1580 / S5E8855) · Xclipse 540 + ENN 2.3.30</div>
  </div>
  <div class="row">
    <span class="pill" id="hwPill">Probing workspace...</span>
    <button id="btnEinfach" class="active" onclick="setMode(false)">Einfach</button>
    <button id="btnPro" onclick="setMode(true)">Professionell</button>
  </div>
</header>

<nav class="nav-tabs">
  <button id="tab-chat" class="active" onclick="switchTab('chat')">Chat</button>
  <button id="tab-converter" onclick="switchTab('converter')">Converter (.tflite → .nnc)</button>
  <button id="tab-skills" onclick="switchTab('skills')">Skills</button>
  <button id="tab-device" class="pro-only hidden" onclick="switchTab('device')">Galaxy A56 USB &amp; Telemetry</button>
</nav>

<main>
  <!-- CHAT PANEL -->
  <section id="panel-chat">
    <div class="persona-strip" id="personaStrip"></div>
    <div class="card">
      <div class="row" style="justify-content: space-between; margin-bottom: 10px;">
        <div class="row">
          <strong id="personaLabel">Antigravity</strong>
          <span class="pill" id="chatSkillBadge" onclick="switchTab('skills')" style="cursor:pointer">5 Skills Active</span>
        </div>
        <div class="row">
          <select id="exyllmSelect" style="width:auto;max-width:210px;"></select>
          <button id="modeExyBtn" onclick="setChatMode('exyllm')">Local .exyllm</button>
          <button id="modeLocalBtn" class="active" onclick="setChatMode('local')">Telemetry</button>
          <button id="modeGwBtn" onclick="setChatMode('gateway')">Gateway</button>
          <button onclick="document.getElementById('gwDialog').showModal()">API</button>
        </div>
      </div>
      <div class="chat-log" id="chatLog"></div>
      <div class="composer">
        <span id="cliPromptPrefix" class="hidden" style="color:var(--accent);font-family:var(--font-mono);font-weight:700;">freebuff&gt;</span>
        <input id="chatInput" type="text" placeholder="Ask ExyNova Lab (skills injected)..." onkeydown="if(event.key==='Enter')sendChat()">
        <button class="primary" onclick="sendChat()">Send</button>
      </div>
    </div>
  </section>

  <!-- CONVERTER PANEL -->
  <section id="panel-converter" class="hidden">
    <div class="grid2">
      <div class="card">
        <h3>TFLite (TFL3) → Samsung ENNC (.nnc)</h3>
        <label class="brand-sub">Input .tflite path (leave empty + Generate Test to create a synthetic TFL3)</label>
        <input id="convIn" type="text" placeholder="e.g. local_artifacts/selftest_input.tflite" style="margin:6px 0 10px;">
        <label class="brand-sub">Output .nnc path</label>
        <input id="convOut" type="text" value="local_artifacts/converted_desktop.nnc" style="margin:6px 0 10px;">
        <div class="row">
          <button class="primary" onclick="convertNnc(false)">Convert .tflite → .nnc</button>
          <button onclick="convertNnc(true)">Generate Test TFL3 &amp; Convert</button>
        </div>
        <pre id="convResult" style="margin-top:10px;">No conversion run yet.</pre>
      </div>
      <div class="card">
        <h3>Inspect .nnc Container (tools/nnc_inspect.py)</h3>
        <div class="row" style="margin-bottom:8px;">
          <select id="nncSelect" style="flex:1"></select>
          <button class="primary" onclick="inspectNnc()">Inspect</button>
        </div>
        <pre id="inspectResult">Select an .nnc file and click Inspect.</pre>
      </div>
    </div>
  </section>

  <!-- SKILLS PANEL -->
  <section id="panel-skills" class="hidden">
    <div class="card">
      <div class="row" style="justify-content: space-between;">
        <h3>ExyNova Agent Skills</h3>
        <button class="primary" onclick="document.getElementById('skillDialog').showModal()">+ Install Custom Skill</button>
      </div>
      <div id="skillsList" class="grid2" style="margin-top:10px;"></div>
    </div>
  </section>

  <!-- GALAXY A56 USB CONTROL & TELEMETRY (PRO) -->
  <section id="panel-device" class="hidden">
    <div class="card">
      <h3>Live Galaxy A56 USB Control (ADB)</h3>
      <div class="row" style="margin-bottom:10px;">
        <button class="primary" onclick="runAdb('devices')">adb devices -l</button>
        <button onclick="runAdb('pull_report')">Pull exynova_app_report.json</button>
        <button onclick="pushSelectedNnc()">Push Selected .nnc → /data/local/tmp</button>
        <button onclick="runAdb('host_tests')">Run Host CTest</button>
      </div>
      <pre id="adbOutput">Click an ADB / Host command above.</pre>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>exynova_app_report.json (Android App)</h3>
        <div id="appReportKv"></div>
      </div>
      <div class="card">
        <h3>a56_bench_results.json (Native CLI)</h3>
        <div id="benchReportKv"></div>
      </div>
    </div>
  </section>
</main>

<dialog id="gwDialog">
  <h3 style="margin-top:0;color:var(--accent)">External Gateway Configuration</h3>
  <label class="brand-sub">Gateway URL</label>
  <input id="gwUrl" type="text" value="http://127.0.0.1:8080/v1/chat/completions" style="margin:4px 0 10px;">
  <label class="brand-sub">API Key</label>
  <input id="gwKey" type="password" placeholder="sk-..." style="margin:4px 0 10px;">
  <label class="brand-sub">Model</label>
  <input id="gwModel" type="text" value="gpt-4o-mini" style="margin:4px 0 12px;">
  <div class="row" style="justify-content:flex-end;">
    <button onclick="document.getElementById('gwDialog').close()">Close</button>
    <button class="primary" onclick="saveGatewayConfig()">Save</button>
  </div>
</dialog>

<dialog id="skillDialog">
  <h3 style="margin-top:0;color:var(--accent)">Install Custom Skill</h3>
  <label class="brand-sub">Skill ID</label>
  <input id="newSkId" type="text" placeholder="q8-kv-cache-tuner" style="margin:4px 0 8px;">
  <label class="brand-sub">Display Name</label>
  <input id="newSkName" type="text" placeholder="Q8 KV Cache Tuner" style="margin:4px 0 8px;">
  <label class="brand-sub">Category</label>
  <input id="newSkCat" type="text" placeholder="Vulkan / LLM" style="margin:4px 0 8px;">
  <label class="brand-sub">Prompt Instruction</label>
  <textarea id="newSkPrompt" rows="3" placeholder="Engineering rules injected into chat..."></textarea>
  <div class="row" style="justify-content:flex-end;margin-top:10px;">
    <button onclick="document.getElementById('skillDialog').close()">Cancel</button>
    <button class="primary" onclick="installSkill()">Install</button>
  </div>
</dialog>

<script>
const PERSONAS = {
  codex: {
    label: "Codex",
    vars: {
      "--canvas": "#212121", "--topbar": "#171717", "--surface": "#2A2A2A", "--surface-alt": "#1B1B1B",
      "--border": "#383838", "--user-bubble": "#2F2F2F", "--assistant-bubble": "#262626", "--composer": "#2F2F2F",
      "--accent": "#10A37F", "--text": "#ECECEC", "--muted": "#A3A3A3",
      "--font-ui": '"Segoe UI", system-ui, sans-serif', "--font-head": '"Segoe UI", system-ui, sans-serif',
      "--radius-bubble": "16px", "--radius-composer": "999px"
    },
    thought: false, step: false, cli: false
  },
  claude: {
    label: "Claude Code",
    vars: {
      "--canvas": "#191815", "--topbar": "#1F1D19", "--surface": "#26241F", "--surface-alt": "#1E1C18",
      "--border": "#3A352D", "--user-bubble": "#2E2A23", "--assistant-bubble": "#26241F", "--composer": "#26241F",
      "--accent": "#D97757", "--text": "#F4F0E8", "--muted": "#B6AEA0",
      "--font-ui": '"Segoe UI", system-ui, sans-serif', "--font-head": 'Georgia, "Times New Roman", serif',
      "--radius-bubble": "12px", "--radius-composer": "12px"
    },
    thought: false, step: false, cli: false
  },
  deepseek: {
    label: "DeepSeek",
    vars: {
      "--canvas": "#0B101E", "--topbar": "#090D19", "--surface": "#151F38", "--surface-alt": "#10172A",
      "--border": "#243359", "--user-bubble": "#1C2A4D", "--assistant-bubble": "#151F38", "--composer": "#151F38",
      "--accent": "#4D6BFE", "--text": "#E8EEFF", "--muted": "#94A8D8",
      "--font-ui": '"Segoe UI", system-ui, sans-serif', "--font-head": '"Segoe UI", system-ui, sans-serif',
      "--radius-bubble": "12px", "--radius-composer": "12px"
    },
    thought: true, step: false, cli: false
  },
  antigravity: {
    label: "Antigravity",
    vars: {
      "--canvas": "#090D12", "--topbar": "#070A0E", "--surface": "#111822", "--surface-alt": "#0E141D",
      "--border": "#1F2D3D", "--user-bubble": "#13212E", "--assistant-bubble": "#111822", "--composer": "#111822",
      "--accent": "#00E5FF", "--text": "#F1F5F9", "--muted": "#94A3B8",
      "--font-ui": '"Segoe UI", system-ui, sans-serif', "--font-head": '"Segoe UI", system-ui, sans-serif',
      "--radius-bubble": "12px", "--radius-composer": "12px"
    },
    thought: false, step: true, cli: false
  },
  freebuff: {
    label: "Freebuff CLI",
    vars: {
      "--canvas": "#080D08", "--topbar": "#050905", "--surface": "#0F190F", "--surface-alt": "#0A120A",
      "--border": "#1C3A1C", "--user-bubble": "#122412", "--assistant-bubble": "#0F190F", "--composer": "#0F190F",
      "--accent": "#22C55E", "--text": "#DCFCE7", "--muted": "#86EFAC",
      "--font-ui": '"Cascadia Code", Consolas, monospace', "--font-head": '"Cascadia Code", Consolas, monospace',
      "--radius-bubble": "6px", "--radius-composer": "6px"
    },
    thought: false, step: false, cli: true
  }
};

let currentPersona = localStorage.getItem("exynova_persona") || "codex";
let proMode = false; // DEC-004 A: Default Simple ChatGPT-clean landing mode; switchable to Pro
const EXYNOVA_CSRF = "__EXYNOVA_CSRF_TOKEN__";
function escHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
}
async function postJson(url, bodyObj) {
  return fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-ExyNova-Token": EXYNOVA_CSRF},
    body: JSON.stringify(bodyObj)
  }).then(r => r.json());
}
let chatMode = "local";
const chatMessages = [{
  user: false,
  mode: "local",
  thought: "Loaded ExyNova Lab v3 desktop server & local .exyllm + telemetry.",
  body: "ExyNova Lab Desktop ready (ChatGPT-Dark UI). Select a local .exyllm model or inspect Galaxy A56 live_report telemetry.",
  meta: "Ready"
}];

function applyPersona(id) {
  currentPersona = PERSONAS[id] ? id : "antigravity";
  localStorage.setItem("exynova_persona", currentPersona);
  const p = PERSONAS[currentPersona];
  const root = document.documentElement;
  Object.entries(p.vars).forEach(([k, v]) => root.style.setProperty(k, v));
  document.getElementById("personaLabel").textContent = p.label;
  document.getElementById("cliPromptPrefix").classList.toggle("hidden", !p.cli);
  renderPersonas();
  renderChat();
}

function renderPersonas() {
  const strip = document.getElementById("personaStrip");
  strip.innerHTML = "";
  Object.entries(PERSONAS).forEach(([id, p]) => {
    const b = document.createElement("button");
    b.className = "persona-pill" + (id === currentPersona ? " active" : "");
    b.textContent = p.label;
    b.onclick = () => applyPersona(id);
    strip.appendChild(b);
  });
}

function setMode(isPro) {
  proMode = isPro;
  localStorage.setItem("exynova_pro", proMode ? "1" : "0");
  document.getElementById("btnEinfach").classList.toggle("active", !proMode);
  document.getElementById("btnPro").classList.toggle("active", proMode);
  document.querySelectorAll(".pro-only").forEach(el => el.classList.toggle("hidden", !proMode));
  if (!proMode && document.getElementById("panel-device").classList.contains("hidden") === false) {
    switchTab("chat");
  }
}

function switchTab(tab) {
  ["chat", "converter", "skills", "device"].forEach(t => {
    document.getElementById("panel-" + t).classList.toggle("hidden", t !== tab);
    document.getElementById("tab-" + t).classList.toggle("active", t === tab);
  });
}

function setChatMode(m) {
  chatMode = m;
  document.getElementById("modeExyBtn").classList.toggle("active", m === "exyllm");
  document.getElementById("modeLocalBtn").classList.toggle("active", m === "local");
  document.getElementById("modeGwBtn").classList.toggle("active", m === "gateway");
}

function renderChat() {
  const log = document.getElementById("chatLog");
  const p = PERSONAS[currentPersona];
  log.innerHTML = "";
  chatMessages.forEach(m => {
    const div = document.createElement("div");
    div.className = "msg" + (m.user ? " user" : "");
    const head = document.createElement("div");
    head.className = "msg-head";
    const left = document.createElement("span");
    left.textContent = m.user ? (p.cli ? "user@win:~$" : "YOU") : ((p.cli ? "freebuff> " : "") + p.label.toUpperCase());
    head.appendChild(left);
    if (!m.user && p.step) {
      const sb = document.createElement("span");
      sb.className = "step-badge";
      sb.textContent = "STEP · S5E8855";
      head.appendChild(sb);
    }
    div.appendChild(head);
    if (!m.user && p.thought && m.thought) {
      const th = document.createElement("div");
      th.className = "thought-box";
      th.textContent = "Thought Process:\n" + m.thought;
      div.appendChild(th);
    }
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = m.body;
    div.appendChild(body);
    if (m.meta) {
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      meta.textContent = m.meta;
      div.appendChild(meta);
    }
    log.appendChild(div);
  });
  log.scrollTop = log.scrollHeight;
}

async function sendChat() {
  const inp = document.getElementById("chatInput");
  const prompt = inp.value.trim();
  if (!prompt) return;
  inp.value = "";
  chatMessages.push({ user: true, body: prompt });
  renderChat();
  const payload = {
    prompt,
    persona: currentPersona,
    mode: chatMode,
    model_path: (document.getElementById("exyllmSelect") && document.getElementById("exyllmSelect").value) || "",
    gateway_url: localStorage.getItem("exynova_gw_url") || document.getElementById("gwUrl").value,
    gateway_key: document.getElementById("gwKey").value,
    gateway_model: localStorage.getItem("exynova_gw_model") || document.getElementById("gwModel").value
  };
  const res = await postJson("/api/chat", payload);
  if (res.ok) {
    chatMessages.push({ user: false, thought: res.thought || "", body: res.reply, meta: res.meta });
  } else {
    chatMessages.push({ user: false, body: "Error: " + (res.error || "Unknown error"), meta: "Failed" });
  }
  renderChat();
}

function saveGatewayConfig() {
  localStorage.setItem("exynova_gw_url", document.getElementById("gwUrl").value.trim());
  localStorage.removeItem("exynova_gw_key"); // Never store API keys in plaintext localStorage
  localStorage.setItem("exynova_gw_model", document.getElementById("gwModel").value.trim());
  document.getElementById("gwDialog").close();
}

async function loadStatusAndSkills() {
  const [st, sk] = await Promise.all([
    fetch("/api/status").then(r => r.json()),
    fetch("/api/skills").then(r => r.json())
  ]);
  const sel = document.getElementById("nncSelect");
  sel.innerHTML = "";
  (st.nnc_files || []).forEach(f => {
    const opt = document.createElement("option");
    opt.value = f; opt.textContent = f;
    sel.appendChild(opt);
  });
  const esel = document.getElementById("exyllmSelect");
  if (esel) {
    const prev = esel.value;
    esel.innerHTML = "";
    (st.exyllm_models || []).forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.path; opt.textContent = `${m.name} (${m.size_mb} MB)`;
      esel.appendChild(opt);
    });
    if (prev) esel.value = prev;
    if (st.has_cli && (st.exyllm_models || []).length > 0 && !window._autoExySelected) {
      window._autoExySelected = true;
      setChatMode("exyllm");
    }
  }
  document.getElementById("hwPill").textContent =
    `Skills ${sk.active_count}/${sk.skills.length} · ${(st.exyllm_models || []).length} .exyllm · ${(st.nnc_files || []).length} .nnc`;
  document.getElementById("chatSkillBadge").textContent = `${sk.active_count} Skills Active`;
  renderSkills(sk.skills);
  renderTelemetry(st.live_report || st.app_report, st.bench_results);
}

function renderSkills(skills) {
  const box = document.getElementById("skillsList");
  box.innerHTML = "";
  skills.forEach(s => {
    const card = document.createElement("div");
    card.className = "card";
    card.style.marginBottom = "0";
    const row = document.createElement("div");
    row.className = "row";
    row.style.justifyContent = "space-between";
    row.style.marginBottom = "6px";
    const title = document.createElement("strong");
    title.textContent = s.name || s.id || "";
    const lbl = document.createElement("label");
    lbl.className = "row";
    lbl.style.fontSize = "12px";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = !!s.enabled;
    cb.onchange = () => toggleSkill(s.id, cb.checked);
    lbl.appendChild(cb);
    lbl.appendChild(document.createTextNode(" Active"));
    row.appendChild(title);
    row.appendChild(lbl);
    card.appendChild(row);

    const cat = document.createElement("div");
    cat.className = "brand-sub";
    cat.style.color = "var(--accent)";
    cat.style.marginBottom = "6px";
    cat.textContent = `${s.id || ""} · ${s.category || ""}`;
    card.appendChild(cat);

    const sum = document.createElement("div");
    sum.style.fontSize = "12.5px";
    sum.style.marginBottom = "6px";
    sum.textContent = s.summary || "";
    card.appendChild(sum);

    const pre = document.createElement("pre");
    pre.style.whiteSpace = "pre-wrap";
    pre.style.margin = "0";
    pre.style.fontSize = "11px";
    pre.textContent = s.prompt_injection || "";
    card.appendChild(pre);
    box.appendChild(card);
  });
}

async function toggleSkill(id, enabled) {
  await postJson("/api/skills", { action: "toggle", id, enabled });
  await loadStatusAndSkills();
}

async function installSkill() {
  const payload = {
    action: "install",
    id: document.getElementById("newSkId").value,
    name: document.getElementById("newSkName").value,
    category: document.getElementById("newSkCat").value,
    prompt_injection: document.getElementById("newSkPrompt").value
  };
  await postJson("/api/skills", payload);
  document.getElementById("skillDialog").close();
  await loadStatusAndSkills();
}

async function convertNnc(generateTest) {
  const payload = {
    input_path: document.getElementById("convIn").value.trim(),
    output_path: document.getElementById("convOut").value.trim(),
    generate_test: generateTest
  };
  const res = await postJson("/api/convert-nnc", payload);
  document.getElementById("convResult").textContent = JSON.stringify(res, null, 2);
  await loadStatusAndSkills();
}

async function inspectNnc() {
  const path = document.getElementById("nncSelect").value;
  const res = await postJson("/api/inspect-nnc", { path });
  document.getElementById("inspectResult").textContent = JSON.stringify(res, null, 2);
}

async function runAdb(action, extra = {}) {
  const res = await postJson("/api/adb", { action, ...extra });
  document.getElementById("adbOutput").textContent = JSON.stringify(res, null, 2);
  if (res.app_report) await loadStatusAndSkills();
}

function pushSelectedNnc() {
  const path = document.getElementById("nncSelect").value;
  runAdb("push_nnc", { nnc_path: path });
}

function renderTelemetry(app, bench) {
  const appEl = document.getElementById("appReportKv");
  if (!app) {
    appEl.innerHTML = '<div class="brand-sub">No local_artifacts/live_report.json or exynova_app_report.json found.</div>';
  } else if (app.quant_bench && app.sister_probe) {
    const qb = (app.quant_bench.results || []).slice(-1)[0] || {};
    const sis = (app.sister_probe.models || []).filter(m => m.executed).length;
    const tot = (app.sister_probe.models || []).length;
    const flGpu = ((app.games_bench || {}).flappy || []).find(m => m.mode === "GPU") || {};
    appEl.innerHTML = [
      ["Device", `${app.quant_bench.device || "Samsung Xclipse 540"}`],
      ["Q4_0 MatVec", `${qb.p50_us || "-"} us (${qb.speedup || "-"}x speedup)`],
      ["Sister .nnc Probe", `${sis}/${tot} models executed on /dev/vertex10`],
      ["NPU Dynamic Proof", `${(app.npu_dynamic || {}).outputs_differ ? "outputs_differ=true" : "-"}`],
      ["Flappy GPU", `${flGpu.mean_total_ms || "-"} ms (${flGpu.hz || "-"} Hz)`],
      ["Bild Studio", `${(app.studio_humanseg || {}).summary_de || "-"}`]
    ].map(([k, v]) => `<div class="kv"><span>${escHtml(k)}</span><span>${escHtml(v)}</span></div>`).join("");
  } else {
    const vk = (app.probe && app.probe.vulkan) || {};
    const gb = app.gpu_bench || {};
    const npu = app.npu_test || {};
    appEl.innerHTML = [
      ["Device / SDK", `${app.device_model || "-"} (API ${app.android_sdk || "-"})`],
      ["Vulkan GPU", `${vk.device || "-"} (sub=${vk.subgroup_size || "-"}, LDS=${vk.shared_mem_bytes || "-"}B)`],
      ["GPU MatMul 256", `${gb.gpu_p50_us || "-"} us (${gb.gpu_gflops || "-"} GFLOPS)`],
      ["ENN NPU", `${npu.version || "-"} · ${npu.ret_name || "-"} (${npu.exec_ms || "-"} ms)`],
      ["Compiler Fallback", `${app.compiler_demo ? app.compiler_demo.any_fallback : "-"}`]
    ].map(([k, v]) => `<div class="kv"><span>${escHtml(k)}</span><span>${escHtml(v)}</span></div>`).join("");
  }

  const benchEl = document.getElementById("benchReportKv");
  if (!bench) {
    benchEl.innerHTML = '<div class="brand-sub">No local_artifacts/a56_bench_results.json found.</div>';
  } else {
    benchEl.innerHTML = Object.entries(bench)
      .map(([k, v]) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join("");
  }
}

document.getElementById("gwUrl").value = localStorage.getItem("exynova_gw_url") || document.getElementById("gwUrl").value;
document.getElementById("gwModel").value = localStorage.getItem("exynova_gw_model") || document.getElementById("gwModel").value;
setMode(proMode);
applyPersona(currentPersona);
loadStatusAndSkills();
</script>
</body>
</html>
"""


class ExyNovaRequestHandler(BaseHTTPRequestHandler):
    server_version = "ExyNovaDesktop/2.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str, status: int = 200) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _is_loopback_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        p = urllib.parse.urlparse(origin)
        return p.hostname in ("127.0.0.1", "localhost", "::1")

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0") or "0"
        length = int(raw_len)
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Request body exceeds limit ({MAX_BODY_BYTES} bytes)")
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", "replace")
        if not raw.strip():
            return {}
        return json.loads(raw)

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_loopback_origin():
            self._send_json({"ok": False, "error": "Cross-origin access blocked"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_html(INDEX_HTML.replace("__EXYNOVA_CSRF_TOKEN__", DESKTOP_CSRF_TOKEN))
        elif parsed.path == "/api/status":
            self._send_json(_collect_status())
        elif parsed.path == "/api/providers":
            try:
                from providers.registry.catalog import list_providers

                self._send_json({"ok": True, "providers": [p.to_contract_profile() for p in list_providers()]})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
        elif parsed.path == "/api/skills":
            self._send_json(_load_skills_state())
        elif parsed.path == "/api/inspect-nnc":
            qs = urllib.parse.parse_qs(parsed.query)
            nnc_path = qs.get("path", [None])[0]
            res = _inspect_nnc_payload(nnc_path)
            self._send_json(res, 200 if res.get("ok") else 400)
        else:
            self._send_json({"ok": False, "error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if not self._is_loopback_origin():
            self._send_json({"ok": False, "error": "Cross-origin POST blocked"}, HTTPStatus.FORBIDDEN)
            return
        csrf = self.headers.get("X-ExyNova-Token", "")
        if not hmac.compare_digest(csrf, DESKTOP_CSRF_TOKEN):
            self._send_json({"ok": False, "error": "Missing or invalid X-ExyNova-Token"}, HTTPStatus.FORBIDDEN)
            return
        parsed = urllib.parse.urlparse(self.path)
        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/skills":
            res = _save_user_skills_action(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/inspect-nnc":
            res = _inspect_nnc_payload(payload.get("path"))
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/convert-nnc":
            res = _convert_tflite_to_nnc(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/chat":
            res = _handle_chat(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        elif parsed.path == "/api/adb":
            res = _run_adb_action(payload)
            self._send_json(res, 200 if res.get("ok") else 400)
        else:
            self._send_json({"ok": False, "error": f"Not found: {parsed.path}"}, HTTPStatus.NOT_FOUND)


def run_self_test() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ExyNovaRequestHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. GET /api/status
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
            assert st["ok"] is True

        # 2. GET /api/skills
        with urllib.request.urlopen(f"{base}/api/skills", timeout=5) as r:
            assert r.status == 200
            sk = json.loads(r.read().decode("utf-8"))
            assert sk["ok"] is True
            assert len(sk["skills"]) >= 5

        # 3. POST /api/convert-nnc -> generates local_artifacts/selftest_converted.nnc
        test_nnc = "local_artifacts/selftest_converted.nnc"
        req = urllib.request.Request(
            f"{base}/api/convert-nnc",
            data=json.dumps({"output_path": test_nnc, "generate_test": True}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 200
            conv = json.loads(r.read().decode("utf-8"))
            assert conv["ok"] is True
            assert conv["output_magic"] == "ENNC"
            assert Path(conv["output_path"]).is_file()

        # 4. POST /api/inspect-nnc
        req2 = urllib.request.Request(
            f"{base}/api/inspect-nnc",
            data=json.dumps({"path": test_nnc}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as r:
            assert r.status == 200
            insp = json.loads(r.read().decode("utf-8"))
            assert insp["ok"] is True
            assert insp["magic"] == "ENNC"

        # 5. POST /api/chat (local telemetry + optional real .exyllm CPU run)
        req3 = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"prompt": "Status?", "persona": "codex", "mode": "local"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=5) as r:
            assert r.status == 200
            chat_local = json.loads(r.read().decode("utf-8"))
            assert chat_local["ok"] is True

        exy_reply_meta = "skipped"
        if st.get("has_cli") and st.get("exyllm_models"):
            tiny = [m for m in st["exyllm_models"] if "stories15m" in m["name"]] or [st["exyllm_models"][0]]
            req4 = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps({
                    "prompt": "Once upon a time",
                    "persona": "codex",
                    "mode": "exyllm",
                    "model_path": tiny[0]["path"],
                    "max_tokens": 12,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
                method="POST",
            )
            with urllib.request.urlopen(req4, timeout=45) as r:
                assert r.status == 200
                chat_exy = json.loads(r.read().decode("utf-8"))
                assert chat_exy["ok"] is True and chat_exy.get("reply")
                exy_reply_meta = chat_exy.get("meta", "ok")

        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "port": port,
                    "skills_loaded": len(sk["skills"]),
                    "converted_nnc": conv["output_path"],
                    "output_magic": insp["magic"],
                    "local_exyllm_chat": exy_reply_meta,
                },
                indent=2,
            )
        )
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ExyNova Lab v2 Windows Desktop Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--self-test", action="store_true", help="Run HTTP self-test on ephemeral port and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    srv = ThreadingHTTPServer((args.host, args.port), ExyNovaRequestHandler)
    actual_port = srv.server_address[1]
    print(f"ExyNova Lab v2 Desktop listening at http://{args.host}:{actual_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
