"""Tests for the desktop device/converter controllers and the static UI."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from contracts.v1 import check_workspace_path_safe
from windows.controllers.converter_controller import ConverterServices, convert_tflite_to_nnc, inspect_nnc_payload
from windows.controllers.device_controller import (
    DeviceServices,
    collect_device_telemetry,
    collect_status,
    list_nnc_files,
    parse_battery_output,
    parse_meminfo_output,
    parse_thermal_output,
    run_adb_action,
)

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _device_services(root: Path, *, which=lambda _name: "/usr/bin/adb", run=None) -> DeviceServices:
    return DeviceServices(
        root_dir=root,
        local_artifacts=root / "local_artifacts",
        app_report_file=root / "local_artifacts" / "app.json",
        live_report_file=root / "local_artifacts" / "live.json",
        bench_results_file=root / "local_artifacts" / "bench.json",
        device_profile_file=root / "local_artifacts" / "profile.json",
        model_to_nnc_script=root / "tools" / "model_to_nnc.py",
        skills_state=lambda: {
            "ok": True,
            "active_count": 1,
            "skills": [{"id": "code-review", "enabled": True}],
        },
        list_models=lambda: [{"name": "tiny.exyllm", "path": "local_artifacts/models/tiny.exyllm", "size_mb": 1.0}],
        find_cli=lambda: root / "build-host" / "exynova_cli.exe",
        which=which,
        run=run or (lambda *a, **k: subprocess.CompletedProcess(a, 0, "", "")),
    )


class ParsingTests(unittest.TestCase):
    def test_battery_output(self) -> None:
        parsed = parse_battery_output(
            "Current Battery Service state:\n  status: 2\n  level: 62\n  voltage: 4023\n  temperature: 338\n"
        )
        self.assertEqual(parsed["temperature_c"], 33.8)
        self.assertEqual(parsed["level_percent"], 62)
        self.assertEqual(parsed["voltage_mv"], 4023)
        self.assertEqual(parsed["status"], 2)

    def test_thermal_parser_prefers_current_hal_block(self) -> None:
        text = (
            "Thermal Status: 0\n"
            "Cached temperatures:\n"
            "\tTemperature{mValue=99.0, mType=0, mName=AP, mStatus=0}\n"
            "Current temperatures from HAL:\n"
            "\tTemperature{mValue=39.3, mType=0, mName=AP, mStatus=0}\n"
            "\tTemperature{mValue=33.8, mType=2, mName=BAT, mStatus=0}\n"
            "\tTemperature{mValue=0.0, mType=2, mName=SUBBAT, mStatus=0}\n"
        )
        parsed = parse_thermal_output(text)
        self.assertEqual(parsed["temperatures"]["AP"], 39.3)
        self.assertEqual(parsed["temperatures"]["BAT"], 33.8)
        self.assertNotIn("SUBBAT", parsed["temperatures"])
        self.assertEqual(parsed["status"], 0)

    def test_meminfo_output(self) -> None:
        parsed = parse_meminfo_output("MemTotal: 7594836 kB\nMemFree: 310748 kB\nMemAvailable: 3046240 kB\n")
        self.assertEqual(parsed, {"total_kb": 7594836, "available_kb": 3046240, "free_kb": 310748})


class DeviceControllerTests(unittest.TestCase):
    def test_status_collects_models_nnc_and_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "local_artifacts").mkdir(parents=True)
            (root / "local_artifacts" / "sample.nnc").write_bytes(b"ENNC")
            _write(root / "local_artifacts" / "app.json", {"device_model": "SM-A566B"})
            status = collect_status(_device_services(root))
            self.assertTrue(status["ok"])
            self.assertTrue(status["has_adb"])
            self.assertEqual(status["exyllm_models"][0]["name"], "tiny.exyllm")
            self.assertEqual(status["nnc_files"], ["local_artifacts/sample.nnc"])
            self.assertEqual(status["active_skills"], 1)
            self.assertEqual(status["app_report"]["device_model"], "SM-A566B")

    def test_list_nnc_files_includes_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "local_artifacts" / "nnc_samples").mkdir(parents=True)
            (root / "local_artifacts" / "a.nnc").write_bytes(b"x")
            (root / "local_artifacts" / "nnc_samples" / "b.nnc").write_bytes(b"x")
            self.assertEqual(
                list_nnc_files(_device_services(root)),
                ["local_artifacts/a.nnc", "local_artifacts/nnc_samples/b.nnc"],
            )

    def test_adb_unknown_action_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = run_adb_action({"action": "explode"}, _device_services(Path(tmp)))
            self.assertFalse(res["ok"])
            self.assertIn("Unknown ADB/Control action", res["error"])

    def test_adb_devices_uses_the_injected_runner(self) -> None:
        calls: list[list[str]] = []

        def fake_run(args, **kwargs):
            calls.append(list(args))
            return subprocess.CompletedProcess(args, 0, "List of devices attached\nTESTSERIAL001 device", "")

        with tempfile.TemporaryDirectory() as tmp:
            res = run_adb_action({"action": "devices"}, _device_services(Path(tmp), run=fake_run))
            self.assertTrue(res["ok"])
            self.assertIn("TESTSERIAL001", res["stdout"])
            self.assertEqual(calls[0][1:], ["devices", "-l"])

    def test_push_nnc_blocks_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = run_adb_action(
                {"action": "push_nnc", "nnc_path": "../../outside.nnc"},
                _device_services(Path(tmp)),
            )
            self.assertFalse(res["ok"])
            self.assertIn("Unsafe workspace path", res["error"])

    def test_telemetry_is_honest_without_adb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = collect_device_telemetry(_device_services(Path(tmp), which=lambda _n: None))
            self.assertFalse(res["ok"])
            self.assertFalse(res["available"])
            self.assertIn("adb executable not found", res["error"])

    def test_telemetry_parses_adb_blocks(self) -> None:
        payload = (
            "__BATTERY__\n  level: 62\n  voltage: 4023\n  temperature: 338\n"
            "__THERMAL__\nThermal Status: 0\nCurrent temperatures from HAL:\n"
            "\tTemperature{mValue=39.3, mType=0, mName=AP, mStatus=0}\n"
            "\tTemperature{mValue=33.8, mType=2, mName=BAT, mStatus=0}\n"
            "__MEM__\nMemTotal: 7594836 kB\nMemAvailable: 3046240 kB\n"
            "__MODEL__\nSM-A566B\n"
        )

        def fake_run(args, **kwargs):
            self.assertEqual(args[1], "shell")
            return subprocess.CompletedProcess(args, 0, payload, "")

        with tempfile.TemporaryDirectory() as tmp:
            res = collect_device_telemetry(_device_services(Path(tmp), run=fake_run))
            self.assertTrue(res["ok"])
            self.assertTrue(res["available"])
            self.assertEqual(res["model"], "SM-A566B")
            self.assertEqual(res["battery"]["temperature_c"], 33.8)
            self.assertEqual(res["thermal"]["temperatures"]["AP"], 39.3)
            self.assertEqual(res["memory"]["available_kb"], 3046240)


class ConverterControllerTests(unittest.TestCase):
    def _services(self, root: Path) -> ConverterServices:
        return ConverterServices(
            root_dir=root,
            local_artifacts=root / "local_artifacts",
            model_to_nnc_script=root / "tools" / "model_to_nnc.py",
            list_nnc_files=lambda: [],
            resolve_path=lambda raw: _resolve(root, raw),
        )

    def test_generate_test_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = convert_tflite_to_nnc(
                {
                    "output_path": "local_artifacts/generated.nnc",
                    "generate_test": True,
                },
                self._services(root),
            )
            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(res["input_magic"], "TFL3")
            self.assertEqual(res["output_magic"], "ENNC")
            self.assertTrue((root / "local_artifacts" / "generated.nnc").is_file())

    def test_inspect_roundtrip_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            services = self._services(root)
            converted = convert_tflite_to_nnc(
                {"output_path": "local_artifacts/generated.nnc", "generate_test": True},
                services,
            )
            inspected = inspect_nnc_payload("local_artifacts/generated.nnc", services)
            self.assertTrue(inspected["ok"])
            self.assertEqual(inspected["magic"], converted["output_magic"])
            missing = inspect_nnc_payload("local_artifacts/nope.nnc", services)
            self.assertFalse(missing["ok"])
            self.assertIn("File not found", missing["error"])

    def test_path_escape_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = convert_tflite_to_nnc(
                {"output_path": "../../escape.nnc", "generate_test": True},
                self._services(Path(tmp)),
            )
            self.assertFalse(res["ok"])
            self.assertIn("Unsafe workspace path", res["error"])


def _resolve(root: Path, raw: str) -> Path:
    ok, resolved = check_workspace_path_safe(root, raw)
    if not ok:
        raise ValueError(f"Unsafe workspace path blocked ({resolved}): {raw}")
    return Path(resolved)


class StaticUiTests(unittest.TestCase):
    def test_index_html_is_static_and_has_one_csrf_placeholder(self) -> None:
        ui = (ROOT / "windows" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertEqual(ui.count("__EXYNOVA_CSRF_TOKEN__"), 1)
        for marker in ("chatLog", "/api/telemetry", "/api/health", "renderMarkdown", "sendChat", "providerSelect"):
            self.assertIn(marker, ui)

    def test_desktop_composition_root_renders_the_file(self) -> None:
        from windows import exynova_desktop

        self.assertFalse(hasattr(exynova_desktop, "INDEX_HTML"))
        html = exynova_desktop._render_index_html()
        self.assertIn(exynova_desktop.DESKTOP_CSRF_TOKEN, html)
        self.assertNotIn("__EXYNOVA_CSRF_TOKEN__", html)

    def test_desktop_self_test_imports_controllers(self) -> None:
        from windows import exynova_desktop

        self.assertTrue(callable(exynova_desktop._collect_status))
        self.assertTrue(callable(exynova_desktop._run_adb_action))
        self.assertTrue(callable(exynova_desktop._convert_tflite_to_nnc))
        self.assertTrue(callable(exynova_desktop._device_telemetry))


if __name__ == "__main__":
    unittest.main()
