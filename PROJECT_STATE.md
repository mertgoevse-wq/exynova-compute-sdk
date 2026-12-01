# ExyNova — Aktueller Projektstand (`PROJECT_STATE.md`, SSOT)

**Stand:** `2026-12-01T17:52+01:00` · **Aktive Phase:** `Phase 0 (Audit & Entscheidungen)` · **Branch:** `main` (Basis `5a48836`; `exynova-kernels` auf `ba8956d`)

## 1. Maßgebliche Informationsorte (Kein Dokument-Wildwuchs)

| Thema | Maßgebliche Datei |
|---|---|
| Nutzerfestlegungen (nicht erneut fragen) | [`USER_PREFERENCES.md`](USER_PREFERENCES.md) |
| Modulare Zielarchitektur & Technologie | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| Roadmap & Abnahmekriterien (Phase 0–13) | [`ROADMAP.md`](ROADMAP.md) & [`.exynova/tasks.json`](.exynova/tasks.json) |
| Feature- & Lückenstatus | [`FEATURE_MATRIX.md`](FEATURE_MATRIX.md) |
| Hardware-Wahrheit & Operator-Platzierung | [`HARDWARE_CAPABILITIES.md`](HARDWARE_CAPABILITIES.md) |
| Reproduzierbare Messwerte & Ablationen | [`BENCHMARKS.md`](BENCHMARKS.md) & [`.exynova/benchmarks/phase0_hardware_audit.json`](.exynova/benchmarks/phase0_hardware_audit.json) |
| Provider-Endpunkte & Limits | [`PROVIDER_MATRIX.md`](PROVIDER_MATRIX.md) |
| Standards, OSS & Companion-Bridges | [`COMPATIBILITY_MATRIX.md`](COMPATIBILITY_MATRIX.md) |
| Sicherheitsmodell & Code-Audit-Befunde | [`SECURITY_MODEL.md`](SECURITY_MODEL.md) |
| Entscheidungen & Offene Fragen | [`DECISIONS.md`](DECISIONS.md), [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md), [`.exynova/decisions/`](.exynova/decisions/) |
| Maschinenlesbare Verträge & Guards | [`contracts/v1/`](contracts/v1/) & [`tests/test_phase0_contracts.py`](tests/test_phase0_contracts.py) |

## 2. Verifizierter Ist-Stand nach Phase-0-Audit

- **Host-Umgebung (Windows 11 Pro, `C:` `51 GB` frei):** MSVC 2022, Android NDK `27.2.12479018`, Python `3.14.7`, Node `v24.22.1`, PowerShell `7.7.0`, FFmpeg `9.0.2`, SQLite `3.50.6` betriebsbereit. `rustup` hat **keine** installierte Standard-Toolchain.
- **Angeschlossenes Gerät:** `Samsung Galaxy A56 5G (SM-A566B)` via USB/ADB aktiv (`Android 17`, `SDK 37`, Kernel `6.6.127`).
- **Bestehende Test-Suites:**
  - Host CTest: **`6/6 PASS`** (`0.15 s`) inkl. aktualisiertem `exynova_cli` mit Ablations-Telemetrie.
  - `exynova-kernels` Host CTest: **`3/3 PASS`** (`0.25 s`).
  - Phase-0 Contracts & Security Tests (`test_phase0_contracts.py`): **`7/7 PASS`** (`0.013 s`).
  - Neue Phase-0 Live-Ablation auf A56: `Qwen2.5-0.5B Q4_0` GPU Hybrid **`2.365×` schneller** als CPU (`5.18 vs 2.19 tok/s`, TTFT `3.71 s vs 9.16 s`, bit-identische Greedy-Antwort, `0.0 °C` Akku-Delta).
- **Wichtige Audit-Entdeckungen:**
  1. `LlmEngine v3` nutzt Vulkan bisher nur für `MatVec`, noch nicht für 1D-Ops/Attention/Batched-Prefill; **Qwen3.5-4B** braucht `llama.cpp`/GGUF + M-RoPE/Gated-DeltaNet.
  2. Eigene LLMs auf physischer NPU (`/dev/vertex10`) bleiben durch Samsungs geschlossenen `NCP v26`-Compiler blockiert (`BLK-05`).
  3. Konkrete Sicherheitsbefunde in `windows/exynova_desktop.py`, `sdk/src/exynova_jni.cpp` und `MainActivity.java` sowie Fallback-Werte in `tools/generate_benchmark_charts.py` wurden dokumentiert und terminiert.
  4. Lokale Companion-Projekte **`Harmonora`** (`HarmonoraAI`, No-GPL Studio DAW) und **`TradeOra`** (`127.0.0.1:8765`, `PAPER_ONLY` + MCP) sind vorhanden und dokumentiert.
