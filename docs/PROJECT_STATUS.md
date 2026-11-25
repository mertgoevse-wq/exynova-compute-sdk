# Projektstatus – ExyNova Compute SDK

**Stand:** 2026-11-25  
**Aktiver Branch:** `main`  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `s5e8855` / `erd8855`, `<REDACTED_SERIAL>`)

---

## Status-Matrix der Subsysteme

| Bereich | Modul / Pfad | Status | Details |
|---|---|---|---|
| **Phase 0: Bootstrap & Merge** | `.gitignore`, `CMakeLists.txt`, `AGENTS.md`, `CLAUDE.md` | `Hardwareverifiziert` | Toolchain (VS 2022, NDK 27.2.12479018, Ninja, `aapt2`/`d8`/`apksigner`) verifiziert; Branches auf `main` vereint |
| **Phase 1: Geräte- & ENN-Analyse** | `docs/DEVICE_ANALYSIS.md`, `docs/NPU_REVERSE_ENGINEERING.md` | `Hardwareverifiziert` | `ENN_VERSION_2.3.30`, 82 mangled Symbole, Struct-Offsets, NNAPI-Fehlen, OpenCL `3.546` entdeckt |
| **Phase 2: Exynos-Forschung** | `research/EXYNOS_FAMILY_MATRIX.md`, `research/OPEN_QUESTIONS.md` | `Implementiert` | Vergleich A56 (`S5E8855`), Tab S10 FE, A55 (`S5E8845`), 1380–2600 |
| **Phase 4: NPU Reverse Engineering & ENN Backend** | `tools/nnc_inspect.py`, `backends/npu_enn/` | `Hardwareverifiziert` (App-Kontext) / `Blockiert` (`shell`) | In `ExyNovaHardwareLab`-APK: `EnnInitialize=0`, `.nnc` geöffnet (`13.64 ms`) & ausgeführt (`7.03 ms`, `NpuUserDriver`); in `adb shell` per Binder `EPERM` blockiert |
| **Phase 5: GPU Vulkan & OpenCL (Xclipse 540)** | `backends/vulkan/`, `tests/test_vulkan_compute.cpp` | `Hardwareverifiziert` | 7/7 Vulkan-Kernels auf A56 bestanden (`0` Fehler, bis **23.19 GFLOPS** / **34.58×** Speedup vs CPU); OpenCL `Samsung Xclipse 540 (3.546)` verifiziert |
| **Phase 6: ExyNova Compiler** | `compiler/` (`ir`, `partitioner`, `artifact`) | `Hardwareverifiziert` / `Host-getestet` | `test_compiler_ir` 46/46 OK; Strict `GPU_ONLY` & heterogener `AUTO`-Graph live auf A56 ausgeführt |
| **Phase 7/8: Runtime, SDK & CLI** | `runtime/`, `sdk/`, `tools/exynova_cli.cpp` | `Hardwareverifiziert` / `Host-getestet` | `test_sdk_e2e` 37/37 OK; `exynova_cli` & `libexynova_jni.so` auf A56 verifiziert |
| **Phase 9: ExyNova Hardware Lab App** | `android/`, `scripts/build_android_apk.ps1` | `Auf Gerät ausgeführt` / `Hardwareverifiziert` | Natives Carbon/Obsidian-UI installiert & auf A56 gestartet; erzeugt Live-JSON-Telemetrie |
| **Phase 14: CI & Hygiene** | `.github/workflows/ci.yml`, `docs/HANDOFF.md` | `Implementiert` | Host- & Android-CI-Workflow eingerichtet, Seriennummern bereinigt |
