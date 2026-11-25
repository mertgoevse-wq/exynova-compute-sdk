# Projektstatus – ExyNova Compute SDK

**Stand:** 2026-11-25  
**Aktiver Branch:** `main` (Worktree `feat/exynova-hardware-research` integriert)  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `s5e8855` / `erd8855`, `<REDACTED_SERIAL>`)

---

## Status-Matrix der Subsysteme

| Bereich | Modul / Pfad | Status | Details |
|---|---|---|---|
| **Phase 0: Bootstrap & Merge** | `.gitignore`, `CMakeLists.txt`, `AGENTS.md`, `CLAUDE.md` | `Hardwareverifiziert` | Toolchain (VS 2022, NDK 27.2.12479018, Ninja, `glslc`, `spirv-val`) verifiziert; Branches auf `main` zusammengeführt |
| **Phase 1: Geräte- & ENN-Analyse** | `docs/DEVICE_ANALYSIS.md`, `docs/NPU_REVERSE_ENGINEERING.md` | `Hardwareverifiziert` | `ENN_VERSION_2.3.30`, 82 mangled Symbole, Struct-Offsets, NNAPI-Fehlen, 3 `.nnc` (`NCP v26`), `custom_mode_config.json` |
| **Phase 2: Exynos-Forschung** | `research/EXYNOS_FAMILY_MATRIX.md`, `research/OPEN_QUESTIONS.md` | `Implementiert` | Vergleich A56 (`S5E8855`), Tab S10 FE, A55 (`S5E8845`), 1380–2600 aus `a55-kernel`, `a56-kernel`, `executorch`, `litert` |
| **Phase 4: NPU Reverse Engineering** | `tools/nnc_inspect.py`, `backends/npu_enn/` | `Kompiliert` / `Hardwareverifiziert` (Analyse) | `nnc_inspect.py` an 3 echten A56-Modellen verifiziert; `exynova_npu_probe` ARM64 gebaut (Device-Run wartet auf USB-Reconnect) |
| **Phase 5: GPU Vulkan (Xclipse 540)** | `backends/vulkan/`, `tools/compile_shaders.py`, `tests/test_vulkan_compute.cpp` | `Kompiliert` / `Host-getestet` (`gpu_probe`) | 6 GLSL-Shader mit `spirv-val` validiert; `test_vulkan_probe` 38/38 bestanden; `test_vulkan_compute` ARM64 gebaut |
| **Phase 6: ExyNova Compiler** | `compiler/` (`ir`, `partitioner`, `artifact`) | `Host-getestet` | ExyNova IR v1, DCE, Fusion, Liveness-Plan, Strict/Hybrid-Partitioner, `.exyn` CRC32; `test_compiler_ir` 46/46 bestanden |
| **Phase 7/8: Runtime, SDK & CLI** | `runtime/`, `sdk/`, `tools/exynova_cli.cpp` | `Host-getestet` / `Kompiliert` | `test_sdk_e2e` 37/37 bestanden; `exynova_cli.exe` auf Host verifiziert; ARM64 `exynova_cli` gebaut |
| **Phase 9: Android Hardware Lab App** | `android/`, `sdk/src/exynova_jni.cpp` | `In Entwicklung` | JNI-Bridge (`exynova_jni.cpp`) NDK-kompiliert; vollständige Compose-UI folgt nach Live-Device-Test |
| **Phase 14: CI & Hygiene** | `.github/workflows/ci.yml`, `docs/HANDOFF.md` | `Implementiert` | Host- & Android-CI-Workflow eingerichtet, Seriennummern bereinigt |

---

## Aktuelle Build- & Testmetriken

- **Host-Suite (`ctest --test-dir build-host -C Release --output-on-failure`):** `4/4` Test-Binaries bestanden (`test_vulkan_probe`, `test_cpu_ref`, `test_compiler_ir`, `test_sdk_e2e`).
- **SPIR-V-Validierung (`python tools/compile_shaders.py`):** `6/6` Compute-Shader durch `spirv-val` (`vulkan1.1`) ohne Fehler validiert.
- **Android ARM64 Build (`build-android`, Ninja + NDK 27.2, `-DANDROID_STL=c++_static`):** `20/20` Build-Schritte fehlerfrei abgeschlossen (`test_vulkan_compute`, `exynova_npu_probe`, `exynova_cli`).
- **Aktueller Blocker für Live-Hardware-Lauf:** Die USB/ADB-Verbindung zum Galaxy A56 wurde nach den Reverse-Engineering-Dumps unterbrochen (`adb devices -l` leer). Sobald das Gerät wieder verbunden ist, führt `.\scripts\run_device_tests.ps1` alle 3 ARM64-Binaries direkt aus.
