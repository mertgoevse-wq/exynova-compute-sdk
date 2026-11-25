# Agent Handoff – ExyNova Compute SDK

**Datum:** 2026-11-25  
**Aktiver Branch:** `main`  
**Letzter Stand:** Host-Tests grün (`4/4`), SPIR-V-Shader validiert (`6/6`), Android ARM64 Binaries kompiliert (`[20/20]`), Galaxy A56 USB-Verbindung aktuell getrennt.

## Was bereits vollständig funktioniert

1. **NPU Reverse Engineering (abgeschlossen auf Binary- & Container-Ebene):**
   - Exakte `dlsym`-Namen von `libenn_public_api_cpp.so` (`ENN_VERSION_2.3.30`) in [NPU_REVERSE_ENGINEERING.md](NPU_REVERSE_ENGINEERING.md) und `backends/npu_enn/src/enn_backend.cpp`.
   - `tools/nnc_inspect.py` parst reale Samsung `ENNC` + `NCP v26` Modelle inklusive Quantisierung, Shapes und Compiler-Flags.
2. **GPU Vulkan Backend (kompiliert & validiert):**
   - 6 GLSL-450-Compute-Shader in `backends/vulkan/shaders/` mit `tools/compile_shaders.py` (`glslc` + `spirv-val`) in `backends/vulkan/generated/shaders_spv.h` eingebettet.
   - `VulkanComputeBackend` unterstützt `Add`, `Mul`, `Relu`, `SiLU`, `Softmax` und Tiled `MatMul` mit Timestamp-Queries.
3. **Compiler, Runtime & SDK (Host-getestet):**
   - `ExyNova IR v1`, Shape Inference, DCE, Operator Fusion (`MatMul+Relu`, `Conv2D+Relu`), Memory-Liveness-Plan.
   - `Partitioner` (`Exynos1580Profile`) ohne stillen CPU-Fallback im Strict-Modus.
   - `.exyn` Binärformat mit CRC32-Integritätsprüfung.
   - C++17 & C11 SDK + JNI-Bridge (`sdk/src/exynova_jni.cpp`) + `tools/exynova_cli.cpp`.

## Sofortiger Einstieg für den nächsten Agenten

1. Prüfe `adb devices -l`. Sobald das Galaxy A56 verbunden ist:
   ```powershell
   .\scripts\run_device_tests.ps1
   ```
2. Werte `local_artifacts/device_test_run.log` und `local_artifacts/a56_bench_results.json` aus:
   - Aktualisiere `docs/HARDWARE_EVIDENCE.md` mit den realen Xclipse-540-Limits, Latenzen und GFLOPS.
   - Prüfe die Ausgabe von `exynova_npu_probe`:
     - Falls `EnnInitialize()` in `u:r:shell:s0` wegen SELinux oder Linker-Namespace scheitert (`ENN_RET_FAILED_SERVICE_NULL` oder `dlopen`-Verweigerung), baue eine minimale Kotlin/JNI-Test-APK unter `android/` (nutzt bereits vorbereitetes `sdk/src/exynova_jni.cpp`), installiere sie per `adb install` und teste ENN aus dem `untrusted_app`-Kontext.
