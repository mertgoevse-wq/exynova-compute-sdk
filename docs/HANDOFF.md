# Agent Handoff – ExyNova Compute SDK

**Datum:** 2026-11-25  
**Aktiver Branch:** `main`  
**Letzter Stand:** Host-Tests grün (`4/4`), **Galaxy A56 Hardwareverifizierung abgeschlossen** für Vulkan Xclipse 540 (`23.19 GFLOPS`, 7/7 Kernels), OpenCL-Probe (`3.546`), ExyNova Compiler/SDK (`GPU_ONLY` + `AUTO` auf Gerät) sowie **Samsung ENN NPU-Ausführung im App-Kontext** (`ExyNovaHardwareLab-debug.apk`, `7.03 ms` mit `NpuUserDriver`).

## Verifizierte Befehle für sofortige Reproduktion

```powershell
# 1. Host-Suite
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure

# 2. Android-Binaries & Hardware Lab APK bauen
.\scripts\build_android_apk.ps1

# 3. CLI-Tests & Benchmarks auf verbundenem Galaxy A56
.\scripts\run_device_tests.ps1

# 4. Hardware Lab APK installieren & Live-Report abrufen
adb install -r local_artifacts\ExyNovaHardwareLab-debug.apk
adb shell "am start -W -S -n com.exynova.lab/.MainActivity"
adb shell "cat /sdcard/Android/data/com.exynova.lab/files/exynova_app_report.json"
```
