# CLAUDE.md — ExyNova Compute SDK Project Guide

This repository (`ExyNova`) develops an open-source heterogeneous compute SDK & Android lab targeting **Samsung Galaxy A56 5G (`SM-A566B`, Exynos 1580 / `s5e8855`)**: **Xclipse 540 GPU (Vulkan 1.3)** and **Samsung ENN 2.3.30 NPU (`/dev/vertex10`)**.

## Build & Test Rules (Windows 11 + Android NDK)
- **Host CMake + Tests:**
  - `cmake --build build-host --config Release -j 4`
  - `ctest --test-dir build-host -C Release --output-on-failure`
- **Android APK + ARM64 binaries:**
  - Use `powershell -ExecutionPolicy Bypass -File scripts/build_android_apk.ps1` (outputs `local_artifacts\ExyNovaHardwareLab-debug.apk` and builds `build-android\test_vulkan_compute`, `build-android\exynova_cli`, `libexynova_jni.so`).
  - **NEVER** run host and Android builds concurrently (`-j 4` max on 16 GB RAM host).
- **SPIR-V Shaders (`backends/vulkan/shaders/*.comp`):**
  - Always run `python tools/compile_shaders.py` after editing any `.comp` shader to regenerate & `spirv-val` validate `backends/vulkan/generated/shaders_spv.h`.
- **Android 15 SELinux:**
  - Store app-readable `.exyllm` / `.tok` / `.nnc` files under `/sdcard/Android/data/com.exynova.lab/files/` (not only `/data/local/tmp/`).
- **Host Contract & Security Tests:**
  - `python -m unittest discover -s tests -p "test_*.py" -v`
- **Git & Public Hygiene:**
  - NEVER commit device serials, API keys, `.apk`, `.keystore`, `.exyllm`, `.tok`, `.nnc`, `.png`, `.exynova/sessions/`, `.exynova/checkpoints/`, `.exynova/events.jsonl`, or `local_artifacts/`.
  - Public mirror repo lives at `C:\Users\Win11 Pro\Projects\exynova-kernels` -> `https://github.com/mertgoevse-wq/exynova-kernels`.
  - See `AGENTS.md`, `PROJECT_STATE.md`, and `HANDOFF_CONTEXT.md` for canonical SSOT docs, verified hardware truth, and current tasks.
