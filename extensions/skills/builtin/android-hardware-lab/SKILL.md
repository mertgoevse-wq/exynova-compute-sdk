---
name: Android Hardware Lab
description: Samsung Galaxy A56 (Exynos 1580 / S5E8855) ENN 2.3.30 NPU, Xclipse 540 Vulkan compute, and ADB hardware verification.
triggers:
  - /npu
  - '\npu'
  - /bench
  - '\bench'
  - /doctor
  - '\doctor'
  - exynos
  - xclipse
  - vulkan
  - enn
  - adb
---

# Android Hardware Lab

Operate on verified Exynos 1580 (`S5E8855`) and Xclipse 540 (RDNA mobile, Wave64, 32 KB LDS) hardware workflows.

## Rules
1. Never fabricate latency, tok/s, GFLOPS, or NPU pass statuses; report exact observed measurements.
2. Check `ExecutionReport::any_fallback` and per-node backend traces (`NPU_ENN`, `GPU_VULKAN`, `CPU_REFERENCE`) to catch silent CPU fallbacks.
3. Distinguish clearly between `Host-getestet`, `Kompiliert`, `Auf Gerät ausgeführt`, and `Hardwareverifiziert`.
4. Respect Android SELinux boundaries (e.g., `/dev/vertex10` permissions via `libenn_public_api_cpp.so` and `EnnInitialize` / `EnnOpenModel` / `EnnExecuteModelId`).
