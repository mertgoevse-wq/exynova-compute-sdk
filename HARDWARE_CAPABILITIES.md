# ExyNova — Hardware Capability Matrix & Wahrheitsbericht (SSOT)

Verbindlich nach **Abschnitt 4.1 (Hardwarewahrheit)**: Strikte Trennung in `VERIFIED` / `PARTIALLY VERIFIED` / `EXPERIMENTAL` / `UNSUPPORTED` / `BLOCKED` / `NOT TESTED`.

## 1. Geräte- & Backend-Matrix

| Gerät / Subsystem | Zustand | Exakte Ausführungsrealität | Beleg |
|---|---|---|---|
| **Dell Latitude 5530 (Windows 11 Pro, i5-1245U, 16 GB RAM)** | `VERIFIED` | Nativ ohne WSL: Python `3.14.7`, Rust `1.100.1`, Node `24.22.1`, MSVC 2022, FFmpeg `9.0.2`, SQLite `3.50.6` (`48.9 GB` SSD frei) | `exynova doctor`, `ctest 6/6` |
| **Galaxy A56 (`SM-A566B`, Android 17 / SDK 37) — CPU ARMv9** | `VERIFIED` | Deterministische Referenz (`cpu_all_ops`), schneller als Sync-GPU-Hybrid bei Mini-Modellen (`SmolLM2-135M`: `7.25 tok/s` vs `6.84 tok/s`) | `phase0_hardware_audit.json` |
| **Galaxy A56 — Samsung Xclipse 540 GPU (Vulkan SPAL 25.3.21)** | `VERIFIED` (13 Kernels) / `PARTIALLY VERIFIED` (LLM Hybrid) | 13 SPIR-V-Kernels (`subgroup_arithmetic=true`, Wave64, `1408 MiB` Gewichtscache, `12` `slot_buffers`). **Neu:** Shader #13 `matvec_q4_0_tiled4` (`subgroupAdd`, Auto-Dispatch `M >= 1536`) erreicht **`2.79×`** bei `(4096×1536)`. Im `LlmEngine v3` laufen `MatVec` auf GPU (`2.14×` bei `Qwen2.5-0.5B`), 1D-Ops & Attention noch auf CPU. | `test_vulkan_compute` (`0 failure(s)`), `exynova-kernels` `3/3 PASS` |
| **Samsung ENN `2.3.30` — Eigene ENNC-v211-Container (`TargetHw=1`)** | `PARTIALLY VERIFIED` (CPU-Treiber in ENN!) | `valid_add_cpu_hw1.nnc` kehrt mit `ENN_RET_SUCCESS` zurück (`0.387 ms`), nutzt **`TargetHw=1` (`libenn_user_driver_cpu.so`)**, **nicht** NPU. Aus ADB-`shell` durch SELinux gesperrt (`ENN_RET_FAILED(1)`), läuft nur in der App-UID. | `local_artifacts/live_report.json#L212-L260` |
| **Samsung ENN `2.3.30` — Physische NPU (`/dev/vertex10`, `TargetHw=4`)** | `VERIFIED` (5 Samsung-Modelle) / **`BLOCKED` (`BLK-05`)** für eigene LLMs | 5 vorcompilierte Samsung-`NCP v26`-Modelle laufen dynamisch (`Scene A != Scene B` FNV-1a-Hash) auf `/dev/vertex10`. Eigene LLMs durch geschlossenen Offline-Compiler (`nncontainer-gen`) blockiert. | `live_report.json#L67-L135`, `nnc_converter.cpp` |
| **Qwen3.5-4B (`Qwen/Qwen3.5-4B`) in `LlmEngine v3`** | `UNSUPPORTED` (aktuell) | Nutzt 24× **Gated DeltaNet** + 8× **Full Attention (`head_dim=256`, `attn_output_gate`, Partial M-RoPE `0.25`)** + 24-Layer ViT. Zielpfad ab Phase 4: **`llama.cpp` GGUF + `mmproj`**. | `huggingface.co/Qwen/Qwen3.5-4B` |
| **OnePlus 6T & Raspberry Pi 400** | `NOT TESTED` | Geplant ab Phase 10. | — |
