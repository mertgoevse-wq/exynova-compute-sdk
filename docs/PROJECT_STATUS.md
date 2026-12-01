# Projektstatus – ExyNova Compute SDK

> **Historischer Stand:** 2026-11-28. Aktuelle, maßgebliche Zusammenfassung: [`ANTIGRAVITY_HANDOFF.md`](../ANTIGRAVITY_HANDOFF.md).

**Stand:** 2026-11-28  
**Aktiver Branch:** `main`  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `s5e8855` / `Santa`, `<REDACTED_SERIAL>`)

---

## Status-Matrix der Subsysteme

| Bereich | Modul / Pfad | Status | Details |
|---|---|---|---|
| **Phase 0–2: Bootstrap, Analyse & Matrix** | `docs/`, `research/` | `Hardwareverifiziert` | Toolchain (VS 2022, NDK 27.2, `aapt2`/`d8`/`apksigner`), A56-Inventar, Exynos-Familienmatrix |
| **Phase 4: ENN NPU, Sister-Zoo & `.nnc`** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py`, `docs/SISTER_MODELS_AND_NPU_PORTING.md` | `Hardwareverifiziert` | **5/5** A55 (`ex8845`), `Rose` & `Santa` `.nnc`-Modelle (`HumanSeg`, `SID`, `aiUPSCALER`, `aiDEBLUR`, `aifrc`) + Custom `valid_add_cpu_hw1.nnc` (`0.387 ms`, `ENN_RET_SUCCESS`) laufen auf ENN `2.3.30` |
| **Phase 5: Xclipse 540 GPU (`15/15` + Batching)** | `backends/vulkan/`, `tests/test_vulkan_compute.cpp` | `Hardwareverifiziert` | **15/15 PASS (`0 failures`)**: **Batched QKV/FFN (`matvec_q4_0_batch`/`q8_0_batch`)**, `1408 MiB` VRAM-Cache, `2D Workgroup Dispatch (M > 65535)`, `Q4_0` **6.39×** schneller (`37.66 µs`) |
| **Phase 5/7: Multi-LLM Engine (`Streaming + KV-Reuse`)** | `runtime/src/llm_engine.cpp`, `tests/test_llm_engine.cpp` | `Hardwareverifiziert` | **`Qwen2.5-1.5B Q4_0` `2.85 tok/s`** live im NPU+GPU Hybrid-Chat (`2.61 tok/s` CLI), **`Qwen2.5-0.5B Q8_0` `5.71 tok/s`**, **`SmolLM2-135M` `6.52 tok/s`**, **`TinyStories-15M` `28.43 tok/s`** + UTF-8 Streaming, Cancel & KV-Prefix-Reuse |
| **Phase 8: Flappy AI & Neon Swarm (`128x KI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardwareverifiziert` | Flappy `GPU` `0.711 ms` (`1406 Hz`) / `NPU` `6.896 ms` (`145 Hz`); Neon Swarm `128x` `0.629 ms` (`1589 Hz` GPU) / `8.493 ms` (`GPU+NPU`) |
| **Phase 9: ChatGPT-UI Android App v6 + Desktop** | `android/src/com/exynova/lab/`, `windows/exynova_desktop.py` | `Hardwareverifiziert` / `Host-getestet` | ChatGPT-Mobil-Layout (Startkarten, Slide-Out-Sidebar-Drawer, Chat-Verlauf, Live-Streaming + Stopp-Knopf, Bild-Studio PNG-Export, NPU+GPU Vision-Chat) live auf `SM-A566B` per Screenshots verifiziert |
| **Phase 10–17: CLI + Public `exynova-kernels`** | `tools/exynova_cli.cpp`, `docs/assets/*.svg`, `exynova-kernels` | `Hardwareverifiziert` / `Veröffentlicht` | `7/7` ExyNova CTest + `3/3` `exynova-kernels` CTest (separates Schwester-Repo) + aktuelle GitHub-Commits |
