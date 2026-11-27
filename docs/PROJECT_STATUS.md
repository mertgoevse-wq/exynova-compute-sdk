# Projektstatus – ExyNova Compute SDK

**Stand:** 2026-11-27  
**Aktiver Branch:** `main`  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `s5e8855` / `Santa`, `<REDACTED_SERIAL>`, aktuell nicht verbunden)

---

## Status-Matrix der Subsysteme

| Bereich | Modul / Pfad | Status | Details |
|---|---|---|---|
| **Phase 0–2: Bootstrap, Analyse & Matrix** | `docs/`, `research/` | `Hardwareverifiziert` | Toolchain (VS 2022, NDK 27.2, `aapt2`/`d8`/`apksigner`), A56-Inventar, Exynos-Familienmatrix |
| **Phase 4: ENN NPU, Sister-Zoo & `.nnc`** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py`, `docs/SISTER_MODELS_AND_NPU_PORTING.md` | `Hardwareverifiziert` | **5/5** A55 (`ex8845`), `Rose` & `Santa` `.nnc`-Modelle (`HumanSeg`, `SID`, `aiUPSCALER`, `aiDEBLUR`, `aifrc`) + Custom `valid_add_cpu_hw1.nnc` öffnen und rechnen auf ENN `2.3.30` |
| **Phase 5: Xclipse 540 GPU (`14/14` Tests)** | `backends/vulkan/`, `tests/test_vulkan_compute.cpp` | `Hardwareverifiziert` | **2D Workgroup Dispatch (`M > 65535`)**, `MatVec Q4_0 Vocab (70000x64)` `max_abs_err=9.537e-07`, `960 MiB` Cache-Fix, `Q4_0` **5.29×** schneller (`38.83 µs`) |
| **Phase 5/7: Multi-LLM Engine (`Streaming + KV-Reuse`)** | `runtime/src/llm_engine.cpp`, `tests/test_llm_engine.cpp` | `Hardwareverifiziert` + `Host-getestet` | Auf A56: `Qwen2.5-1.5B Q4_0` `1.56 tok/s`, `Qwen2.5-0.5B Q8_0` `2.60 tok/s`. Neu (`Host-getestet`): **UTF-8 `StreamCallback`, Early-Cancel, Multi-Turn KV-Prefix-Reuse, C++ `.bin` -> `.exyllm` Konverter** |
| **Phase 8: Flappy AI & Neon Swarm (`128x KI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardwareverifiziert` | Flappy `GPU` `0.795 ms` (`1258 Hz`) / `NPU` `6.355 ms` (`157 Hz`); Neon Swarm `128x` `0.902 ms` (`1109 Hz` GPU) / `8.580 ms` (`GPU+NPU`) |
| **Phase 9: ExyNova Lab ChatGPT-UI + Desktop** | `android/src/com/exynova/lab/`, `windows/exynova_desktop.py`, `scripts/install_when_connected.ps1` | `Kompiliert` / `Host-getestet` | ChatGPT-Design (Slide-Out-Sidebar, `ChatSessionStore` Verlauf, leere Startkarten, `↑`/`■` Streaming/Stopp, Foto-NPU-Vision, Skills, In-App TinyStories Downloader) & Desktop-`.exyllm`-Chat (**APK `9.34 MB` bereit für A56**) |
| **Phase 10–16: CLI + Public `exynova-kernels`** | `tools/exynova_cli.cpp`, `docs/assets/*.svg`, `exynova-kernels` | `Host-getestet` / `Veröffentlicht` | `6/6` ExyNova CTest (`0.53 s`) + Desktop Self-Test `PASS` (`63.98 tok/s` TinyStories / `2.07 tok/s` Qwen2.5-0.5B Host) + `3/3` `exynova-kernels` CTest |
