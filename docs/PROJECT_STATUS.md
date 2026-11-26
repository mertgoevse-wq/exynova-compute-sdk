# Projektstatus – ExyNova Compute SDK

**Stand:** 2026-11-26  
**Aktiver Branch:** `main`  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `s5e8855` / `Santa`, `<REDACTED_SERIAL>`)

---

## Status-Matrix der Subsysteme

| Bereich | Modul / Pfad | Status | Details |
|---|---|---|---|
| **Phase 0–2: Bootstrap, Analyse & Matrix** | `docs/`, `research/` | `Hardwareverifiziert` | Toolchain (VS 2022, NDK 27.2, `aapt2`/`d8`/`apksigner`), A56-Inventar, Exynos-Familienmatrix |
| **Phase 4: ENN NPU, Sister-Zoo & `.nnc`** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py`, `docs/SISTER_MODELS_AND_NPU_PORTING.md` | `Hardwareverifiziert` | **5/5** A55 (`ex8845`), `Rose` & `Santa` `.nnc`-Modelle (`HumanSeg`, `SID`, `aiUPSCALER`, `aiDEBLUR`, `aifrc`) + Custom `valid_add_cpu_hw1.nnc` öffnen und rechnen auf ENN `2.3.30` |
| **Phase 5: Xclipse 540 GPU (`14/14` Tests)** | `backends/vulkan/`, `tests/test_vulkan_compute.cpp` | `Hardwareverifiziert` | **2D Workgroup Dispatch (`M > 65535`)**, `MatVec Q4_0 Vocab (70000x64)` `max_abs_err=9.537e-07`, `960 MiB` Cache-Fix, `Q4_0` **5.29×** schneller (`38.83 µs`) |
| **Phase 5/7: Multi-LLM ChatML (`LlmEngine v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardwareverifiziert` | Wortgrenzen-BPE + Repetition-Penalty `1.12f` + `.exyllm v3`: **`Qwen2.5-1.5B Q4_0` `1.56 tok/s`** im **NPU+GPU Hybrid-Chat** (`1.29 tok/s` CLI), `Qwen2.5-0.5B Q8_0` `2.60 tok/s` |
| **Phase 8: Flappy AI & Neon Swarm (`128x KI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardwareverifiziert` | Flappy `GPU` `0.795 ms` (`1258 Hz`) / `NPU` `6.355 ms` (`157 Hz`); Neon Swarm `128x` `0.902 ms` (`1109 Hz` GPU) / `8.580 ms` (`GPU+NPU`) |
| **Phase 9: ExyNova Lab 4-Tab UI + Studio** | `android/src/com/exynova/lab/MainActivity.java` | `Hardwareverifiziert` | 4 Tabs (`Chat` + `NPU+GPU`, `Bild & NPU` Studio Vorher/Nachher + Foto-Picker, `Spiele`, `System`), sauberes UTF-8 |
| **Phase 10–15: CLI + Public `exynova-kernels`** | `tools/exynova_cli.cpp`, `docs/assets/*.svg`, `exynova-kernels` | `Hardwareverifiziert` / `Veröffentlicht` | `6/6` ExyNova CTest + `3/3` `exynova-kernels` CTest + aktuelle GitHub-Commits |
