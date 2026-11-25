# Projektstatus – ExyNova Compute SDK

**Stand:** 2026-11-25  
**Aktiver Branch:** `main`  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `s5e8855` / `erd8855`, `<REDACTED_SERIAL>`)

---

## Status-Matrix der Subsysteme

| Bereich | Modul / Pfad | Status | Details |
|---|---|---|---|
| **Phase 0–2: Bootstrap, Analyse & Matrix** | `docs/`, `research/` | `Hardwareverifiziert` | Toolchain (VS 2022, NDK 27.2, `aapt2`/`d8`/`apksigner`), A56-Inventar, Exynos-Familienmatrix |
| **Phase 4: ENN NPU & `.nnc`-Übersetzer** | `backends/npu_enn/`, `tools/model_to_nnc.py`, `compiler/src/nnc_converter.cpp` | `Hardwareverifiziert` (System-NNC) / `Blockiert` (Custom-Graph ohne `NCP v26`) | `EnnInitialize=0`, `.nnc` `open_session`/`execute_session` in `6.0–7.2 ms`; `TargetHw=2/1` FlatBuffers liefern `ENN_RET_FAILED (1)` mangels Samsung `NCP v26` Compiler-Binary |
| **Phase 5: Xclipse 540 GPU (`12` SPIR-V Kernels)** | `backends/vulkan/`, `tests/test_vulkan_compute.cpp` | `Hardwareverifiziert` | **13/13** Tests bestanden (`FP32`, `FP16`, `Q8_0`, `Q4_0`, `RoPE 0/1`, `RMSNorm`, `Conv2D`); persistent VRAM Weight-Cache; `Q4_0` **6.97×** schneller & **6.4×** kleiner als FP32 |
| **Phase 5/7: Echtes HF LLM (`LlmEngine` + `ETOK`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardwareverifiziert` | `TinyStories-15M Q4_0` (32k BPE) läuft live auf Xclipse 540 + ENN Context Pass (`7.12 tok/s`) |
| **Phase 8: Flappy Bird 4-Modi AI Game** | `android/.../FlappyBirdView.java`, `examples/flappy_bird_ai/` | `Hardwareverifiziert` | Spielbar + 50-Frame-Bench für `NPU`, `NPU+GPU`, `GPU`, `GPU+NPU` auf Galaxy A56 |
| **Phase 9: ExyNova Lab v3 (Android APK)** | `android/` (`com.exynova.lab`), `HuggingFaceCatalog.java` | `Hardwareverifiziert` | **Einfach ↔ Pro**, Animationen, 5 Chat-Themes, 20 kompatible & abliterated HF-Modelle, Flappy AI, SVG Charts |
| **Phase 10–14: Desktop Lab & Public `exynova-kernels`** | `windows/`, `docs/assets/*.svg`, `exynova-kernels` | `Hardwareverifiziert` / `Veröffentlicht` | `6/6` ExyNova CTest + `3/3` `exynova-kernels` CTest + Public GitHub Release |
