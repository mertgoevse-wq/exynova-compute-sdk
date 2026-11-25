# Projektstatus – ExyNova Compute SDK

**Stand:** 2026-11-25  
**Aktiver Branch:** `main`  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, `s5e8855` / `erd8855`, `<REDACTED_SERIAL>`)

---

## Status-Matrix der Subsysteme

| Bereich | Modul / Pfad | Status | Details |
|---|---|---|---|
| **Phase 0–2: Bootstrap, Analyse & Matrix** | `docs/`, `research/` | `Hardwareverifiziert` | Toolchain (VS 2022, NDK 27.2, `aapt2`/`d8`/`apksigner`), A56-Inventar, Exynos-Familienmatrix |
| **Phase 4: ENN NPU & `.nnc` Deep-Dive** | `backends/npu_enn/`, `tools/model_to_nnc.py`, `docs/NPU_NNC_DEEP_DIVE.md` | `Hardwareverifiziert` (`valid_add_cpu_hw1` + System-NNC) | Dynamischer `/dev/vertex10` Szenen-Beweis (`7.14 ms` vs `8.52 ms`, Hash `3f9058db92cf6a68` != `b4b8477a5f793400`); **`valid_add_cpu_hw1.nnc` (`ENNC v211` + `AddOptions`) läuft in `0.361 ms` (`ENN_RET_SUCCESS`)**; `TargetHw=4` braucht proprietären `NCP v26` CMDQ-Compiler |
| **Phase 5: Xclipse 540 GPU (`12` SPIR-V Kernels)** | `backends/vulkan/`, `tests/test_vulkan_compute.cpp` | `Hardwareverifiziert` | **13/13** Kernels bestanden (`MatVec Q4_0` `27.19 µs`); persistente Slot-Buffers + `384 MiB` Weight-Cache; `Q4_0` **5.35×** schneller & **6.40×** kleiner als CPU |
| **Phase 5/7: Multi-LLM ChatML (`LlmEngine` `v3` + `tok_style=2`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardwareverifiziert` | **`TinyStories-15M Q4_0` `18.38 tok/s`** (`2.58×` Boost), **`SmolLM2-135M Q4_0` `3.43 tok/s`**, **`Qwen2.5-0.5B Q4_0` (`qkv_bias=true`) `2.76 tok/s`** auf Deutsch live auf Xclipse 540 |
| **Phase 8: Flappy AI & Neon Swarm (`128x KI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardwareverifiziert` | Ehrliche KI ohne Guard/Teleport: Flappy `GPU` `2.48 ms` (`404 Hz`) / `NPU` `6.25 ms` (`160 Hz`); **Neon Swarm `128`-Agent-MLP** `1.94 ms` (`514 Hz` GPU) / `9.24 ms` (`GPU+NPU`) |
| **Phase 9: ExyNova Lab Control Center (Android 15)** | `android/` (`com.exynova.lab`), `HuggingFaceCatalog.java` | `Hardwareverifiziert` | 4-Tab UI (`Chat`, `Zentrale`, `Spiele`, `Modelle`), `WindowInsets` Safe-Area, **Einfach ↔ Pro**, NPU Live-Beweis, ChatML + Qwen2.5 + SmolLM2 |
| **Phase 10–14: CLI `llm` + Public `exynova-kernels`** | `tools/exynova_cli.cpp`, `docs/assets/*.svg`, `exynova-kernels` | `Hardwareverifiziert` / `Veröffentlicht` | `6/6` ExyNova CTest + `exynova-kernels` CTest + aktuelle GitHub-Releases |
