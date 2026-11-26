# HANDOFF_CONTEXT.md — ExyNova Compute SDK

**Datum:** 2026-11-26  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, Exynos 1580 / `s5e8855` / `Santa`, `Xclipse 540` GPU, `ENN 2.3.30` NPU `/dev/vertex10`)  
**Repos:**
- Haupt-SDK & App: `c:\Users\Win11 Pro\Projects\ExyNova` (`origin/main`)
- Public Kernel SDK: `C:\Users\Win11 Pro\Projects\exynova-kernels` (`origin/main`)

## Verifizierter Stand (Hardware-evidenzbasiert)
1. **Vulkan Compute & Qwen2.5 Root-Cause Fixes:**
   - `matvec_q4_0.comp`, `matvec_q8_0.comp`, `matvec_f16.comp` nutzen 2D Workgroup Dispatch (`gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x`) -> `test_vulkan_compute` **14/14 PASS** auf `SM-A566B` (inkl. `MatVec Q4_0 Vocab (70000x64)` mit `max_abs_err=9.537e-07` in `2537.19 µs`).
   - `backends/vulkan/src/vulkan_backend.cpp`: `kMaxCacheBytes` auf `960 MiB`, Mid-Dispatch `clear_weight_cache()` entfernt, Timestamp-Queries nur noch bei `gpu_us != nullptr`.
   - `LlmEngine` (`runtime/src/llm_engine.cpp`): `.exyllm v3` Bitmask (`1=qkv_bias`, `2=FP16 emb`, `4=Q8_0 lm_head`), Wortgrenzen-Pre-Splitter für `tok_style=2`, Repetition-Penalty `1.12f`.
   - **Live LLM Speeds auf `SM-A566B`:** `Qwen2.5-1.5B-Instruct Q4_0` = **`1.56 tok/s`** im **NPU+GPU Hybrid Vision-Chat** in der APK (`1.29 tok/s` CLI), `Qwen2.5-0.5B Q8_0` = **`2.60 tok/s`** in der App (`1.91 tok/s` CLI), `SmolLM2-135M Q4_0` = `3.43 tok/s`, `TinyStories-15M Q4_0` = `18.38 tok/s`.
2. **Samsung Sister / Rose `.nnc` & Bild-Studio + NPU+GPU Hybrid:**
   - `tools/nnc_sister_zoo.py` & `docs/SISTER_MODELS_AND_NPU_PORTING.md`: Signaturfreie Ausführung fremder Exynos-Modelle (`ex8845` A55 + `Rose` Midas + `Santa`) verifiziert.
   - `live_report.json` **`sister_probe` 6/6 PASS (`opened=true, executed=true`):** `SRIB_HumanSeg` (`13.63 ms`), `SRIB_SID_V018` (`61.84 ms`), `Rose aiUPSCALER 2X` (`200.35 ms`), `Rose aiDEBLUR V140` (`145.41 ms`), `Santa aifrc` (`14.14 ms`), `valid_add_cpu_hw1.nnc` (`0.23 ms`).
   - Vereinfachte 4-Tab-APK (`Chat` mit `NPU+GPU`, `Bild & NPU` Studio, `Spiele`, `System`), UTF-8-Umlaute in `json_escape` gefixt, ENN-Session-Retry in `run_npu_studio_locked`.
   - Modelle bereits auf dem Handy unter `/sdcard/Android/data/com.exynova.lab/files/`: `qwen25_15b_q4_0.exyllm` (`1.48 GB`), `qwen25_05b_q8_0.exyllm`, `smollm2_135m_q4_0.exyllm`, `stories15m_q4_0.exyllm`, `valid_add_cpu_hw1.nnc`, `valid_fc_cpu_hw1.nnc`.

## Nächste sinnvolle Ausbaupfade für Claude / FreeBuff
1. **Größere Vision-Modelle & Upscaler-Export:** In `Bild & NPU` Studio den `1024x1024` Output von `SRIBMidas_aiUPSCALER_2X` direkt als Full-Res PNG in die Galerie speicherbar machen.
2. **LLM NPU Prefill Hybrid:** Untersuchen, ob `NCP v26` CMDQ-Blöcke aus `Santa`-Firmware (`aifrc.nnc`) als Schablone für einfache INT8/INT16 `MatMul`-Operatoren dienen können (bisher Blockade BLK-05: `libnpu_compiler` offline benötigt).
3. **Build & Check-Regeln:** Siehe `CLAUDE.md` — Host- und Android-Builds **niemals parallel**, max `-j 4`.
