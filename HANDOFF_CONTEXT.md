# HANDOFF_CONTEXT.md — ExyNova Compute SDK

**Datum:** 2026-11-28  
**Zielgerät:** Samsung Galaxy A56 5G (`SM-A566B`, Exynos 1580 / `s5e8855` / `Santa`, `Xclipse 540` GPU, `ENN 2.3.30` NPU `/dev/vertex10`) — aktuell USB verbunden & live verifiziert  
**Repos:**
- Haupt-SDK & App: `c:\Users\Win11 Pro\Projects\ExyNova` (`origin/main`)
- Public Kernel SDK: `C:\Users\Win11 Pro\Projects\exynova-kernels` (`origin/main`)

## Verifizierter Hardware-Stand (28.11.2026 — SM-A566B)
1. **Batched Vulkan MatVec + `1408 MiB` VRAM Cache (`15/15` `test_vulkan_compute` PASS):**
   - `VulkanComputeBackend::matvec_q4_0_batch` & `matvec_q8_0_batch` (`backends/vulkan/src/vulkan_backend.cpp`): Bündeln `Q/K/V` (`3×`) und `Gate/Up` (`2×`) pro Transformer-Layer in eine einzige `vkQueueSubmit`-Ausführung; `12` persistente Slot-Buffer; `kMaxCacheBytes` auf `1408 MiB` erweitert (damit passen alle 28 Layer + `Q8_0` `lm_head` von `Qwen2.5-1.5B` ohne Eviction in den VRAM-Cache).
   - `LlmEngine` (`runtime/src/llm_engine.cpp`): Vorberechnetes `rope_inv_freq_`, schnelle L1-Scalar-Loops für 1D `RMSNorm`/`RoPE`/`Softmax`/`SiLU` (eliminieren ~168 GPU-Roundtrips/Token), UTF-8 `StreamCallback`, Early-Cancel, KV-Cache-Prefix-Reuse und C++ `.bin`-Konverter.
   - **Live gemessene Geschwindigkeiten auf `SM-A566B`:**
     - `Qwen2.5-1.5B-Instruct Q4_0`: **`2.85 tok/s`** im NPU+GPU Hybrid-Chat in der APK (`2.61 tok/s` CLI — **2.02× schneller**!)
     - `Qwen2.5-0.5B-Instruct Q8_0`: **`5.71 tok/s`** CLI (**2.99× schneller**!)
     - `SmolLM2-135M Q4_0`: **`6.52 tok/s`** CLI (**1.90× schneller**!)
     - `TinyStories-15M Q4_0`: **`28.43 tok/s`** CLI (**1.55× schneller**!)
     - `test_vulkan_compute` Test #15 (`MatVec Q4_0 & Q8_0 Batch 3x 256x512`): `max_abs_err=0.000e+00`, `63.98 µs`.
2. **ChatGPT-Style Android App (`ExyNovaHardwareLab-debug.apk`, `9,470,432 B` live auf A56 verifiziert):**
   - Live-Screenshots geprüft (`00_chatgpt_welcome.png`, `00b_chatgpt_drawer.png`, `01_chat_qwen_deutsch.png`, `02_bild_npu_studio.png`, `03_spiele_neon_swarm_128x.png`): `#212121` ChatGPT-Dark, Slide-Out-Sidebar mit Verlauf, NPU+GPU Hybrid-Chat, Studio mit PNG-Export, `1589 Hz` Neon Swarm.
   - `live_report.json`: `Q4_0` `6.39×` (`37.656 µs`), `5/5` Sister/Rose `.nnc` (`HumanSeg 6.34 ms`, `SID 56.38 ms`, `Rose aiUPSCALER 182.96 ms`, `Rose Deblur 140.22 ms`, `Santa aifrc 14.11 ms`), `valid_add_cpu_hw1.nnc` `0.387 ms`, Flappy GPU `1406 Hz`, Swarm GPU `1589 Hz`.

## Build- & Check-Regeln
- Siehe `CLAUDE.md` — Host- und Android-Builds **niemals parallel**, max `-j 4`.
