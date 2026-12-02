# ExyNova Compute SDK

![ExyNova hero banner](assets/branding/exynova_hero_banner.png)

**English** · [Deutsch](docs/i18n/README.de.md) · [Français](docs/i18n/README.fr.md) · [Español](docs/i18n/README.es.md) · [简体中文](docs/i18n/README.zh-CN.md) · [हिन्दी](docs/i18n/README.hi.md)

**Model Compiler (`exynova-compile`: HF/GGUF incl. Q4_K_M and split 7B shards → one `.exyllm v4` file), Multi-Quant LLM Engine (`Q4_0`/`Q8_0`/`FP16`, verified with Qwen2.5-0.5B/1.5B/3B/7B), Samsung ENN NPU Image Studio & Sister `.nnc` Zoo (`5/5` live), NPU+GPU Hybrid Chat, Flappy Bird 4-Mode AI & Android Lab v3 for Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Unlock the compute potential through engineering, not assumptions.*

[![Host CTest](https://img.shields.io/badge/Host_CTest-7%2F7_Passed-10B981?style=flat-square)](#quickstart)
[![Model Compiler](https://img.shields.io/badge/exynova--compile-1_File_.exyllm_v4-8B5CF6?style=flat-square)](docs/COMPILER.md)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-15%2F15_Kernels_2D_Vocab-00E5FF?style=flat-square)](#verified-hardware-status-galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-5%2F5_Sister_NNC_Live-D97757?style=flat-square)](#verified-hardware-status-galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](LICENSE)

---

## Standalone public kernel & game SDK (`exynova-kernels`)

The slim, forkable **Kernel & NDK SDK** for your own Android apps and games
(Unity, Unreal, Godot, NativeActivity — including the **Flappy Bird AI benchmark**)
lives here:

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *(Apache-2.0, host + Android ARM64 `libexynova_kernels.so` / `.a`)*

👉 **New here?** Every technical term (`shader`, `SPIR-V`, quantization
`Q4_0/Q8_0/FP16`, `ELLM loader`, `KV cache`, `NPU vs GPU`, `.nnc`) is explained in
plain language with everyday examples in the
[glossary (simply explained)](docs/GLOSSAR_EINFACH_ERKLAERT.md). Details about the
Galaxy A55/Rose sister models are in
[SISTER_MODELS_AND_NPU_PORTING.md](docs/SISTER_MODELS_AND_NPU_PORTING.md).

---

## Live benchmarks & diagrams (Samsung Galaxy A56 5G / `SM-A566B`)

The benchmark tables below are generated from [`benchmarks/ssot_metrics.json`](benchmarks/ssot_metrics.json)
and its JSON evidence files under `local_artifacts/evidence/`. The tables are checked
with `python tools/sync_benchmark_docs.py --check`; a drifted table fails that check.

### 1. Flappy AI (4 modes) & Neon Swarm (`128x AI`) live comparison
![Flappy AI and Neon Swarm on Galaxy A56](docs/assets/flappy_ai_4modes_a56.svg)

<!-- ssot:games:begin -->
| Mode | Executed hardware | Run | Avg time / frame | Rate | NPU | Vulkan GPU |
|---|---|---|---:|---:|---:|---:|
| Flappy NPU | Samsung ENN 2.3.30 (/dev/vertex10, spatially) | isolated per-frame UI telemetry (older build) | 6.90 ms | 145 Hz | 6.60 ms | 0.00 ms |
| Flappy NPU+GPU | ENN .nnc -> Vulkan 64-agent MLP | isolated per-frame UI telemetry (older build) | 8.92 ms | 112 Hz | 6.34 ms | 0.027 ms |
| Flappy GPU | Xclipse 540 Vulkan Conv2D + 64-agent MLP | isolated per-frame UI telemetry (older build) | 0.710 ms | 1406 Hz | 0.00 ms | 0.038 ms |
| Flappy GPU+NPU | Vulkan MLP -> ENN .nnc hazard check | isolated per-frame UI telemetry (older build) | 8.34 ms | 120 Hz | 5.97 ms | 0.028 ms |
| Swarm GPU (128x MLP) | Vulkan 128-agent MLP (128x8 -> 16 -> 2) | isolated per-frame UI telemetry (older build) | 0.630 ms | 1589 Hz | 0.00 ms | 0.028 ms |
| Swarm GPU+NPU (128x+Scan) | Vulkan 128-agent MLP + ENN hazard scan | isolated per-frame UI telemetry (older build) | 8.49 ms | 118 Hz | 5.96 ms | 0.031 ms |
| Flappy NPU | Samsung ENN 2.3.30 (/dev/vertex10, spatially) | 25-frame in-app benchmark (current APK) | 7.13 ms | 140 Hz | — | — |
| Flappy NPU+GPU | ENN .nnc -> Vulkan 64-agent MLP | 25-frame in-app benchmark (current APK) | 9.47 ms | 106 Hz | — | — |
| Flappy GPU | Xclipse 540 Vulkan Conv2D + 64-agent MLP | 25-frame in-app benchmark (current APK) | 2.23 ms | 449 Hz | — | — |
| Flappy GPU+NPU | Vulkan MLP -> ENN .nnc hazard check | 25-frame in-app benchmark (current APK) | 9.50 ms | 105 Hz | — | — |
| Swarm GPU (128x MLP) | Vulkan 128-agent MLP (128x8 -> 16 -> 2) | 25-frame in-app benchmark (current APK) | 1.97 ms | 507 Hz | — | — |
| Swarm GPU+NPU (128x+Scan) | Vulkan 128-agent MLP + ENN hazard scan | 25-frame in-app benchmark (current APK) | 9.42 ms | 106 Hz | — | — |
<!-- ssot:games:end -->

Both runs below are real measurements under different conditions: the
isolated per-frame UI telemetry of the older build and the 25-frame in-app
benchmark of the current APK. The cause of the difference is not isolated,
so both are listed instead of one replacing the other.

### 2. Quantization comparison (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, `512×512` MatVec)
![Quantization latency on Galaxy A56](docs/assets/quantization_speedup_a56.svg)

### 3. Real HuggingFace LLMs (`Qwen2.5-1.5B`, `Qwen2.5-0.5B`, `TinyStories-15M`) + dynamic NPU proof
![Galaxy A56 telemetry snapshot](docs/assets/llm_inference_a56.svg)

* **Vulkan compute + batched MatVec optimizations (`15/15` `test_vulkan_compute` on `SM-A566B`):**
  1. **Batched QKV & Gate+Up (`matvec_q4_0_batch` / `matvec_q8_0_batch`) + `1408 MiB` VRAM cache:** fuses `Q/K/V` (`3×`) and `Gate/Up` (`2×`) per layer into a single Vulkan submit and keeps all 28 layers plus the output head of `Qwen2.5-1.5B` entirely in the VRAM cache (no continuous `memcpy` loop).
  2. **2D Vulkan workgroup dispatch (`M > 65535`):** vocabularies like `Qwen2.5` (`151,936 > 65535`) compute all 151,936 logits (incl. `<|im_end|>`) to `9.5e-7` accuracy; paired with word-boundary BPE (`tok_style=2`), streaming, KV prefix reuse and `.exyllm v3` (`qkv_bias` + `FP16` embedding + `Q8_0 lm_head`).
* **`Qwen2.5-1.5B-Instruct Q4_0`** (`1.48 GB`, `28` layers, v3): **`2.85 tok/s`** live in the ChatGPT Android app in **NPU+GPU Hybrid Vision-Chat** (`2.61 tok/s` CLI).
* **`Qwen2.5-0.5B-Instruct Q8_0`** (v3, `789.79 MiB`, `24` layers): **`5.71 tok/s`** CLI.
* **`SmolLM2-135M Q4_0`** (`188.29 MiB`): **`6.52 tok/s`** | **`TinyStories-15M Q4_0`** (`44.22 MiB`): **`28.43 tok/s`**.

### 4. Compiler v4: real Q4_K_M → one file, GPU/CPU on the A56

The v4 compiler reads **Q4_K, Q6_K and Q5_0** byte-exactly (verified against
`gguf.quants.dequantize`, `max_abs_err=0.0`) and therefore compiles stock
Q4_K_M GGUFs without a re-export. The earlier Qwen transpose (an extra `.T`
on GGUF matrices) is fixed and protected by a non-square regression test. The
compiler detects split GGUF shard families (`-00001-of-00002.gguf`), requires
every sibling, merges them tensor by tensor and fingerprints every shard, so a
manipulated second shard changes the source fingerprint.

<!-- ssot:runtime32:begin -->
| Model | File | A56 GPU (32 tokens) | A56 CPU (32 tokens) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **6.36 tok/s** | 1.83 tok/s | **3.5×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **2.70 tok/s** | 0.76 tok/s | **3.6×** | — |
| Qwen2.5-3B | 2.52 GiB | **1.67 tok/s** | 0.35 tok/s | **4.8×** | — |
<!-- ssot:runtime32:end -->

<!-- ssot:a56_gpu:begin -->
| Model | Tokens | Decode | Peak RSS (CLI / sampler) | Condition |
|---|---:|---:|---:|---|
| Qwen2.5-7B | 8 | 0.24 tok/s | 1567.66 MB | 8 tokens, max-seq-len 64, gpu-cache 256 MB, Q8 KV cache, mmap sequential (MADV_SEQUENTIAL + readahead), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-0.5B | 16 | 5.45 tok/s | 451.73 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap random (page cache fits), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-0.5B | 16 | 2.64 tok/s | 280.29 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap sequential (drops cached pages), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-0.5B | 8 | 7.69 tok/s | 454.37 MB | 8 tokens, max-seq-len 128, gpu-cache 256 MB, mmap weights, A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-1.5B | 8 | 2.16 tok/s | 1130.23 MB | 8 tokens, max-seq-len 128, gpu-cache 256 MB, mmap weights, A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-3B | 16 | 0.47 tok/s | 1845.16 / 1869.05 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap sequential (drops cached pages), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-3B | 16 | 0.31 tok/s | 1814.56 / 1868.12 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap random (2.7 GB does not stay cached), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-3B | 6 | 1.24 tok/s | 1884.97 MB | 6 tokens, max-seq-len 64, gpu-cache 192 MB, mmap weights, A56 (SM-A566B), 2026-12-02 |
<!-- ssot:a56_gpu:end -->

These are the first **mmap/bounded-cache** GPU LLM runs on the A56 (older 32/4-token GPU runs exist in the runtime table). The headline is **Qwen2.5-7B on the A56 GPU**: 4 tokens with 25.7 s TTFT and 8 tokens with 24.5 s TTFT, 0.24–0.28 tok/s decode, peak RSS 1568–1647 MB, Q8 KV cache, 256 MB GPU cache and `max-seq-len 64`. The 4-token run returned " Paris. The capital"; the 8-token run returned " Paris. The capital of Spain is Madrid". The earlier 45-minute run with no token was caused by `MADV_RANDOM` disabling readahead on a 5.4 GiB mmap; `--mmap-advice sequential` (readahead + `POSIX_FADV_SEQUENTIAL`) turned the same model into a completed run. The 8-token run has 7 valid telemetry samples: `VmRSS` max 1,489,912 kB, `MemAvailable` min 2,874,300 kB, AP 49.6 °C, battery 34.4 °C.

The 16-token file-backed CORE runs show the advice trade-off: 0.5B reaches 5.45 tok/s with `random` (451.73 MB) but only 2.64 tok/s with `sequential` (280.29 MB), because sequential readahead drops pages behind and a 619 MB model otherwise stays cached. 3B is the opposite: 2.7 GB no longer stays cached, so `sequential` wins with 0.47 vs 0.31 tok/s (`random`, 1814.56 MB). 7B needs `sequential`; small models that fit in page cache should keep `random`. The first successful 4-token 7B run was measured before the sampler quoting fix, so its `.telemetry.json` has zero valid samples; its CLI JSON is complete, and the 8-token rerun has clean telemetry. The `Peak-RSS` cell shows the CLI JSON peak; when the 1-Hz sampler observes a higher peak, it is added after the slash: the sampler can miss a short malloc spike (0.5B: only 2 samples, 78.45 MB, clearly startup noise) or see a longer one (3B, 1869.05 vs. 1845.16 MB). A missed peak is marked as such, not shown as a second peak.

> This table is generated from [`benchmarks/ssot_metrics.json`](benchmarks/ssot_metrics.json)
> (`python tools/sync_benchmark_docs.py --check`). SmolLM2-135M is submit-bound:
> 6.0–7.1 tok/s on the A56 GPU vs 7.52 tok/s on the A56 CPU; those ranges are not
> backed by a JSON evidence file and are therefore not part of the SSOT table.
> 7B now has verified 4- and 8-token GPU runs; the 32-token table still has no 7B
> row. The 4-token table is in [`BENCHMARKS.md`](BENCHMARKS.md) §3.1.

All Qwen outputs are coherent ("Paris, and the capital of France is also called…"
and "Paris. The capital of Spain is Madrid…"). 0.5B/1.5B/3B were checked against
the HF/llama.cpp reference path; 7B is coherent on the A56 GPU but **not** fully
reference-checked. The GPU advantage is positive for every Qwen size but thermally
influenced, while SmolLM2-135M is honestly reported as submit-bound. The table uses
the newest 32-token runs; earlier measurements were 0.5B 4.65–5.10/2.12–2.14
(GPU/CPU), 1.5B 3.25–3.49/0.70 and 3B 0.84 cold/1.65 warm/0.35. Thermal state and
run time influence the values; the stored JSON logs under
`local_artifacts/evidence/` are the truth. **7B** was merged from two GGUF shards
and executed on the host (0.14 tok/s, 5.66 GB RSS), on the A56 CPU (0.07 tok/s,
4.95 GB RSS) and now on the A56 GPU. The earlier GPU failure (exit 255; 45 min with
repeated I/O blocks and no output) and the mmap CPU run (42 min, `VmRSS ≈ 1.38 GiB`
instead of the 4.95 GB heap peak, still no token) remain documented as failures in
`local_artifacts/evidence/*.telemetry.json`; the successful GPU runs above are the
new, reproducible result, not a reinterpretation of those failures.

The `SHA-256` values above are **content digests** over all bytes before the
trailing 32-byte digest. The real file hash is printed by
`exynova_compile.py inspect` as `file sha256` (e.g. 1.5B `e5eece2e…`), so that
`sha256sum` on the downloaded file is verifiable.

### 5. NPU: image models live, LLM lowering blocked

In the APK context (`untrusted_app`) ENN 2.3.30 initializes successfully; the app
runs `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` and reports
**NPU 12.2 ms (0.8× vs CPU)** in the older UI run; the current
`live_report.json` measures **6.46–7.44 ms NPU vs 6.48–7.60 ms CPU**. In
`adb shell` ENN is blocked by SELinux/Binder (`ENN_RET_FAILED(1)`), which is
**not** evidence against the NPU. Samsung Exynos AI LiteCore 1.2 supports as
compile targets only E9955/E9965, not S5E8855; the closed NCP v26 generator
remains the blocker for custom LLMs. The packaged NPU segment toolchain is public:
`https://github.com/mertgoevse-wq/exynova-npu`.
* **Samsung Sister/Rose `.nnc` NPU zoo (`5/5` + custom `ENNC v211` live executed):**
  * On `/dev/vertex10`, not only native `Santa` models run (`aifrc.nnc`, `14.11 ms`), but also, signature-free, Galaxy A55 (`ex8845`: `SRIB_HumanSeg` `6.34–6.46 ms`, `SRIB_SID` `[1,3,832,832]` `56.38 ms`) and `Rose` Midas models (`aiUPSCALER 2X` `182.96 ms`, `aiDEBLUR V140` `140.22 ms`), plus our own generated `valid_add_cpu_hw1.nnc` (`2.79 ms` open, `0.387 ms` exec, `ENN_RET_SUCCESS`).

---

## System architecture

```mermaid
flowchart LR
    subgraph Lab["ExyNova Lab v3 (4-tab Android APK + Windows Desktop)"]
        UI["Chat (NPU+GPU Hybrid Vision-Chat & Qwen2.5-1.5B) · Image & NPU Studio (before/after)\nGames (Flappy AI 4 modes + Neon Swarm 128x) · System (5/5 Sister/Rose .nnc probe)"]
    end

    subgraph Core["Compiler, Multi-Quant LLM & SDK (C++17 / C11 / JNI)"]
        CMP["exynova-compile: HF/GGUF → IR → plan → one .exyllm v4 (SHA-256, NPU payloads)"]
        IR["ExyNova IR v1 + partitioner + .exyn (CRC32)"]
        LLM["LlmEngine v3/v4 (Q4_0 / Q8_0 / FP16, word BPE .tok or embedded ETOK, GQA KV cache)"]
        CONV["NNC translator & inspector (TFL3 → ENNC v211 + Sister/Rose .nnc zoo)"]
        GAME["exynova_game_ai.h + examples/flappy_bird_ai/"]
    end

    subgraph Hardware["Galaxy A56 5G hardware backends"]
        CPU["cpu_ref (ARMv9-A / host x64)"]
        GPU["gpu_vulkan (Xclipse 540 · 15/15 kernels · 2D vocab dispatch)"]
        NPU["npu_enn (ENN 2.3.30 /dev/vertex10 · 5/5 Sister/Rose .nnc verified)"]
    end

    UI --> Core
    CMP --> LLM
    Core --> CPU
    Core --> GPU
    Core --> NPU
```

---

## Verified hardware status (Galaxy A56 5G / `SM-A566B`)

| Component | Path / artifact | Status | Measured hardware evidence |
|---|---|---|---|
| **Xclipse 540 GPU (Vulkan 1.3.304)** | `backends/vulkan/` (`12` shaders, `15` tests) | `Hardware verified` | **15/15** kernels passed (incl. **`MatVec Q4_0 & Q8_0 Batch 3x 256x512` `max_abs_err=0.000e+00`, `63.98 µs`** and `Vocab 70000x64` `9.537e-07`); `1408 MiB` cache; `Q4_0` **6.39×** faster (`37.66 µs`) than CPU |
| **Multi-LLM ChatML (`LlmEngine v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardware verified` | **`Qwen2.5-1.5B Q4_0` `2.85 tok/s`** in **NPU+GPU Hybrid Chat** (`2.61 tok/s` CLI), **`Qwen2.5-0.5B Q8_0` `5.71 tok/s`**, `SmolLM2-135M` `6.52 tok/s`, `TinyStories-15M` **`28.43 tok/s`** (+ streaming, cancel & KV prefix reuse) |
| **Samsung ENN NPU & Sister `.nnc` zoo** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py` | `Hardware verified` | **5/5** `ex8845` (A55), `Rose` & `Santa` `.nnc` models run live on `/dev/vertex10` (`HumanSeg 6.34–6.46 ms`, `SID 56.38 ms`, `aiUPSCALER 182.96 ms`, `aiDEBLUR 140.22 ms`, `aifrc 14.11 ms`) + `valid_add_cpu_hw1.nnc` `0.387 ms` (`ENN_RET_SUCCESS`) |
| **Flappy AI & Neon Swarm (`128x AI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardware verified` | Flappy `GPU` `0.71 ms` (`1406 Hz`) / `NPU` `6.90 ms` (`145 Hz`); Neon Swarm `128x` `0.63 ms` (`1589 Hz` GPU) / `8.49 ms` (`GPU+NPU`) |
| **ExyNova Lab (ChatGPT UI + Desktop)** | `android/`, `windows/exynova_desktop.py` | `Hardware verified` / `Host tested` | ChatGPT mobile layout (sidebar drawer, chat history, live streaming + stop button, in-app downloader, photo vision) verified live with screenshots on `SM-A566B` |
| **Host test suite (`ctest`)** | `CMakeLists.txt` | `Host tested` | **7/7** test suites passed + desktop self-test (`PASS`, `63.98 tok/s` TinyStories-15M on host CPU) |

---

<a id="quickstart"></a>

## Quickstart (Windows 11 + Galaxy A56)

```powershell
# 1. Host build & run all 7 CTest suites
cmake -S . -B build-host -G "Visual Studio 17 2022" -A x64 -DEXYNOVA_BUILD_HOST_TOOLS=ON -DEXYNOVA_BUILD_ANDROID=OFF
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure

# 2. Windows Desktop Workstation (with real Qwen2.5 .exyllm host chat!)
python windows/exynova_desktop.py

# 3. Download a HuggingFace LLM & convert it to Q4_0 / Q8_0 (incl. coder & safety presets)
python tools/download_hf_llm.py --preset qwen2.5-0.5b --quant q8_0 --out-dir local_artifacts/models

# 4. Build the Android APK & install it automatically once the Galaxy A56 is connected
.\scripts\build_android_apk.ps1
.\scripts\install_when_connected.ps1

# 5. Benchmark tables: single source of truth + docs check
python tools/sync_benchmark_docs.py --check
```

---

**Tags:** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
