# ExyNova Compute SDK

![ExyNova 主视觉横幅](../../assets/branding/exynova_hero_banner.png)

[English](../../README.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · **简体中文** · [हिन्दी](README.hi.md)

**模型编译器（`exynova-compile`：HF/GGUF，包含 Q4_K_M 与分割的 7B 分片 → 一个 `.exyllm v4` 文件）、多量化 LLM 引擎（`Q4_0`/`Q8_0`/`FP16`，已用 Qwen2.5-0.5B/1.5B/3B/7B 验证）、Samsung ENN NPU 图像工作室与 Sister `.nnc` 模型库（`5/5` 实时运行）、NPU+GPU 混合聊天、Flappy Bird 四模式 AI 与面向 Samsung Exynos 1580（`S5E8855` / Galaxy A56 5G）的 Android Lab v3**

> *通过工程手段释放算力潜力，而不是靠假设。*

[![Host CTest](https://img.shields.io/badge/Host_CTest-7%2F7_Passed-10B981?style=flat-square)](#快速开始windows-11--galaxy-a56)
[![Model Compiler](https://img.shields.io/badge/exynova--compile-1_File_.exyllm_v4-8B5CF6?style=flat-square)](../../docs/COMPILER.md)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-15%2F15_Kernels_2D_Vocab-00E5FF?style=flat-square)](#已验证的硬件状态galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-5%2F5_Sister_NNC_Live-D97757?style=flat-square)](#已验证的硬件状态galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](../../LICENSE)

---

## 独立公开的内核与游戏 SDK（`exynova-kernels`）

面向你自己的 Android 应用与游戏（Unity、Unreal、Godot、NativeActivity——包括
**Flappy Bird AI 基准测试**）的轻量、可 fork 的 **内核与 NDK SDK** 位于这里：

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *（Apache-2.0，主机 + Android ARM64 `libexynova_kernels.so` / `.a`）*

👉 **第一次接触？** 每一项技术术语（`shader`、`SPIR-V`、量化
`Q4_0/Q8_0/FP16`、`ELLM 加载器`、`KV 缓存`、`NPU vs GPU`、`.nnc`）都在
[术语表（通俗解释）](../../docs/GLOSSAR_EINFACH_ERKLAERT.md)中用日常例子做了通俗解释。
关于 Galaxy A55/Rose 姊妹机型的细节见
[SISTER_MODELS_AND_NPU_PORTING.md](../../docs/SISTER_MODELS_AND_NPU_PORTING.md)。

---

## 实时基准与图表（Samsung Galaxy A56 5G / `SM-A566B`）

下面的每一个数字都由 [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json)
及其在 `local_artifacts/evidence/` 下的 JSON 证据文件生成。表格由
`python tools/sync_benchmark_docs.py --check` 校验；一旦表格与数据漂移，该检查就会失败。

### 1. Flappy AI（4 种模式）与 Neon Swarm（`128x AI`）实时对比
![Galaxy A56 上的 Flappy AI 与 Neon Swarm](../../docs/assets/flappy_ai_4modes_a56.svg)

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

两次运行都是不同条件下的真实测量；差异原因尚未隔离。第二次 GPU 尝试
（45 分钟无输出，`VmRSS ≈ 0,9 GiB`）和 mmap CPU 运行（42 分钟，
`VmRSS ≈ 1,38 GiB`，而非 4,95 GiB 堆）作为遥测记录在
`local_artifacts/evidence/*.telemetry.json` 中，**不是**已完成的运行。

### 2. 量化对比（`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`，`512×512` MatVec）
![Galaxy A56 上的量化延迟](../../docs/assets/quantization_speedup_a56.svg)

### 3. 真实 HuggingFace LLM（`Qwen2.5-1.5B`、`Qwen2.5-0.5B`、`TinyStories-15M`）+ 动态 NPU 证明
![Galaxy A56 遥测快照](../../docs/assets/llm_inference_a56.svg)

* **Vulkan 计算 + 批量 MatVec 优化（在 `SM-A566B` 上 `15/15` 项 `test_vulkan_compute`）：**
  1. **批量 QKV 与 Gate+Up（`matvec_q4_0_batch` / `matvec_q8_0_batch`）+ `1408 MiB` 显存缓存：** 将每层的 `Q/K/V`（`3×`）与 `Gate/Up`（`2×`）融合为一次 Vulkan 提交，并把 `Qwen2.5-1.5B` 的全部 28 层加输出头完整保留在显存缓存中（不再有持续的 `memcpy` 循环）。
  2. **二维 Vulkan 工作组调度（`M > 65535`）：** 像 `Qwen2.5` 这样的大词表（`151,936 > 65535`）以 `9.5e-7` 的精度计算全部 151,936 个 logits（含 `<|im_end|>`）；配合词边界 BPE（`tok_style=2`）、流式输出、KV 前缀复用以及 `.exyllm v3`（`qkv_bias` + `FP16` 嵌入 + `Q8_0 lm_head`）。
* **`Qwen2.5-1.5B-Instruct Q4_0`**（`1.48 GB`，`28` 层，v3）：在 ChatGPT Android 应用的 **NPU+GPU 混合视觉聊天**中实时达到 **`2.85 tok/s`**（CLI 为 `2.61 tok/s`）。
* **`Qwen2.5-0.5B-Instruct Q8_0`**（v3，`789.79 MiB`，`24` 层）：CLI 达到 **`5.71 tok/s`**。
* **`SmolLM2-135M Q4_0`**（`188.29 MiB`）：**`6.52 tok/s`** | **`TinyStories-15M Q4_0`**（`44.22 MiB`）：**`28.43 tok/s`**。

### 4. 编译器 v4：真实 Q4_K_M → 单个文件，A56 上的 GPU/CPU

v4 编译器以字节精确的方式读取 **Q4_K、Q6_K 和 Q5_0**（已对照
`gguf.quants.dequantize` 验证，`max_abs_err=0.0`），因此可以直接编译原版
Q4_K_M GGUF，无需重新导出。此前的 Qwen 转置问题（在 GGUF 矩阵上多加一次
`.T`）已修复，并由一个非方阵回归测试保护。编译器能识别分割的 GGUF 分片家族
（`-00001-of-00002.gguf`），要求所有同族分片齐全，逐张量合并，并对每个分片
计算指纹，因此被篡改的第二个分片会改变源指纹。

<!-- ssot:runtime32:begin -->
| Model | File | A56 GPU (32 tokens) | A56 CPU (32 tokens) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **6.36 tok/s** | 1.83 tok/s | **3.5×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **2.70 tok/s** | 0.76 tok/s | **3.6×** | — |
| Qwen2.5-3B | 2.52 GiB | **1.67 tok/s** | 0.35 tok/s | **4.8×** | — |
<!-- ssot:runtime32:end -->

> 该表格由 [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json) 生成
> （`python tools/sync_benchmark_docs.py --check`）。SmolLM2-135M 受提交开销限制：
> A56 GPU 为 6.0–7.1 tok/s，A56 CPU 为 7.52 tok/s；这些范围没有 JSON 证据文件
> 支撑，因此不属于 SSOT 表格。7B 现在有已验证的 4/8-token GPU 运行；这张
> 32-token 表格仍没有 7B 行。4-token 表格见 [`BENCHMARKS.md`](../../BENCHMARKS.md) §3.1。

所有 Qwen 输出都是连贯的（"Paris, and the capital of France is also called…"
和 "Paris. The capital of Spain is Madrid…"）。0.5B/1.5B/3B 已对照
HF/llama.cpp 参考路径检查；7B 在 A56 GPU 上输出连贯，但**尚未**完整对照参考
路径检查。对所有 Qwen 尺寸而言 GPU 优势都是正的，但受温度影响；而 SmolLM2-135M
则如实报告为受提交开销限制。该表格使用最新的 32-token 运行；更早的测量为 0.5B
4.65–5.10/2.12–2.14（GPU/CPU）、1.5B 3.25–3.49/0.70 以及 3B 冷态 0.84/热态
1.65/0.35。热状态与运行时长会影响数值；`local_artifacts/evidence/` 下保存的
JSON 日志才是事实来源。**7B** 由两个 GGUF 分片合并而来，并分别在主机（0.14
tok/s，5.66 GB RSS）、A56 CPU（0.07 tok/s，4.95 GB RSS）和 **A56 GPU** 上执行：
4/8 tokens，0,24–0,28 tok/s，峰值 RSS 1568–1647 MB，Q8 KV 缓存及
`--mmap-advice sequential`。早前的失败（exit 255；45 分钟无输出）仍保留为证据；
第二次失败的原因是 `MADV_RANDOM`，而不是内存不足。

上表中的 `SHA-256` 值是覆盖末尾 32 字节摘要之前所有字节的**内容摘要**。真正的
文件哈希由 `exynova_compile.py inspect` 以 `file sha256` 打印（例如 1.5B 的
`e5eece2e…`），这样就能用 `sha256sum` 校验下载到的文件。

### 5. NPU：图像模型实时运行，LLM 下沉被阻塞

在 APK 上下文（`untrusted_app`）中，ENN 2.3.30 初始化成功；应用会运行
`SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc`，并在较早的 UI 运行中报告
**NPU 12.2 ms（相对 CPU 0.8×）**；当前的 `live_report.json` 测得
**NPU 6.46–7.44 ms，CPU 6.48–7.60 ms**。在 `adb shell` 中，ENN 被
SELinux/Binder 阻塞（`ENN_RET_FAILED(1)`），这**不是**否定 NPU 的证据。Samsung
Exynos AI LiteCore 1.2 支持的编译目标只有 E9955/E9965，不支持 S5E8855；闭源的
NCP v26 生成器仍然是为自定义 LLM 生成 NPU 代码的阻塞点。已打包的 NPU 段工具链是
公开的：`https://github.com/mertgoevse-wq/exynova-npu`。
* **Samsung Sister/Rose `.nnc` NPU 模型库（`5/5` + 自定义 `ENNC v211` 实时执行）：**
  * 在 `/dev/vertex10` 上，不仅有原生 `Santa` 模型运行（`aifrc.nnc`，`14.11 ms`），
    还有无需签名的 Galaxy A55（`ex8845`：`SRIB_HumanSeg` `6.34–6.46 ms`、`SRIB_SID`
    `[1,3,832,832]` `56.38 ms`）和 `Rose` Midas 模型（`aiUPSCALER 2X` `182.96 ms`、
    `aiDEBLUR V140` `140.22 ms`），以及我们自己生成的 `valid_add_cpu_hw1.nnc`
    （打开 `2.79 ms`，执行 `0.387 ms`，`ENN_RET_SUCCESS`）。

---

## 系统架构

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

## 已验证的硬件状态（Galaxy A56 5G / `SM-A566B`）

| 组件 | 路径 / 产物 | 状态 | 实测硬件证据 |
|---|---|---|---|
| **Xclipse 540 GPU（Vulkan 1.3.304）** | `backends/vulkan/`（`12` 个 shader，`15` 项测试） | `硬件已验证` | **15/15** 个内核通过（含 **`MatVec Q4_0 & Q8_0 Batch 3x 256x512` `max_abs_err=0.000e+00`、`63.98 µs`** 及 `Vocab 70000x64` `9.537e-07`）；`1408 MiB` 缓存；`Q4_0` 比 CPU **快 6.39×**（`37.66 µs`） |
| **多 LLM ChatML（`LlmEngine v3`）** | `runtime/src/llm_engine.cpp`、`tools/download_hf_llm.py` | `硬件已验证` | **`Qwen2.5-1.5B Q4_0` `2.85 tok/s`**（**NPU+GPU 混合聊天**；CLI 为 `2.61 tok/s`）、**`Qwen2.5-0.5B Q8_0` `5.71 tok/s`**、`SmolLM2-135M` `6.52 tok/s`、`TinyStories-15M` **`28.43 tok/s`**（+ 流式输出、取消与 KV 前缀复用） |
| **Samsung ENN NPU 与 Sister `.nnc` 模型库** | `backends/npu_enn/`、`tools/nnc_sister_zoo.py` | `硬件已验证` | **5/5** `ex8845`（A55）、`Rose` 与 `Santa` `.nnc` 模型在 `/dev/vertex10` 上实时运行（`HumanSeg 6.34–6.46 ms`、`SID 56.38 ms`、`aiUPSCALER 182.96 ms`、`aiDEBLUR 140.22 ms`、`aifrc 14.11 ms`）+ `valid_add_cpu_hw1.nnc` `0.387 ms`（`ENN_RET_SUCCESS`） |
| **Flappy AI 与 Neon Swarm（`128x AI`）** | `FlappyBirdView.java`、`NeonSwarmView.java` | `硬件已验证` | Flappy `GPU` `0.71 ms`（`1406 Hz`）/ `NPU` `6.90 ms`（`145 Hz`）；Neon Swarm `128x` `0.63 ms`（GPU `1589 Hz`）/ `8.49 ms`（`GPU+NPU`） |
| **ExyNova Lab（ChatGPT UI + 桌面端）** | `android/`、`windows/exynova_desktop.py` | `硬件已验证` / `主机已测试` | ChatGPT 移动端布局（侧边栏抽屉、聊天历史、实时流式输出 + 停止按钮、应用内下载器、照片视觉）已在 `SM-A566B` 上用截图实时验证 |
| **主机测试套件（`ctest`）** | `CMakeLists.txt` | `主机已测试` | **7/7** 个测试套件通过 + 桌面自检（`PASS`，主机 CPU 上 TinyStories-15M `63.98 tok/s`） |

---

## 快速开始（Windows 11 + Galaxy A56）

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

**标签：** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
