# ExyNova Compute SDK

![ExyNova hero banner](../../assets/branding/exynova_hero_banner.png)

[English](../../README.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · **Español** · [简体中文](README.zh-CN.md) · [हिन्दी](README.hi.md)

**Compilador de modelos (`exynova-compile`: HF/GGUF incl. Q4_K_M y shards 7B divididos → un único archivo `.exyllm v4`), motor LLM multi-quant (`Q4_0`/`Q8_0`/`FP16`, verificado con Qwen2.5-0.5B/1.5B/3B/7B), Samsung ENN NPU Image Studio y zoo `.nnc` Sister (`5/5` en vivo), NPU+GPU Hybrid Chat, Flappy Bird 4-Mode AI y Android Lab v3 para Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Desbloquea el potencial de cómputo mediante ingeniería, no suposiciones.*

[![Host CTest](https://img.shields.io/badge/Host_CTest-7%2F7_Passed-10B981?style=flat-square)](#inicio-rápido-windows-11--galaxy-a56)
[![Model Compiler](https://img.shields.io/badge/exynova--compile-1_File_.exyllm_v4-8B5CF6?style=flat-square)](../../docs/COMPILER.md)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-15%2F15_Kernels_2D_Vocab-00E5FF?style=flat-square)](#estado-de-hardware-verificado-galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-5%2F5_Sister_NNC_Live-D97757?style=flat-square)](#estado-de-hardware-verificado-galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](../../LICENSE)

---

## SDK público independiente de kernels y juegos (`exynova-kernels`)

El **Kernel & NDK SDK** ligero y forkable para tus propias apps y juegos de Android
(Unity, Unreal, Godot, NativeActivity — incluido el **benchmark Flappy Bird AI**)
está aquí:

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *(Apache-2.0, host + Android ARM64 `libexynova_kernels.so` / `.a`)*

👉 **¿Nuevo por aquí?** Todos los términos técnicos (`shader`, `SPIR-V`, cuantización
`Q4_0/Q8_0/FP16`, `ELLM loader`, `KV cache`, `NPU vs GPU`, `.nnc`) se explican en
lenguaje sencillo con ejemplos cotidianos en el
[glosario (explicado de forma sencilla)](../../docs/GLOSSAR_EINFACH_ERKLAERT.md). Los detalles sobre los
modelos hermanos Galaxy A55/Rose están en
[SISTER_MODELS_AND_NPU_PORTING.md](../../docs/SISTER_MODELS_AND_NPU_PORTING.md).

---

## Benchmarks y diagramas en vivo (Samsung Galaxy A56 5G / `SM-A566B`)

Cada número de abajo se genera a partir de [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json)
y sus archivos de evidencia JSON en `local_artifacts/evidence/`. Las tablas se comprueban
con `python tools/sync_benchmark_docs.py --check`; una tabla desincronizada hace fallar esa comprobación.

### 1. Flappy AI (4 modos) y Neon Swarm (`128x AI`) comparación en vivo
![Flappy AI and Neon Swarm on Galaxy A56](../../docs/assets/flappy_ai_4modes_a56.svg)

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

Ambas ejecuciones son mediciones reales en condiciones distintas; la causa
de la diferencia no está aislada. El segundo intento de GPU (45 min sin
salida, `VmRSS ≈ 0,9 GiB`) y la ejecución de CPU con mmap (42 min,
`VmRSS ≈ 1,38 GiB` en lugar de 4,95 GiB de heap) están como telemetría en
`local_artifacts/evidence/*.telemetry.json` y **no** son ejecuciones
terminadas.

### 2. Comparación de cuantización (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, MatVec `512×512`)
![Quantization latency on Galaxy A56](../../docs/assets/quantization_speedup_a56.svg)

### 3. LLMs reales de HuggingFace (`Qwen2.5-1.5B`, `Qwen2.5-0.5B`, `TinyStories-15M`) + prueba dinámica de NPU
![Galaxy A56 telemetry snapshot](../../docs/assets/llm_inference_a56.svg)

* **Cómputo Vulkan + optimizaciones MatVec por lotes (`15/15` `test_vulkan_compute` en `SM-A566B`):**
  1. **QKV y Gate+Up por lotes (`matvec_q4_0_batch` / `matvec_q8_0_batch`) + caché VRAM de `1408 MiB`:** fusiona `Q/K/V` (`3×`) y `Gate/Up` (`2×`) por capa en un único submit de Vulkan y mantiene las 28 capas más la cabeza de salida de `Qwen2.5-1.5B` completamente en la caché VRAM (sin bucle continuo de `memcpy`).
  2. **Dispatch 2D de workgroups de Vulkan (`M > 65535`):** vocabularios como `Qwen2.5` (`151,936 > 65535`) calculan los 151.936 logits (incl. `<|im_end|>`) con precisión `9.5e-7`; combinado con BPE de límites de palabra (`tok_style=2`), streaming, reutilización de prefijo KV y `.exyllm v3` (`qkv_bias` + embedding `FP16` + `Q8_0 lm_head`).
* **`Qwen2.5-1.5B-Instruct Q4_0`** (`1.48 GB`, `28` capas, v3): **`2.85 tok/s`** en vivo en la app de ChatGPT para Android en **NPU+GPU Hybrid Vision-Chat** (`2.61 tok/s` CLI).
* **`Qwen2.5-0.5B-Instruct Q8_0`** (v3, `789.79 MiB`, `24` capas): **`5.71 tok/s`** CLI.
* **`SmolLM2-135M Q4_0`** (`188.29 MiB`): **`6.52 tok/s`** | **`TinyStories-15M Q4_0`** (`44.22 MiB`): **`28.43 tok/s`**.

### 4. Compilador v4: Q4_K_M real → un archivo, GPU/CPU en el A56

El compilador v4 lee **Q4_K, Q6_K y Q5_0** byte a byte exacto (verificado contra
`gguf.quants.dequantize`, `max_abs_err=0.0`) y, por tanto, compila GGUFs Q4_K_M
estándar sin un re-export. La transposición anterior de Qwen (un `.T` adicional
en las matrices GGUF) está corregida y protegida por una prueba de regresión no
cuadrada. El compilador detecta familias de shards GGUF divididos
(`-00001-of-00002.gguf`), exige todos los hermanos, los fusiona tensor a tensor y
calcula la huella de cada shard, de modo que un segundo shard manipulado cambia la
huella de origen.

<!-- ssot:runtime32:begin -->
| Model | File | A56 GPU (32 tokens) | A56 CPU (32 tokens) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **6.36 tok/s** | 1.83 tok/s | **3.5×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **2.70 tok/s** | 0.76 tok/s | **3.6×** | — |
| Qwen2.5-3B | 2.52 GiB | **1.67 tok/s** | 0.35 tok/s | **4.8×** | — |
<!-- ssot:runtime32:end -->

> Esta tabla se genera a partir de [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json)
> (`python tools/sync_benchmark_docs.py --check`). SmolLM2-135M está limitado por el envío
> (submit-bound): 6.0–7.1 tok/s en la GPU A56 frente a 7.52 tok/s en la CPU A56; esos rangos
> no están respaldados por un archivo de evidencia JSON y, por tanto, no forman parte de la
> tabla SSOT. 7B solo se ejecutó con 4 tokens, así que esta tabla de 32 tokens no tiene
> fila de 7B; la tabla de 4 tokens está en [`BENCHMARKS.md`](../../BENCHMARKS.md) §3.1.

Todas las salidas de Qwen son coherentes («Paris, and the capital of France is also
called…» y «Paris. The capital of Spain is Madrid…»). 0.5B/1.5B/3B se comprobaron
contra la ruta de referencia HF/llama.cpp; 7B es coherente pero en las ejecuciones
guardadas de 4 tokens **no** está completamente comprobado contra la referencia. La
ventaja de la GPU es positiva para todos los tamaños Qwen, pero está influida por la
temperatura, mientras que SmolLM2-135M se reporta honestamente como limitado por el
envío. La tabla usa las ejecuciones más recientes de 32 tokens; las mediciones
anteriores fueron 0.5B 4.65–5.10/2.12–2.14 (GPU/CPU), 1.5B 3.25–3.49/0.70 y 3B 0.84
en frío/1.65 en caliente/0.35. El estado térmico y el tiempo de ejecución influyen
en los valores; los logs JSON guardados en `local_artifacts/evidence/` son la verdad.
**7B** se fusionó a partir de dos shards GGUF y se ejecutó en el host (0.14 tok/s,
5.66 GB RSS) así como en la CPU A56 (0.07 tok/s, 4.95 GB RSS). El intento de carga
en la GPU A56 terminó con exit 255 y sin salida y **no** se cuenta como éxito de
GPU; la causa no está aislada, y el A56 solo tenía ~2.5 GB de RAM libre en un
intento anterior con un tamaño de modelo de 5.4 GB.

Los valores `SHA-256` de arriba son **digests de contenido** sobre todos los bytes
antes del digest final de 32 bytes. El hash real del archivo lo imprime
`exynova_compile.py inspect` como `file sha256` (p. ej. 1.5B `e5eece2e…`), de modo
que `sha256sum` sobre el archivo descargado es verificable.

### 5. NPU: modelos de imagen en vivo, lowering de LLM bloqueado

En el contexto de la APK (`untrusted_app`) ENN 2.3.30 se inicializa correctamente; la app
ejecuta `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` y reporta
**NPU 12.2 ms (0.8× vs CPU)** en la ejecución antigua de la UI; el
`live_report.json` actual mide **6.46–7.44 ms NPU vs 6.48–7.60 ms CPU**. En
`adb shell` ENN está bloqueado por SELinux/Binder (`ENN_RET_FAILED(1)`), lo que
**no** es evidencia contra la NPU. Samsung Exynos AI LiteCore 1.2 admite como
objetivos de compilación solo E9955/E9965, no S5E8855; el generador cerrado NCP v26
sigue siendo el bloqueo para LLMs personalizados. La toolchain de segmentos NPU
empaquetada es pública: `https://github.com/mertgoevse-wq/exynova-npu`.
* **Zoo NPU `.nnc` Samsung Sister/Rose (`5/5` + `ENNC v211` personalizado ejecutado en vivo):**
  * En `/dev/vertex10` no solo corren modelos nativos `Santa` (`aifrc.nnc`, `14.11 ms`), sino también, sin firma, modelos Galaxy A55 (`ex8845`: `SRIB_HumanSeg` `6.34–6.46 ms`, `SRIB_SID` `[1,3,832,832]` `56.38 ms`) y `Rose` Midas (`aiUPSCALER 2X` `182.96 ms`, `aiDEBLUR V140` `140.22 ms`), además de nuestro propio `valid_add_cpu_hw1.nnc` generado (`2.79 ms` apertura, `0.387 ms` ejecución, `ENN_RET_SUCCESS`).

---

## Arquitectura del sistema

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

## Estado de hardware verificado (Galaxy A56 5G / `SM-A566B`)

| Componente | Ruta / artefacto | Estado | Evidencia de hardware medida |
|---|---|---|---|
| **GPU Xclipse 540 (Vulkan 1.3.304)** | `backends/vulkan/` (`12` shaders, `15` pruebas) | `Hardware verificado` | **15/15** kernels superados (incl. **`MatVec Q4_0 & Q8_0 Batch 3x 256x512` `max_abs_err=0.000e+00`, `63.98 µs`** y `Vocab 70000x64` `9.537e-07`); caché de `1408 MiB`; `Q4_0` **6.39×** más rápido (`37.66 µs`) que la CPU |
| **Multi-LLM ChatML (`LlmEngine v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardware verificado` | **`Qwen2.5-1.5B Q4_0` `2.85 tok/s`** en **NPU+GPU Hybrid Chat** (`2.61 tok/s` CLI), **`Qwen2.5-0.5B Q8_0` `5.71 tok/s`**, `SmolLM2-135M` `6.52 tok/s`, `TinyStories-15M` **`28.43 tok/s`** (+ streaming, cancelación y reutilización de prefijo KV) |
| **Samsung ENN NPU y zoo `.nnc` Sister** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py` | `Hardware verificado` | **5/5** `ex8845` (A55), los modelos `.nnc` `Rose` y `Santa` corren en vivo en `/dev/vertex10` (`HumanSeg 6.34–6.46 ms`, `SID 56.38 ms`, `aiUPSCALER 182.96 ms`, `aiDEBLUR 140.22 ms`, `aifrc 14.11 ms`) + `valid_add_cpu_hw1.nnc` `0.387 ms` (`ENN_RET_SUCCESS`) |
| **Flappy AI y Neon Swarm (`128x AI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardware verificado` | Flappy `GPU` `0.71 ms` (`1406 Hz`) / `NPU` `6.90 ms` (`145 Hz`); Neon Swarm `128x` `0.63 ms` (`1589 Hz` GPU) / `8.49 ms` (`GPU+NPU`) |
| **ExyNova Lab (UI ChatGPT + Desktop)** | `android/`, `windows/exynova_desktop.py` | `Hardware verificado` / `Probado en host` | Diseño móvil tipo ChatGPT (sidebar desplegable, historial de chat, streaming en vivo + botón de parada, descargador integrado, visión de fotos) verificado en vivo con capturas de pantalla en `SM-A566B` |
| **Suite de pruebas de host (`ctest`)** | `CMakeLists.txt` | `Probado en host` | **7/7** suites de pruebas superadas + self-test de escritorio (`PASS`, `63.98 tok/s` TinyStories-15M en CPU host) |

---

## Inicio rápido (Windows 11 + Galaxy A56)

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

**Etiquetas:** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
