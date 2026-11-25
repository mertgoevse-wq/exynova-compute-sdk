# ExyNova Compute SDK

**Heterogener KI-Compiler, Multi-Quant-LLM-Engine (`Q4_0`/`Q8_0`/`FP16`), Samsung ENN NPU Runtime, Flappy Bird 4-Modi AI & Android Lab v3 für Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Unlock the compute potential through engineering, not assumptions.*

[![Host CTest](https://img.shields.io/badge/Host_CTest-6%2F6_Passed-10B981?style=flat-square)](#schnellstart)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-13%2F13_Kernels_49_GFLOPS-00E5FF?style=flat-square)](#verifizierter-hardware-status-galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-Verified_in_App-D97757?style=flat-square)](#verifizierter-hardware-status-galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](LICENSE)

---

## Eigenständiges öffentliches Kernel- & Game-SDK (`exynova-kernels`)

Das schlanke, forkbare **Kernel- & NDK-SDK** für eigene Android-Apps und Spiele (Unity, Unreal, Godot, NativeActivity — inklusive **Flappy Bird AI Benchmark**) findest du hier:

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *(Apache-2.0, Host + Android ARM64 `libexynova_kernels.so` / `.a`)*

👉 **Neu hier?** Alle Fachbegriffe (`Shader`, `SPIR-V`, `Quantisierung Q4_0/Q8_0/FP16`, `ELLM-Loader`, `KV-Cache`, `NPU vs GPU`, `.nnc`) sind einfach und mit Alltags-Beispielen im [Glossar (einfach erklärt)](docs/GLOSSAR_EINFACH_ERKLAERT.md) erklärt!

---

## Live-Benchmarks & Diagramme (Samsung Galaxy A56 5G / `SM-A566B`)

### 1. Flappy Bird KI — 4 Hardware-Modi im Live-Vergleich
![Flappy Bird AI 4 Modes on Galaxy A56](docs/assets/flappy_ai_4modes_a56.svg)

| Modus | Ausgeführte Hardware | Ø Gesamtzeit / Frame | Max KI-Rate | NPU-Anteil | Vulkan-GPU-Anteil | Röhren passiert (`50` Frames) |
|---|---|---|---|---|---|---|
| **1. `NPU`** | Samsung ENN `2.3.30` (`/dev/vertex10` `.nnc`) | **`6.403 ms`** (P50 `6.231 ms`) | `156.2 Hz` | `6.252 ms` | `0.000 ms` | `1` (`0` Crashes) |
| **2. `NPU + GPU`** | ENN `.nnc` Feature-Pass → Xclipse 540 Vulkan 64-Agent-MLP | **`9.938 ms`** (P50 `9.887 ms`) | `100.6 Hz` | `6.039 ms` | `0.029 ms` | `1` (`0` Crashes) |
| **3. `GPU`** | Xclipse 540 Vulkan `Conv2D` + 64-Agent-Policy-MLP | **`6.067 ms`** (P50 `6.438 ms`) | **`164.8 Hz`** | `0.000 ms` | `0.048 ms` | `1` (`0` Crashes) |
| **4. `GPU + NPU`** | Xclipse 540 GPU Policy → ENN `.nnc` Hazard-Check | **`9.891 ms`** (P50 `9.743 ms`) | `101.1 Hz` | `6.277 ms` | `0.029 ms` | `1` (`0` Crashes) |

### 2. Quantisierungs-Vergleich (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, `512×512` MatVec)
![Quantization Latency on Galaxy A56](docs/assets/quantization_speedup_a56.svg)

### 3. Echtes HuggingFace-LLM (`TinyStories-15M Q4_0`) + NPU-Hybrid auf dem Gerät
![Galaxy A56 Telemetry Snapshot](docs/assets/llm_inference_a56.svg)

* **Ausgeführtes Modell:** `karpathy/tinyllamas` (`stories15M` → `stories15m_q4_0.exyllm`, `44.22 MiB`, `32.000` BPE-Vokabular `.tok`, `dim=288`, `6` Layer).
* **Prompt:** `"Once upon a time"` → **Live-Ausgabe auf Xclipse 540 (`Q4_0` + NPU-Kontext `7.19 ms`):**
  > `", there was a little girl named Lily. She loved to play outside and explore the world around her. One day, she saw a big, scary"`

---

## Systemarchitektur

```mermaid
flowchart LR
    subgraph Lab["ExyNova Lab v3 (Android APK + Windows Desktop)"]
        UI["Einfach ↔ Pro UI · 5 Harness Themes (Codex, Claude, DeepSeek, Antigravity, Freebuff)\nPlayable Flappy Bird AI · 20-Model HuggingFace Catalog · .tflite→.nnc · Skills"]
    end

    subgraph Core["Compiler, Multi-Quant LLM & SDK (C++17 / C11 / JNI)"]
        IR["ExyNova IR v1 + Partitioner + .exyn (CRC32)"]
        LLM["LlmEngine (Q4_0 / Q8_0 / FP16 / FP32, BPE .tok, GQA KV-Cache, VRAM Cache)"]
        CONV["NNC Translator (TFL3 → ENNC + schema_ver=211 + TargetHw slot 9)"]
        GAME["exynova_game_ai.h + examples/flappy_bird_ai/"]
    end

    subgraph Hardware["Galaxy A56 5G Hardware Backends"]
        CPU["cpu_ref (ARMv9-A / Host x64)"]
        GPU["gpu_vulkan (Xclipse 540 · 12 SPIR-V Kernels · bis 49.03 GFLOPS)"]
        NPU["npu_enn (ENN 2.3.30 → NpuUserDriver · 6.0–7.2 ms in App)"]
    end

    UI --> Core
    Core --> CPU
    Core --> GPU
    Core --> NPU
```

---

## Verifizierter Hardware-Status (Galaxy A56 5G / `SM-A566B`)

| Komponente | Pfad / Artefakt | Status | Gemessene Hardware-Evidenz |
|---|---|---|---|
| **Xclipse 540 GPU (Vulkan 1.3.304)** | `backends/vulkan/` (`12` Shader, `13` Tests) | `Hardwareverifiziert` | **13/13** Kernels bestanden (`Add`, `Mul`, `Relu`, `SiLU`, `Softmax`, `MatMul`, `RMSNorm`, `RoPE` Mode 0/1, `MatVec Q8_0`, `MatVec Q4_0`, `MatVec FP16`, `Conv2D`); `Q4_0` **6.97×** schneller als CPU |
| **Echtes HuggingFace-LLM (`LlmEngine`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardwareverifiziert` | `TinyStories-15M Q4_0` mit `32k` BPE-Tokenizer & VRAM-Weight-Cache **7.12 tok/s** auf Xclipse 540 + `7.19 ms` ENN NPU Context; Demo TinyLM **21–40 tok/s** |
| **Flappy Bird KI (4 Modi)** | `android/.../FlappyBirdView.java`, `examples/flappy_bird_ai/` | `Hardwareverifiziert` | Spielbar per Touch oder KI-Autopilot; alle 4 Hardware-Modi (`NPU`, `NPU+GPU`, `GPU`, `GPU+NPU`) bestehen 50-Frame-Bench auf dem A56 |
| **Samsung ENN NPU & `TargetHw` Probe** | `backends/npu_enn/`, `tools/model_to_nnc.py` | `Hardwareverifiziert` / `Analysiert` | `SRIB_HumanSegVideoLite...nnc` läuft in **6.41–7.21 ms** (`ENN_RET_SUCCESS`); eigens erzeugte `TargetHw=2/1` FlatBuffers liefern ehrlich `ENN_RET_FAILED (1)`, da `EnnOpenModel` herstellerkompilierte `NCP v26` Payloads verlangt |
| **ExyNova Lab v3 (Android + Desktop)** | `android/`, `windows/exynova_desktop.py` | `Hardwareverifiziert` / `Host-getestet` | **Einfach ↔ Pro**, 5 Chat-Designs, 20 kompatible & abliterated HF-Modelle, Flappy AI Game, `.nnc`-Übersetzer, Skills |
| **Host-Test-Suite (`ctest`)** | `CMakeLists.txt` | `Host-getestet` | **6/6** Test-Suites bestanden (`test_vulkan_probe`, `test_cpu_ref`, `test_compiler_ir`, `test_sdk_e2e`, `test_llm_engine`, `flappy_bird_ai_bench`) |

---

## Schnellstart (Windows 11 + Galaxy A56)

```powershell
# 1. Host-Build & alle 6 CTest-Suites ausführen
cmake -S . -B build-host -G "Visual Studio 17 2022" -A x64 -DEXYNOVA_BUILD_HOST_TOOLS=ON -DEXYNOVA_BUILD_ANDROID=OFF
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure

# 2. HuggingFace-LLM herunterladen & in Q4_0 / Q8_0 konvertieren
python tools/download_hf_llm.py --preset tinystories-15m --quant q4_0 q8_0 --out-dir local_artifacts/models

# 3. Android APK v3 bauen, installieren & starten
.\scripts\build_android_apk.ps1
adb install -r local_artifacts\ExyNovaHardwareLab-debug.apk
adb shell am start -W -S -n com.exynova.lab/.MainActivity
```

---

**Tags:** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
