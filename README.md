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

### 1. Flappy AI (4 Modi) & Neon Swarm (`128x KI`) im Live-Vergleich
![Flappy AI and Neon Swarm on Galaxy A56](docs/assets/flappy_ai_4modes_a56.svg)

| Spiel / Modus | Ausgeführte Hardware | Ø Zeit / Frame | Max KI-Rate | NPU (`ENN`) | Vulkan GPU |
|---|---|---|---|---|---|
| **Flappy · `NPU`** | Samsung ENN `2.3.30` (`/dev/vertex10` räumlich) | **`6.25 ms`** | `160 Hz` | `5.95 ms` | `0.000 ms` |
| **Flappy · `NPU + GPU`** | ENN `.nnc` → Vulkan 64-Agent-MLP | **`8.95 ms`** | `112 Hz` | `6.19 ms` | `0.024 ms` |
| **Flappy · `GPU`** | Xclipse 540 Vulkan `Conv2D` + 64-Agent-MLP | **`2.48 ms`** | **`404 Hz`** | `0.000 ms` | `0.034 ms` |
| **Flappy · `GPU + NPU`** | Vulkan MLP → ENN `.nnc` Hazard-Check | **`9.24 ms`** | `108 Hz` | `6.36 ms` | `0.024 ms` |
| **Neon Swarm · `GPU`** | Vulkan `128`-Agent-MLP (`128×8 → 16 → 2`) | **`1.94 ms`** | **`514 Hz`** | `0.000 ms` | `0.026 ms` |
| **Neon Swarm · `GPU+NPU`** | Vulkan `128`-Agent-MLP + ENN Hazard-Scan | **`9.24 ms`** | `108 Hz` | `6.19 ms` | `0.030 ms` |

### 2. Quantisierungs-Vergleich (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, `512×512` MatVec)
![Quantization Latency on Galaxy A56](docs/assets/quantization_speedup_a56.svg)

### 3. Echte HuggingFace-LLMs (`Qwen2.5-0.5B`, `SmolLM2-135M`, `TinyStories-15M`) + Dynamischer NPU-Beweis
![Galaxy A56 Telemetry Snapshot](docs/assets/llm_inference_a56.svg)

* **`TinyStories-15M Q4_0`** (`44.22 MiB`, `32k` BPE): **`18.38 tok/s`** auf Xclipse 540 GPU (**`2.58×`** schneller durch persistente Vulkan-Slot-Buffer).
* **`SmolLM2-135M-Instruct Q4_0`** (`188.29 MiB`, `30` Layer, ChatML BPE): **`3.43 tok/s`** auf Xclipse 540 GPU.
* **`Qwen2.5-0.5B-Instruct Q4_0`** (`813.90 MiB`, `.exyllm v3` mit `QKV-Bias`): **`2.76 tok/s`** live auf Deutsch in `ExyNova Lab` (`36` Tokens in `13.04 s`).
* **Dynamischer NPU-Beweis & Custom `ENNC v211`:** `Szene A` vs. `Szene B` auf `/dev/vertex10` liefert echte unterschiedliche Tensor-Hashes (`3f9058db92cf6a68` vs `b4b8477a5f793400`, `mean_abs_diff=0.0020`). Zudem öffnet und **rechnet** unser eigens erzeugter `valid_add_cpu_hw1.nnc` (`ENNC v211` mit `AddOptions` + 4D-Tensoren) fehlerfrei auf ENN `2.3.30` (`0.361 ms`, `ENN_RET_SUCCESS`). Warum eigene LLMs dennoch auf Vulkan GPU statt NPU-only laufen, erklärt [NPU_NNC_DEEP_DIVE.md](docs/NPU_NNC_DEEP_DIVE.md).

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
| **Xclipse 540 GPU (Vulkan 1.3.304)** | `backends/vulkan/` (`12` Shader, `13` Tests) | `Hardwareverifiziert` | **13/13** Kernels bestanden (`Q4_0` `27.19 µs`, `MatMul 256×256` `1.75 ms`); persistente Slot-Buffer; `Q4_0` **5.35×** schneller & **6.40×** kleiner als CPU |
| **Multi-LLM ChatML (`LlmEngine` `v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardwareverifiziert` | `TinyStories-15M` **`18.38 tok/s`**, `SmolLM2-135M` **`3.43 tok/s`**, `Qwen2.5-0.5B` (`qkv_bias=true`) **`2.76 tok/s`** live auf Deutsch (Xclipse 540 GPU) |
| **Flappy AI & Neon Swarm (`128x KI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardwareverifiziert` | Ehrliche KI ohne Guard/Teleport: Flappy `GPU` `2.48 ms` (`404 Hz`) / `NPU` `6.25 ms`; Neon Swarm `128x` `1.94 ms` (`514 Hz` GPU) / `9.24 ms` (`GPU+NPU`) |
| **Samsung ENN NPU & `ENNC v211`** | `backends/npu_enn/`, `tools/model_to_nnc.py` | `Hardwareverifiziert` | Dynamischer Szenen-Beweis (`7.14 ms` vs `8.52 ms`, `3f9058db92cf6a68` != `b4b8477a5f793400`); **`valid_add_cpu_hw1.nnc` läuft in `0.361 ms` (`ENN_RET_SUCCESS`)**; `TargetHw=4` benötigt `NCP v26` |
| **ExyNova Lab Control Center** | `android/`, `windows/exynova_desktop.py` | `Hardwareverifiziert` / `Host-getestet` | 4-Tab-Oberfläche (`Chat`, `Zentrale`, `Spiele`, `Modelle`), Safe-Area, **Einfach ↔ Pro**, 5 Themes, 20 HF-Modelle, Live-NPU-Beweis |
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
