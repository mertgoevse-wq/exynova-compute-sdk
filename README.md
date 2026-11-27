# ExyNova Compute SDK

**Heterogener KI-Compiler, Multi-Quant-LLM-Engine (`Q4_0`/`Q8_0`/`FP16` inkl. `Qwen2.5-1.5B`), Samsung ENN NPU Bild-Studio & Sister-`.nnc`-Zoo (`5/5` live), NPU+GPU Hybrid-Chat, Flappy Bird 4-Modi AI & Android Lab v3 für Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Unlock the compute potential through engineering, not assumptions.*

[![Host CTest](https://img.shields.io/badge/Host_CTest-6%2F6_Passed-10B981?style=flat-square)](#schnellstart)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-14%2F14_Kernels_2D_Vocab-00E5FF?style=flat-square)](#verifizierter-hardware-status-galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-5%2F5_Sister_NNC_Live-D97757?style=flat-square)](#verifizierter-hardware-status-galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](LICENSE)

---

## Eigenständiges öffentliches Kernel- & Game-SDK (`exynova-kernels`)

Das schlanke, forkbare **Kernel- & NDK-SDK** für eigene Android-Apps und Spiele (Unity, Unreal, Godot, NativeActivity — inklusive **Flappy Bird AI Benchmark**) findest du hier:

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *(Apache-2.0, Host + Android ARM64 `libexynova_kernels.so` / `.a`)*

👉 **Neu hier?** Alle Fachbegriffe (`Shader`, `SPIR-V`, `Quantisierung Q4_0/Q8_0/FP16`, `ELLM-Loader`, `KV-Cache`, `NPU vs GPU`, `.nnc`) sind einfach und mit Alltags-Beispielen im [Glossar (einfach erklärt)](docs/GLOSSAR_EINFACH_ERKLAERT.md) erklärt! Details zu Galaxy-A55/Rose-Schwestermodellen stehen in [SISTER_MODELS_AND_NPU_PORTING.md](docs/SISTER_MODELS_AND_NPU_PORTING.md).

---

## Live-Benchmarks & Diagramme (Samsung Galaxy A56 5G / `SM-A566B`)

### 1. Flappy AI (4 Modi) & Neon Swarm (`128x KI`) im Live-Vergleich
![Flappy AI and Neon Swarm on Galaxy A56](docs/assets/flappy_ai_4modes_a56.svg)

| Spiel / Modus | Ausgeführte Hardware | Ø Zeit / Frame | Max KI-Rate | NPU (`ENN`) | Vulkan GPU |
|---|---|---|---|---|---|
| **Flappy · `NPU`** | Samsung ENN `2.3.30` (`/dev/vertex10` räumlich) | **`6.36 ms`** | `157 Hz` | `6.06 ms` | `0.000 ms` |
| **Flappy · `NPU + GPU`** | ENN `.nnc` → Vulkan 64-Agent-MLP | **`8.61 ms`** | `116 Hz` | `6.03 ms` | `0.028 ms` |
| **Flappy · `GPU`** | Xclipse 540 Vulkan `Conv2D` + 64-Agent-MLP | **`0.80 ms`** | **`1258 Hz`** | `0.000 ms` | `0.039 ms` |
| **Flappy · `GPU + NPU`** | Vulkan MLP → ENN `.nnc` Hazard-Check | **`8.62 ms`** | `116 Hz` | `6.10 ms` | `0.029 ms` |
| **Neon Swarm · `GPU`** | Vulkan `128`-Agent-MLP (`128×8 → 16 → 2`) | **`0.90 ms`** | **`1109 Hz`** | `0.000 ms` | `0.029 ms` |
| **Neon Swarm · `GPU+NPU`** | Vulkan `128`-Agent-MLP + ENN Hazard-Scan | **`8.58 ms`** | `117 Hz` | `6.18 ms` | `0.031 ms` |

### 2. Quantisierungs-Vergleich (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, `512×512` MatVec)
![Quantization Latency on Galaxy A56](docs/assets/quantization_speedup_a56.svg)

### 3. Echte HuggingFace-LLMs (`Qwen2.5-1.5B`, `Qwen2.5-0.5B`, `TinyStories-15M`) + Dynamischer NPU-Beweis
![Galaxy A56 Telemetry Snapshot](docs/assets/llm_inference_a56.svg)

* **Qwen2.5 Root-Cause-Fixes (`14/14` `test_vulkan_compute` auf `SM-A566B`):**
  1. **2D Vulkan Workgroup Dispatch (`M > 65535`):** Vocabs wie `Qwen2.5` (`151,936 > 65535`) überstiegen das 1D-Workgroup-Limit der Xclipse 540; per `gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x` werden nun alle 151.936 Logits (inkl. `<|im_end|>`) auf `9.5e-7` genau berechnet.
  2. **VRAM-Cache & BPE-Splitter:** Weight-Cache auf `960 MiB` erweitert (kein Mid-Dispatch Use-After-Free), GPT-2-Wortgrenzen-BPE für `tok_style=2`, Repetition-Penalty `1.12f` sowie `.exyllm v3` (`qkv_bias` + `FP16`-Embedding + `Q8_0 lm_head`).
* **`Qwen2.5-1.5B-Instruct Q4_0`** (`1.48 GB`, `28` Layer): **`1.56 tok/s`** live in der Android-APK im **NPU+GPU Hybrid Vision-Chat** (`NPU 6.7 ms -> Vulkan LLM`, akkurate deutsche Sätze!) und `1.29 tok/s` per `exynova_cli`.
* **`Qwen2.5-0.5B-Instruct Q8_0`** (`789.89 MiB`, `24` Layer): **`2.60 tok/s`** in der App (`1.91 tok/s` CLI).
* **`TinyStories-15M Q4_0`** (`44.22 MiB`): **`18.38 tok/s`** | **`SmolLM2-135M Q4_0`**: **`3.43 tok/s`**.
* **Samsung Sister/Rose `.nnc` NPU-Zoo (`5/5` + Custom `ENNC v211` live ausgeführt):**
  * Auf `/dev/vertex10` laufen nicht nur native `Santa`-Modelle (`aifrc.nnc`, `14.14 ms`), sondern signaturfrei auch Galaxy-A55- (`ex8845`: `SRIB_HumanSeg` `12.05 ms`, `SRIB_SID` `[1,3,832,832]` `61.84 ms`) und `Rose`-Midas-Modelle (`aiUPSCALER 2X` `200.35 ms`, `aiDEBLUR V140` `145.41 ms`), plus unser eigens generiertes `valid_add_cpu_hw1.nnc` (`4.48 ms` Open, `0.23 ms` Exec, `ENN_RET_SUCCESS`).

---

## Systemarchitektur

```mermaid
flowchart LR
    subgraph Lab["ExyNova Lab v3 (4-Tab Android APK + Windows Desktop)"]
        UI["Chat (NPU+GPU Hybrid Vision-Chat & Qwen2.5-1.5B) · Bild & NPU Studio (Vorher/Nachher)\nSpiele (Flappy AI 4 Modi + Neon Swarm 128x) · System (5/5 Sister/Rose .nnc Probe)"]
    end

    subgraph Core["Compiler, Multi-Quant LLM & SDK (C++17 / C11 / JNI)"]
        IR["ExyNova IR v1 + Partitioner + .exyn (CRC32)"]
        LLM["LlmEngine v3 (Q4_0 / Q8_0 / FP16, Wort-BPE .tok, GQA KV-Cache, 960 MiB VRAM Cache)"]
        CONV["NNC Translator & Inspector (TFL3 → ENNC v211 + Sister/Rose .nnc Zoo)"]
        GAME["exynova_game_ai.h + examples/flappy_bird_ai/"]
    end

    subgraph Hardware["Galaxy A56 5G Hardware Backends"]
        CPU["cpu_ref (ARMv9-A / Host x64)"]
        GPU["gpu_vulkan (Xclipse 540 · 14/14 Kernels · 2D Vocab Dispatch)"]
        NPU["npu_enn (ENN 2.3.30 /dev/vertex10 · 5/5 Sister/Rose .nnc verifiziert)"]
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
| **Xclipse 540 GPU (Vulkan 1.3.304)** | `backends/vulkan/` (`12` Shader, `14` Tests) | `Hardwareverifiziert` | **14/14** Kernels bestanden (inkl. **`MatVec Q4_0 Vocab 70000x64` `max_abs_err=9.537e-07`, `2537.19 µs`**); `960 MiB` Cache; `Q4_0` **5.29×** schneller (`38.83 µs`) & **6.40×** kleiner als CPU |
| **Multi-LLM ChatML (`LlmEngine v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardwareverifiziert` + `Host-getestet` (Streaming/KV-Reuse) | **`Qwen2.5-1.5B Q4_0` `1.56 tok/s`** im Hybrid-Chat (`1.29 tok/s` CLI), **`Qwen2.5-0.5B Q8_0` `2.60 tok/s`** (`2.07 tok/s` Windows Host CLI); neu: **UTF-8 Token-Streaming, Cancel, KV-Prefix-Reuse & `.bin`-Konverter** (`Host-getestet`) |
| **Samsung ENN NPU & Sister `.nnc`-Zoo** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py` | `Hardwareverifiziert` | **5/5** `ex8845` (A55), `Rose` & `Santa` `.nnc` Modelle laufen live auf `/dev/vertex10` (`HumanSeg 12.05 ms`, `SID 61.84 ms`, `aiUPSCALER 200.35 ms`, `aiDEBLUR 145.41 ms`, `aifrc 14.14 ms`) + `valid_add_cpu_hw1.nnc` `0.23 ms` (`ENN_RET_SUCCESS`) |
| **Flappy AI & Neon Swarm (`128x KI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardwareverifiziert` | Flappy `GPU` `0.80 ms` (`1258 Hz`) / `NPU` `6.36 ms` (`157 Hz`); Neon Swarm `128x` `0.90 ms` (`1109 Hz` GPU) / `8.58 ms` (`GPU+NPU`) |
| **ExyNova Lab (ChatGPT-UI + Desktop)** | `android/`, `windows/exynova_desktop.py` | `Kompiliert` / `Host-getestet` | ChatGPT-Mobil-Layout (Sidebar-Drawer, Chat-Verlauf, Live-Streaming + Stopp-Knopf, In-App-Downloader, Foto-Vision) & Windows Desktop `.exyllm`-Chat (**APK `9.34 MB` bereit für A56** via `scripts/install_when_connected.ps1`) |
| **Host-Test-Suite (`ctest`)** | `CMakeLists.txt` | `Host-getestet` | **6/6** Test-Suites bestanden (`0.53 s`) + Desktop Self-Test (`PASS`, `63.98 tok/s` TinyStories-15M auf Host-CPU) |

---

## Schnellstart (Windows 11 + Galaxy A56)

```powershell
# 1. Host-Build & alle 6 CTest-Suites ausführen
cmake -S . -B build-host -G "Visual Studio 17 2022" -A x64 -DEXYNOVA_BUILD_HOST_TOOLS=ON -DEXYNOVA_BUILD_ANDROID=OFF
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure

# 2. Windows Desktop Workstation (mit echtem Qwen2.5 .exyllm Host-Chat!)
python windows/exynova_desktop.py

# 3. HuggingFace-LLM herunterladen & in Q4_0 / Q8_0 konvertieren (inkl. Coder & Safety-Presets)
python tools/download_hf_llm.py --preset qwen2.5-0.5b --quant q8_0 --out-dir local_artifacts/models

# 4. Android APK bauen & automatisch installieren sobald das Galaxy A56 verbunden ist
.\scripts\build_android_apk.ps1
.\scripts\install_when_connected.ps1
```

---

**Tags:** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
