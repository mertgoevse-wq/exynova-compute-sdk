# ExyNova Compute SDK

![ExyNova Hero-Banner](../../assets/branding/exynova_hero_banner.png)

[English](../../README.md) · **Deutsch** · [Français](README.fr.md) · [Español](README.es.md) · [简体中文](README.zh-CN.md) · [हिन्दी](README.hi.md)

**Modell-Compiler (`exynova-compile`: HF/GGUF inkl. Q4_K_M und gesplittete 7B-Shards → eine `.exyllm v4`-Datei), Multi-Quant-LLM-Engine (`Q4_0`/`Q8_0`/`FP16`, verifiziert mit Qwen2.5-0.5B/1.5B/3B/7B), Samsung ENN NPU Bild-Studio & Sister-`.nnc`-Zoo (`5/5` live), NPU+GPU Hybrid-Chat, Flappy Bird 4-Modi AI & Android Lab v3 für Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Unlock the compute potential through engineering, not assumptions.*

[![Host CTest](https://img.shields.io/badge/Host_CTest-7%2F7_Passed-10B981?style=flat-square)](#schnellstart)
[![Model Compiler](https://img.shields.io/badge/exynova--compile-1_File_.exyllm_v4-8B5CF6?style=flat-square)](../COMPILER.md)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-15%2F15_Kernels_2D_Vocab-00E5FF?style=flat-square)](#verifizierter-hardware-status-galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-5%2F5_Sister_NNC_Live-D97757?style=flat-square)](#verifizierter-hardware-status-galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](../../LICENSE)

---

## Eigenständiges öffentliches Kernel- & Game-SDK (`exynova-kernels`)

Das schlanke, forkbare **Kernel- & NDK-SDK** für eigene Android-Apps und Spiele
(Unity, Unreal, Godot, NativeActivity — inklusive **Flappy Bird AI Benchmark**)
findest du hier:

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *(Apache-2.0, Host + Android ARM64 `libexynova_kernels.so` / `.a`)*

👉 **Neu hier?** Alle Fachbegriffe (`Shader`, `SPIR-V`, Quantisierung
`Q4_0/Q8_0/FP16`, `ELLM-Loader`, `KV-Cache`, `NPU vs GPU`, `.nnc`) sind einfach und
mit Alltags-Beispielen im [Glossar (einfach erklärt)](../GLOSSAR_EINFACH_ERKLAERT.md)
erklärt. Details zu den Galaxy-A55/Rose-Schwestermodellen stehen in
[SISTER_MODELS_AND_NPU_PORTING.md](../SISTER_MODELS_AND_NPU_PORTING.md).

---

## Live-Benchmarks & Diagramme (Samsung Galaxy A56 5G / `SM-A566B`)

Jede Zahl unten wird aus [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json)
und ihren JSON-Evidenzdateien unter `local_artifacts/evidence/` erzeugt. Die Tabellen
werden mit `python tools/sync_benchmark_docs.py --check` geprüft; eine abweichende
Tabelle lässt diesen Check fehlschlagen.

### 1. Flappy AI (4 Modi) & Neon Swarm (`128x KI`) im Live-Vergleich
![Flappy AI and Neon Swarm on Galaxy A56](../assets/flappy_ai_4modes_a56.svg)

<!-- ssot:games:begin -->
| Modus | Ausführung | Lauf | Ø Zeit / Frame | Rate | NPU | Vulkan GPU |
|---|---|---|---:|---:|---:|---:|
| Flappy NPU | Samsung ENN 2.3.30 (/dev/vertex10, spatially) | isolated per-frame UI telemetry (older build) | 6,90 ms | 145 Hz | 6,60 ms | 0,00 ms |
| Flappy NPU+GPU | ENN .nnc -> Vulkan 64-agent MLP | isolated per-frame UI telemetry (older build) | 8,92 ms | 112 Hz | 6,34 ms | 0,027 ms |
| Flappy GPU | Xclipse 540 Vulkan Conv2D + 64-agent MLP | isolated per-frame UI telemetry (older build) | 0,710 ms | 1406 Hz | 0,00 ms | 0,038 ms |
| Flappy GPU+NPU | Vulkan MLP -> ENN .nnc hazard check | isolated per-frame UI telemetry (older build) | 8,34 ms | 120 Hz | 5,97 ms | 0,028 ms |
| Swarm GPU (128x MLP) | Vulkan 128-agent MLP (128x8 -> 16 -> 2) | isolated per-frame UI telemetry (older build) | 0,630 ms | 1589 Hz | 0,00 ms | 0,028 ms |
| Swarm GPU+NPU (128x+Scan) | Vulkan 128-agent MLP + ENN hazard scan | isolated per-frame UI telemetry (older build) | 8,49 ms | 118 Hz | 5,96 ms | 0,031 ms |
| Flappy NPU | Samsung ENN 2.3.30 (/dev/vertex10, spatially) | 25-frame in-app benchmark (current APK) | 7,13 ms | 140 Hz | — | — |
| Flappy NPU+GPU | ENN .nnc -> Vulkan 64-agent MLP | 25-frame in-app benchmark (current APK) | 9,47 ms | 106 Hz | — | — |
| Flappy GPU | Xclipse 540 Vulkan Conv2D + 64-agent MLP | 25-frame in-app benchmark (current APK) | 2,23 ms | 449 Hz | — | — |
| Flappy GPU+NPU | Vulkan MLP -> ENN .nnc hazard check | 25-frame in-app benchmark (current APK) | 9,50 ms | 105 Hz | — | — |
| Swarm GPU (128x MLP) | Vulkan 128-agent MLP (128x8 -> 16 -> 2) | 25-frame in-app benchmark (current APK) | 1,97 ms | 507 Hz | — | — |
| Swarm GPU+NPU (128x+Scan) | Vulkan 128-agent MLP + ENN hazard scan | 25-frame in-app benchmark (current APK) | 9,42 ms | 106 Hz | — | — |
<!-- ssot:games:end -->

Beide Läufe sind echte Messungen unter unterschiedlichen Bedingungen; die
Ursache der Abweichung ist nicht isoliert. Der zweite GPU-Versuch (45 min
ohne Output, `VmRSS ≈ 0,9 GiB`) und der mmap-CPU-Lauf (42 min,
`VmRSS ≈ 1,38 GiB` statt 4,95 GiB Heap) stehen als Telemetrie unter
`local_artifacts/evidence/*.telemetry.json` und sind **keine**
abgeschlossenen Läufe.

### 2. Quantisierungs-Vergleich (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, `512×512` MatVec)
![Quantization latency on Galaxy A56](../assets/quantization_speedup_a56.svg)

### 3. Echte HuggingFace-LLMs (`Qwen2.5-1.5B`, `Qwen2.5-0.5B`, `TinyStories-15M`) + dynamischer NPU-Beweis
![Galaxy A56 Telemetry Snapshot](../assets/llm_inference_a56.svg)

* **Vulkan Compute + gebatchte MatVec-Optimierungen (`15/15` `test_vulkan_compute` auf `SM-A566B`):**
  1. **Gebatchte QKV & Gate+Up (`matvec_q4_0_batch` / `matvec_q8_0_batch`) + `1408 MiB` VRAM-Cache:** fasst `Q/K/V` (`3×`) und `Gate/Up` (`2×`) je Layer in eine einzige Vulkan-Submit-Anweisung zusammen und hält alle 28 Layer plus den Output-Head von `Qwen2.5-1.5B` komplett im VRAM-Cache (keine `memcpy`-Dauerschleife).
  2. **2D Vulkan Workgroup Dispatch (`M > 65535`):** Vocabs wie `Qwen2.5` (`151,936 > 65535`) berechnen alle 151.936 Logits (inkl. `<|im_end|>`) auf `9.5e-7` genau; gepaart mit Wortgrenzen-BPE (`tok_style=2`), Streaming, KV-Prefix-Reuse und `.exyllm v3` (`qkv_bias` + `FP16`-Embedding + `Q8_0 lm_head`).
* **`Qwen2.5-1.5B-Instruct Q4_0`** (`1.48 GB`, `28` Layer, v3): **`2.85 tok/s`** live in der ChatGPT-Android-App im **NPU+GPU Hybrid Vision-Chat** (`2.61 tok/s` CLI).
* **`Qwen2.5-0.5B-Instruct Q8_0`** (v3, `789.79 MiB`, `24` Layer): **`5.71 tok/s`** CLI.
* **`SmolLM2-135M Q4_0`** (`188.29 MiB`): **`6.52 tok/s`** | **`TinyStories-15M Q4_0`** (`44.22 MiB`): **`28.43 tok/s`**.

### 4. Compiler v4: echtes Q4_K_M → eine Datei, GPU/CPU auf der A56

Der v4-Compiler liest **Q4_K, Q6_K und Q5_0** byte-genau (verifiziert gegen
`gguf.quants.dequantize`, `max_abs_err=0.0`) und kompiliert damit handelsübliche
Q4_K_M-GGUFs ohne Re-Export. Die frühere Qwen-Transposition (ein zusätzliches `.T`
auf GGUF-Matrizen) ist behoben und durch einen Nicht-Quadrat-Regressionstest
abgesichert. Der Compiler erkennt gesplittete GGUF-Shard-Familien
(`-00001-of-00002.gguf`), verlangt jedes Geschwister, merged sie Tensor für Tensor
und fingerprinted jeden Shard, sodass ein manipulierter zweiter Shard den
Source-Fingerprint ändert.

<!-- ssot:runtime32:begin -->
| Modell | Datei | A56 GPU (32 Tok.) | A56 CPU (32 Tok.) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **6,36 tok/s** | 1,83 tok/s | **3,5×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **2,70 tok/s** | 0,76 tok/s | **3,6×** | — |
| Qwen2.5-3B | 2.52 GiB | **1,67 tok/s** | 0,35 tok/s | **4,8×** | — |
<!-- ssot:runtime32:end -->

> Diese Tabelle wird aus [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json)
> erzeugt (`python tools/sync_benchmark_docs.py --check`). SmolLM2-135M ist
> submit-bound: 6.0–7.1 tok/s auf der A56 GPU gegenüber 7.52 tok/s auf der A56 CPU;
> diese Ranges sind nicht durch eine JSON-Evidenzdatei belegt und deshalb nicht Teil
> der SSOT-Tabelle. 7B hat jetzt verifizierte 4- und 8-Token-GPU-Läufe; diese
> 32-Token-Tabelle enthält noch keine 7B-Zeile. Die 4-Token-Tabelle steht in
> [`BENCHMARKS.md`](../../BENCHMARKS.md) §3.1.

Alle Qwen-Ausgaben sind kohärent („Paris, and the capital of France is also called…“
und „Paris. The capital of Spain is Madrid…“). 0.5B/1.5B/3B wurden gegen den
HF-/llama.cpp-Referenzpfad geprüft; 7B ist auf der A56-GPU kohärent, aber **nicht**
vollständig referenzgeprüft. Der GPU-Vorteil ist bei allen Qwen-Größen positiv, aber
thermisch beeinflusst, während SmolLM2-135M ehrlich als submit-bound ausgewiesen
bleibt. Die Tabelle nutzt die neuesten 32-Token-Läufe; frühere Messungen lagen bei
0.5B 4.65–5.10/2.12–2.14 (GPU/CPU), 1.5B 3.25–3.49/0.70 und 3B 0.84 kalt/1.65
warm/0.35. Thermik und Laufzeit beeinflussen die Werte; die gespeicherten JSON-Logs
unter `local_artifacts/evidence/` sind die Wahrheit. **7B** wurde aus zwei
GGUF-Shards gemerged und auf dem Host (0.14 tok/s, 5.66 GB RSS), der A56-CPU
(0.07 tok/s, 4.95 GB RSS) und der **A56-GPU** ausgeführt: 4/8 Tokens, 0,24–0,28
tok/s, Peak-RSS 1568–1647 MB, Q8-KV-Cache und `--mmap-advice sequential`. Die
früheren Fehlschläge (Exit 255; 45 min ohne Output) bleiben als Evidenz dokumentiert;
die Ursache des zweiten war `MADV_RANDOM`, nicht fehlender RAM.

Die oben genannten `SHA-256`-Werte sind **Content-Digests** über alle Bytes vor dem
abschließenden 32-Byte-Digest. Der echte Datei-Hash wird von
`exynova_compile.py inspect` als `file sha256` ausgegeben (z. B. 1.5B `e5eece2e…`),
damit `sha256sum` auf der heruntergeladenen Datei prüfbar ist.

### 5. NPU: Bildmodelle live, LLM-Lowering blockiert

Im APK-Kontext (`untrusted_app`) initialisiert ENN 2.3.30 erfolgreich; die App führt
`SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` aus und meldet
**NPU 12.2 ms (0.8× vs CPU)** im älteren UI-Lauf; der aktuelle
`live_report.json` misst **6.46–7.44 ms NPU vs 6.48–7.60 ms CPU**. In `adb shell`
ist ENN durch SELinux/Binder blockiert (`ENN_RET_FAILED(1)`), was **kein** Beweis
gegen die NPU ist. Samsung Exynos AI LiteCore 1.2 unterstützt als Compile-Ziele nur
E9955/E9965, nicht S5E8855; der geschlossene NCP-v26-Generator bleibt der Blocker
für eigene LLMs. Die paketierte NPU-Segment-Toolchain ist öffentlich:
`https://github.com/mertgoevse-wq/exynova-npu`.
* **Samsung Sister/Rose `.nnc` NPU-Zoo (`5/5` + Custom `ENNC v211` live ausgeführt):**
  * Auf `/dev/vertex10` laufen nicht nur native `Santa`-Modelle (`aifrc.nnc`, `14.11 ms`), sondern signaturfrei auch Galaxy-A55-Modelle (`ex8845`: `SRIB_HumanSeg` `6.34–6.46 ms`, `SRIB_SID` `[1,3,832,832]` `56.38 ms`) und `Rose`-Midas-Modelle (`aiUPSCALER 2X` `182.96 ms`, `aiDEBLUR V140` `140.22 ms`), plus unser eigens generiertes `valid_add_cpu_hw1.nnc` (`2.79 ms` Open, `0.387 ms` Exec, `ENN_RET_SUCCESS`).

---

## Systemarchitektur

```mermaid
flowchart LR
    subgraph Lab["ExyNova Lab v3 (4-Tab Android APK + Windows Desktop)"]
        UI["Chat (NPU+GPU Hybrid Vision-Chat & Qwen2.5-1.5B) · Bild & NPU Studio (Vorher/Nachher)\nSpiele (Flappy AI 4 Modi + Neon Swarm 128x) · System (5/5 Sister/Rose .nnc Probe)"]
    end

    subgraph Core["Compiler, Multi-Quant LLM & SDK (C++17 / C11 / JNI)"]
        CMP["exynova-compile: HF/GGUF → IR → Plan → eine .exyllm v4 (SHA-256, NPU-Payloads)"]
        IR["ExyNova IR v1 + Partitioner + .exyn (CRC32)"]
        LLM["LlmEngine v3/v4 (Q4_0 / Q8_0 / FP16, Wort-BPE .tok oder eingebettetes ETOK, GQA KV-Cache)"]
        CONV["NNC Translator & Inspector (TFL3 → ENNC v211 + Sister/Rose .nnc Zoo)"]
        GAME["exynova_game_ai.h + examples/flappy_bird_ai/"]
    end

    subgraph Hardware["Galaxy A56 5G Hardware-Backends"]
        CPU["cpu_ref (ARMv9-A / Host x64)"]
        GPU["gpu_vulkan (Xclipse 540 · 15/15 Kernels · 2D Vocab Dispatch)"]
        NPU["npu_enn (ENN 2.3.30 /dev/vertex10 · 5/5 Sister/Rose .nnc verifiziert)"]
    end

    UI --> Core
    CMP --> LLM
    Core --> CPU
    Core --> GPU
    Core --> NPU
```

---

## Verifizierter Hardware-Status (Galaxy A56 5G / `SM-A566B`)

| Komponente | Pfad / Artefakt | Status | Gemessene Hardware-Evidenz |
|---|---|---|---|
| **Xclipse 540 GPU (Vulkan 1.3.304)** | `backends/vulkan/` (`12` Shader, `15` Tests) | `Hardwareverifiziert` | **15/15** Kernels bestanden (inkl. **`MatVec Q4_0 & Q8_0 Batch 3x 256x512` `max_abs_err=0.000e+00`, `63.98 µs`** und `Vocab 70000x64` `9.537e-07`); `1408 MiB` Cache; `Q4_0` **6.39×** schneller (`37.66 µs`) als CPU |
| **Multi-LLM ChatML (`LlmEngine v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardwareverifiziert` | **`Qwen2.5-1.5B Q4_0` `2.85 tok/s`** im **NPU+GPU Hybrid-Chat** (`2.61 tok/s` CLI), **`Qwen2.5-0.5B Q8_0` `5.71 tok/s`**, `SmolLM2-135M` `6.52 tok/s`, `TinyStories-15M` **`28.43 tok/s`** (+ Streaming, Cancel & KV-Prefix-Reuse) |
| **Samsung ENN NPU & Sister `.nnc`-Zoo** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py` | `Hardwareverifiziert` | **5/5** `ex8845` (A55), `Rose` & `Santa` `.nnc`-Modelle laufen live auf `/dev/vertex10` (`HumanSeg 6.34–6.46 ms`, `SID 56.38 ms`, `aiUPSCALER 182.96 ms`, `aiDEBLUR 140.22 ms`, `aifrc 14.11 ms`) + `valid_add_cpu_hw1.nnc` `0.387 ms` (`ENN_RET_SUCCESS`) |
| **Flappy AI & Neon Swarm (`128x KI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardwareverifiziert` | Flappy `GPU` `0.71 ms` (`1406 Hz`) / `NPU` `6.90 ms` (`145 Hz`); Neon Swarm `128x` `0.63 ms` (`1589 Hz` GPU) / `8.49 ms` (`GPU+NPU`) |
| **ExyNova Lab (ChatGPT-UI + Desktop)** | `android/`, `windows/exynova_desktop.py` | `Hardwareverifiziert` / `Host-getestet` | ChatGPT-Mobil-Layout (Sidebar-Drawer, Chat-Verlauf, Live-Streaming + Stopp-Knopf, In-App-Downloader, Foto-Vision) live mit Screenshots auf `SM-A566B` verifiziert |
| **Host-Test-Suite (`ctest`)** | `CMakeLists.txt` | `Host-getestet` | **7/7** Test-Suites bestanden + Desktop-Self-Test (`PASS`, `63.98 tok/s` TinyStories-15M auf Host-CPU) |

---

<a id="schnellstart"></a>

## Schnellstart (Windows 11 + Galaxy A56)

```powershell
# 1. Host-Build & alle 7 CTest-Suites ausführen
cmake -S . -B build-host -G "Visual Studio 17 2022" -A x64 -DEXYNOVA_BUILD_HOST_TOOLS=ON -DEXYNOVA_BUILD_ANDROID=OFF
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure

# 2. Windows Desktop Workstation (mit echtem Qwen2.5 .exyllm Host-Chat!)
python windows/exynova_desktop.py

# 3. HuggingFace-LLM herunterladen & in Q4_0 / Q8_0 konvertieren (inkl. Coder- & Safety-Presets)
python tools/download_hf_llm.py --preset qwen2.5-0.5b --quant q8_0 --out-dir local_artifacts/models

# 4. Android APK bauen & automatisch installieren, sobald das Galaxy A56 verbunden ist
.\scripts\build_android_apk.ps1
.\scripts\install_when_connected.ps1

# 5. Benchmark-Tabellen: Single Source of Truth + Docs-Check
python tools/sync_benchmark_docs.py --check
```

---

**Tags:** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
