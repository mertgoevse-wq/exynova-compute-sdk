# Hardware-Evidenz – Samsung Galaxy A56 5G (`SM-A566B`)

Alle Angaben stammen direkt aus Messungen auf dem verbundenen Samsung Galaxy A56 5G (`<REDACTED_SERIAL>`, Android 17 SDK 37, Kernel `6.6.127-android15-8-abA566BXXSFDZK1-4k`) sowie den Host-Tests unter Windows 11.

---

## 1. Xclipse 540 GPU — Vulkan 1.3.304 & OpenCL (`Hardwareverifiziert`)

### 1.1 Vulkan Capabilities (`test_vulkan_compute`)

- **Device:** `Samsung Xclipse 540` (`0x144D` / `0x2300100`), API `1.3.304`, Driver `SPAL 25.3.21` (`1.4.1.1`)
- **Subgroup / Shared Mem:** Subgroup `64`, Shared Memory `32.768 B`, `171` Extensions, `VK_KHR_shader_float16_int8 = true`, Device Local `6564.0 MB`, Timestamp Period `39.062 ns`

### 1.2 Alle 13 Vulkan Compute Kernel Tests (`test_vulkan_compute`, 0 Fehler)

| # | Kernel | Größe / Parameter | `max_abs_err` vs CPU | GPU-Zeit |
|---|---|---|---|---|
| 1 | `Add` | `65.536` | `0.000e+00` (`tol 1e-4`) | `121.91 µs` |
| 2 | `Mul` | `65.536` | `0.000e+00` (`tol 1e-4`) | `56.17 µs` |
| 3 | `Relu` | `65.536` | `0.000e+00` (`tol 1e-4`) | `37.11 µs` |
| 4 | `SiLU` | `16.384` | `9.537e-07` (`tol 1e-4`) | `13.55 µs` |
| 5 | `Softmax` | `64 × 256` | `3.725e-09` (`tol 1e-4`) | `28.01 µs` |
| 6 | `MatMul` | `128 × 128` | `0.000e+00` (`tol 1e-4`) | `229.14 µs` |
| 7 | `MatMul` | `256 × 256` | `0.000e+00` (`tol 1e-3`) | `0.684 ms` (`49.03 GFLOPS`) / App P50 `1.753 ms` (`19.14 GFLOPS`, `29.25×`) |
| 8 | `RMSNorm` | `16 × 256` | `4.768e-07` (`tol 1e-3`) | `15.74 µs` |
| 9 | `RoPE` | `8 × 64 (pos=17)` | `1.371e-06` (`tol 1e-3`) | `9.18 µs` |
| 10 | `MatVec Q8_0` | `256 × 512` (INT8 block-32) | `1.526e-05` (`tol 1e-3`) | `27.50 µs` |
| 11 | `Conv2D NCHW` | `1 × 8 × 16 × 16` | `3.576e-07` (`tol 1e-3`) | `24.73 µs` |
| 12 | `MatVec Q4_0` | `256 × 512` (4-Bit block-32) | `1.526e-05` (`tol 1e-3`) | `26.91 µs` |
| 13 | `MatVec FP16` | `256 × 512` (IEEE FP16x2) | `1.526e-05` (`tol 1e-3`) | `38.59 µs` |

### 1.3 Quantisierungs-Vergleich mit persistenten Slot-Buffers (`512×512` MatVec in `ExyNova Lab`)

| Backend / Format | P50 Latenz | Speicher | Komprimierung | Speedup vs CPU FP32 | Max Abs Error |
|---|---|---|---|---|---|
| **CPU FP32** | `201.563 µs` | `1,048,576 B` | `1.00×` | `1.00×` | `0.000` |
| **Vulkan FP32** | `382.266 µs` | `1,048,576 B` | `1.00×` | `0.53×` | `0.000` |
| **Vulkan FP16** | `45.391 µs` | `524,288 B` | `2.00×` | `4.44×` | `0.000` |
| **Vulkan Q8_0** | `38.398 µs` | `294,912 B` | `3.56×` | `5.25×` | `0.008` |
| **Vulkan Q4_0** | **`37.695 µs`** | **`163,840 B`** | **`6.40×`** | **`5.35×`** | `0.260` |

### 1.4 Echte HuggingFace-LLMs live auf Xclipse 540 (`Q4_0`, persistente Slot-Buffers + ChatML `ETOK`)

- **`TinyStories-15M Q4_0`** (`44.22 MiB`, `32k` BPE, `6` Layer): **`18.38 tok/s`** (`prefill=195.85 ms`, `decode=1741.19 ms` / `32` Tokens — **2.58× schneller** durch Slot-Buffer-Reuse).
- **`HuggingFaceTB/SmolLM2-135M-Instruct Q4_0`** (`188.29 MiB`, `49k` BPE `tok_style=2`, `30` Layer): **`3.43 tok/s`** (`prefill=6873.39 ms`, `decode=9324.06 ms` / `32` Tokens).
- **`Qwen/Qwen2.5-0.5B-Instruct Q4_0`** (`813.90 MiB`, `151.9k` BPE, `24` Layer, `qkv_bias=true`, `.exyllm v3`): **`2.76 tok/s`** in `ExyNova Lab` Chat (`36` Tokens / `13.04 s` auf Deutsch) und `2.36–2.71 tok/s` per `exynova_cli`.

---

## 2. Spiele-Benchmarks — Flappy AI (4 Modi) & Neon Swarm (`128x KI`) (25 Frames/Modus auf `SM-A566B`)

| Spiel / Modus | Hardware-Pfad | Ø Gesamtzeit | AI-Rate | NPU (`ENN`) | GPU (`Vulkan`) |
|---|---|---|---|---|---|
| **Flappy · `NPU`** | Samsung ENN `2.3.30` (`/dev/vertex10` räumlich) | `6.246 ms` | `160.1 Hz` | `5.945 ms` | `0.000 ms` |
| **Flappy · `NPU+GPU`** | ENN `.nnc` → Vulkan `64`-Agent-MLP | `8.953 ms` | `111.7 Hz` | `6.187 ms` | `0.024 ms` |
| **Flappy · `GPU`** | Vulkan `Conv2D` + `64`-Agent-MLP | **`2.477 ms`** | **`403.7 Hz`** | `0.000 ms` | `0.034 ms` |
| **Flappy · `GPU+NPU`** | Vulkan MLP → ENN `.nnc` Hazard-Check | `9.239 ms` | `108.2 Hz` | `6.360 ms` | `0.024 ms` |
| **Neon Swarm · `GPU`** | Vulkan `128`-Agent-MLP (`128×8 → 16 → 2`) | **`1.944 ms`** | **`514.4 Hz`** | `0.000 ms` | `0.026 ms` |
| **Neon Swarm · `GPU+NPU`** | Vulkan `128`-Agent-MLP + ENN Hazard-Scan | `9.239 ms` | `108.2 Hz` | `6.192 ms` | `0.030 ms` |

---

## 3. Samsung ENN (`2.3.30`) — Dynamischer NPU-Beweis & Custom `ENNC v211`

- **Dynamischer Szenen-Beweis (`/dev/vertex10` · `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc`):**
  - `Szene A (oben)`: `7.138 ms`, Output FNV-1a = `3f9058db92cf6a68`, `centroid = 0.4928`
  - `Szene B (unten)`: `8.524 ms`, Output FNV-1a = `b4b8477a5f793400`, `centroid = 0.4925`
  - **`mean_abs_diff = 0.0020`, `outputs_differ = true`** — beweist echte Eingabe-abhängige NPU-Ausführung!
- **Eigener `ENNC v211` FlatBuffer mit `AddOptions` + 4D-Tensoren (`tools/model_to_nnc.py`):**
  - `valid_add_cpu_hw1.nnc` (`TargetHw = 1`): **`opened = true`, `executed = true`, `open = 4.027 ms`, `exec = 0.361 ms`, `ENN_RET_SUCCESS`**!
  - `valid_add_gpu_hw2.nnc` (`TargetHw = 2`): erreicht `A Model is created`, schlägt im `GpuUserDriver` mit `ENN_RET_FAILED (1)` fehl; `TargetHw = 4` (`ENN_NPU`) benötigt proprietäres `NCP v26` CMDQ-Binary (`nncontainer-gen`).

---

## 4. Host & Standalone `exynova-kernels`

- **ExyNova Host CTest (`MSVC Release`):** `6/6` Suites bestanden (`test_vulkan_probe`, `test_cpu_ref`, `test_compiler_ir`, `test_sdk_e2e`, `test_llm_engine`, `flappy_bird_ai_bench`).
- **OpenCL Probe:** `Samsung Mobile GPU Platform` · `Samsung Xclipse 540` · Driver `3.546, 1cda690147`.
- **NNAPI (Android 17):** Nur `nnapi-reference` (`CPU`, `type=2`).
