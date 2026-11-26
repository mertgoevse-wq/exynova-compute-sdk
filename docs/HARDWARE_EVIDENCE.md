# Hardware-Evidenz – Samsung Galaxy A56 5G (`SM-A566B`)

Alle Angaben stammen direkt aus Messungen auf dem verbundenen Samsung Galaxy A56 5G (`<REDACTED_SERIAL>`, Kernel `6.6.127-android15`) sowie den Host-Tests unter Windows 11.

---

## 1. Xclipse 540 GPU — Vulkan 1.3.304 (`Hardwareverifiziert`)

### 1.1 Vulkan Compute Kernel Tests (`test_vulkan_compute`, 14/14 PASS, 0 Fehler)

- **Device:** `Samsung Xclipse 540` (`0x144D` / `0x2300100`), API `1.3.304`, Driver `SPAL 25.3.21` (`1.4.1.1`)
- **2D Workgroup Dispatch (`M > 65535`):** `matvec_q4_0.comp`, `matvec_q8_0.comp`, `matvec_f16.comp` addressieren Zeilen via `gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x`.
- **Test #14 `MatVec Q4_0 Vocab (70000x64)` live auf `SM-A566B`:** `max_abs_err = 9.537e-07` (`tol 1e-3`), `gpu_time = 2537.19 µs`, **14/14 PASS**.
- **VRAM Weight-Cache:** `kMaxCacheBytes = 960 MiB` ohne Mid-Dispatch Eviction (`clear_weight_cache()`-Bug behoben).

### 1.2 Quantisierungs-Vergleich (`512×512` MatVec in `local_artifacts/live_report.json`)

| Backend / Format | P50 Latenz | Speicher | Komprimierung | Speedup vs CPU FP32 | Max Abs Error |
|---|---|---|---|---|---|
| **CPU FP32** | `205.274 µs` | `1,048,576 B` | `1.00×` | `1.00×` | `0.000` |
| **Vulkan FP32** | `382.070 µs` | `1,048,576 B` | `1.00×` | `0.54×` | `0.000` |
| **Vulkan FP16** | `49.297 µs` | `524,288 B` | `2.00×` | `4.16×` | `0.000` |
| **Vulkan Q8_0** | `39.180 µs` | `294,912 B` | `3.56×` | `5.24×` | `0.008` |
| **Vulkan Q4_0** | **`38.828 µs`** | **`163,840 B`** | **`6.40×`** | **`5.29×`** | `0.260` |

### 1.3 Echte HuggingFace-LLMs live auf Xclipse 540 (`.exyllm v3` + Wortgrenzen-BPE)

- **`Qwen/Qwen2.5-1.5B-Instruct Q4_0`** (`1477.00 MiB`, `28` Layer, `qkv_bias=true`, `151.9k` Vocab):
  - **In Android APK (`NPU+GPU` Hybrid Vision-Chat):** **`1.56 tok/s`** (`NPU 6.7 ms -> Vulkan LLM`), korrekte deutsche Antworten unter Einbeziehung des Live-NPU-Signals (`01_chat_qwen_deutsch.png`).
  - **In `exynova_cli` auf `SM-A566B`:** **`1.29 tok/s`**, saubere deutsche Definition (`used_vulkan_gpu=true`).
- **`Qwen/Qwen2.5-0.5B-Instruct Q8_0`** (`789.89 MiB`, `24` Layer): **`2.60 tok/s`** (APK) / **`1.91 tok/s`** (`exynova_cli`, bitgenau identischer Text vs Host-CPU, stoppt sauber bei `<|im_end|>`).
- **`TinyStories-15M Q4_0`** (`44.22 MiB`): **`18.38 tok/s`** | **`SmolLM2-135M Q4_0`** (`188.29 MiB`): **`3.43 tok/s`**.

---

## 2. Spiele-Benchmarks — Flappy AI (4 Modi) & Neon Swarm (`128x KI`) (`25` Frames/Modus)

| Spiel / Modus | Hardware-Pfad | Ø Gesamtzeit | AI-Rate | NPU (`ENN`) | Vulkan (`GPU`) |
|---|---|---|---|---|---|
| **Flappy · `NPU`** | Samsung ENN `2.3.30` (`/dev/vertex10` räumlich) | `6.355 ms` | `157.4 Hz` | `6.058 ms` | `0.000 ms` |
| **Flappy · `NPU+GPU`** | ENN `.nnc` → Vulkan `64`-Agent-MLP | `8.605 ms` | `116.2 Hz` | `6.032 ms` | `0.028 ms` |
| **Flappy · `GPU`** | Vulkan `Conv2D` + `64`-Agent-MLP | **`0.795 ms`** | **`1258.1 Hz`** | `0.000 ms` | `0.039 ms` |
| **Flappy · `GPU+NPU`** | Vulkan MLP → ENN `.nnc` Hazard-Check | `8.620 ms` | `116.0 Hz` | `6.096 ms` | `0.029 ms` |
| **Neon Swarm · `GPU`** | Vulkan `128`-Agent-MLP (`128×8 → 16 → 2`) | **`0.902 ms`** | **`1108.9 Hz`** | `0.000 ms` | `0.029 ms` |
| **Neon Swarm · `GPU+NPU`** | Vulkan `128`-Agent-MLP + ENN Hazard-Scan | `8.580 ms` | `116.6 Hz` | `6.183 ms` | `0.031 ms` |

---

## 3. Samsung ENN (`2.3.30`) — Sister/Rose `.nnc`-Zoo (`6/6` live in `live_report.json`)

| Modell auf `SM-A566B` | Herkunft / Tag | Open | Exec | In -> Out Bytes | Status |
|---|---|---|---|---|---|
| `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` | A55 Sister (`ex8845`) | `22.60 ms` | `13.63 ms` | `1,327,104 -> 663,552` | `opened=true, executed=true` |
| `SRIB_SID_INT16_V018_ex8845_enn200b.nnc` | A55 Sister (`ex8845` Depth) | `77.29 ms` | `61.84 ms` | `8,306,688 -> 2,768,896` | `opened=true, executed=true` |
| `SRIBMidas_aiUPSCALER_2X_V210_FP16_rose.nnc` | `Rose` Super-Res | `88.98 ms` | `200.35 ms` | `3,145,728 -> 12,582,912` | `opened=true, executed=true` |
| `SRIBMidas_aiDEBLUR_V140_INT16_rose.nnc` | `Rose` Deblur | `53.85 ms` | `145.41 ms` | `28,311,552 -> 28,311,552` | `opened=true, executed=true` |
| `aifrc.nnc` | `Santa` (A56 nativ) | `21.58 ms` | `14.14 ms` | `4,177,920 -> 12,533,760` | `opened=true, executed=true` |
| `valid_add_cpu_hw1.nnc` | Custom `ENNC v211` (`TargetHw=1`) | `4.48 ms` (`2.67 ms`) | `0.23 ms` | `16 -> 16` | `opened=true, executed=true` |

- **Dynamischer Szenen-Beweis (`HumanSeg`):** `Scene A (8.797 ms, 3f9058db92cf6a68)` != `Scene B (10.376 ms, b4b8477a5f793400)`, `mean_abs_diff = 0.0020`, `outputs_differ = true`.
- **Bild & NPU Studio (`studio_humanseg` in `live_report.json` & `02_bild_npu_studio.png`):** `HumanSeg [1,4,288,288]` live `7.09 ms` (Live-Demo) / `12.05 ms` (Suite) vs `6.48–6.80 ms` ARM64-CPU `1x 16-ch 3x3 Conv`-Referenz.

---

## 4. Host & Standalone `exynova-kernels`

- **ExyNova Host CTest (`MSVC Release`):** `6/6` Suites bestanden (`test_vulkan_probe`, `test_cpu_ref`, `test_compiler_ir`, `test_sdk_e2e`, `test_llm_engine`, `flappy_bird_ai_bench`).
- **OpenCL / NNAPI:** `Samsung Xclipse 540` OpenCL `3.546`; NNAPI meldet nur `nnapi-reference` (`CPU`, `type=2`).
