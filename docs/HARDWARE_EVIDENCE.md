# Hardware-Evidenz – Samsung Galaxy A56 5G (`SM-A566B`)

> **Hinweis:** Aktuelle, maßgebliche Zusammenfassung inkl. 7B und Teststand: [`ANTIGRAVITY_HANDOFF.md`](../ANTIGRAVITY_HANDOFF.md).

Alle Angaben stammen direkt aus Messungen auf dem verbundenen Samsung Galaxy A56 5G (`<REDACTED_SERIAL>`, Kernel `6.6.127-android15`) sowie den Host-Tests unter Windows 11.

---

## 1. Xclipse 540 GPU — Vulkan 1.3.304 (`Hardwareverifiziert`)

### 1.1 Vulkan Compute Kernel Tests (`test_vulkan_compute`, 15/15 PASS, 0 Fehler)

- **Device:** `Samsung Xclipse 540` (`0x144D` / `0x2300100`), API `1.3.304`, Driver `SPAL 25.3.21` (`1.4.1.1`)
- **2D Workgroup Dispatch (`M > 65535`):** `matvec_q4_0.comp`, `matvec_q8_0.comp`, `matvec_f16.comp` addressieren Zeilen via `gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x`.
- **Test #14 `MatVec Q4_0 Vocab (70000x64)`:** `max_abs_err = 9.537e-07` (`tol 1e-3`), `gpu_time = 2542.23 µs`.
- **Test #15 `MatVec Q4_0 & Q8_0 Batch (3x 256x512)`:** `max_abs_err = 0.000e+00` (`tol 1e-4`), `gpu_time = 63.98 µs`, **15/15 PASS (`0 failures`)**.
- **VRAM Weight-Cache (`1408 MiB`):** Hält alle 28 Layer + `Q8_0` `lm_head` von `Qwen2.5-1.5B` im Grafikspeicher ohne Mid-Dispatch-`memcpy`.

### 1.2 Quantisierungs-Vergleich (`512×512` MatVec in `local_artifacts/live_report.json`)

| Backend / Format | P50 Latenz | Speicher | Komprimierung | Speedup vs CPU FP32 | Max Abs Error |
|---|---|---|---|---|---|
| **CPU FP32** | `240.781 µs` | `1,048,576 B` | `1.00×` | `1.00×` | `0.000` |
| **Vulkan FP32** | `381.172 µs` | `1,048,576 B` | `1.00×` | `0.63×` | `0.000` |
| **Vulkan FP16** | `46.992 µs` | `524,288 B` | `2.00×` | `5.12×` | `0.000` |
| **Vulkan Q8_0** | `38.203 µs` | `294,912 B` | `3.56×` | `6.30×` | `0.008` |
| **Vulkan Q4_0** | **`37.656 µs`** | **`163,840 B`** | **`6.40×`** | **`6.39×`** | `0.260` |

### 1.3 Echte HuggingFace-LLMs live auf Xclipse 540 (Batched-MatVec + `1408 MiB` Cache)

- **`Qwen/Qwen2.5-1.5B-Instruct Q4_0`** (`1476.78 MiB`, `28` Layer, `qkv_bias=true`, `151.9k` Vocab):
  - **In ChatGPT-UI Android APK (`NPU+GPU` Hybrid Vision-Chat):** **`2.85 tok/s`** (`NPU 8.2 ms -> Vulkan LLM`, `01_chat_qwen_deutsch.png` live verifiziert!).
  - **In `exynova_cli` auf `SM-A566B`:** **`2.61 tok/s`** (`prefill=14667.61 ms`, `decode=24529.54 ms` / `64` Tokens).
- **`Qwen/Qwen2.5-0.5B-Instruct Q8_0`** (`789.79 MiB`, `24` Layer): **`5.71 tok/s`** CLI (`48` Tokens, `8409.61 ms`) — **2.99× schneller**.
- **`HuggingFaceTB/SmolLM2-135M-Instruct Q4_0`** (`188.29 MiB`, `30` Layer): **`6.52 tok/s`** CLI (`24` Tokens).
- **`TinyStories-15M Q4_0`** (`44.22 MiB`, `6` Layer): **`28.43 tok/s`** CLI (`64` Tokens).

---

## 2. Spiele-Benchmarks — Flappy AI (4 Modi) & Neon Swarm (`128x KI`) (`25` Frames/Modus)

| Spiel / Modus | Hardware-Pfad | Ø Gesamtzeit | AI-Rate | NPU (`ENN`) | Vulkan (`GPU`) |
|---|---|---|---|---|---|
| **Flappy · `NPU`** | Samsung ENN `2.3.30` (`/dev/vertex10` räumlich) | `6.896 ms` | `145.0 Hz` | `6.602 ms` | `0.000 ms` |
| **Flappy · `NPU+GPU`** | ENN `.nnc` → Vulkan `64`-Agent-MLP | `8.919 ms` | `112.1 Hz` | `6.335 ms` | `0.027 ms` |
| **Flappy · `GPU`** | Vulkan `Conv2D` + `64`-Agent-MLP | **`0.711 ms`** | **`1405.7 Hz`** | `0.000 ms` | `0.038 ms` |
| **Flappy · `GPU+NPU`** | Vulkan MLP → ENN `.nnc` Hazard-Check | `8.343 ms` | `119.9 Hz` | `5.969 ms` | `0.028 ms` |
| **Neon Swarm · `GPU`** | Vulkan `128`-Agent-MLP (`128×8 → 16 → 2`) | **`0.629 ms`** | **`1588.8 Hz`** | `0.000 ms` | `0.028 ms` |
| **Neon Swarm · `GPU+NPU`** | Vulkan `128`-Agent-MLP + ENN Hazard-Scan | `8.493 ms` | `117.8 Hz` | `5.955 ms` | `0.031 ms` |

---

## 3. Samsung ENN (`2.3.30`) — Sister/Rose `.nnc`-Zoo (`live_report.json`)

| Modell auf `SM-A566B` | Herkunft / Tag | Open | Exec | In -> Out Bytes | Status |
|---|---|---|---|---|---|
| `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` | A55 Sister (`ex8845`) | `13.04 ms` | `6.34 ms` | `1,327,104 -> 663,552` | `opened=true, executed=true` |
| `SRIB_SID_INT16_V018_ex8845_enn200b.nnc` | A55 Sister (`ex8845` Depth) | `76.66 ms` | `56.38 ms` | `8,306,688 -> 2,768,896` | `opened=true, executed=true` |
| `SRIBMidas_aiUPSCALER_2X_V210_FP16_rose.nnc` | `Rose` Super-Res | `53.90 ms` | `182.96 ms` | `3,145,728 -> 12,582,912` | `opened=true, executed=true` |
| `SRIBMidas_aiDEBLUR_V140_INT16_rose.nnc` | `Rose` Deblur | `47.91 ms` | `140.22 ms` | `28,311,552 -> 28,311,552` | `opened=true, executed=true` |
| `aifrc.nnc` | `Santa` (A56 nativ) | `26.36 ms` | `14.11 ms` | `4,177,920 -> 12,533,760` | `opened=true, executed=true` |
| `valid_add_cpu_hw1.nnc` | Custom `ENNC v211` (`TargetHw=1`) | `2.789 ms` | `0.387 ms` | `16 -> 16` | `opened=true, executed=true` (`ENN_RET_SUCCESS`) |

- **Dynamischer Szenen-Beweis (`HumanSeg`):** `Scene A (6.648 ms, 3f9058db92cf6a68)` != `Scene B (6.561 ms, b4b8477a5f793400)`, `mean_abs_diff = 0.0020`, `outputs_differ = true`.
- **Bild & NPU Studio (`studio_humanseg` in `live_report.json` & `02_bild_npu_studio.png`):** `HumanSeg [1,4,288,288]` live `6.46–7.44 ms` NPU vs `6.48–7.60 ms` ARM64-CPU `1x 16-ch 3x3 Conv`-Referenz.

---

## 4. Host & Standalone `exynova-kernels`

- **ExyNova Host CTest (`MSVC Release`):** `7/7` Suites bestanden.
- **Desktop Workstation (`windows/exynova_desktop.py --self-test`):** `PASS` (`stories15m_q4_0.exyllm` `63.98 tok/s` Host CPU, `qwen25_05b_q8_0.exyllm` `2.07 tok/s` CLI).
- **OpenCL / NNAPI:** `Samsung Xclipse 540` OpenCL `3.546`; NNAPI meldet nur `nnapi-reference` (`CPU`, `type=2`).
