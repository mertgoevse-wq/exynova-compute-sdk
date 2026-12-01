# ExyNova — Reproduzierbare Benchmarks & Ablationen (SSOT)

Alle Messungen stammen aus direkt ausgeführten Host- und `SM-A566B`-Läufen mit identischen Eingaben (`tools/phase0_hardware_audit.py` -> `.exynova/benchmarks/phase0_hardware_audit.json`, alle Geräteseriennummern maskiert).

## 1. Phase-0 Hardware-Wahrheits-Ablation (`2026-12-01`)

### A. Samsung Galaxy A56 (`SM-A566B`, Android 17 / SDK 37, Kernel `6.6.127`)
- **Systemzustand vor/nach Lauf:** RAM total `7416.8 MiB` (`1889.6 MiB` verfügbar); Akku `65 %`, **Temperatur `31.6 °C` -> `31.6 °C` (`Δ = 0.0 °C`)**, Spannung `4050 mV -> 4043 mV`.
- **Prompt (identisch):** `"<|im_start|>user\nExplain in two short sentences what a GPU does.<|im_end|>\n<|im_start|>assistant\n"` (`19` Prompt-Tokens, Greedy `temperature=0.0`, `operator_placement`: `cpu_all_ops` vs `hybrid_vulkan_matvec_cpu_1d_attn`).

| Modell | Quant | Modus | Start | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak RSS (MiB) | Speedup vs CPU (Warm) | Exakte Ausgabegleichheit |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | CPU (`cpu_all_ops`) | Kalt | 460.54 | 2612.96 | 7.28 | 7.56 | 261.16 | — | — |
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | CPU (`cpu_all_ops`) | Warm | 257.17 | 2609.04 | 7.29 | **7.56** | 261.09 | 1.000× | — |
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | Vulkan Hybrid | Kalt | 240.88 | 3193.11 | 5.95 | 7.01 | 297.95 | — | Ja |
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | Vulkan Hybrid | Warm | 243.71 | 2924.88 | 6.51 | **7.21** | 297.77 | **0.954×** *(Overhead > Gewinn bei 135M)* | **Ja (`exact match`)** |
| `Qwen2.5-0.5B` (`619.2 MiB`) | `Q4_0` | CPU (`cpu_all_ops`) | Warm | 1004.54 | 9159.64 | 2.07 | **2.19** | 687.69 | 1.000× | — |
| `Qwen2.5-0.5B` (`619.2 MiB`) | `Q4_0` | Vulkan Hybrid | Warm | 1021.01 | **3705.99** | **5.13** | **5.18** | 724.96 | **2.365×** *(TTFT `2.47×` schneller)* | **Ja (`exact match`)** |

> **Wichtige Hardware-Erkenntnis:** Bei kleinen Modellen (`SmolLM2-135M`, 30 dünne Layer) überwiegt aktuell der synchrone Vulkan-`vkQueueSubmit`/`vkWaitForFences`-Overhead knapp gegen ARMv9-NEON-CPU (`0.954×`). Sobald die Matrixdimensionen wachsen (`Qwen2.5-0.5B`, `vocab=151.936`), beschleunigt die Xclipse-540-GPU bereits im Hybrid-Pfad um **`2.365×`** (Decode) bzw. **`2.47×`** (TTFT).

### B. Xclipse 540 Kernel-Stichprobe (`/data/local/tmp/test_vulkan_compute`, `2026-12-01`)
- `MatVec Q4_0 (256x512)`: **`26.68 µs`** (`max_abs_err=1.526e-05`)
- `MatVec Q8_0 (256x512)`: **`35.90 µs`** (`max_abs_err=1.526e-05`)
- `MatVec FP16 (256x512)`: **`57.38 µs`** (`max_abs_err=1.526e-05`)
- `MatVec Q4_0 & Q8_0 Batch (3x 256x512)`: **`69.41 µs`** (`max_abs_err=0.000e+00`)
- `MatVec Q4_0 Vocab (70000x64)`: **`2514.69 µs`** (`max_abs_err=9.537e-07`)

### C. Host-Baseline (`Dell Latitude 5530`, CPU-only)
- `TinyStories-15M Q4_0` (`44.22 MiB`, Prompt `"Once upon a time"`, `24` Tokens):
  - **Kalt:** Load `87.38 ms`, TTFT `50.00 ms`, Decode **`81.55 tok/s`**, Peak RSS `55.85 MiB`.
  - **Warm:** Load `44.27 ms`, TTFT `51.37 ms`, Decode **`87.16 tok/s`**, Peak RSS `55.85 MiB`.

## 2. Historische APK- & NPU-Werte aus Bestandslogs (`local_artifacts/live_report.json`)

- **Android Lab APK v6 (`ExyNovaHardwareLab-debug.apk`):** `Qwen2.5-1.5B-Instruct Q4_0` in-app GPU-Hybrid Chat: `2.85 tok/s`.
- **Samsung ENN `2.3.30` physische NPU (`/dev/vertex10`, App-UID):**
  - `SRIB_HumanSegVideoLite.nnc`: `6.34 ms` (`Scene A != Scene B` Hash `3f9058db92cf6a68` vs `b4b8477a5f793400`)
  - `aifrc.nnc`: `14.11 ms`
  - `SRIB_SID_V018.nnc`: `56.38 ms`
  - `SRIBMidas_aiDEBLUR_V140.nnc`: `140.22 ms`
  - `SRIBMidas_aiUPSCALER_2X.nnc`: `182.96 ms`
- **Hinweis zur Chart-Integrität:** `tools/generate_benchmark_charts.py` enthält in `build_llm_chart` noch hartcodierte Fallback-Werte für den Fall fehlender JSON-Keys — wird in Phase 5 (`TASK-005`) entfernt.
