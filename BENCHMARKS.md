# ExyNova — Reproduzierbare Benchmarks & Ablationen (SSOT)

Alle Messungen stammen aus direkt ausgeführten Host- und `SM-A566B`-Läufen mit identischen Eingaben (`tools/phase0_hardware_audit.py` -> `.exynova/benchmarks/phase0_hardware_audit.json`, alle Geräteseriennummern maskiert). Hartcodierte Fallback-Werte in `tools/generate_benchmark_charts.py` wurden entfernt.

## 1. Xclipse 540 Vulkan Wave64 Kernel-Upgrade (`matvec_q4_0_tiled4`, `2026-12-01`)

Gemessen live auf **Samsung Galaxy A56 5G (`SM-A566B`, Exynos 1580, Vulkan 1.3.304 SPAL 25.3.21)** mit `/data/local/tmp/test_vulkan_compute` (**`Summary: 0 failure(s)`**, `Subgroup arithmetic supported: true`):

| Kernel & Form | Baseline Scalar P50 | Wave64 Tiled4 P50 | Speedup | Max Abs Error (vs Ref) | Einsatzschwelle |
|---|---:|---:|---:|---:|---|
| `MatVec Q4_0 (256×512)` | `26.02 µs` | **`19.22 µs`** | **`1.35×`** | `1.526e-05` | Isolierter Kernel-Test |
| `MatVec Q4_0 (4096×1536)` *(Qwen-FFN-Größe)* | `856.91 µs` | **`306.64 µs`** | **`2.79×`** | `3.052e-05` | Auto-Dispatch (`M >= 1536`) |
| `MatVec Q4_0 Vocab (70000×64)` | `2514.69 µs` *(Vorher)* | **`1552.19 µs`** | **`1.62×`** | `9.537e-07` | Auto-Dispatch (`M >= 1536`) |
| `MatVec Q4_0 & Q8_0 Batch (3× 256×512)` | — | **`62.03 µs`** | — | `0.000e+00` | Gebündelte Submit-Ausführung |

## 2. Identische CPU-vs-Vulkan-Ablation auf `SM-A566B` (`M >= 1536` Dispatch, `2026-12-01`)

- **Bedingungen:** identischer ChatML-Prompt (`19` Prompt-Tokens), `temperature=0.0`, Akku-Temperatur-Delta nach Testserie **`+0.2 °C`**.

| Modell | Quant | Modus | Start | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Speedup vs CPU (Warm) | Exakte Ausgabegleichheit |
|---|---|---|---|---:|---:|---:|---:|---|
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | CPU (`cpu_all_ops`) | Warm | 2721.54 | 6.99 | **7.25** | 1.000× | — |
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | Vulkan Hybrid | Warm | 3159.63 | 6.02 | 6.84 | **0.943×** *(Submit-Overhead dominiert bei 135M)* | **Ja (`exact match`)** |
| `Qwen2.5-0.5B` (`619.2 MiB`) | `Q4_0` | CPU (`cpu_all_ops`) | Warm | 9559.89 | 1.99 | **2.12** | 1.000× | — |
| `Qwen2.5-0.5B` (`619.2 MiB`) | `Q4_0` | Vulkan Hybrid | Warm | **3929.92** | **4.84** | **4.54** | **2.142×** *(TTFT `2.43×` schneller)* | **Ja (`exact match`)** |

> **Mess-Erkenntnis:** Durch Anheben der `matvec_q4_0_tiled4`-Schwelle von `M >= 4` auf `M >= 1536` vermeiden kleinere Aufmerksamkeitsschichten (`M < 1536`) Wave64-Unterauslastung, während große FFN-/Vokabular-Layer (`>= 1536`) bis zu **`2,79×`** Kernel-Beschleunigung nutzen.

## 3. Host- & Bestands-Referenzen

- **Host CPU (`Dell Latitude 5530`, `TinyStories-15M Q4_0`):** Load `44.27 ms`, TTFT `51.37 ms`, Decode **`87.16 tok/s`** (warm), Peak RSS `55.85 MiB`.
- **Android Lab APK v6 (`ExyNovaHardwareLab-debug.apk`):** `Qwen2.5-1.5B Q4_0` Hybrid-Chat `2.85 tok/s`; 5/5 Samsung `.nnc` auf `/dev/vertex10` (`SRIB_HumanSeg` `6.34 ms`, `aifrc` `14.11 ms`, `SRIB_SID` `56.38 ms`, `Deblur` `140.22 ms`, `Upscaler 2X` `182.96 ms`).
