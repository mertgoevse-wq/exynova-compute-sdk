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

### 1.3 Quantisierungs-Vergleich mit persistentem Weight-Cache (`512×512` MatVec in App v3)

| Backend / Format | P50 Latenz | Speicher | Komprimierung | Speedup vs CPU FP32 | Max Abs Error |
|---|---|---|---|---|---|
| **CPU FP32** | `323.047 µs` | `1,048,576 B` | `1.00×` | `1.00×` | `0.000` |
| **Vulkan FP32** | `463.047 µs` | `1,048,576 B` | `1.00×` | `0.70×` | `0.000` |
| **Vulkan FP16** | `82.500 µs` | `524,288 B` | `2.00×` | `3.92×` | `0.000` |
| **Vulkan Q8_0** | `51.367 µs` | `294,912 B` | `3.56×` | `6.29×` | `0.008` |
| **Vulkan Q4_0** | **`46.367 µs`** | **`163,840 B`** | **`6.40×`** | **`6.97×`** | `0.260` |

### 1.4 Echtes HuggingFace-LLM (`TinyStories-15M Q4_0`) + NPU-Vorlauf (`ExyNovaHardwareLab` v3)

- **Modell:** `karpathy/tinyllamas/stories15M.bin` konvertiert zu `stories15m_q4_0.exyllm` (`44.22 MiB`) + `32.000`-BPE-Vokabular (`.tok`).
- **Gemessen:** `dim=288`, `layers=6`, `vocab=32000`, `Q4_0`, `used_vulkan_gpu=true`, `used_bpe_vocab=true`, `npu_context_ok=true` (`7.19 ms`), Prefill `558.04 ms`, Decode `4495.16 ms` (`7.12 tokens/s`).
- **Output auf `"Once upon a time"`:** `", there was a little girl named Lily. She loved to play outside and explore the world around her. One day, she saw a big, scary"`

---

## 2. Flappy Bird KI — 4 Hardware-Modi (50-Frame-Bench auf `SM-A566B`)

| Modus | Ø Gesamtzeit | P50 | Max KI-Hz | NPU (`ENN`) | GPU (`Vulkan`) | Röhren passiert |
|---|---|---|---|---|---|---|
| `NPU` | `6.403 ms` | `6.231 ms` | `156.18 Hz` | `6.252 ms` | `0.000 ms` | `1` (`0` Crashes) |
| `NPU+GPU` | `9.938 ms` | `9.887 ms` | `100.63 Hz` | `6.039 ms` | `0.029 ms` | `1` (`0` Crashes) |
| `GPU` | `6.067 ms` | `6.438 ms` | `164.84 Hz` | `0.000 ms` | `0.048 ms` | `1` (`0` Crashes) |
| `GPU+NPU` | `9.891 ms` | `9.743 ms` | `101.11 Hz` | `6.277 ms` | `0.029 ms` | `1` (`0` Crashes) |

---

## 3. Samsung ENN (`2.3.30`) & Custom `TargetHw` Experiment (`Hardwareverifiziert` / `Analysiert`)

- **`SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc`:** `EnnInitialize()=0`, Open `8.833 ms`, Execute `7.209 ms` (`ENN_RET_SUCCESS`, `out_nonzero=true`, `FNV1a=0xf8602fe576a395bb`).
- **Synthetisierte/konvertierte `ENNC` v211 mit `Operator.TargetHw` Slot `9`:** `add_gpu_hw2.nnc` (`TargetHw=2`), `mlp_gpu_hw2.nnc` (`TargetHw=2`), `mlp_npu_hw1.nnc` (`TargetHw=1`) und `mlcata.tflite->converted_add.nnc` liefern allesamt `ENN_RET_FAILED (1)` aus `EnnOpenModel()`. Der Samsung-Vendor-Loader akzeptiert nur vollständig mit Samsung `nncontainer-gen` / `NCP v26` signierte & gelowerte `.nnc`-Container.

---

## 4. Host & Standalone `exynova-kernels`

- **ExyNova Host CTest (`MSVC Release`):** `6/6` Suites bestanden (`test_vulkan_probe`, `test_cpu_ref`, `test_compiler_ir`, `test_sdk_e2e`, `test_llm_engine`, `flappy_bird_ai_bench`).
- **OpenCL Probe:** `Samsung Mobile GPU Platform` · `Samsung Xclipse 540` · Driver `3.546, 1cda690147`.
- **NNAPI (Android 17):** Nur `nnapi-reference` (`CPU`, `type=2`).
