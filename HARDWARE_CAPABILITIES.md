# ExyNova — Hardware Capability Matrix & Wahrheitsbericht (SSOT)

Dieses Dokument setzt **Abschnitt 4.1 (Hardwarewahrheit)** verbindlich um: Jeder Zustand wird strikt getrennt in `VERIFIED`, `PARTIALLY VERIFIED`, `EXPERIMENTAL`, `UNSUPPORTED`, `BLOCKED` oder `NOT TESTED`. Keine Behauptung geht über direkte Mess- und Code-Belege hinaus.

## 1. Übersicht der Hardware-Fähigkeiten

| Gerät / Subsystem | Zustand | Exakte Ausführungsrealität | Beleg |
|---|---|---|---|
| **Dell Latitude 5530 (Windows 11 Pro, i5-1245U, 16 GB RAM)** | `VERIFIED` | Nativ unterstützt (MSVC 2022, Python 3.14.7, Node 24.22.1, FFmpeg 9.0.2, SQLite 3.50.6). Host-CPU-LLM (`stories15m_q4_0`: `87.16 tok/s` warm) | `ctest 6/6 PASS`, `phase0_hardware_audit.json` |
| **Galaxy A56 (`SM-A566B`, Android 17 / SDK 37, Kernel 6.6.127) — CPU ARMv9** | `VERIFIED` | Alle `LlmEngine v3`-Operatoren laufen deterministisch auf CPU (`cpu_all_ops`), nützlich als Referenz & schneller bei Mini-Modellen (`SmolLM2-135M`: `7.56 tok/s`) | `phase0_hardware_audit.json` |
| **Galaxy A56 — Samsung Xclipse 540 GPU (Vulkan SPAL 25.3.21)** | `VERIFIED` (Kernels) / `PARTIALLY VERIFIED` (LLM Hybrid) | 12 SPIR-V-Compute-Kernels (`subgroup=64`, `32 KB` LDS, 2D-Dispatch `vocab > 65535`, `1408 MiB` Gewichtscache, `12` `slot_buffers`). **Wichtig:** Im aktuellen `LlmEngine v3` laufen **nur `MatVec`-Projektionen** (`Q4_0`/`Q8_0`/`FP16`) auf der Vulkan-GPU (`hybrid_vulkan_matvec_cpu_1d_attn`), während Token-Embedding, `RMSNorm`, `RoPE`, `Softmax`, Attention `Q·K^T`/`probs·V` und `SwiGLU` noch auf CPU-Schleifen laufen! | `runtime/src/llm_engine.cpp#L991-L1372`, `backends/vulkan/src/vulkan_backend.cpp#L240-L879` |
| **Samsung ENN `2.3.30` — Eigene ENNC-v211-Container (`TargetHw=1`)** | `PARTIALLY VERIFIED` (CPU-Treiber in ENN!) | `valid_add_cpu_hw1.nnc` kehrt mit `ENN_RET_SUCCESS` zurück (`2.789 ms` open, `0.387 ms` exec), nutzt aber **`TargetHw=1` (`libenn_user_driver_cpu.so`, ENN-CPU)** — **keine** physische NPU! Zudem `EnnInitialize` in ADB-Shell-UID (`shell`) durch SELinux blockiert (`ENN_RET_FAILED(1)`); läuft nur im App-Kontext (`com.exynova.lab` über AIDL). | `local_artifacts/live_report.json#L212-L260`, `probe --json` |
| **Samsung ENN `2.3.30` — Physische NPU (`/dev/vertex10`, `TargetHw=4`, Op `1013`)** | `VERIFIED` (für 5 Samsung-Modelle) / **`BLOCKED` (`BLK-05`) für eigene LLMs** | 5 vorcompilierte Samsung-`NCP v26`-Bildmodelle (`SRIB_HumanSeg`, `SRIB_SID_V018`, `SRIBMidas_aiUPSCALER_2X`, `SRIBMidas_aiDEBLUR_V140`, `aifrc.nnc`) laufen verifiziert dynamisch (`Scene A != Scene B` FNV-1a-Hash) auf `/dev/vertex10`. Beliebige eigene LLMs/Graphen bleiben durch Samsungs geschlossenen Offline-Compiler (`nncontainer-gen` für `NCP v26` CMDQ-Maschinencode) **blockiert (`BLK-05`)**. | `local_artifacts/live_report.json#L67-L135`, `compiler/src/nnc_converter.cpp#L52-L162` |
| **Android NNAPI (`NPU_NNAPI`)** | `UNSUPPORTED` | Seit Android 15 (API 35) veraltet (`deprecated`); Gerät läuft auf Android 17 (SDK 37). | `exynova_cli probe --json` |
| **Qwen3.5-4B (`Qwen/Qwen3.5-4B`) im nativen `LlmEngine v3`** | `UNSUPPORTED` (aktuell) | Verwendet 3:1-Hybrid aus **24× Gated DeltaNet** (Causal Conv1d `k=4`, L2Norm, Delta-Rule-State `[32,128,128]`, Gated RMSNorm) + **8× Full Attention** (`head_dim=256 != 2560/16`, `attn_output_gate`, Partial M-RoPE `0.25` `[11,11,10]`, `vocab=248.320`) + **24-Layer ViT**. Über **`llama.cpp` (GGUF + `mmproj`)** Upstream unterstützt -> Zielpfad Phase 4! | Web-Verifikation (`huggingface.co/Qwen/Qwen3.5-4B`, `ggml-org/llama.cpp`) |
| **OnePlus 6T (SD845/Adreno 630) & Raspberry Pi 400** | `NOT TESTED` | Noch keine Phase-0-Gerätemessungen in diesem Workspace; geplant ab Phase 10. | — |

## 2. Exakte Operator-Platzierung in `LlmEngine v3` (`GPU` vs `CPU`)

Quelle: [`runtime/src/llm_engine.cpp`](runtime/src/llm_engine.cpp#L991-L1372) und [`backends/vulkan/src/vulkan_backend.cpp`](backends/vulkan/src/vulkan_backend.cpp).

- **Auf Vulkan GPU (synchron pro Submit via `vkQueueSubmit` + `vkWaitForFences`):**
  - `run_matvec_batch` (`count=3`): `wq`, `wk`, `wv` (`Q4_0`, `Q8_0`)
  - `run_matvec_batch` (`count=2`): `w1`, `w3` (`Q4_0`, `Q8_0`)
  - `run_matvec`: `wo`, `w2`, `lm_head` (`Q4_0`, `Q8_0`, `FP16`; `F32` uncached über `matmul`)
  - Gewichtscache: `kMaxCacheBytes = 1408 MiB` (`HOST_VISIBLE`), ohne LRU-Eviction; Überlauf streamt über 12 `slot_buffers`.
- **Auf CPU (trotz vorhandener Vulkan-Shader für `RMSNorm`, `RoPE`, `Softmax`, `SiLU`, `Add`, `Mul`):**
  - `Token Embedding`, `RMSNorm`, `QKV-Bias`, `RoPE`, KV-Cache-Copy, Attention `Q·K^T`, `Softmax`, `probs·V`, Residual-Adds, `SwiGLU`, `Repetition Penalty` + `Sampling`.
  - **Prefill:** läuft sequenziell **Token für Token** (`forward_token`), noch **nicht** als gebatchtes `MatMul`.
  - **Compiler IR (`runtime_executors.cpp`):** `VulkanSdkExecutor` unterstützt nur FP32 `Add`, `Mul`, `Relu`, `SiLU`, `Softmax (2D)`, `MatMul (2D)`; `RMSNorm` & `Conv2D` fallen im IR aktuell auf CPU zurück.
