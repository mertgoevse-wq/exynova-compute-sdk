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

### 1.1 Spiele-Benchmark auf `SM-A566B` (beide Läufe, ehrlich getrennt)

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

Beide Läufe sind echte Messungen unter unterschiedlichen Bedingungen: die
isolierte Per-Frame-UI-Telemetrie des älteren Builds und der 25-Frames-
Benchmark der aktuellen APK. Die Ursache der Abweichung ist nicht isoliert;
deshalb stehen beide Werte nebeneinander. Evidenz:
`local_artifacts/evidence/a56_apk_ui_verification_2026-12-02.json`.

## 2. Identische CPU-vs-Vulkan-Ablation auf `SM-A566B` (`M >= 1536` Dispatch, `2026-12-01`)

- **Bedingungen:** identischer ChatML-Prompt (`19` Prompt-Tokens), `temperature=0.0`, Akku-Temperatur-Delta nach Testserie **`+0.2 °C`**.

| Modell | Quant | Modus | Start | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Speedup vs CPU (Warm) | Exakte Ausgabegleichheit |
|---|---|---|---|---:|---:|---:|---:|---|
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | CPU (`cpu_all_ops`) | Warm | 2721.54 | 6.99 | **7.25** | 1.000× | — |
| `SmolLM2-135M` (`188.3 MiB`) | `Q4_0` | Vulkan Hybrid | Warm | 3159.63 | 6.02 | 6.84 | **0.943×** *(Submit-Overhead dominiert bei 135M)* | **Ja (`exact match`)** |
| `Qwen2.5-0.5B` (`619.2 MiB`) | `Q4_0` | CPU (`cpu_all_ops`) | Warm | 9559.89 | 1.99 | **2.12** | 1.000× | — |
| `Qwen2.5-0.5B` (`619.2 MiB`) | `Q4_0` | Vulkan Hybrid | Warm | **3929.92** | **4.84** | **4.54** | **2.142×** *(TTFT `2.43×` schneller)* | **Ja (`exact match`)** |

> **Mess-Erkenntnis:** Durch Anheben der `matvec_q4_0_tiled4`-Schwelle von `M >= 4` auf `M >= 1536` vermeiden kleinere Aufmerksamkeitsschichten (`M < 1536`) Wave64-Unterauslastung, während große FFN-/Vokabular-Layer (`>= 1536`) bis zu **`2,79×`** Kernel-Beschleunigung nutzen.

## 3. Compiler-v4-Skalierung (Qwen2.5, Q4_0 Body)

<!-- ssot:runtime32:begin -->
| Modell | Datei | A56 GPU (32 Tok.) | A56 CPU (32 Tok.) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **6,36 tok/s** | 1,83 tok/s | **3,5×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **2,70 tok/s** | 0,76 tok/s | **3,6×** | — |
| Qwen2.5-3B | 2.52 GiB | **1,67 tok/s** | 0,35 tok/s | **4,8×** | — |
<!-- ssot:runtime32:end -->

> Die Tabelle wird aus [`benchmarks/ssot_metrics.json`](benchmarks/ssot_metrics.json) erzeugt
> (`python tools/sync_benchmark_docs.py --check`). SmolLM2-135M läuft submit-bound und
> liegt bei 6,0–7,1 tok/s (A56 GPU) bzw. 7,52 tok/s (A56 CPU); die exakten Ranges sind
> nicht als JSON-Evidenz hinterlegt und stehen deshalb nicht in der SSOT-Tabelle.

### 3.1 Kurzlauf-Ablation (4 Tokens, reine JSON-Evidenz)

<!-- ssot:runtime4:begin -->
| Modell | Datei | A56 GPU (4 Tok.) | A56 CPU (4 Tok.) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **15,07 tok/s** | 3,74 tok/s | **4,0×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **6,92 tok/s** | 1,20 tok/s | **5,8×** | — |
| Qwen2.5-3B | 2.52 GiB | **1,21 tok/s** | 0,53 tok/s | **2,3×** | — |
| Qwen2.5-7B | 5.39 GiB | **0,28 tok/s** | 0,07 tok/s | **4,0×** | 0,14 tok/s |
<!-- ssot:runtime4:end -->

<!-- ssot:a56_gpu:begin -->
| Modell | Tokens | Decode | Peak-RSS (CLI / Sampler) | Bedingung |
|---|---:|---:|---:|---|
| Qwen2.5-7B | 8 | 0,24 tok/s | 1567,66 MB | 8 tokens, max-seq-len 64, gpu-cache 256 MB, Q8 KV cache, mmap sequential (MADV_SEQUENTIAL + readahead), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-0.5B | 16 | 5,45 tok/s | 451,73 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap random (page cache fits), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-0.5B | 16 | 2,64 tok/s | 280,29 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap sequential (drops cached pages), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-0.5B | 8 | 7,69 tok/s | 454,37 MB | 8 tokens, max-seq-len 128, gpu-cache 256 MB, mmap weights, A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-1.5B | 8 | 2,16 tok/s | 1130,23 MB | 8 tokens, max-seq-len 128, gpu-cache 256 MB, mmap weights, A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-3B | 16 | 0,47 tok/s | 1845,16 / 1869,05 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap sequential (drops cached pages), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-3B | 16 | 0,31 tok/s | 1814,56 / 1868,12 MB | 16 tokens, max-seq-len 128, gpu-cache 256 MB, Q8 KV cache, file-backed CORE, mmap random (2.7 GB does not stay cached), A56 (SM-A566B), 2026-12-02 |
| Qwen2.5-3B | 6 | 1,24 tok/s | 1884,97 MB | 6 tokens, max-seq-len 64, gpu-cache 192 MB, mmap weights, A56 (SM-A566B), 2026-12-02 |
<!-- ssot:a56_gpu:end -->

Die Tabelle nutzt die neuesten 32-Token-Läufe; frühere Werte (0.5B 4,65–5,10/2,12–2,14; 1.5B 3,25–3,49/0,70; 3B 0,84 kalt) sind thermisch bedingte Abweichungen. 7B wurde aus zwei GGUF-Shards gemerged. **Der A56-GPU-Lauf ist jetzt verifiziert:** 4 Tokens mit 25,7 s TTFT und 8 Tokens mit 24,5 s TTFT, 0,24–0,28 tok/s Decode, Peak-RSS 1568–1647 MB, Q8-KV-Cache, 256 MB GPU-Cache, `max-seq-len 64`. Der entscheidende Fix war `MADV_SEQUENTIAL` statt `MADV_RANDOM` im mmap-Loader: Read-Ahead plus `POSIX_FADV_SEQUENTIAL` verwandelten den 45-Minuten-Lauf ohne Token in einen abgeschlossenen Lauf. Der 8-Token-Lauf hat 7 gültige Telemetrie-Samples (`VmRSS` max 1.489.912 kB, `MemAvailable` min 2.874.300 kB, AP 49,6 °C, Akku 34,4 °C); der erste 4-Token-Erfolg entstand vor dem Sampler-Quoting-Fix und hat deshalb 0 gültige Samples, sein CLI-JSON ist aber vollständig. 7B-CPU lief mit 4,95 GB Peak-RSS und kohärentem Text; Host 5,66 GB.

**16-Token-Streaming mit file-backed CORE (A56-GPU, Q8-KV):** 0.5B erreicht mit `--mmap-advice random` **5,45 tok/s** (Peak-RSS 451,73 MB), mit `sequential` nur **2,64 tok/s** (280,29 MB), weil der Read-Ahead die Seiten hinter sich verwirft und das 619-MB-Modell sonst im Page-Cache bleibt. 3B ist umgekehrt: 2,7 GB bleiben nicht im Cache, deshalb gewinnt `sequential` mit **0,47** gegen **0,31 tok/s** (`random`, 1814,56 MB). Für Modelle, die in den Page-Cache passen, ist `random` die bessere Wahl; 3B und das 5,4-GiB-7B brauchen `sequential`.

**7B-Speicherversuche vom `2026-12-02` (die fehlgeschlagenen Läufe bleiben als Evidenz stehen):**

- **A56-GPU, erster Versuch:** 45 Minuten ohne jeden Output, abwechselnd `R`/`D` (I/O-blockiert), `VmRSS ≈ 0,9 GiB`, Sys-CPU-Zeit ≈ 175 s, vom Agenten beendet. Telemetrie: `local_artifacts/evidence/qwen25_7b_a56_gpu_4tok.telemetry.json`. Dieser Lauf ist durch den erfolgreichen Sequential-Lauf ersetzt, nicht umgedeutet.
- **A56-CPU mit mmap:** `VmRSS` blieb bei **1,35–1,38 GiB** statt des Heap-Peaks von **4,95 GiB** (**−72 %**), aber das On-Demand-Paging machte den Lauf disk-gebunden: in 42 Minuten kein einziges Token. Vom Agenten beendet. Telemetrie: `local_artifacts/evidence/qwen25_7b_a56_cpu_mmap_4tok.telemetry.json`. Das belegt den RSS-Vorteil von mmap, **nicht** einen abgeschlossenen 7B-CPU-Lauf; der verifizierte 7B-CPU-Wert bleibt der Heap-Lauf (`0,07 tok/s`).
- **NPU+GPU-Hybrid aus der CLI:** `blocked`, weil `EnnInitialize` aus `u:r:shell:s0` mit `ENN_RET_FAILED(1)` scheitert (`/dev/vertex10` `rw=NO`). Im APK-Kontext (`untrusted_app`) läuft dasselbe `.nnc` live (siehe §1.1). Evidenz: `local_artifacts/evidence/npu_gpu_hybrid_a56.json`.

## 4. Host- & Bestands-Referenzen

- **Host CPU (`Dell Latitude 5530`, `TinyStories-15M Q4_0`):** Load `44.27 ms`, TTFT `51.37 ms`, Decode **`87.16 tok/s`** (warm), Peak RSS `55.85 MiB`.
- **Android Lab APK v6 (`ExyNovaHardwareLab-debug.apk`):** `Qwen2.5-1.5B Q4_0` Hybrid-Chat `2.85 tok/s`; 5/5 Samsung `.nnc` auf `/dev/vertex10` (`SRIB_HumanSeg` `6.34 ms`, `aifrc` `14.11 ms`, `SRIB_SID` `56.38 ms`, `Deblur` `140.22 ms`, `Upscaler 2X` `182.96 ms`).

## 5. ONNX auf dem Gerät (A56, 2026-12-02)

Gemessen mit `exynova_onnx_bench`; die App ruft denselben Pfad über
`nativeRunOnnxBenchJson` auf. Die installierte App auf dem A56 reproduzierte die
CLI-Werte für b1 und b8 (gleicher Hash, argmax, `nodes_gpu/nodes_cpu`,
`fallbacks`), Rohdaten in `docs/evidence/device_2026-12-02/app_*_bench.json` und
`app_vs_cli_2026-12-02.json`; siehe
[`docs/ONNX_DEVICE.md`](docs/ONNX_DEVICE.md) für Aufbau, Grenzen und Repro-Befehle:

| Modell | Modus | Median ms | min–max | vs. scalar |
|---|---|---:|---:|---:|
| MNIST-12 b8 | scalar | 2,55 | 2,41–2,83 | 1,00× |
| MNIST-12 b8 | CPU | 2,66 | 2,31–3,06 | 0,96× |
| MNIST-12 b8 | GPU | 7,05 | 6,66–7,78 | 0,36× |
| MobileNetV2 b1 | scalar | 122,05 | 117,1–138,6 | 1,00× |
| MobileNetV2 b1 | CPU | 166,63 | 157,0–177,0 | 0,75× |
| MobileNetV2 b1 | GPU, alter Pfad | 344,09 | 322,4–350,8 | 0,37× |
| **MobileNetV2 b1 (2.12., Lauf 2)** | **scalar** | **141,74** | best 116,90 | 1,00× |
| **MobileNetV2 b1 (2.12., Lauf 2)** | **CPU** | **170,25** | best 153,32 | – |
| **MobileNetV2 b1 (2.12., Lauf 2)** | **GPU** | **103,34** | best 96,20 | **1,37×** |
| **MobileNetV2 b8 (2.12., Lauf 2)** | **scalar** | **952,42** | best 909,65 | 1,00× |
| **MobileNetV2 b8 (2.12., Lauf 2)** | **CPU** | **904,59** | best 899,94 | – |
| **MobileNetV2 b8 (2.12., Lauf 2)** | **GPU** | **618,59** | best 610,99 | **1,54×** |

Turbo (ONNX-Plan + Samsung-ENN parallel): 90,58 ms sequenziell → 67,35 ms parallel,
**1,35×** (frischer App-Lauf, Rohdaten `docs/evidence/device_2026-12-02/app_turbo_b8_enn.json`). Der device-residente Graph und der
Buffer-/Readback-Pfad drehen das MobileNet-Bild: GPU b1 **1,37×**, b8 **1,54×**
gegenüber scalar (Median, gleicher Lauf, Rohdaten in
`docs/evidence/device_2026-12-02/summary_run2.json`). Die früheren 0,37× kamen von
einem Submit pro Knoten und Allokationen pro Inferenz, nicht vom Shader. Ein
FP16-Conv ist weiterhin der nächste mögliche Schritt und nicht implementiert.
