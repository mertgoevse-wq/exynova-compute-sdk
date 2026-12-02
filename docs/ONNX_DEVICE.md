# ONNX auf dem Gerät (.exyndev)

Stand: 2026-12-02, Galaxy A56 (SM-A566B, Exynos 1580 / S5E8855).

Dieses Dokument beschreibt den einzigen ONNX-Ausführungspfad, der echte Messwerte
auf dem Telefon erzeugt — nicht den Host-Interpreter.

## 1. Kette

```
ONNX (opset 13+)
  └─ tools/exynova_onnx.py device --plan out.exyndev
       ├─ compiler/exynova_compile/device_plan.py
       │    BatchNorm → Conv fusion, Constant-Folding, Batch-Override
       ├─ compiler/exynova_compile/onnx_ops.py   (eine Op-/Attribut-Registry)
       └─ .exyndev  (EXYNDEV1, Gewichte eingebettet, keine externen Daten)
            └─ runtime/src/onnx_runtime.cpp       (CPU NEON/Threads, Vulkan, Batch-Split)
                 └─ JNI: ExyNovaNative.nativeRunOnnxBenchJson / nativeRunOnnxTurboJson
                      └─ App: „Labor“ → ONNX-Karte (oder Intent, siehe §6)
```

Die Registry `onnx_ops.py` ist die einzige Wahrheit für Op-IDs, Attribut-IDs and
Geräte-Ops; `HOST_EXECUTOR_OPS` im Bridge und `NUMPY_EXECUTOR_OPS` werden daraus
abgeleitet, damit Python-Referenz und C++-Executor nicht auseinanderlaufen.

## 2. Was auf dem A56 läuft

Verifizierte Modelle (identische Ausgabe-Hashes zwischen scalar, CPU und GPU):

| Modell | Batch | Knoten | Gewichte | Op-Set |
|---|---:|---:|---:|---|
| MNIST-12 | 8 | 11 (nach Constant-Folding) | 24 KB | Conv, Relu, MaxPool, Reshape, MatMul, Add, Softmax |
| MobileNetV2-7 | 1 | 102 (nach BN-Folding) | 13,95 MB | Conv (inkl. Depthwise), Relu, Add, GAP, Reshape, Softmax |

Der Executor unterstützt Conv (Gruppen, Pads, Dilatation, Strides), MatMul/Gemm,
MaxPool/AveragePool (inkl. `ceil_mode`), elementweise Ops mit Broadcast, Softmax
(opset-13-Semantik, Achse), BatchNorm, GlobalAveragePool, Transpose und Concat.
Ausgaben werden als FNV-1a-Hash plus Argmax zurückgegeben.

## 3. Gemessene Werte (A56, 2026-12-02, Median aus 5 Läufen)

Befehl: `exynova_onnx_bench <plan> --iters N --json`, identisch in der App über
`nativeRunOnnxBenchJson` (gleiche Hashes je Modus).

| Modell | Modus | ms (Median; neue Zeilen best/mean) | min–max | Speedup vs. scalar |
|---|---|---:|---:|---:|
| MNIST-12 b8 (30 Iter.) | scalar | 2,55 | 2,41–2,83 | 1,00× |
| MNIST-12 b8 | CPU (Threads) | 2,66 | 2,31–3,06 | 0,96× |
| MNIST-12 b8 | GPU (Vulkan) | 7,05 | 6,66–7,78 | 0,36× |
| MNIST-12 b8 | Hybrid | 8,42 | 7,18–11,21 | 0,30× |
| MobileNetV2 b1 (5 Iter.) | scalar | 122,05 | 117,1–138,6 | 1,00× |
| MobileNetV2 b1 | CPU | 166,63 | 157,0–177,0 | 0,75× |
| MobileNetV2 b1 | GPU, alter Pfad | 344,09 | 322,4–350,8 | 0,37× |
| MobileNetV2 b1 (5 Iter., 2.12., neuer Graph) | scalar | 115,99 (best) / 126,70 (mean) | – | 1,00× |
| MobileNetV2 b1, neuer Graph | CPU | 121,52 / 144,60 | – | 0,95× |
| MobileNetV2 b1, neuer Graph | GPU | 161,35 / 182,06 | – | 0,72× |

Rohdaten des neuen Laufs:
[`docs/evidence/device_2026-12-02/`](evidence/device_2026-12-02/summary.json)
(`b1_{scalar,cpu,gpu}.json`, je 5 Iterationen, gekühlt, 45 s Pause zwischen den
Modi). Der GPU-Lauf meldet `nodes_gpu=100`, `nodes_cpu=2` und als Fallbacks nur
`GlobalAveragePool` und `Reshape` — **kein** Depthwise-Conv. Hash
`0207dc6c3149d3d4`, argmax `881`, identisch zu scalar und CPU.

Eine spätere Nachmessung (Audit 2) lag 5–12 % höher — MNIST hybrid 9,41 ms,
MobileNet GPU 325 ms (alter Pfad) — also Thermal-/Scheduler-Drift bei gleichem Codepfad, keine
andere Messmethode. Die Streuung ist Teil des Ergebnisses, nicht ein Ausreißer.

Turbo (ONNX-Plan und Samsung-ENN parallel), 10 Iterationen, 3 Läufe:

| Größe | Median |
|---|---:|
| sequenziell (ONNX b8 + ENN) | 105,6 ms (104,7–111,2) |
| parallel | 69,1 ms (66,1–69,6) |
| Speedup | **1,44×** Median (1,42–1,53×) |
| ONNX-Anteil parallel | 30,8 ms |
| ENN-Anteil parallel | 66,2 ms |

Gerät: Exynos 1580, Xclipse 540 (Vulkan 1.3.304, Treiber 25.6.3), Android 17,
ENN 2.3.30, `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc`.

**Ehrlich:** Diese Medianwerte stützen **keinen** 2×- oder 4×-Gewinn. Einzelne
Läufe schwanken thermisch (CPU 0,96–1,35×, GPU 0,36–0,41×), deshalb steht hier
der Median und keine Bestmarke. Die GPU verliert bei Batch 1 an Latenz, der CPU-Pfad
ist speicherbandbreitenbegrenzt (siehe §4). Der einzige gemessene Gewinn ist der
Turbo-Split mit **1,44×** (Median, 1,42–1,53×), und der ist durch die
ENN-Laufzeit gedeckelt: bei 31 ms ONNX und 66 ms ENN liegt die Decke bei
1 + 31/66 = 1,47×, mehr geht nur mit gleich langen Beinen.

### 3.1 Batch 8 auf dem Gerät

`--batch 8` schlug lange mit `shape-only op element count mismatch at node 101`
fehl: MobileNetV2 endet auf `Reshape` mit Ziel `[0, -1]`, und die Shape-Inferenz
löste `-1` gegen das ganze Tensor-Volumen statt gegen die bereits aufgelösten
Dimensionen auf ([8, 8000] statt [8, 1000]). Der Fehler ist behoben und durch
`tests/test_onnx_exec.py::DevicePlanBatchTest` abgedeckt.

Gemessen (A56, gekühlt, 5 Iterationen, identischer Hash `086db718c181f5d7`,
argmax 7881 in allen Modi):

| Modus | best ms | mean ms | Speedup vs. scalar |
|---|---:|---:|---:|
| scalar | 560,7 | 622,9 | 1,00× |
| CPU (Threads) | 558,2 | 598,9 | 1,00× |
| GPU (Vulkan), alter Pfad | 1315,5 | 1377,2 | 0,43× |
| scalar (2.12., neuer Graph) | 958,60 | 1040,41 | 1,00× |
| CPU (Threads), neuer Graph | 893,52 | 936,78 | 1,07× |
| GPU (Vulkan), neuer Graph | 1095,74 | 1244,00 | 0,87× |

Der neue GPU-Lauf (Rohdaten
[`b8_gpu.json`](evidence/device_2026-12-02/b8_gpu.json)) meldet `nodes_gpu=100`,
`nodes_cpu=2`, Fallbacks nur `GlobalAveragePool` und `Reshape`, Hash
`086db718c181f5d7`, argmax `7881` — identisch zu scalar und CPU. Gegenüber dem
alten Pfad ist b8-GPU um 17 % schneller (1315,5 → 1095,7 ms), bleibt aber
langsamer als die CPU. Die absoluten Werte liegen höher als im ersten Lauf
(560,7 ms), weil das Gerät bei diesem Lauf wärmer war; verglichen wird deshalb
innerhalb desselben Laufs.

### 3.2 Vulkan-Kernel: Depthwise und Tiling

**Status: auf dem A56 gemessen (2.12.), Host-Beweis zusätzlich vorhanden.**

MobileNetV2 (`mobilenetv2-7.onnx`) hat 54 Conv-Knoten, davon **17** mit
`group > 1` und `group == C_in == C_out` (Depthwise). Nachgezählt mit dem
Repo-Parser, Rohdaten in
[`docs/evidence/mobilenetv2_depthwise_count.json`](evidence/mobilenetv2_depthwise_count.json).
Eine frühere Angabe von 19 war schlicht falsch und ist hier korrigiert. Der allgemeine Conv-Kernel indiziert Gewichte als
`[C_out][C_in][KH][KW]`; ein Depthwise-Layer speichert aber einen Filter pro
Kanal (`[C][1][KH][KW]`). Deshalb fielen diese 17 Knoten bisher aus dem
GPU-Graph und liefen auf der CPU.

- `backends/vulkan/shaders/conv2d_depthwise_f32.comp` ist ein eigener Kernel für
  genau diese Form (ein Invocation pro Ausgabeelement, Gewichtsstride `KH*KW`).
- `backends/vulkan/shaders/conv2d_f32_tiled.comp` ersetzt den bisherigen
  Eins-Pixel-pro-Invocation-Kernel: ein Invocation besitzt vier aufeinander
  folgende Pixel einer Ausgabezeile, Dispatch ist
  `N * C_out * H_out * ceil(W_out / 4)` (eine 256er-Workgroup deckt 1024 Pixel).
- `runtime/src/onnx_runtime.cpp` entscheidet Depthwise **vor** dem
  `group == 1`-Zweig und ruft `graph_conv_depthwise`; der allgemeine Zweig nutzt
  den getileten Kernel.
- Die Dispatch-Geometrie liegt als `conv_dispatch` im öffentlichen Header, damit
  Backend und Test dieselbe Rechnung benutzen.

Host-Beweis (dieser Lauf, Rohdaten in
[`docs/evidence/vulkan_conv_host_proof_2026-12-02.json`](evidence/vulkan_conv_host_proof_2026-12-02.json)):

- beide Shader kompilieren mit `glslc` und bestehen `spirv-val`; der generierte
  Header stimmt byte-genau mit den Quellen überein (`compile_shaders.py --check`),
- `tests/test_conv_kernels.cpp` rechnet die Index- und Akkumulationsreihenfolge
  beider Shader nach und vergleicht sie **bit-identisch** (memcmp) mit der
  skalaren Referenz: Depthwise 3×3 s1/s2, allgemein 3×3 s2 (W_out = 5, also
  nicht durch 4 teilbar) und 1×1,
- jede Ausgabepixel-Position gehört genau einem Tile, und die Workgroup-Zahl
  deckt alle Invocations ab (inklusive 112×112-Depthwise),
- **echte Ausführung der SPIR-V-Kernel:** `tests/test_host_vulkan_conv.cpp`
  startet einen headless Vulkan-Compute-Context (lädt `vulkan-1.dll` zur Laufzeit,
  kein Import-Lib) und führt beide Kernel auf dem Host-GPU-Gerät aus. Ergebnis
  dieses Laufs: Intel Iris Xe Graphics (API 1.4.323), alle sieben Fälle
  (Depthwise s1/s2, Depthwise 112×112 mit C=32 wie in MobileNets erstem Block,
  N=2, getileter Conv mit W_out = 5, 1×1) **bit-identisch** zur skalaren
  Referenz. Das ist ein Desktop-GPU-Beweis für die Shader, keine
  Adreno-Messung.

Fallback-Einträge nennen die Conv-Art jetzt beim Namen (`Conv(depthwise)`,
`Conv(group=N)`, sonst nur `Conv`), damit die Zielvorgabe „kein Depthwise-Conv im
`fallbacks`-Array" überhaupt prüfbar ist. Asymmetrische Pads (`pads=[t,l,b,r]` mit
`t != b` oder `l != r`) bleiben bewusst auf der CPU: beide Shader nehmen einen
Pad-Wert pro Achse, ein anderer Output-Rahmen würde sonst über den Puffer
schreiben.

Der Host-Test braucht Vulkan-Header (`VULKAN_SDK` oder
`build-host/vkheaders`, siehe CMake-Kommentar); ohne Gerät/Header beendet er
sich mit `SKIP` und Exit 0, damit ctest auf fremden Rechnern grün bleibt.

Gerätemessung (A56, 5 Iterationen, gekühlt, Rohdaten
[`docs/evidence/device_2026-12-02/`](evidence/device_2026-12-02/summary.json)):

- b1-GPU: **161,35 ms best / 182,06 ms mean**, 0,72× gegenüber scalar; b8-GPU:
  **1095,74 ms best / 1244,00 ms mean**, 0,87×.
- Beide GPU-Läufe melden **keinen Depthwise-Conv** im `fallbacks`-Array; übrig
  bleiben nur `GlobalAveragePool` und `Reshape` (2 von 102 Knoten).
- Hash und argmax sind in allen Modi identisch (b1 `0207dc6c3149d3d4`/881,
  b8 `086db718c181f5d7`/7881).
- Die GPU bleibt auf diesem Modell **langsamer als die CPU**. Sie wird deshalb
  nicht als Gewinn verkauft; der Nutzen dieses Slices ist, dass der Graph nicht
  mehr am Depthwise-Filter zerbricht (b8 1315,5 → 1095,7 ms) und die Ausgabe
  exakt bleibt. Der Standardpfad für MobileNetV2 bleibt die CPU.

Nebenbefund, der den alten GPU-Zahlen zugrunde lag: der Vulkan-Graph hatte
einen Descriptor-Pool für nur 8 Knoten. MobileNetV2 hat 102, also brach der
Graph bei Knoten 8 ab und der Rest lief per Einzel-Dispatch. Der Pool ist jetzt
für volle Graphen dimensioniert (`graph_begin` resettet ihn vor jeder
Aufnahme).

## 4. Warum die GPU (noch) nicht gewinnt — und was dagegen gebaut wurde

Die erste GPU-Version submitete **einen Compute-Dispatch pro ONNX-Knoten** und las
jeden Zwischentensor auf den Host zurück. Auf dem A56 kostet ein Submit + Fence
1,5–5 ms; bei 83 GPU-Knoten sind das ~200 ms reine Latenz, unabhängig von der
Rechenarbeit. Messung: MobileNet GPU 335 ms, davon 77 ms allein für 36 Relu-Knoten.

Gegenmaßnahmen im Code:

1. **Device-resident Graph** (`VulkanComputeBackend::graph_begin/graph_conv/.../graph_end`):
   viele Kernel werden in *einen* Command Buffer geschrieben, einmal submitted und
   erst am Kettenende zurückgelesen. Zwischen den Dispatches liegt eine
   Compute→Compute-Barriere. MobileNet GPU: 335 → 220 ms in der Bestmarke (−34 %);
   im Median bleiben 344 ms.
2. **Readback**: `graph_end` kopiert **jeden** geschriebenen Tensor zurück. Ein
   partieller Readback (nur die Eingaben des nächsten CPU-Knotens) lieferte bei
   aliasten Views ein falsches MobileNet-Ergebnis und ist deshalb bewusst nicht
   aktiv; Korrektheit vor Tempo (§7).
3. **Hybrid = echter Batch-Split**: GPU und CPU rechnen je eine Hälfte des Batches
   parallel, kein stiller Fallback. Für Batch 1 wird Hybrid ehrlich abgelehnt.

Die verbleibende Grenze ist der naive Conv-Shader: ein Thread pro Ausgabewert ohne
Register-Blocking, dazu ~70 MB Aktivierungen pro MobileNet-Inferenz. Das ist
Speicherbandbreite, nicht Rechenleistung. Ein Tile-/im2col-Shader mit FP16 wäre der
nächste Schritt; er ist **nicht** implementiert und wird hier nicht behauptet.

## 5. NPU: was geht und was nicht

- **Geht:** vorcompilierte Samsung-`.nnc`-Modelle über ENN 2.3.30 im App-Kontext
  (`/dev/vertex10`). Sie laufen parallel zu ONNX auf CPU/GPU (Turbo, §3).
- **Geht nicht:** eigene ONNX-Graphen auf die NPU bringen. Für den S5E8855 fehlt der
  lizenzierte NCP-v26-Compiler (`BLK-05`); NNAPI meldet nur `nnapi-reference` mit
  `accelerator_count=0`. Deshalb bleibt `npu_executable=false` und **kein** ONNX-Knoten
  wird als NPU-ausgeführt gemeldet. Der Plan markiert NPU-Fähigkeit nur strukturell.

## 6. Reproduktion

```bash
# Plan kompilieren (Host)
python tools/exynova_onnx.py device --onnx local_artifacts/models/mobilenetv2-7.onnx \
  --plan local_artifacts/models/mobilenetv2-7.exyndev --batch 1

# Auf das Gerät legen
adb push local_artifacts/models/mobilenetv2-7.exyndev \
  /sdcard/Android/data/com.exynova.lab/files/

# CLI-Bench (CPU/GPU/Hybrid)
adb push build-android/exynova_onnx_bench /data/local/tmp/
adb shell chmod 755 /data/local/tmp/exynova_onnx_bench
adb shell /data/local/tmp/exynova_onnx_bench \
  /data/local/tmp/mobilenetv2-7.exyndev --iters 10 --json

# In der App (Intent, schreibt onnx_bench.json / onnx_turbo.json ins App-Verzeichnis)
adb shell am start -n com.exynova.lab/.MainActivity \
  --ez run_onnx_bench true --es onnx_plan mobilenetv2-7.exyndev --ei onnx_iters 10
adb shell am start -n com.exynova.lab/.MainActivity \
  --ez run_onnx_turbo true --es onnx_plan mnist-12-b8.exyndev --ei onnx_iters 10 --es onnx_mode cpu
```

## 7. Ehrliche Grenzen

- **Kein 2× für MobileNet b1 auf diesem Gerät.** Der beste gemessene ONNX-Wert ist
  CPU 1,02–1,35× gegenüber scalar; GPU liegt bei 0,41×. Die Behauptung „mindestens
  doppelt“ ist mit diesem Modell, dieser Batch-Größe und diesen Kernen nicht belegbar.
- **Turbo-Decke:** Für zwei ungleich lange Beine ist der maximale Speedup
  `1 + min/max`. Bei 31 ms ONNX und 66 ms ENN sind das 1,47× theoretisch, im
  Median 1,44× gemessen (Einzelbestmarke 1,53×). Mehr geht nur, wenn beide Beine
  gleich lang sind oder ein Bein schneller wird.
- **GPU-Hash:** Der Graph-Pfad liefert für MNIST und MobileNet denselben Hash wie
  scalar/CPU (bit-identisch). Der partielle Readback ist deaktiviert, bis die
  Aliasing-Fälle sauber aufgelöst sind.
