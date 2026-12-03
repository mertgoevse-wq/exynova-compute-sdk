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

## 3. Gemessene Werte (A56, 2026-12-02, Median aus 5 Iterationen je Modus)

Befehl: `exynova_onnx_bench <plan> --iters N --json`, identisch in der App über
`nativeRunOnnxBenchJson` (gleiche Hashes je Modus).

| Modell | Modus | ms | min–max / best | Speedup vs. scalar |
|---|---|---:|---:|---:|
| MNIST-12 b8 (30 Iter.) | scalar | 2,55 | 2,41–2,83 | 1,00× |
| MNIST-12 b8 | CPU (Threads) | 2,66 | 2,31–3,06 | 0,96× |
| MNIST-12 b8 | GPU (Vulkan) | 7,05 | 6,66–7,78 | 0,36× |
| MNIST-12 b8 | Hybrid | 8,42 | 7,18–11,21 | 0,30× |
| MobileNetV2 b1 (5 Iter.) | scalar | 122,05 | 117,1–138,6 | 1,00× |
| MobileNetV2 b1 | CPU | 166,63 | 157,0–177,0 | 0,75× |
| MobileNetV2 b1 | GPU, alter Pfad | 344,09 | 322,4–350,8 | 0,37× |
| MobileNetV2 b1, Graph ohne Overhead-Fix | GPU | 161,35 best / 182,06 mean | – | 0,72× |
| **MobileNetV2 b1, 2.12. Lauf 2** | **scalar** | **141,74** (median) | best 116,90 | 1,00× |
| **MobileNetV2 b1, 2.12. Lauf 2** | **CPU** | **170,25** (median, best 153,32) | – | – |
| **MobileNetV2 b1, 2.12. Lauf 2** | **GPU** | **103,34** (median, best 96,20) | – | **1,37× vs scalar, 1,65× vs CPU** |

Rohdaten: [`run2_b1_scalar.json`](evidence/device_2026-12-02/run2_final_b1_scalar.json),
[`run2_b1_cpu.json`](evidence/device_2026-12-02/run2_final_b1_cpu.json),
[`run2_b1_gpu.json`](evidence/device_2026-12-02/run2_final_b1_gpu.json), je 5
Iterationen, gekühlt (60 s Pause), Median der 5 Iterationszeiten. Diese Dateien
wurden vor dem `samples`-Feld geschrieben und enthalten best/median/mean; die
Bench serialisiert die Einzelwerte seit diesem Commit als `samples`, damit jeder
künftige Median aus den Rohdaten nachrechenbar ist (host-seitig geprüft). Der GPU-Lauf meldet
`nodes_gpu=100`, `nodes_cpu=2`, Fallbacks nur `GlobalAveragePool` und `Reshape`
— **kein** Depthwise-Conv — und Hash `0207dc6c3149d3d4` / argmax `881` wie
scalar und CPU.

Der Sprung von 161,35 auf 103,34 ms kommt aus drei Änderungen, jede auf dem
Gerät gemessen: Wiederverwendung der ~100 Aktivierungs-Buffer statt
`vkAllocateMemory` pro Knoten und Inferenz, Readback nur noch für Tensoren, die
eine CPU-Node oder der Aufrufer wirklich liest, und kein Host-Upload für
Write-only-Ausgaben. Die Trace-Datei
[`trace_b1_gpu_run2.txt`](evidence/device_2026-12-02/trace_b1_gpu_run2.txt)
zeigt das direkt: die erste Inferenz braucht `allocs 206`, die folgenden
`allocs 0` bzw. `2`, und `read` liegt bei `0,01–0,38 ms` statt beim Kopieren aller
~100 geschriebenen Tensoren. Ein Caching der Descriptor-Sets über
Inferenzen hinweg wurde getestet und **verworfen**: es spart unter 1 ms, aber der
Samsung-Treiber stürzte bei Wiederverwendung ab (SIGSEGV in
`vulkan.samsung.so`); jetzt wird pro Inferenz ein frischer Satz aus einem
separaten Graph-Pool allokiert.

Die Streuung bleibt Teil des Ergebnisses (mehrere Läufe: GPU-Median 93,9–106,3 ms
bei gleichem Code); verglichen wird deshalb innerhalb eines Laufs, nicht über
Läufe hinweg.

Turbo (ONNX-Plan und Samsung-ENN parallel), 10 Iterationen, frischer Lauf vom
3.12. über den App-Pfad, Rohdaten
[`app_turbo_b8_enn.json`](evidence/device_2026-12-02/app_turbo_b8_enn.json):

| Größe | Wert |
|---|---:|
| sequenziell (ONNX b8 + ENN) | 90,58 ms |
| parallel | 67,35 ms |
| Speedup | **1,35×** |
| ONNX-Anteil parallel | 28,55 ms |
| ENN-Anteil parallel | 64,20 ms |

Gerät: Exynos 1580, Xclipse 540 (Vulkan 1.3.304, Treiber 25.6.3), Android 17,
ENN 2.3.30, `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc`. Ein früherer
Dreifach-Lauf mit Median 1,44× wird hier nicht mehr als Zahl geführt, weil seine
Rohdateien nicht archiviert wurden; der frische Lauf ist vollständig belegt.

**Ehrlich:** Die historischen Zeilen oben (GPU 0,36–0,41×) sind überholt; der
aktuelle GPU-Pfad liegt bei b1 **1,37×** und b8 **1,54×** gegenüber scalar
(§3, gleicher Lauf). Ein 2×-Gewinn für b1 ist auch damit nicht belegt und wird
nicht behauptet. Einzelne Läufe schwanken thermisch, deshalb steht hier der Median
und keine Bestmarke. Der frische Turbo-Lauf liegt bei **1,35×** (90,58 → 67,35 ms)
und ist durch die ENN-Laufzeit gedeckelt: bei 28,55 ms ONNX und 64,20 ms ENN
liegt die Decke bei 1 + 28,55/64,20 = 1,44×, mehr geht nur mit gleich langen
Beinen.

### 3.1 Batch 8 auf dem Gerät

`--batch 8` schlug lange mit `shape-only op element count mismatch at node 101`
fehl: MobileNetV2 endet auf `Reshape` mit Ziel `[0, -1]`, und die Shape-Inferenz
löste `-1` gegen das ganze Tensor-Volumen statt gegen die bereits aufgelösten
Dimensionen auf ([8, 8000] statt [8, 1000]). Der Fehler ist behoben und durch
`tests/test_onnx_exec.py::DevicePlanBatchTest` abgedeckt.

Gemessen (A56, gekühlt, 5 Iterationen, identischer Hash `086db718c181f5d7`,
argmax 7881 in allen Modi):

| Modus | best ms | median ms | mean ms | Speedup vs. scalar (median) |
|---|---:|---:|---:|---:|
| scalar (alt) | 560,7 | – | 622,9 | 1,00× |
| CPU (Threads, alt) | 558,2 | – | 598,9 | 1,00× |
| GPU (Vulkan, alter Pfad) | 1315,5 | – | 1377,2 | 0,43× |
| scalar, vor Overhead-Fix | 958,60 | – | 1040,41 | 1,00× |
| CPU (Threads), vor Overhead-Fix | 893,52 | – | 936,78 | 1,07× |
| GPU, vor Overhead-Fix | 1095,74 | – | 1244,00 | 0,87× |
| **scalar, 2.12. Lauf 2** | **909,65** | **952,42** | 944,69 | 1,00× |
| **CPU (Threads), 2.12. Lauf 2** | **899,94** | **904,59** | 904,63 | – |
| **GPU (Vulkan), 2.12. Lauf 2** | **610,99** | **618,59** | 677,44 | **1,54× vs scalar, 1,46× vs CPU** |

Der GPU-Lauf meldet `nodes_gpu=100`, `nodes_cpu=2`, Fallbacks nur
`GlobalAveragePool` und `Reshape`, Hash `086db718c181f5d7`, argmax `7881` —
identisch zu scalar und CPU (Rohdaten
[`run2_final_b8_scalar.json`](evidence/device_2026-12-02/run2_final_b8_scalar.json),
[`run2_final_b8_cpu.json`](evidence/device_2026-12-02/run2_final_b8_cpu.json);
der GPU-Lauf selbst ist als `b8_gpu` in
[`summary_run2.json`](evidence/device_2026-12-02/summary_run2.json) festgehalten).
Er wurde zwei Minuten vor den scalar/CPU-Läufen auf demselben Gerät gefahren; die
USB-Verbindung brach vor der Wiederholung ab. Nach dem Reconnect am 3.12. lief
ein frischer b8-GPU-Lauf derselben Builds
([`cli_b8_gpu_run3.json`](evidence/device_2026-12-02/cli_b8_gpu_run3.json)):
**691,20 ms Median** (best 652,47; die erste Iteration enthält den Warmup mit
1282,11 ms), `nodes_gpu=100`, `nodes_cpu=2`, dieselben zwei Fallbacks und
Hash/argmax `086db718c181f5d7`/7881. Der dokumentierte Blockwert bleibt
**618,59 ms**; der neue Lauf ist eine separate Verifikation, keine Ersetzung.
Die absoluten Werte liegen höher als im ersten Lauf (560,7 ms), weil das Gerät
wärmer war; verglichen wird innerhalb desselben Messblocks.

### 3.2b App-Reproduktion auf dem A56 (3.12.)

Die frisch gebaute APK (`15.086.484 B`, SHA-256 in der Vergleichsdatei) wurde per
`adb install -r` installiert; beide Pläne lagen unter
`/sdcard/Android/data/com.exynova.lab/files/`. Der Bench lief zweimal über den
realen App-Pfad (`am start ... --ez run_onnx_bench true`), die App schrieb
`onnx_bench.json`, das nach jedem Lauf gezogen wurde:

| Modell | Modus | Median ms | Hash | argmax | nodes_gpu / nodes_cpu |
|---|---|---:|---|---:|---:|
| b1 | scalar | 89,82 | `0207dc6c3149d3d4` | 881 | 0 / 102 |
| b1 | CPU | 89,00 | `0207dc6c3149d3d4` | 881 | 0 / 102 |
| b1 | **GPU** | **53,95** | `0207dc6c3149d3d4` | 881 | **100 / 2** |
| b8 | scalar | 693,33 | `086db718c181f5d7` | 7881 | 0 / 102 |
| b8 | CPU | 718,92 | `086db718c181f5d7` | 7881 | 0 / 102 |
| b8 | **GPU** | **430,12** | `086db718c181f5d7` | 7881 | **100 / 2** |
| b8 | Hybrid | 379,74 | `086db718c181f5d7` | 7881 | 100 / 104 |

Rohdaten: [`app_b1_bench.json`](evidence/device_2026-12-02/app_b1_bench.json),
[`app_b8_bench.json`](evidence/device_2026-12-02/app_b8_bench.json), frischer
CLI-Vergleichslauf derselben Session
[`cli_b1_gpu_run3.json`](evidence/device_2026-12-02/cli_b1_gpu_run3.json),
[`cli_b8_gpu_run3.json`](evidence/device_2026-12-02/cli_b8_gpu_run3.json) und die
maschinell geprüfte Gegenüberstellung
[`app_vs_cli_2026-12-02.json`](evidence/device_2026-12-02/app_vs_cli_2026-12-02.json).
Für b1 und b8 sind `output_hash`, `argmax`, `nodes_gpu`, `nodes_cpu` und die
`fallbacks`-Liste zwischen App und CLI **identisch**, und in keinem Fallback
steht ein Depthwise-Conv. App- und CLI-Lauf sind verschiedene Zeitpunkte mit
eigenem Warmup; die ms-Zahlen dieses Verifikationsblocks werden deshalb nicht
gegen §3 oder gegeneinander als Speedup gerechnet. §3 behält die dokumentierten
103,34 / 618,59 ms.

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
`fallbacks`-Array" überhaupt prüfbar ist.

Geprüfter Write-only-Vertrag statt Konvention: `vulkan_graph_contract.h` führt
für alle 17 graph-fähigen Kernel Name, Binding-Anzahl und Write-only-Maske;
jeder `graph_*`-Aufruf übergibt seine Maske explizit an `graph_record`, das sie
gegen diesen Vertrag prüft. `tests/test_graph_contract.cpp` (ctest) akzeptiert
die echten Masken und lehnt fehlende (`0`), umsortierte (Ausgabe auf Binding 0),
aus dem Kernel herausragende und zu einem anderen Kernel gehörende Masken ab.
Die Binding-Anzahl kommt jetzt aus derselben Tabelle (kein zweites Zahlenpaar in
`get_kernel_spec`), und ein Write-only-Binding, das zugleich als Konstante
markiert ist, wird als Rollenwiderspruch abgelehnt. Dieselbe Testdatei belegt den
Readback-Filter: eine Aktivierung, die nur ein weiterer GPU-Knoten liest, wird
**nicht** zurückgelesen; eine von einer CPU-Node oder als Plan-Ausgabe gelesene
**schon**. Asymmetrische Pads (`pads=[t,l,b,r]` mit
`t != b` oder `l != r`) bleiben bewusst auf der CPU: beide Shader nehmen einen
Pad-Wert pro Achse, ein anderer Output-Rahmen würde sonst über den Puffer
schreiben.

Der Host-Test braucht Vulkan-Header (`VULKAN_SDK` oder
`build-host/vkheaders`, siehe CMake-Kommentar); ohne Gerät/Header beendet er
sich mit `SKIP` und Exit 0, damit ctest auf fremden Rechnern grün bleibt.

Gerätemessung (A56, 5 Iterationen, gekühlt, Rohdaten
[`docs/evidence/device_2026-12-02/`](evidence/device_2026-12-02/summary.json)):

- b1-GPU: **103,34 ms Median / 96,20 ms best**, 1,37× gegenüber scalar
  (141,74 ms) und 1,65× gegenüber CPU (170,25 ms) im selben Lauf.
- b8-GPU: **618,59 ms Median / 610,99 ms best**, 1,54× gegenüber scalar
  (952,42 ms) und 1,46× gegenüber CPU (904,59 ms).
- Beide GPU-Läufe melden **keinen Depthwise-Conv** im `fallbacks`-Array; übrig
  bleiben nur `GlobalAveragePool` und `Reshape` (2 von 102 Knoten).
- Hash und argmax sind in allen Modi identisch (b1 `0207dc6c3149d3d4`/881,
  b8 `086db718c181f5d7`/7881).
- Der Gewinn kommt aus dem Graph- und Speicherpfad, nicht aus einer Toleranz:
  Buffer-Wiederverwendung, Readback nur für tatsächliche Konsumenten, kein
  Upload für Write-only-Ausgaben. Details und die verworfenen Varianten stehen
  in §3 und §4.

Nebenbefund, der den alten GPU-Zahlen zugrunde lag: der Vulkan-Graph hatte
einen Descriptor-Pool für nur 8 Knoten. MobileNetV2 hat 102, also brach der
Graph bei Knoten 8 ab und der Rest lief per Einzel-Dispatch. Der Pool ist jetzt
für volle Graphen dimensioniert (`graph_begin` resettet ihn vor jeder
Aufnahme).

## 4. Was die GPU früher gebremst hat — und was jetzt gewinnt

Die erste GPU-Version submitete **einen Compute-Dispatch pro ONNX-Knoten** und las
jeden Zwischentensor auf den Host zurück. Auf dem A56 kostet ein Submit + Fence
1,5–5 ms; bei ~100 Knoten ist das reine Latenz. Der Device-resident Graph
(`graph_begin`/`graph_record`/`graph_end`) schreibt viele Kernel in *einen*
Command Buffer und submitet einmal; das war die erste große Korrektur und ist
seit dem vorherigen Slice gemessen (b1 335 → 220 ms, b8 1315 ms).

Danach blieben drei Kosten, die nichts mit Rechenarbeit zu tun hatten und die
dieser Lauf einzeln auf dem Gerät gemessen und entfernt hat:

1. **~100 Buffer-Allokationen pro Inferenz.** `graph_end` zerstörte jeden
   Aktivierungs-Buffer, `graph_begin` legte ihn neu an — inklusive
   `vkAllocateMemory`. Ein Spare-Pool nach Größe (best fit) hält die Buffer
   zwischen Inferenzen: b1-GPU fiel von 161,35 auf 103,34 ms Median (§3).
2. **Readback aller ~100 Zwischentensoren.** `graph_end` bekommt jetzt die Liste
   der Tensoren, die eine CPU-Node oder der Aufrufer wirklich liest; nur die
   werden kopiert. Die archivierte Trace-Datei zeigt `read 0,01–0,38 ms` und
   `allocs 206 → 0/2`; vorher kopierte `graph_end` jeden geschriebenen Tensor.
3. **Host-Upload für Write-only-Ausgaben.** Jede Ausgabe wurde vor dem Dispatch
   unnötig vom Host in den Buffer kopiert. Welche Bindings nur geschrieben
   werden, steht jetzt pro Kernel als explizite Maske in
   `backends/vulkan/include/exynova/vulkan_graph_contract.h` (kein
   „Binding n-1 ist die Ausgabe" mehr); `graph_record` prüft die Maske gegen den
   Vertrag und meldet eine falsche, fehlende oder umsortierte Angabe als Fehler,
   statt still veraltete Bytes zu lesen. `tests/test_graph_contract.cpp` deckt
   genau diese Fälle ab (siehe §3.2).

Zusammen: b1-GPU **103,34 ms Median** (vorher 161,35), b8-GPU **618,59 ms
Median** (vorher 1095,74) — jeweils unter scalar und CPU desselben Laufs.

**Verworfen, weil gemessen nutzlos oder falsch:** ein Cache der Descriptor-Sets
über Inferenzen hinweg spart unter 1 ms, ließ den Samsung-Treiber aber mit
SIGSEGV in `vulkan.samsung.so` abstürzen (drei Läufe, reproduzierbar) — deshalb
pro Inferenz ein frischer Satz aus einem separaten Graph-Pool. Ein partieller
Readback ohne Konsumentenliste hatte in einem früheren Versuch falsche
MobileNet-Ausgaben geliefert; die jetzige Variante ist nur deshalb korrekt, weil
die Runtime die tatsächlichen Eingaben der folgenden CPU-Node übergibt.

Was bleibt: der Submit selbst kostet b1 ~42 ms, b8 ~500 ms GPU-Zeit. Der
Depthwise-/Tiling-Shader ist jetzt fachlich passend, aber nicht FP16 und ohne
Register-Blocking; das ist der nächste mögliche Hebel und **nicht** umgesetzt.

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

- **Kein 2× für MobileNet b1 auf diesem Gerät.** Gemessen sind GPU 1,37× (b1) und
  1,54× (b8) gegenüber scalar im selben Lauf (§3). Die Behauptung „mindestens
  doppelt“ ist mit diesem Modell, dieser Batch-Größe und diesen Kernen nicht belegbar.
- **Turbo-Decke:** Für zwei ungleich lange Beine ist der maximale Speedup
  `1 + min/max`. Bei 28,55 ms ONNX und 64,20 ms ENN sind das 1,44× theoretisch,
  im frischen Lauf 1,35× gemessen
  ([`app_turbo_b8_enn.json`](evidence/device_2026-12-02/app_turbo_b8_enn.json)).
  Mehr geht nur, wenn beide Beine gleich lang sind oder ein Bein schneller wird.
- **GPU-Hash:** Der Graph-Pfad liefert für MNIST und MobileNet denselben Hash wie
  scalar/CPU (bit-identisch). Der Readback ist auf die Tensoren begrenzt, die eine
  CPU-Node oder der Aufrufer tatsächlich liest (`graph_end(err, host_needed)`);
  jede Größe hat dabei einen eigenen Buffer, es gibt keine Offset-Aliase.
