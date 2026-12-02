# ONNX-Brücke & NPU-Destillation (S5E8855 / Galaxy A56)

**Status:** `implementiert` · `host_getestet` · NPU-Ausführung `blockiert (BLK-05)`
**Stand:** `2026-12-02`

## 1. Warum diese Schicht existiert

Reifere Handy-KI-Stacks (Snapdragon, Pixel, Exynos-Referenzgeräte) liefern
fertige ONNX-Graphen: MobileNetV3, EfficientNet-Lite0, YOLOX-Nano, DeepLabV3,
Whisper-Tiny-Encoder, MiniLM, PP-OCRv3, Real-ESRGAN, RIFE, BlazeFace. ExyNova
übernimmt diese Modelle, anstatt sie neu zu trainieren. Die Brücke beantwortet
drei Fragen, die vorher offen waren:

1. **Was ist in der Datei?** Ein eigener Protobuf-Leser (kein `onnx`-Paket)
   dekodiert `ModelProto`, `GraphProto`, `NodeProto`, `TensorProto` und
   `ValueInfoProto` inklusive Attributen, Initialisierern und Shapes.
2. **Wo soll jeder Knoten laufen?** Eine statische Shape-/FLOP-Analyse ordnet
   jeden Knoten einer *Ziel-PU* (NPU/GPU/CPU) und einem **heute wirklich
   ausführbaren** Backend zu.
3. **Was darf behauptet werden?** Nichts, was nicht gemessen wurde. Jeder Plan
   trägt `npu_executable=false`, `isa_verified=false` und `blocker="BLK-05"`.

ONNX hat keinen Magic-Header. Die Datei wird strukturell validiert
(`ir_version` + `graph` + mindestens ein Knoten/Initialisierer/Input);
Samsung-Container (`ENNC`, `TFL3`) und GGUF werden mit klarer Meldung
abgelehnt, statt falsch geparst zu werden.

## 2. Architektur

```text
  .onnx  ──►  read_onnx()            pure Python protobuf decoder
              │
              ├─►  infer_shapes()    NCHW/NHWC, Conv/Pool/Gemm/MatMul/Reshape/…
              │                      (unbekannte Shape ⇒ FLOPs = 0, kein Raten)
              │
              ├─►  _classify()       NPU_OPS / GPU_OPS / CPU_NEON
              │                      + Begründung pro Knoten
              │
              └─►  build_plan()      deterministisches .exynn v1 (JSON)
                                     target_pu  ≠  runtime_backend
```

**Ziel-PU vs. Runtime:** `target_pu="NPU"` heißt „strukturell im ENN-HW1-Opset,
mit festem Raster und statischer Shape“. `runtime_backend` ist der Kernel, der den
Knoten heute ausführen *könnte* (`GPU_VULKAN` oder `CPU_NEON`). Der Graph-Executor liegt seit dem
Geräte-Slice in `runtime/src/onnx_runtime.cpp`; `.exyndev`-Pläne laufen auf dem
A56 über CPU, Vulkan-GPU und den Batch-Split. `gpu_executable`,
`cpu_executable` und `device_executable` beschreiben diesen Pfad.
`npu_executable=false` bleibt, weil kein NCP-v26-Compiler existiert (BLK-05). Die numerische Prüfung läuft
hostseitig über `python tools/exynova_onnx.py exec model.onnx --zeros`, einen
numpy-Referenz-Executor für die unterstützte Op-Teilmenge. Ein
`runtime_backend="NPU_ENN"` gibt es für LLM/Vision-Graphen nicht, solange BLK-05
offen ist.
GPU-Arbeit wird nie als NPU bezeichnet.

### NPU-Regeln (konservativ)

| Regel | Wert |
|---|---|
| max. Rang | 4 |
| max. Dimension | 8192 |
| max. Kernel | 7×7 |
| Softmax-Achse | ≤ 4096 |
| Dtypes | FP32 (Kalibrierung empfohlen), FP16, INT8, UINT8 |
| Shapes | vollständig statisch; sonst GPU/CPU |

### FLOPs

- `Conv = 2 · N · Cout · outH · outW · Kh · Kw · (Cin/group)`
- `MatMul/Gemm = 2 · M · K · N` (Batch wird multipliziert)
- Pooling = `out_elems · Kh · Kw`, Aktivierungen 1–5 FLOPs/Element.
- Unbekannte Shape ⇒ `flops = 0` und die Begründung nennt „static shape unknown“.

## 3. Modell-Zoo (permissive Lizenzen + ein Geräteasset)

`tools/model_zoo/known_models.json` enthält 14 Einträge. Auszug:

| Modell | Lizenz | Ziel-PU | Warum A56 |
|---|---|---|---|
| MobileNetV3-Small/Large | Apache-2.0 | NPU | Depthwise + HardSwish, INT8-freundlich |
| MobileNetV2 1.0 | Apache-2.0 | NPU | verbreitetste Mobile-Backbone, Relu6/Add |
| EfficientNet-Lite0 | Apache-2.0 | NPU | nur Relu6, ideal für ENN HW1 |
| YOLOX-Nano | Apache-2.0 | NPU + CPU-NMS | Regionen für „auf Objekt zeigen“ |
| DeepLabV3-MobileNetV2 | Apache-2.0 | NPU | echte Segmentierungsmaske |
| Whisper-Tiny Encoder | MIT | GPU | Sprache ohne Cloud, festes 30-s-Fenster |
| all-MiniLM-L6-v2 | Apache-2.0 | GPU/NPU | lokales Gedächtnis, 128-Token-Fixraster |
| SqueezeNet 1.1 | BSD-3-Clause | NPU | 4,9-MB-Smoke-Test |
| Real-ESRGAN x4plus | BSD-3-Clause | NPU/GPU | Screenshot-Crop → 1024 px |
| RIFE 4.6-lite | MIT | GPU/NPU | Keyframes interpolieren = Animation |
| BlazeFace short-range | Apache-2.0 | NPU | „auf Person zeigen“, 0,4 MB |
| PP-OCRv3 Detector | Apache-2.0 | NPU | Screenshots sind Text |
| SRIB HumanSeg ex8845 | proprietär (Geräteasset) | NPU | **einziger** real auf der A56-NPU ausgeführter Graph |

**Bewusst nicht enthalten:** Ultralytics YOLOv8/YOLO11 (AGPL-3.0) und YOLOv5
(GPL-3.0). Der Zoo enthält stattdessen YOLOX-Nano (Apache-2.0). HumanSeg wird
nicht redistribuiert (`redistributable=false`).

## 4. Destillation (Lehrer → NPU-Schüler)

`tools/training/distill_to_npu.py` trainiert einen kompakten MLP-Schüler
(`d → h → h → c`) mit numpy und Adam. Verlust:

```text
loss = T² · KL( softmax(teacher/T) ‖ softmax(student/T) ) + α · MSE(student, teacher)
```

Lehrer sind entweder ein deterministischer synthetischer 2-Layer-Lehrer oder
echte Logits aus JSONL (`{"x": [...], "logits": [...]}`). Der Export erzeugt:

1. `student_int8.npz` — per-Zeile symmetrisch quantisierte INT8-Gewichte + Skalen,
2. `student.onnx` — gültiger Graph (opset 17, feste Batch 1, `MatMul/Add/Relu/…/Softmax`),
3. `student.exynn` — Plan über die ONNX-Brücke,
4. `train_report.json` + `student_quant.json` — echte Loss-/Fehlerwerte.

**Gemessener Demo-Lauf** (`32→64→64→8`, 512 Samples, 24 Epochen, Seed 7):

| Metrik | Wert |
|---|---|
| Loss | `0,41910 → 0,01269` |
| Übereinstimmung mit Lehrer (argmax) | `0,902` |
| INT8 max. Absolutfehler | `0,002411` |
| INT8 mittlerer Absolutfehler | `0,000727` |
| ONNX | opset 17, 9 Knoten, 6 Initialisierer, 27.168 B |
| `.exynn` | 9/9 Knoten NPU-strukturell, `npu_executable=false` |

**Grenze:** `onnxruntime` ist in dieser Umgebung nicht installiert. Die
numerische Parität gegen ORT wurde daher **nicht** gemessen; der Export wird
mit dem eigenen Leser re-parst und strukturell geprüft. Das ist im Report als
`onnxruntime_parity: "not_run (onnxruntime is not installed)"` festgehalten.

## 5. Befehle

```bash
# Zoo anzeigen (prüft Lizenzen, IDs, https)
python tools/exynova_onnx.py zoo

# Graph lesen, Shapes inferieren
python tools/exynova_onnx.py inspect mobilenetv3.onnx --verbose

# Partitionieren (NPU/GPU/CPU) und Plan schreiben
python tools/exynova_onnx.py plan mobilenetv3.onnx --json --out mobilenetv3.exynn
python tools/exynova_onnx.py compile mobilenetv3.onnx -o mobilenetv3.exynn

# Destillieren (synthetischer Lehrer)
python tools/training/distill_to_npu.py --out-dir local_artifacts/distill/demo

# Destillieren (echte Lehrer-Logits)
python tools/training/distill_to_npu.py --teacher-jsonl teacher.jsonl --epochs 40

# SDK-Wächter: ein Lauf / alle 15 Minuten
python tools/samsung_sdk_watcher.py --once --json
python tools/samsung_sdk_watcher.py --interval 900
```

Gewichte werden **nicht** automatisch heruntergeladen (Lizenz-Click-Through,
Hugging-Face-Token). Dateien gehören nach `local_artifacts/models/` (gitignored).

## 6. SDK-Wächter

`tools/samsung_sdk_watcher.py` prüft standardmäßig alle 900 s vier offizielle
HTTPS-Endpunkte (ONNX Runtime auf dem PyPI-Index, ONNX-Tags, Samsung-ONE-Releases,
enge GitHub-Suche nach `nncontainer-gen`/`ncp v26` ohne das eigene Repo). Er speichert ETag/Last-Modified,
SHA-256 und Bytezahl in `local_artifacts/sdk_watch/state.json`. Ein „Hit“
entsteht **nur**, wenn ein Schlüsselwort (`s5e8855`, `exynos 1580`,
`nncontainer`, `litecore`, `ncp v26`) wirklich im Body steht. Ein 404, Timeout
oder 304 ist kein Hit; es wird nichts heruntergeladen.

## 7. Was das für die NPU bedeutet

Die Brücke beweist die **Struktur**, nicht die Ausführung. Ein Plan mit
`npu_structural_flop_share = 1.0` heißt: jeder Knoten liegt im ENN-HW1-Opset und
hat ein statisches Raster. Ausführbar wird er erst mit einem lizenzierten
S5E8855-NCP-v26-Compiler. Bis dahin gilt unverändert:

- `npu_executable = false`
- `isa_verified = false`
- `blocker = BLK-05`
- GPU/CPU übernehmen jeden Knoten ehrlich.

Der einzige Graph, der auf dieser A56-NPU nachweislich läuft, bleibt
`SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` im App-Kontext
(6,46–7,63 ms). Diese Brücke ändert daran nichts und behauptet nichts anderes.

## 8. Tests

`python -m unittest tests.test_onnx_bridge tests.test_distill_to_npu tests.test_samsung_sdk_watcher`

- **28 Tests**, Laufzeit < 1 s, kein Netzwerk, kein `onnx`/`onnxruntime`.
- Abgedeckt: Reader/Writer-Roundtrip, unbekannte Dimensionen (Rang bleibt
  erhalten), Conv/Pool/Gemm-Shapes und FLOPs, NPU-Ablehnung bei dynamischer
  Shape, CPU-Fallback für unbekannte Ops, deterministische Pläne, `.exynn`-
  Honesty-Guard, Zoo-Lizenzprüfung, INT8-Fehlerbounds, echter Trainingsabfall,
  ONNX-Re-Parse, JSONL-Validierung sowie ETag/SHA-Status des Wächters.

## 9. Dateien

| Datei | Zweck |
|---|---|
| `compiler/exynova_compile/onnx_bridge.py` | Reader/Writer, Shape-Inferenz, Partitionierung, `.exynn` |
| `tools/exynova_onnx.py` | CLI `inspect` / `plan` / `compile` / `zoo` |
| `tools/model_zoo/known_models.json` | 14 kuratierte Modelle + Lizenzen |
| `tools/model_zoo/README.md` | Lizenzpolitik & Nutzung |
| `tools/training/distill_to_npu.py` | Destillation, INT8, ONNX-Export |
| `tools/samsung_sdk_watcher.py` | 15-Min-SDK-Wächter |
| `tests/test_onnx_bridge.py` | 15 Tests |
| `tests/test_distill_to_npu.py` | 7 Tests |
| `tests/test_samsung_sdk_watcher.py` | 6 Tests |
