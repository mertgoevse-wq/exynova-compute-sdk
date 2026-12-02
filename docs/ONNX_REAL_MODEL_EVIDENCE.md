# Reale ONNX-Modelle: Messevidenz (A56-Projekt)

Diese Seite belegt, was mit **fremden, öffentlich lizenzierten ONNX-Graphen** in
diesem Repository tatsächlich passiert — nicht, was geplant ist. Alle Zahlen
stammen aus Läufen auf dem Host (Windows, numpy), nicht vom A56.

## Getestete Modelle

| Modell | Quelle | Lizenz (Repository) | Größe | SHA-256 |
|---|---|---|---|---|
| `mnist-12.onnx` | `onnx/models` → `validated/vision/classification/mnist` | Apache-2.0 | 26.143 B | `5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd` |
| `mobilenetv2-7.onnx` | `onnx/models` → `validated/vision/classification/mobilenet` | Apache-2.0 | 14.246.826 B | siehe `mobilenetv2_7_inspect.json` |

Beide Dateien liegen nur lokal unter `local_artifacts/models/` (gitignored) und
werden nicht redistribuiert.

## MNIST-12: vollständig geplant **und** ausgeführt

```
python tools/exynova_onnx.py inspect local_artifacts/models/mnist-12.onnx
python tools/exynova_onnx.py plan    local_artifacts/models/mnist-12.onnx --json
python tools/exynova_onnx.py exec    local_artifacts/models/mnist-12.onnx --zeros --json
```

- 12 Knoten, 8 Initializer, 5.998 Parameter, opset 12, Produzent `CNTK`.
- Ops: `Add`×3, `Conv`×2, `MatMul`×1, `MaxPool`×2, `Relu`×2, `Reshape`×2.
- Plan: `nodes_by_target_pu = {"NPU": 12}`, aber `partition_feasible=false`,
  `gpu_executable=false`, `cpu_executable=false`, `executor="none"` — der Plan
  ist strukturell, keine Ausführbarkeitsbehauptung.
- Host-Referenz: `host_reference_executable=true`, Ausgabe `Plus214_Output_0`
  mit Shape `[1,10]`, alle Werte finit, Laufzeit ≈ 0,48 s.
  Ausgabe-SHA-256 (float32 LE):
  `92fc257d10ed14b72991f2d5d09a9558dfcda22aa7782850321cbfcf1615b091`.
- Erste acht Logits: `-0.044856, 0.007792, 0.068101, 0.029994, -0.126410,
  0.140219, -0.055285, -0.049384` (kein Softmax im Graphen; das Modell endet
  mit `MatMul`/`Add`).

Damit ist die Kette **fremder ONNX-Graph → eigener Parser → Plan → numerische
Ausführung** einmal real durchlaufen, ohne `onnx`/`onnxruntime`.

## MobileNetV2-7: geplant, ehrlich **nicht** ausgeführt

- 155 Knoten, 267 Initializer, 3.539.138 Parameter, opset 7.
- Ops: `Add`×10, `BatchNormalization`×53, `Conv`×54, `GlobalAveragePool`×1,
  `Relu`×36, `Reshape`×1.
- Plan: alle 155 Knoten strukturell NPU, `partition_feasible=false`.
- Host-Referenz: `host_reference_executable=false`,
  `host_unsupported_ops=["BatchNormalization"]`. Der numpy-Executor führt den
  Graphen daher **nicht** aus und täuscht keine Zahlen vor. Selbst mit
  BatchNorm-Unterstützung wäre die reine Python-Conv-Referenz für 224×224 zu
  langsam für einen sinnvollen Lauf; das ist ein bekannter, offener Punkt.
- Der ONNX-Graph-Executor liegt seit dem Geräte-Slice in
  `runtime/src/onnx_runtime.cpp` (`.exyndev`, CPU und Vulkan). Ob ein Modell
  lauffähig ist, sagt `device_unsupported_ops` im Plan — nicht mehr ein
  statisches Feld. Die Ausführung auf der NPU bleibt durch `BLK-05` blockiert
  (kein lizenzierter S5E8855-NCP-v26-Compiler).

## Reproduzierbarkeit

`tools/exynova_onnx.py exec` verweigert unbekannte Ops, fehlende Feeds und
falsche Input-Shapes mit `OnnxExecError`; es gibt keinen stillen Fallback.
Die vollständigen JSON-Ausgaben liegen unter
`local_artifacts/evidence/{mnist12,mobilenetv2_7}_{inspect,plan,exec}.json`.
