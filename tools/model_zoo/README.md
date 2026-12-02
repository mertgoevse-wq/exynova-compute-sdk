# ExyNova Model Zoo — known mobile models for the Galaxy A56

`known_models.json` is a curated list of ONNX graphs that already ship on mature
phone AI stacks (Snapdragon, Pixel, Exynos) and that map well onto the A56's
Exynos 1580 / S5E8855:

| PU | What it is good at | Models |
|---|---|---|
| **NPU (ENN HW1)** | fixed-raster INT8/FP16 convnets: segmentation, detection backbones, embeddings | MobileNetV2/V3, EfficientNet-Lite0, YOLOX-Nano, DeepLabV3, BlazeFace, PP-OCRv3 det, HumanSeg |
| **GPU (Xclipse 540, Vulkan)** | large matmuls, attention, tiled conv, resize | Whisper-Tiny encoder, MiniLM, ESRGAN, RIFE |
| **CPU (NEON)** | decoding, NMS, tokenizers, DB post-processing, orchestration | every graph's glue |

## License policy

Only **Apache-2.0**, **MIT** and **BSD-3-Clause** weights are listed. This is why
the zoo contains **YOLOX-Nano** instead of Ultralytics YOLOv8/YOLO11 (AGPL-3.0) and
no YOLOv5 (GPL-3.0). The Samsung HumanSeg `.nnc` is listed as a
**non-redistributable on-device asset**: it is the proof that the A56 NPU executes,
not a file this repository ships.

## Status semantics

The zoo says what a model *is*, never that it already ran on the NPU. Every
`.exynn` plan produced by `tools/exynova_onnx.py` carries:

- `status.npu_executable = false`
- `status.isa_verified = false`
- `status.blocker = "BLK-05"` (no public S5E8855 NCP v26 compiler)

`target_pu` describes the intended processing unit, `runtime_backend` describes
what actually runs today. GPU work is never labelled NPU.

## Usage

```bash
python tools/exynova_onnx.py zoo
python tools/exynova_onnx.py inspect model.onnx --verbose
python tools/exynova_onnx.py plan model.onnx --json --out model.exynn
python tools/exynova_onnx.py compile model.onnx -o model.exynn
```

Downloading weights is intentionally **not** automated: several entries need a
license click-through or a Hugging Face token. Place the `.onnx` file under
`local_artifacts/models/` (gitignored) and run the commands above.
