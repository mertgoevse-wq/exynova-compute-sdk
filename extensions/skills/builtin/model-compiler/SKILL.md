---
name: Model Compiler
description: Compile HuggingFace safetensors, GGUF, and TFLite (TFL3) models into ExyNova .exyllm v4 or Samsung ENNC .nnc containers.
triggers:
  - /compile
  - '\compile'
  - /npu
  - '\npu'
  - exyllm
  - gguf
  - safetensors
  - nnc
  - tflite
---

# Model Compiler

Guide compilation, repacking, quantization validation, and integrity verification for ExyNova models.

## Workflow
1. Validate input format magic bytes (`TFL3` for TFLite, GGUF header, or safetensors JSON header) and tensor shapes/dtypes.
2. Lower through ExyNova IR (`compiler/exynova_compile/`) to produce a single `.exyllm v4` package (`CORE`, `TOK`, `PLAN`, optional NPU payloads, Manifest, SHA-256/CRC32).
3. Record explicit NPU lowering status (`packaged` vs `blocked` with exact reason) without silently faking NPU coverage.
4. Verify package integrity and numeric parity (`max_abs_err`) against the CPU reference before deployment.
