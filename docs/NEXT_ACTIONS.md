# Nächste konkrete Aufgaben (Priorisiert)

1. **[NPU Compiler-Pfad]** Untersuchen, ob `Samsung ONE` / `AiLiteCore` oder `ExecuTorch Samsung` Offline-Compiler ein `NCP v26`-kompatibles `.nnc` für eigene ExyNova-IR-Graphen auf `Rose` (`S5E8855`) erzeugen können (`OpType::EnnPrecompiled`).
2. **[NPU Verifikation]** Einen bekannten deterministischen Referenz-Tensor (z. B. `add.tflite` / bekanntes `.nnc`) durch CPU-Referenz vs. `EnnNpuBackend` numerisch vergleichen, um exakte End-to-End-Ausgabekorrektheit auf der NPU zu verifizieren.
3. **[GPU Phase 5.2]** Weitere Compute-Kernels ergänzen: `conv2d_f32.comp`, `rmsnorm.comp`, `layernorm.comp`, `quantize_i8.comp`, `dequantize_i8.comp` und `VK_KHR_shader_float16_int8` FP16-MatMul auf Xclipse 540.
4. **[OpenCL-Backend]** Optionales `backends/opencl/`-Experiment gegen `libOpenCL.so` (`3.546`) im Vergleich zu Vulkan Compute (Subgroup 64).
5. **[Compiler Phase 6]** TFLite-FlatBuffer-Importer in ExyNova IR v1 implementieren.
