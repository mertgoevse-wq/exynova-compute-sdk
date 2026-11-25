# Nächste konkrete Aufgaben (Priorisiert)

1. **[Sofort nach USB-Reconnect]** Galaxy A56 per USB verbinden, entsperren und `.\scripts\run_device_tests.ps1` ausführen (`test_vulkan_compute`, `exynova_npu_probe`, `exynova_cli bench`).
2. **[Bei `shell`-Restriktion auf ENN]** Minimale Android-Debug-APK (`android/`) mit Jetpack Compose + `sdk/src/exynova_jni.cpp` bauen, per `adb install` deployen und `EnnInitialize()` / `EnnOpenModel()` im App-Kontext (`untrusted_app`) verifizieren.
3. **[GPU Phase 5.2]** Weitere ML-Compute-Kernels ergänzen: `conv2d_f32.comp`, `rmsnorm.comp`, `layernorm.comp`, `quantize_i8.comp`, `dequantize_i8.comp` und FP16-Varianten (`VK_KHR_shader_float16_int8`).
4. **[Compiler Phase 6]** TFLite-FlatBuffer-Frontend (`tools/` oder `compiler/src/tflite_importer.cpp`) zur direkten Konvertierung in ExyNova IR v1 anbinden.
5. **[Android Hardware Lab App Phase 9]** Jetpack-Compose-Oberfläche (Hardware Overview, Backend Laboratory, Compiler Studio, Benchmark Laboratory, Research Console) über die stabile C11/JNI-API anbinden.
