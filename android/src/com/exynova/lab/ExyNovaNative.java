package com.exynova.lab;

public final class ExyNovaNative {
    static {
        System.loadLibrary("exynova_jni");
    }

    private ExyNovaNative() {}

    public static native int nativeInitialize();
    public static native String nativeListBackendsJson();
    public static native String nativeVersion();
    public static native String nativeProbeAllJson();
    public static native String nativeRunGpuBenchJson(int dim, int iters);
    public static native String nativeRunNpuTestJson(String nncPath);
    public static native String nativeRunCompilerDemoJson();
    public static native String nativeRunLlmBenchJson(String prompt, int maxTokens);
    public static native String nativeConvertTfliteToNncJson(String tflitePath, String outNncPath, boolean runOnNpu);

    // Multi-quantization benchmark & real .exyllm + BPE LLM runner
    public interface StreamListener {
        void onToken(String piece, int count);
    }

    public static native String nativeRunQuantBenchJson(int mDim, int kDim, int iters);
    public static native String nativeRunLlmModelJson(String modelPath, String prompt, int maxTokens,
                                                      float temperature, int quantType, boolean hybridNpuContext);
    public static native String nativeStreamLlmModelJson(String modelPath, String prompt, int maxTokens,
                                                         float temperature, int quantType,
                                                         StreamListener listener);
    public static native void nativeCancelLlm();
    public static native void nativeResetChatKvCache();

    // 6-Mode Flappy Bird AI (0=CPU, 1=GPU, 2=NPU, 3=CPU+GPU, 4=GPU+NPU, 5=CPU+GPU+NPU)
    public static native String nativeInitFlappyAiJson(String nncPath);
    public static native String nativeStepFlappyAiJson(int mode, float birdY, float birdVel,
                                                       float pipeDx, float gapCenterY, float gapHalfH);
    public static native String nativeBenchFlappyAllModesJson(int framesPerMode, String nncPath);

    // Real dynamic NPU execution proof (Scene A vs Scene B output hash & centroid diff)
    public static native String nativeVerifyNpuDynamicJson(String nncPath);

    // Sister & Rose .nnc Model Zoo Probe + Real NPU Image Studio + NPU->GPU Vision Chat
    public static native String nativeProbeSisterModelsJson(String extraDir);
    public static native String nativeRunNpuImageStudioJson(String nncPath, int sceneId,
                                                            int[] customInput256,
                                                            int[] outBeforeAfterArgb);
    public static native String nativeRunNpuVisionChatJson(String nncPath, String llmPath,
                                                           int sceneId, String userQuestion,
                                                           int maxTokens, float temperature);
    public static native String nativeStreamNpuVisionChatJson(String nncPath, String llmPath,
                                                              int sceneId, int[] customInput256,
                                                              String systemExtra, String userQuestion,
                                                              int maxTokens, float temperature,
                                                              StreamListener listener);
    public static native String nativeConvertKarpathyBinToExyllmJson(String binPath, String tokBinPath,
                                                                     String outExyllmPath, int quantType);

    // 2nd Game: 128-Agent Neon Swarm on Vulkan GPU (+ optional ENN NPU hazard scan)
    // Returns float[5 + 128*4]: [gpuMs, npuMs, totalMs, npuActive, hazardY, x0,y0,vx0,vy0, ...]
    public static native float[] nativeStepNeonSwarm(boolean reset, boolean useNpuHazard,
                                                       float targetX, float targetY);
    public static native String nativeBenchGamesJson(int framesPerMode, String nncPath);

    // ENN custom synthesized TargetHw FlatBuffer probe
    public static native String nativeTestEnnCustomGraphsJson(String modelsDir);

    // Heterogeneous v4 (NPU0 + Vulkan GPU) co-execution benchmark
    public static native String nativeRunHybridV4Json(String modelOrV4Path, String fallbackNncPath,
                                                      String prompt, int maxTokens, String cacheDir);

    // Unified 6-Mode Processor Benchmark Matrix (CPU, GPU, NPU, CPU+GPU, GPU+NPU, TURBO CPU+GPU+NPU)
    public static native String nativeRunSixModeMatrixJson(String modelPath, String nncPath, int flappyFrames);

    // Real pixel evidence for screenshot/photo understanding (measured, no invented semantics).
    // tapX/tapY are pixel coordinates in the same buffer, or -1 for no region of interest.
    public static native String nativeAnalyzeImageArgbJson(int[] argb, int width, int height,
                                                           int tapX, int tapY);

    // Executable ONNX device path (.exyndev plans compiled by tools/exynova_onnx.py device).
    // Modes: scalar baseline, NEON+threads CPU, Vulkan GPU, CPU+GPU batch split.
    public static native String nativeRunOnnxBenchJson(String planPath, int iters, int threads);

    // ONNX plan + vendor ENN model running sequentially and concurrently (TURBO).
    public static native String nativeRunOnnxTurboJson(String planPath, String nncPath,
                                                       int iters, String mode);

    // Deterministic procedural art frame (seed = prompt+style, only phase animates).
    // Runs on the CPU; clearly labelled procedural so it is never mistaken for a diffusion model.
    public static native void nativeGenerateArtFrame(int[] outArgb, int width, int height,
                                                     String prompt, int style, float phase);
}
