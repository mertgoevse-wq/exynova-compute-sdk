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
}
