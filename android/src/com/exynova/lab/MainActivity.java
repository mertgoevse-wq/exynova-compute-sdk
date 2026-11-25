package com.exynova.lab;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.widget.Button;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileWriter;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "ExyNovaLab";
    private static final String DEFAULT_NNC =
            "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";

    private static final int BG_CANVAS = Color.parseColor("#090D12");
    private static final int BG_CARD = Color.parseColor("#111822");
    private static final int BG_CARD_ALT = Color.parseColor("#0E141D");
    private static final int BORDER_SUBTLE = Color.parseColor("#1F2D3D");
    private static final int ACCENT_CYAN = Color.parseColor("#00E5FF");
    private static final int ACCENT_GREEN = Color.parseColor("#10B981");
    private static final int ACCENT_AMBER = Color.parseColor("#F59E0B");
    private static final int ACCENT_RED = Color.parseColor("#EF4444");
    private static final int TEXT_PRIMARY = Color.parseColor("#F1F5F9");
    private static final int TEXT_MUTED = Color.parseColor("#94A3B8");

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private LinearLayout contentStack;
    private TextView statusBanner;
    private Button runButton;
    private int activeTab = 0; // 0=Overview, 1=GPU, 2=NPU, 3=Compiler
    private final Button[] tabButtons = new Button[4];

    private JSONObject probeJson;
    private JSONObject gpuJson;
    private JSONObject npuJson;
    private JSONObject compilerJson;
    private boolean suiteRunning = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        Window w = getWindow();
        w.setStatusBarColor(BG_CANVAS);
        w.setNavigationBarColor(BG_CANVAS);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG_CANVAS);
        root.setPadding(dp(16), dp(14), dp(16), dp(12));

        // Header
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView title = new TextView(this);
        title.setText("EXYNOVA LAB");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 21);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setLetterSpacing(0.08f);

        TextView sub = new TextView(this);
        sub.setText(Build.MODEL + " · " + Build.HARDWARE + " · SDK " + Build.VERSION.SDK_INT);
        sub.setTextColor(TEXT_MUTED);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        titleCol.addView(title);
        titleCol.addView(sub);

        TextView badge = makePill("S5E8855", ACCENT_CYAN);
        header.addView(titleCol);
        header.addView(badge);
        root.addView(header);

        // Status banner + Action button
        statusBanner = new TextView(this);
        statusBanner.setText("Initializing native probes...");
        statusBanner.setTextColor(ACCENT_CYAN);
        statusBanner.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        statusBanner.setPadding(0, dp(8), 0, dp(8));
        root.addView(statusBanner);

        runButton = new Button(this);
        runButton.setText("RUN FULL HARDWARE SUITE");
        runButton.setTextColor(BG_CANVAS);
        runButton.setTypeface(Typeface.DEFAULT_BOLD);
        runButton.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        runButton.setBackground(makeRounded(ACCENT_CYAN, ACCENT_CYAN, 10));
        runButton.setPadding(dp(14), dp(10), dp(14), dp(10));
        runButton.setOnClickListener(v -> runFullSuite());
        root.addView(runButton);

        // Tabs
        HorizontalScrollView tabScroll = new HorizontalScrollView(this);
        tabScroll.setHorizontalScrollBarEnabled(false);
        tabScroll.setPadding(0, dp(12), 0, dp(10));
        LinearLayout tabRow = new LinearLayout(this);
        tabRow.setOrientation(LinearLayout.HORIZONTAL);
        String[] labels = {"Overview", "GPU Bench", "NPU ENN", "Compiler"};
        for (int i = 0; i < 4; i++) {
            final int idx = i;
            Button b = new Button(this);
            b.setText(labels[i]);
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            b.setPadding(dp(14), dp(6), dp(14), dp(6));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.rightMargin = dp(8);
            b.setLayoutParams(lp);
            b.setOnClickListener(v -> {
                activeTab = idx;
                styleTabs();
                renderContent();
            });
            tabButtons[i] = b;
            tabRow.addView(b);
        }
        tabScroll.addView(tabRow);
        root.addView(tabScroll);
        styleTabs();

        ScrollView scroll = new ScrollView(this);
        scroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        contentStack = new LinearLayout(this);
        contentStack.setOrientation(LinearLayout.VERTICAL);
        scroll.addView(contentStack);
        root.addView(scroll);

        setContentView(root);
        runFullSuite();
    }

    private void runFullSuite() {
        if (suiteRunning) return;
        suiteRunning = true;
        runButton.setEnabled(false);
        statusBanner.setTextColor(ACCENT_AMBER);
        statusBanner.setText("Running Vulkan, OpenCL, ENN NPU & Compiler benchmarks...");

        executor.execute(() -> {
            try {
                String probeRaw = ExyNovaNative.nativeProbeAllJson();
                String gpuRaw = ExyNovaNative.nativeRunGpuBenchJson(256, 10);
                String npuRaw = ExyNovaNative.nativeRunNpuTestJson(DEFAULT_NNC);
                String compRaw = ExyNovaNative.nativeRunCompilerDemoJson();

                probeJson = new JSONObject(probeRaw);
                gpuJson = new JSONObject(gpuRaw);
                npuJson = new JSONObject(npuRaw);
                compilerJson = new JSONObject(compRaw);

                JSONObject report = new JSONObject();
                report.put("device_model", Build.MODEL);
                report.put("android_sdk", Build.VERSION.SDK_INT);
                report.put("sdk_version", ExyNovaNative.nativeVersion());
                report.put("probe", probeJson);
                report.put("gpu_bench", gpuJson);
                report.put("npu_test", npuJson);
                report.put("compiler_demo", compilerJson);

                String reportStr = report.toString(2);
                Log.i(TAG, "REPORT_START\n" + report.toString() + "\nREPORT_END");

                File outDir = getExternalFilesDir(null);
                if (outDir != null) {
                    File outFile = new File(outDir, "exynova_app_report.json");
                    try (FileWriter fw = new FileWriter(outFile)) {
                        fw.write(reportStr);
                    }
                    Log.i(TAG, "Saved JSON report to " + outFile.getAbsolutePath());
                }

                runOnUiThread(() -> {
                    suiteRunning = false;
                    runButton.setEnabled(true);
                    statusBanner.setTextColor(ACCENT_GREEN);
                    statusBanner.setText("Suite complete · Live device telemetry updated");
                    renderContent();
                });
            } catch (Throwable t) {
                Log.e(TAG, "Suite failed", t);
                runOnUiThread(() -> {
                    suiteRunning = false;
                    runButton.setEnabled(true);
                    statusBanner.setTextColor(ACCENT_RED);
                    statusBanner.setText("Error: " + t.getMessage());
                });
            }
        });
    }

    private void renderContent() {
        contentStack.removeAllViews();
        if (probeJson == null) return;

        if (activeTab == 0) {
            renderOverview();
        } else if (activeTab == 1) {
            renderGpu();
        } else if (activeTab == 2) {
            renderNpu();
        } else {
            renderCompiler();
        }
    }

    private void renderOverview() {
        JSONArray backends = probeJson.optJSONArray("backends");
        if (backends != null) {
            LinearLayout card = addCard("Hardware Backends (Live Probe)");
            for (int i = 0; i < backends.length(); i++) {
                JSONObject b = backends.optJSONObject(i);
                if (b == null) continue;
                String kind = b.optString("kind");
                String st = b.optString("status");
                String dev = b.optString("device");
                String det = b.optString("details");
                int color = statusColor(st);
                addKvRow(card, kind, st + (dev.isEmpty() ? "" : " · " + dev), color);
                if (!det.isEmpty() && !det.equals(dev)) {
                    addSubNote(card, det);
                }
            }
        }

        JSONObject ocl = probeJson.optJSONObject("opencl");
        if (ocl != null) {
            LinearLayout card = addCard("OpenCL Probe (Xclipse 540)");
            addKvRow(card, "libOpenCL.so", ocl.optBoolean("loaded") ? "LOADED" : "MISSING",
                    ocl.optBoolean("loaded") ? ACCENT_GREEN : ACCENT_RED);
            addKvRow(card, "Platforms / GPUs",
                    ocl.optInt("platforms") + " / " + ocl.optInt("gpus"), ACCENT_CYAN);
            addKvRow(card, "Device", ocl.optString("device_name", "-"), TEXT_PRIMARY);
            addKvRow(card, "Driver", ocl.optString("driver_version", "-"), TEXT_MUTED);
            if (!ocl.optString("error").isEmpty()) {
                addSubNote(card, ocl.optString("error"));
            }
        }

        JSONObject nnapi = probeJson.optJSONObject("nnapi");
        if (nnapi != null) {
            LinearLayout card = addCard("NNAPI Status (Android " + Build.VERSION.SDK_INT + ")");
            addKvRow(card, "Device Count", String.valueOf(nnapi.optInt("device_count")), TEXT_PRIMARY);
            addKvRow(card, "First Device", nnapi.optString("first_device", "none"), TEXT_MUTED);
        }
    }

    private void renderGpu() {
        JSONObject vk = probeJson.optJSONObject("vulkan");
        if (vk != null) {
            LinearLayout card = addCard("Xclipse 540 Vulkan Capabilities");
            addKvRow(card, "Device", vk.optString("device"), ACCENT_CYAN);
            addKvRow(card, "Driver", vk.optString("driver_info"), TEXT_PRIMARY);
            addKvRow(card, "Subgroup / Shared Mem",
                    vk.optInt("subgroup_size") + " / " + vk.optInt("shared_mem_bytes") + " B", TEXT_PRIMARY);
            addKvRow(card, "Device Local RAM", vk.optString("device_mem_mb") + " MiB", ACCENT_GREEN);
            addKvRow(card, "Extensions", String.valueOf(vk.optInt("extensions")), TEXT_MUTED);
        }
        if (gpuJson != null) {
            LinearLayout card = addCard("MatMul 256x256 FP32 Benchmark");
            if (gpuJson.optBoolean("ok")) {
                addKvRow(card, "Vulkan GPU P50",
                        String.format("%.2f us (%.2f GFLOPS)",
                                gpuJson.optDouble("gpu_p50_us"), gpuJson.optDouble("gpu_gflops")),
                        ACCENT_GREEN);
                addKvRow(card, "Vulkan GPU P95",
                        String.format("%.2f us", gpuJson.optDouble("gpu_p95_us")), ACCENT_CYAN);
                addKvRow(card, "CPU Reference",
                        String.format("%.2f us (%.3f GFLOPS)",
                                gpuJson.optDouble("cpu_us"), gpuJson.optDouble("cpu_gflops")),
                        TEXT_PRIMARY);
                addKvRow(card, "Speedup vs CPU",
                        String.format("%.2fx", gpuJson.optDouble("speedup")), ACCENT_CYAN);
                addKvRow(card, "Max Abs Error",
                        String.format("%.3e", gpuJson.optDouble("max_abs_err")), ACCENT_GREEN);
            } else {
                addKvRow(card, "Error", gpuJson.optString("error"), ACCENT_RED);
            }
        }
    }

    private void renderNpu() {
        if (npuJson == null) return;
        LinearLayout card = addCard("Samsung ENN NPU Lab (App Domain)");
        boolean init = npuJson.optBoolean("initialized");
        addKvRow(card, "ENN Version", npuJson.optString("version", "-"), TEXT_PRIMARY);
        addKvRow(card, "EnnInitialize()", init ? "SUCCESS (0)" : "FAILED (" + npuJson.optInt("init_code") + ")",
                init ? ACCENT_GREEN : ACCENT_RED);
        addKvRow(card, "Status", npuJson.optString("probe_status"),
                statusColor(npuJson.optString("probe_status")));
        if (!npuJson.optString("probe_error").isEmpty()) {
            addSubNote(card, npuJson.optString("probe_error"));
        }
        if (init) {
            addKvRow(card, "Model Opened",
                    npuJson.optBoolean("opened") + " (" + npuJson.optDouble("open_ms") + " ms)",
                    npuJson.optBoolean("opened") ? ACCENT_GREEN : ACCENT_RED);
            addKvRow(card, "Buffers Allocated", String.valueOf(npuJson.optBoolean("buffers_allocated")), TEXT_PRIMARY);
            addKvRow(card, "Executed",
                    npuJson.optBoolean("executed") + " (" + npuJson.optDouble("exec_ms") + " ms)",
                    npuJson.optBoolean("executed") ? ACCENT_GREEN : ACCENT_RED);
            addKvRow(card, "Return Code",
                    npuJson.optString("ret_name") + " (" + npuJson.optInt("ret_code") + ")", TEXT_MUTED);
            addKvRow(card, "Output NonZero / FNV1a",
                    npuJson.optBoolean("out_nonzero") + " / 0x" + npuJson.optString("out_fnv1a"), ACCENT_CYAN);
            if (!npuJson.optString("run_error").isEmpty()) {
                addSubNote(card, npuJson.optString("run_error"));
            }
        }
    }

    private void renderCompiler() {
        if (compilerJson == null) return;
        LinearLayout card = addCard("ExyNova IR v1 · Heterogeneous Execution");
        boolean ok = compilerJson.optBoolean("ok");
        addKvRow(card, "Execution Status", ok ? "PASS" : "FAIL", ok ? ACCENT_GREEN : ACCENT_RED);
        addKvRow(card, "Total Graph Latency", compilerJson.optDouble("total_us") + " us", ACCENT_CYAN);
        addKvRow(card, "Any Fallback", String.valueOf(compilerJson.optBoolean("any_fallback")), TEXT_MUTED);
        JSONArray traces = compilerJson.optJSONArray("traces");
        if (traces != null) {
            for (int i = 0; i < traces.length(); i++) {
                JSONObject t = traces.optJSONObject(i);
                if (t == null) continue;
                addKvRow(card, t.optString("node"),
                        t.optString("actual") + " · " + t.optDouble("us") + " us",
                        t.optString("actual").contains("GPU") ? ACCENT_GREEN : ACCENT_CYAN);
            }
        }
    }

    private LinearLayout addCard(String heading) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(makeRounded(BG_CARD, BORDER_SUBTLE, 12));
        card.setPadding(dp(14), dp(12), dp(14), dp(12));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(12);
        card.setLayoutParams(lp);

        TextView h = new TextView(this);
        h.setText(heading.toUpperCase());
        h.setTextColor(ACCENT_CYAN);
        h.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        h.setTypeface(Typeface.DEFAULT_BOLD);
        h.setLetterSpacing(0.08f);
        h.setPadding(0, 0, 0, dp(8));
        card.addView(h);
        contentStack.addView(card);
        return card;
    }

    private void addKvRow(LinearLayout card, String k, String v, int valueColor) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(4), 0, dp(4));

        TextView keyTv = new TextView(this);
        keyTv.setText(k);
        keyTv.setTextColor(TEXT_MUTED);
        keyTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        keyTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.9f));

        TextView valTv = new TextView(this);
        valTv.setText(v);
        valTv.setTextColor(valueColor);
        valTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        valTv.setTypeface(Typeface.MONOSPACE);
        valTv.setGravity(Gravity.END);
        valTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.3f));

        row.addView(keyTv);
        row.addView(valTv);
        card.addView(row);
    }

    private void addSubNote(LinearLayout card, String note) {
        TextView tv = new TextView(this);
        tv.setText(note);
        tv.setTextColor(TEXT_MUTED);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        tv.setTypeface(Typeface.MONOSPACE);
        tv.setBackgroundColor(BG_CARD_ALT);
        tv.setPadding(dp(8), dp(4), dp(8), dp(4));
        card.addView(tv);
    }

    private TextView makePill(String text, int color) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(color);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setBackground(makeRounded(BG_CARD, color, 16));
        tv.setPadding(dp(10), dp(4), dp(10), dp(4));
        return tv;
    }

    private void styleTabs() {
        for (int i = 0; i < 4; i++) {
            boolean sel = (i == activeTab);
            tabButtons[i].setTextColor(sel ? BG_CANVAS : TEXT_MUTED);
            tabButtons[i].setBackground(makeRounded(sel ? ACCENT_CYAN : BG_CARD,
                    sel ? ACCENT_CYAN : BORDER_SUBTLE, 8));
        }
    }

    private int statusColor(String st) {
        if ("EXECUTION_VERIFIED".equals(st) || "INITIALIZED".equals(st)) return ACCENT_GREEN;
        if ("EXPERIMENTAL".equals(st) || "DETECTED".equals(st) || "ACCESSIBLE".equals(st)) return ACCENT_AMBER;
        if ("ACCESS_DENIED".equals(st) || "UNSUPPORTED".equals(st)) return ACCENT_RED;
        return TEXT_PRIMARY;
    }

    private GradientDrawable makeRounded(int fill, int stroke, int radiusDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fill);
        gd.setStroke(dp(1), stroke);
        gd.setCornerRadius(dp(radiusDp));
        return gd;
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }
}
