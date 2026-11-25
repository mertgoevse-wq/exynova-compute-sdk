package com.exynova.lab;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.text.InputType;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;
import android.view.animation.AlphaAnimation;
import android.view.animation.AnimationSet;
import android.view.animation.DecelerateInterpolator;
import android.view.animation.TranslateAnimation;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "ExyNovaLab";
    private static final String PREFS_NAME = "exynova_lab_v3_prefs";
    private static final String DEFAULT_NNC =
            "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    private static final String DEFAULT_TFLITE = "/vendor/etc/mlcata.tflite";

    private static final int ACCENT_GREEN = Color.parseColor("#10B981");
    private static final int ACCENT_AMBER = Color.parseColor("#F59E0B");
    private static final int ACCENT_RED = Color.parseColor("#EF4444");
    private static final int ACCENT_VIOLET = Color.parseColor("#A78BFA");

    private static final class PersonaTheme {
        final String id, label, subtitle;
        final int canvasBg, topBarBg, topBarBg2, surfaceBg, surfaceAltBg, border;
        final int userBubbleBg, assistantBubbleBg, composerBg, accent, textPrimary, textMuted;
        final boolean serifHeader, monospaceAll, pillComposer, showThoughtBlock, showStepBadge, terminalPrompt;

        PersonaTheme(String id, String label, String subtitle,
                     String canvasBg, String topBarBg, String topBarBg2,
                     String surfaceBg, String surfaceAltBg, String border,
                     String userBubbleBg, String assistantBubbleBg, String composerBg,
                     String accent, String textPrimary, String textMuted,
                     boolean serifHeader, boolean monospaceAll, boolean pillComposer,
                     boolean showThoughtBlock, boolean showStepBadge, boolean terminalPrompt) {
            this.id = id;
            this.label = label;
            this.subtitle = subtitle;
            this.canvasBg = Color.parseColor(canvasBg);
            this.topBarBg = Color.parseColor(topBarBg);
            this.topBarBg2 = Color.parseColor(topBarBg2);
            this.surfaceBg = Color.parseColor(surfaceBg);
            this.surfaceAltBg = Color.parseColor(surfaceAltBg);
            this.border = Color.parseColor(border);
            this.userBubbleBg = Color.parseColor(userBubbleBg);
            this.assistantBubbleBg = Color.parseColor(assistantBubbleBg);
            this.composerBg = Color.parseColor(composerBg);
            this.accent = Color.parseColor(accent);
            this.textPrimary = Color.parseColor(textPrimary);
            this.textMuted = Color.parseColor(textMuted);
            this.serifHeader = serifHeader;
            this.monospaceAll = monospaceAll;
            this.pillComposer = pillComposer;
            this.showThoughtBlock = showThoughtBlock;
            this.showStepBadge = showStepBadge;
            this.terminalPrompt = terminalPrompt;
        }
    }

    private static final PersonaTheme[] PERSONAS = {
            new PersonaTheme("codex", "Codex", "ChatGPT Neutral Grey Mobile",
                    "#1C1C1C", "#141414", "#232323", "#262626", "#181818", "#3A3A3A",
                    "#2F2F2F", "#242424", "#2E2E2E", "#10A37F", "#F3F4F6", "#9CA3AF",
                    false, false, true, false, false, false),
            new PersonaTheme("claude", "Claude Code", "Warm Anthropic Terracotta",
                    "#181613", "#201D18", "#29241D", "#25211C", "#1B1814", "#3E362D",
                    "#302A22", "#25211C", "#27231E", "#D97757", "#F5EFE6", "#B6ADA0",
                    true, false, false, false, false, false),
            new PersonaTheme("deepseek", "DeepSeek", "Deep Navy Reasoning UI",
                    "#090E1C", "#070B16", "#101B36", "#131F3B", "#0D1529", "#243660",
                    "#1A2A4F", "#131F3B", "#131F3B", "#5B7BFF", "#EBF0FF", "#94A7D6",
                    false, false, false, true, false, false),
            new PersonaTheme("antigravity", "Antigravity", "Obsidian Cyber Neon",
                    "#070B11", "#05080D", "#0E1824", "#101925", "#0B121B", "#1F3044",
                    "#122434", "#101925", "#101925", "#00E5FF", "#F1F5F9", "#94A3B8",
                    false, false, false, false, true, false),
            new PersonaTheme("freebuff", "Freebuff CLI", "Phosphor Retro Terminal",
                    "#060B06", "#040804", "#0C180C", "#0D180D", "#081008", "#1C3B1C",
                    "#112511", "#0D180D", "#0D180D", "#22C55E", "#DCFCE7", "#86EFAC",
                    false, true, false, false, false, true)
    };

    private static final class SkillItem {
        String id, name, category, summary, promptInjection;
        boolean enabled, custom;

        SkillItem(String id, String name, String category, String summary,
                  String promptInjection, boolean enabled, boolean custom) {
            this.id = id;
            this.name = name;
            this.category = category;
            this.summary = summary;
            this.promptInjection = promptInjection;
            this.enabled = enabled;
            this.custom = custom;
        }
    }

    private static final class ChatMessage {
        final boolean isUser;
        final String modeLabel, thought, stepBadge, body, meta;

        ChatMessage(boolean isUser, String modeLabel, String thought,
                    String stepBadge, String body, String meta) {
            this.isUser = isUser;
            this.modeLabel = modeLabel;
            this.thought = thought;
            this.stepBadge = stepBadge;
            this.body = body;
            this.meta = meta;
        }
    }

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private SharedPreferences prefs;

    // Navigation & State
    private boolean proMode = false;
    private int activeTab = 0; // 0=Chat, 1=Flappy AI, 2=HF Models, 3=Converter, 4=Skills, 5=Hardware, 6=Quant, 7=NPU/IR
    private int activePersonaIdx = 3;
    private boolean chatUseGateway = false;
    private boolean chatHybridNpu = true;
    private int selectedQuantType = 2; // 2=Q4_0, 1=Q8_0, 3=FP16
    private String selectedModelPath = "";
    private String hfFilter = "ALL";

    private boolean suiteRunning = false;
    private boolean chatBusy = false;
    private boolean convertBusy = false;
    private boolean flappyBenchBusy = false;
    private String downloadStatusText = "";

    // Views
    private LinearLayout rootLayout, topHeaderBox, tabRow, contentStack;
    private TextView appTitleTv, appSubTv, hwStatusPill, statusBanner, pulseDot;
    private Button modeSimpleBtn, modeProBtn, runButton;
    private final Button[] tabButtons = new Button[8];
    private ScrollView mainScroll;
    private EditText chatComposerEt;
    private FlappyBirdView flappyView;
    private TextView flappyHudTv;

    // Chat / Converter / Skills
    private final List<ChatMessage> chatMessages = new ArrayList<>();
    private String chatDraft = "";
    private String converterInPath = DEFAULT_TFLITE;
    private String converterOutPath = "";
    private boolean converterRunOnNpu = true;
    private final List<SkillItem> skills = new ArrayList<>();

    // Live Telemetry JSON
    private JSONObject probeJson, gpuJson, quantJson, npuJson, compilerJson,
            llmBenchJson, flappyBenchJson, convertJson, customEnnJson;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        activePersonaIdx = Math.max(0, Math.min(PERSONAS.length - 1, prefs.getInt("persona_idx", 3)));
        proMode = prefs.getBoolean("pro_mode", false);
        chatUseGateway = prefs.getBoolean("chat_use_gateway", false);
        selectedQuantType = prefs.getInt("llm_quant_type", 2);

        File extDir = getExternalFilesDir(null);
        converterOutPath = extDir != null
                ? new File(extDir, "converted_add.nnc").getAbsolutePath()
                : "/data/local/tmp/converted_add.nnc";
        selectedModelPath = findBestLocalModelPath();

        loadSkills();
        seedInitialChat();

        getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        buildShellUi();
        applyPersonaTheme();
        renderTabBar();
        renderContent(false);
        runFullSuite();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (flappyView != null) flappyView.release();
        executor.shutdownNow();
    }

    private PersonaTheme theme() {
        return PERSONAS[activePersonaIdx];
    }

    private File modelsDir() {
        File ext = getExternalFilesDir(null);
        File dir = new File(ext != null ? ext : getFilesDir(), "models");
        if (!dir.exists()) dir.mkdirs();
        return dir;
    }

    private List<File> listLocalExyllmModels() {
        List<File> found = new ArrayList<>();
        File[] files = modelsDir().listFiles();
        if (files != null) {
            for (File f : files) {
                if (f.isFile() && f.getName().endsWith(".exyllm") && f.length() > 1024) {
                    found.add(f);
                }
            }
        }
        return found;
    }

    private String findBestLocalModelPath() {
        List<File> models = listLocalExyllmModels();
        for (File f : models) {
            if (f.getName().contains("q4_0")) return f.getAbsolutePath();
        }
        return models.isEmpty() ? "" : models.get(0).getAbsolutePath();
    }

    private void buildShellUi() {
        rootLayout = new LinearLayout(this);
        rootLayout.setOrientation(LinearLayout.VERTICAL);
        rootLayout.setPadding(dp(12), dp(10), dp(12), dp(8));

        topHeaderBox = new LinearLayout(this);
        topHeaderBox.setOrientation(LinearLayout.VERTICAL);
        topHeaderBox.setPadding(dp(13), dp(11), dp(13), dp(11));

        LinearLayout headerRow = new LinearLayout(this);
        headerRow.setOrientation(LinearLayout.HORIZONTAL);
        headerRow.setGravity(Gravity.CENTER_VERTICAL);

        pulseDot = new TextView(this);
        pulseDot.setText("●");
        pulseDot.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        pulseDot.setPadding(0, 0, dp(8), 0);
        headerRow.addView(pulseDot);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        appTitleTv = new TextView(this);
        appTitleTv.setText("EXYNOVA LAB v3");
        appTitleTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        appTitleTv.setLetterSpacing(0.06f);

        appSubTv = new TextView(this);
        appSubTv.setText(Build.MODEL + " · Exynos 1580 (S5E8855) · Xclipse 540");
        appSubTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        titleCol.addView(appTitleTv);
        titleCol.addView(appSubTv);

        LinearLayout modeToggleBox = new LinearLayout(this);
        modeToggleBox.setOrientation(LinearLayout.HORIZONTAL);
        modeToggleBox.setGravity(Gravity.CENTER_VERTICAL);

        modeSimpleBtn = makeCompactBtn("EINFACH", v -> setAppMode(false));
        modeProBtn = makeCompactBtn("PRO", v -> setAppMode(true));
        LinearLayout.LayoutParams mp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        mp.rightMargin = dp(4);
        modeSimpleBtn.setLayoutParams(mp);

        modeToggleBox.addView(modeSimpleBtn);
        modeToggleBox.addView(modeProBtn);
        headerRow.addView(titleCol);
        headerRow.addView(modeToggleBox);
        topHeaderBox.addView(headerRow);

        LinearLayout pillRow = new LinearLayout(this);
        pillRow.setOrientation(LinearLayout.HORIZONTAL);
        pillRow.setGravity(Gravity.CENTER_VERTICAL);
        pillRow.setPadding(0, dp(8), 0, 0);

        hwStatusPill = new TextView(this);
        hwStatusPill.setText("Probing Xclipse 540 & ENN 2.3.30...");
        hwStatusPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        hwStatusPill.setTypeface(Typeface.MONOSPACE);
        hwStatusPill.setPadding(dp(10), dp(5), dp(10), dp(5));
        LinearLayout.LayoutParams hp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        hp.rightMargin = dp(8);
        hwStatusPill.setLayoutParams(hp);

        runButton = makeCompactBtn("RUN SUITE", v -> runFullSuite());
        runButton.setTypeface(Typeface.DEFAULT_BOLD);
        runButton.setPadding(dp(12), dp(6), dp(12), dp(6));

        pillRow.addView(hwStatusPill);
        pillRow.addView(runButton);
        topHeaderBox.addView(pillRow);
        rootLayout.addView(topHeaderBox);

        statusBanner = new TextView(this);
        statusBanner.setText("Starte Live-Hardware-Tests...");
        statusBanner.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        statusBanner.setPadding(dp(4), dp(5), dp(4), dp(3));
        rootLayout.addView(statusBanner);

        // Tabs bar
        HorizontalScrollView tabScroll = new HorizontalScrollView(this);
        tabScroll.setHorizontalScrollBarEnabled(false);
        tabScroll.setPadding(0, dp(3), 0, dp(8));
        tabRow = new LinearLayout(this);
        tabRow.setOrientation(LinearLayout.HORIZONTAL);

        String[] labels = {
                "Chat", "Flappy AI", "HF Modelle", "Übersetzer", "Skills",
                "Hardware", "Quant-Bench", "NPU & IR"
        };
        for (int i = 0; i < labels.length; i++) {
            final int idx = i;
            Button b = makeCompactBtn(labels[i], v -> {
                saveDraftIfNeeded();
                activeTab = idx;
                styleTabs();
                renderContent(true);
            });
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            b.setPadding(dp(12), dp(7), dp(12), dp(7));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.rightMargin = dp(6);
            b.setLayoutParams(lp);
            tabButtons[i] = b;
            tabRow.addView(b);
        }
        tabScroll.addView(tabRow);
        rootLayout.addView(tabScroll);

        mainScroll = new ScrollView(this);
        mainScroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        mainScroll.setFillViewport(true);
        contentStack = new LinearLayout(this);
        contentStack.setOrientation(LinearLayout.VERTICAL);
        mainScroll.addView(contentStack);
        rootLayout.addView(mainScroll);

        setContentView(rootLayout);
    }

    private void setAppMode(boolean isPro) {
        saveDraftIfNeeded();
        proMode = isPro;
        prefs.edit().putBoolean("pro_mode", proMode).apply();
        if (!proMode && activeTab > 4) {
            activeTab = 0;
        }
        renderTabBar();
        applyPersonaTheme();
        renderContent(true);
    }

    private void renderTabBar() {
        for (int i = 0; i < tabButtons.length; i++) {
            tabButtons[i].setVisibility((proMode || i < 5) ? View.VISIBLE : View.GONE);
        }
        styleTabs();
    }

    private void applyPersonaTheme() {
        PersonaTheme t = theme();
        Window w = getWindow();
        w.setStatusBarColor(t.topBarBg);
        w.setNavigationBarColor(t.canvasBg);

        rootLayout.setBackgroundColor(t.canvasBg);
        topHeaderBox.setBackground(makeGradientCard(t.topBarBg, t.topBarBg2, t.border, 14));

        pulseDot.setTextColor(suiteRunning ? ACCENT_AMBER : ACCENT_GREEN);
        appTitleTv.setTextColor(t.textPrimary);
        appTitleTv.setTypeface(t.serifHeader ? Typeface.SERIF : (t.monospaceAll ? Typeface.MONOSPACE : Typeface.DEFAULT_BOLD), Typeface.BOLD);
        appSubTv.setTextColor(t.textMuted);

        hwStatusPill.setTextColor(t.accent);
        hwStatusPill.setBackground(makeRounded(t.surfaceAltBg, t.border, 16));

        modeSimpleBtn.setTextColor(!proMode ? t.canvasBg : t.textMuted);
        modeSimpleBtn.setBackground(makeRounded(!proMode ? t.accent : t.surfaceBg, !proMode ? t.accent : t.border, 10));
        modeProBtn.setTextColor(proMode ? t.canvasBg : t.textMuted);
        modeProBtn.setBackground(makeRounded(proMode ? t.accent : t.surfaceBg, proMode ? t.accent : t.border, 10));

        runButton.setTextColor(t.canvasBg);
        runButton.setBackground(makeRounded(t.accent, t.accent, 10));
        statusBanner.setTextColor(suiteRunning ? ACCENT_AMBER : (probeJson != null ? ACCENT_GREEN : t.accent));
        styleTabs();
    }

    private void styleTabs() {
        PersonaTheme t = theme();
        for (int i = 0; i < tabButtons.length; i++) {
            boolean sel = (i == activeTab);
            tabButtons[i].setTextColor(sel ? t.canvasBg : t.textMuted);
            tabButtons[i].setTypeface(t.monospaceAll ? Typeface.MONOSPACE : Typeface.DEFAULT_BOLD);
            tabButtons[i].setBackground(makeRounded(sel ? t.accent : t.surfaceBg, sel ? t.accent : t.border, 11));
        }
    }

    private void saveDraftIfNeeded() {
        if (chatComposerEt != null) {
            chatDraft = chatComposerEt.getText().toString();
        }
    }

    private void animateIn(View v) {
        AnimationSet set = new AnimationSet(true);
        AlphaAnimation fade = new AlphaAnimation(0.0f, 1.0f);
        fade.setDuration(190);
        TranslateAnimation slide = new TranslateAnimation(0, 0, dp(10), 0);
        slide.setDuration(190);
        set.setInterpolator(new DecelerateInterpolator());
        set.addAnimation(fade);
        set.addAnimation(slide);
        v.startAnimation(set);
    }

    // -------------------------------------------------------------------------
    // Full Hardware Suite
    // -------------------------------------------------------------------------
    private void runFullSuite() {
        if (suiteRunning) return;
        suiteRunning = true;
        runButton.setEnabled(false);
        pulseDot.setTextColor(ACCENT_AMBER);
        statusBanner.setTextColor(ACCENT_AMBER);
        statusBanner.setText("Messe Xclipse 540 (Q4/Q8/FP16/FP32), ENN NPU, Flappy 4-Modi & LLM...");

        executor.execute(() -> {
            try {
                String probeRaw = ExyNovaNative.nativeProbeAllJson();
                String gpuRaw = ExyNovaNative.nativeRunGpuBenchJson(256, 10);
                String quantRaw = ExyNovaNative.nativeRunQuantBenchJson(512, 512, 12);
                String npuRaw = ExyNovaNative.nativeRunNpuTestJson(DEFAULT_NNC);
                String flappyRaw = ExyNovaNative.nativeBenchFlappyAllModesJson(50, DEFAULT_NNC);
                String compRaw = ExyNovaNative.nativeRunCompilerDemoJson();

                selectedModelPath = findBestLocalModelPath();
                String llmRaw = ExyNovaNative.nativeRunLlmModelJson(
                        selectedModelPath, "Once upon a time", 32, 0.0f, selectedQuantType, true);
                String customEnnRaw = ExyNovaNative.nativeTestEnnCustomGraphsJson(modelsDir().getAbsolutePath());

                File outDir = getExternalFilesDir(null);
                String convOut = outDir != null
                        ? new File(outDir, "converted_add.nnc").getAbsolutePath()
                        : "/data/local/tmp/converted_add.nnc";
                String convRaw = ExyNovaNative.nativeConvertTfliteToNncJson(DEFAULT_TFLITE, convOut, true);

                probeJson = safeParseJson(probeRaw);
                gpuJson = safeParseJson(gpuRaw);
                quantJson = safeParseJson(quantRaw);
                npuJson = safeParseJson(npuRaw);
                flappyBenchJson = safeParseJson(flappyRaw);
                compilerJson = safeParseJson(compRaw);
                customEnnJson = safeParseJson(customEnnRaw);
                llmBenchJson = safeParseJson(llmRaw);
                convertJson = safeParseJson(convRaw);

                JSONObject report = new JSONObject();
                report.put("device_model", Build.MODEL);
                report.put("android_sdk", Build.VERSION.SDK_INT);
                report.put("sdk_version", ExyNovaNative.nativeVersion());
                report.put("probe", probeJson);
                report.put("gpu_bench", gpuJson);
                report.put("quant_bench", quantJson);
                report.put("npu_test", npuJson);
                report.put("enn_custom_graphs", customEnnJson);
                report.put("flappy_4modes", flappyBenchJson);
                report.put("compiler_demo", compilerJson);
                report.put("llm_bench", llmBenchJson);
                report.put("tflite_to_nnc", convertJson);

                String reportStr = report.toString(2);
                Log.i(TAG, "REPORT_START\n" + report.toString() + "\nREPORT_END");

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
                    pulseDot.setTextColor(ACCENT_GREEN);
                    statusBanner.setTextColor(ACCENT_GREEN);
                    statusBanner.setText("Suite fertig · Alle Live-Messwerte vom Galaxy A56 aktualisiert");
                    updateHwPill();
                    renderContent(false);
                });
            } catch (Throwable t) {
                Log.e(TAG, "Suite failed", t);
                runOnUiThread(() -> {
                    suiteRunning = false;
                    runButton.setEnabled(true);
                    pulseDot.setTextColor(ACCENT_RED);
                    statusBanner.setTextColor(ACCENT_RED);
                    statusBanner.setText("Fehler: " + t.getMessage());
                });
            }
        });
    }

    private void updateHwPill() {
        if (probeJson == null) return;
        JSONObject vk = probeJson.optJSONObject("vulkan");
        JSONObject enn = probeJson.optJSONObject("enn");
        String gpuName = vk != null ? vk.optString("device", "Xclipse 540").replace("Samsung ", "") : "GPU";
        String ennVer = (enn != null && enn.optBoolean("initialized")) ? "ENN OK" : "ENN off";
        String gflops = (gpuJson != null && gpuJson.optBoolean("ok"))
                ? String.format(Locale.US, " · %.1f GF", gpuJson.optDouble("gpu_gflops"))
                : "";
        hwStatusPill.setText(gpuName + " · " + ennVer + gflops);
    }

    // -------------------------------------------------------------------------
    // Content Router
    // -------------------------------------------------------------------------
    private void renderContent(boolean animate) {
        chatComposerEt = null;
        if (activeTab != 1 && flappyView != null) {
            flappyView.pause();
        }
        contentStack.removeAllViews();

        switch (activeTab) {
            case 0: renderChatTab(); break;
            case 1: renderFlappyTab(); break;
            case 2: renderHfCatalogTab(); break;
            case 3: renderConverterTab(); break;
            case 4: renderSkillsTab(); break;
            case 5: renderOverview(); break;
            case 6: renderQuantBenchTab(); break;
            default: renderNpuAndCompiler(); break;
        }
        if (animate) animateIn(contentStack);
    }

    // -------------------------------------------------------------------------
    // Tab 0: Multi-Persona Harness Chat + Real Local .exyllm Model
    // -------------------------------------------------------------------------
    private void seedInitialChat() {
        chatMessages.add(new ChatMessage(
                false, "On-Device GPU/NPU",
                "Prüfe lokale .exyllm-Modelle, Vulkan Q4_0/Q8_0/FP16 Shader und ENN 2.3.30 NPU.",
                "BEREIT",
                "Willkommen im ExyNova Lab v3! Wähle oben dein Chat-Design (Codex, Claude Code, DeepSeek, Antigravity, Freebuff CLI) oder probiere **Flappy AI** (4 Hardware-Modi) und den **HF-Modellkatalog**.",
                "Skills aktiv: " + countEnabledSkills()));
    }

    private void renderChatTab() {
        PersonaTheme t = theme();

        // Persona pills
        HorizontalScrollView personaScroll = new HorizontalScrollView(this);
        personaScroll.setHorizontalScrollBarEnabled(false);
        personaScroll.setPadding(0, 0, 0, dp(8));
        LinearLayout personaRow = new LinearLayout(this);
        personaRow.setOrientation(LinearLayout.HORIZONTAL);
        for (int i = 0; i < PERSONAS.length; i++) {
            final int pIdx = i;
            PersonaTheme pt = PERSONAS[i];
            boolean sel = (i == activePersonaIdx);
            Button pb = makeCompactBtn(pt.label, v -> {
                saveDraftIfNeeded();
                activePersonaIdx = pIdx;
                prefs.edit().putInt("persona_idx", activePersonaIdx).apply();
                applyPersonaTheme();
                renderContent(true);
            });
            pb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            pb.setTypeface(pt.serifHeader ? Typeface.SERIF : (pt.monospaceAll ? Typeface.MONOSPACE : Typeface.DEFAULT_BOLD));
            pb.setPadding(dp(12), dp(6), dp(12), dp(6));
            pb.setTextColor(sel ? pt.canvasBg : pt.textPrimary);
            pb.setBackground(makeRounded(sel ? pt.accent : pt.surfaceBg, sel ? pt.accent : pt.border, 16));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.rightMargin = dp(6);
            pb.setLayoutParams(lp);
            personaRow.addView(pb);
        }
        personaScroll.addView(personaRow);
        contentStack.addView(personaScroll);

        // Model & Mode card
        LinearLayout modeCard = addCard(t.label + " · " + t.subtitle);

        LinearLayout engineRow = new LinearLayout(this);
        engineRow.setOrientation(LinearLayout.HORIZONTAL);
        engineRow.setPadding(0, dp(2), 0, dp(6));

        Button onDevBtn = makeSmallToggleBtn("Lokal (GPU/NPU)", !chatUseGateway, t);
        onDevBtn.setOnClickListener(v -> {
            chatUseGateway = false;
            prefs.edit().putBoolean("chat_use_gateway", false).apply();
            renderContent(false);
        });
        LinearLayout.LayoutParams e1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        e1.rightMargin = dp(6);
        onDevBtn.setLayoutParams(e1);

        Button gwBtn = makeSmallToggleBtn("Cloud / Gateway", chatUseGateway, t);
        gwBtn.setOnClickListener(v -> {
            chatUseGateway = true;
            prefs.edit().putBoolean("chat_use_gateway", true).apply();
            renderContent(false);
        });
        LinearLayout.LayoutParams e2 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        e2.rightMargin = dp(6);
        gwBtn.setLayoutParams(e2);

        Button cfgBtn = makeCompactBtn("API", v -> showGatewayConfigDialog());
        cfgBtn.setTextColor(t.textPrimary);
        cfgBtn.setBackground(makeRounded(t.surfaceAltBg, t.border, 8));
        cfgBtn.setPadding(dp(10), dp(5), dp(10), dp(5));

        engineRow.addView(onDevBtn);
        engineRow.addView(gwBtn);
        engineRow.addView(cfgBtn);
        modeCard.addView(engineRow);

        if (!chatUseGateway) {
            List<File> locals = listLocalExyllmModels();
            String modelName = selectedModelPath.isEmpty()
                    ? "Eingebautes Demo-TinyLM (kein .exyllm gewählt)"
                    : new File(selectedModelPath).getName();
            addKvRow(modeCard, "Aktives KI-Modell", modelName, t.accent);

            LinearLayout qRow = new LinearLayout(this);
            qRow.setOrientation(LinearLayout.HORIZONTAL);
            qRow.setPadding(0, dp(4), 0, dp(4));
            String[] qNames = {"Q4_0 (4-Bit)", "Q8_0 (8-Bit)", "FP16 (16-Bit)"};
            int[] qCodes = {2, 1, 3};
            for (int i = 0; i < 3; i++) {
                final int qc = qCodes[i];
                Button qb = makeSmallToggleBtn(qNames[i], selectedQuantType == qc, t);
                LinearLayout.LayoutParams qp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
                if (i < 2) qp.rightMargin = dp(5);
                qb.setLayoutParams(qp);
                qb.setOnClickListener(v -> {
                    selectedQuantType = qc;
                    prefs.edit().putInt("llm_quant_type", selectedQuantType).apply();
                    renderContent(false);
                });
                qRow.addView(qb);
            }
            modeCard.addView(qRow);

            LinearLayout actRow = new LinearLayout(this);
            actRow.setOrientation(LinearLayout.HORIZONTAL);
            actRow.setGravity(Gravity.CENTER_VERTICAL);
            actRow.setPadding(0, dp(4), 0, 0);

            CheckBox hybCb = new CheckBox(this);
            hybCb.setText("NPU-Kontext (ENN)");
            hybCb.setChecked(chatHybridNpu);
            hybCb.setTextColor(t.textPrimary);
            hybCb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            hybCb.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            hybCb.setOnCheckedChangeListener((b, c) -> chatHybridNpu = c);

            Button pickModelBtn = makePresetBtn("Modell wählen (" + locals.size() + ")", t);
            pickModelBtn.setOnClickListener(v -> showLocalModelPicker(locals));

            actRow.addView(hybCb);
            actRow.addView(pickModelBtn);
            modeCard.addView(actRow);
        }

        // Chat transcript
        for (ChatMessage msg : chatMessages) {
            contentStack.addView(buildMessageView(msg, t));
        }

        // Composer
        LinearLayout composer = new LinearLayout(this);
        composer.setOrientation(LinearLayout.HORIZONTAL);
        composer.setGravity(Gravity.CENTER_VERTICAL);
        composer.setBackground(makeRounded(t.composerBg, t.border, t.pillComposer ? 24 : 12));
        composer.setPadding(dp(12), dp(6), dp(8), dp(6));
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        clp.topMargin = dp(8);
        clp.bottomMargin = dp(8);
        composer.setLayoutParams(clp);

        if (t.terminalPrompt) {
            TextView pp = new TextView(this);
            pp.setText("freebuff> ");
            pp.setTextColor(t.accent);
            pp.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            pp.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
            composer.addView(pp);
        }

        chatComposerEt = new EditText(this);
        chatComposerEt.setText(chatDraft);
        chatComposerEt.setHint(chatUseGateway ? "Nachricht an Gateway..." : "Prompt an lokales LLM (z.B. Once upon a time)...");
        chatComposerEt.setHintTextColor(t.textMuted);
        chatComposerEt.setTextColor(t.textPrimary);
        chatComposerEt.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        chatComposerEt.setBackgroundColor(Color.TRANSPARENT);
        chatComposerEt.setMaxLines(4);
        chatComposerEt.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        Button sendBtn = makeCompactBtn(chatBusy ? "..." : "SENDEN", v -> sendChatPrompt());
        sendBtn.setEnabled(!chatBusy);
        sendBtn.setTextColor(t.canvasBg);
        sendBtn.setBackground(makeRounded(t.accent, t.accent, t.pillComposer ? 18 : 8));
        sendBtn.setPadding(dp(14), dp(8), dp(14), dp(8));

        composer.addView(chatComposerEt);
        composer.addView(sendBtn);
        contentStack.addView(composer);
    }

    private void showLocalModelPicker(List<File> locals) {
        List<String> names = new ArrayList<>();
        names.add("Demo TinyLM (eingebaut, gewähltes Q4/Q8/FP16)");
        for (File f : locals) {
            names.add(String.format(Locale.US, "%s (%.1f MB)", f.getName(), f.length() / (1024.0 * 1024.0)));
        }
        new AlertDialog.Builder(this)
                .setTitle("Lokales .exyllm Modell wählen")
                .setItems(names.toArray(new String[0]), (d, which) -> {
                    selectedModelPath = (which == 0) ? "" : locals.get(which - 1).getAbsolutePath();
                    renderContent(false);
                })
                .setNeutralButton("Zum HF-Katalog", (d, w) -> {
                    activeTab = 2;
                    styleTabs();
                    renderContent(true);
                })
                .show();
    }

    private void sendChatPrompt() {
        if (chatBusy || chatComposerEt == null) return;
        final String prompt = chatComposerEt.getText().toString().trim();
        if (prompt.isEmpty()) return;

        chatDraft = "";
        chatComposerEt.setText("");
        final PersonaTheme activeP = theme();
        final boolean useGw = chatUseGateway;

        chatMessages.add(new ChatMessage(true, useGw ? "Gateway" : "Lokal GPU/NPU", "", "", prompt, ""));
        chatBusy = true;
        renderContent(false);

        executor.execute(() -> {
            if (!useGw) runOnDeviceChat(prompt, activeP);
            else runGatewayChat(prompt, activeP);
        });
    }

    private void runOnDeviceChat(String prompt, PersonaTheme activeP) {
        String raw;
        try {
            raw = ExyNovaNative.nativeRunLlmModelJson(
                    selectedModelPath, prompt, 40, 0.0f, selectedQuantType, chatHybridNpu);
        } catch (Throwable err) {
            raw = "{\"ok\":false,\"error\":\"" + escapeJsonStr(err.toString()) + "\"}";
        }
        JSONObject res = safeParseJson(raw);
        llmBenchJson = res;

        boolean ok = res.optBoolean("ok", false);
        double tokS = res.optDouble("tokens_per_sec", 0.0);
        String quant = res.optString("quant", "Q8_0");
        boolean realBpe = res.optBoolean("used_bpe_vocab", false);
        boolean npuCtx = res.optBoolean("npu_context_ok", false);
        double npuMs = res.optDouble("npu_context_ms", 0.0);
        String text = res.optString("text", "");

        String thought = "Quantisierung=" + quant + " · BPE-Tokenizer=" + realBpe
                + " · NPU-Vorlauf=" + (npuCtx ? String.format(Locale.US, "%.2f ms", npuMs) : "aus")
                + " · Dim=" + res.optInt("dim") + " · Layer=" + res.optInt("layers");
        String body = !ok
                ? "Fehler: " + res.optString("error", raw)
                : (text + "\n\n```json\n" + String.format(Locale.US,
                        "{\n  \"quant\": \"%s\",\n  \"tok_s\": %.2f,\n  \"prefill_ms\": %.1f,\n  \"decode_ms\": %.1f,\n  \"npu_ctx_ms\": %.2f,\n  \"bpe_vocab\": %s\n}",
                        quant, tokS, res.optDouble("prefill_ms"), res.optDouble("decode_ms"), npuMs, realBpe) + "\n```");
        String meta = String.format(Locale.US, "%.2f tok/s · %s · %.1f MB · Skills: %d",
                tokS, quant, res.optDouble("model_mb"), countEnabledSkills());

        ChatMessage reply = new ChatMessage(false, quant + (npuCtx ? "+NPU" : ""),
                thought, String.format(Locale.US, "%s · %.1f tok/s", quant, tokS), body, meta);

        runOnUiThread(() -> {
            chatBusy = false;
            chatMessages.add(reply);
            renderContent(false);
            mainScroll.post(() -> mainScroll.fullScroll(View.FOCUS_DOWN));
        });
    }

    // -------------------------------------------------------------------------
    // Tab 1: Playable 4-Mode Flappy Bird AI + Benchmark
    // -------------------------------------------------------------------------
    private void renderFlappyTab() {
        PersonaTheme t = theme();

        LinearLayout infoCard = addCard("Flappy Bird KI — 4 Hardware-Modi Live auf Exynos 1580");
        if (!proMode) {
            TextView expl = new TextView(this);
            expl.setText("Spiele selbst durch Tippen oder schalte den KI-Autopilot ein! Vergleiche direkt, wie schnell NPU (KI-Chip), GPU (Grafikchip) und beide zusammen das Spiel steuern.");
            expl.setTextColor(t.textMuted);
            expl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            expl.setPadding(0, 0, 0, dp(6));
            infoCard.addView(expl);
        }

        // Mode switcher row
        LinearLayout modeRow = new LinearLayout(this);
        modeRow.setOrientation(LinearLayout.HORIZONTAL);
        String[] modeLabels = {"1. NPU", "2. NPU+GPU", "3. GPU", "4. GPU+NPU"};
        int curMode = flappyView != null ? flappyView.getHardwareMode() : 1;
        for (int m = 0; m < 4; m++) {
            final int mm = m;
            Button mb = makeSmallToggleBtn(modeLabels[m], curMode == mm, t);
            LinearLayout.LayoutParams mp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            if (m < 3) mp.rightMargin = dp(4);
            mb.setLayoutParams(mp);
            mb.setOnClickListener(v -> {
                if (flappyView != null) flappyView.setHardwareMode(mm);
                renderContent(false);
            });
            modeRow.addView(mb);
        }
        infoCard.addView(modeRow);

        // Controls row
        LinearLayout ctrlRow = new LinearLayout(this);
        ctrlRow.setOrientation(LinearLayout.HORIZONTAL);
        ctrlRow.setGravity(Gravity.CENTER_VERTICAL);
        ctrlRow.setPadding(0, dp(8), 0, dp(6));

        boolean autoOn = flappyView == null || flappyView.isAutopilot();
        Switch autoSw = new Switch(this);
        autoSw.setText("KI-Autopilot");
        autoSw.setChecked(autoOn);
        autoSw.setTextColor(t.textPrimary);
        autoSw.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        autoSw.setOnCheckedChangeListener((b, ch) -> {
            if (flappyView != null) flappyView.setAutopilot(ch);
        });

        Button resetBtn = makePresetBtn("Neu starten", t);
        LinearLayout.LayoutParams rp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        rp.rightMargin = dp(6);
        resetBtn.setLayoutParams(rp);
        resetBtn.setOnClickListener(v -> {
            if (flappyView != null) flappyView.resetWorld();
        });

        Button benchBtn = makeCompactBtn(flappyBenchBusy ? "MESSE..." : "4-MODI BENCHMARK", v -> runFlappyBench());
        benchBtn.setEnabled(!flappyBenchBusy);
        benchBtn.setTextColor(t.canvasBg);
        benchBtn.setBackground(makeRounded(t.accent, t.accent, 8));
        benchBtn.setPadding(dp(10), dp(6), dp(10), dp(6));

        ctrlRow.addView(autoSw);
        ctrlRow.addView(resetBtn);
        ctrlRow.addView(benchBtn);
        infoCard.addView(ctrlRow);

        // Game Canvas
        if (flappyView == null) {
            flappyView = new FlappyBirdView(this);
            flappyView.setTelemetryListener((mode, score, best, npuMs, gpuMs, totMs, swarm, auto) ->
                    runOnUiThread(() -> {
                        if (flappyHudTv != null) {
                            flappyHudTv.setText(String.format(Locale.US,
                                    "Score %d (Rekord %d) · NPU: %.2f ms · GPU: %.2f ms · KI-Schwarm: %d/64",
                                    score, best, npuMs, gpuMs, swarm));
                        }
                    }));
        }
        LinearLayout.LayoutParams gvp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(310));
        gvp.bottomMargin = dp(6);
        if (flappyView.getParent() instanceof LinearLayout) {
            ((LinearLayout) flappyView.getParent()).removeView(flappyView);
        }
        flappyView.setLayoutParams(gvp);
        contentStack.addView(flappyView);
        flappyView.start();

        flappyHudTv = new TextView(this);
        flappyHudTv.setText("Initialisiere NPU/GPU Game-Loop...");
        flappyHudTv.setTextColor(t.accent);
        flappyHudTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        flappyHudTv.setTypeface(Typeface.MONOSPACE);
        flappyHudTv.setPadding(dp(4), 0, dp(4), dp(8));
        contentStack.addView(flappyHudTv);

        // Benchmark Visual Comparison Card
        if (flappyBenchJson != null && flappyBenchJson.has("modes")) {
            LinearLayout bCard = addCard("Flappy AI Benchmark — 4 Hardware-Modi Vergleich (niedriger = schneller)");
            JSONArray modes = flappyBenchJson.optJSONArray("modes");
            double maxLat = 1.0;
            for (int i = 0; i < modes.length(); i++) {
                maxLat = Math.max(maxLat, modes.optJSONObject(i).optDouble("mean_total_ms", 0.0));
            }
            int[] barColors = {ACCENT_AMBER, ACCENT_GREEN, Color.parseColor("#00E5FF"), ACCENT_VIOLET};
            for (int i = 0; i < modes.length(); i++) {
                JSONObject m = modes.optJSONObject(i);
                double tot = m.optDouble("mean_total_ms", 0.0);
                double npu = m.optDouble("mean_npu_ms", 0.0);
                double gpu = m.optDouble("mean_gpu_ms", 0.0);
                double hz = m.optDouble("max_ai_hz", 0.0);
                int pipes = m.optInt("pipes_cleared", 0);
                String label = String.format(Locale.US, "%s  ·  %.2f ms (%.0f Hz)  [NPU %.2f / GPU %.2f]  Pipes %d",
                        m.optString("name"), tot, hz, npu, gpu, pipes);
                addMetricBarRow(bCard, label, tot / maxLat, barColors[i % 4]);
            }
        }
    }

    private void runFlappyBench() {
        if (flappyBenchBusy) return;
        flappyBenchBusy = true;
        renderContent(false);
        executor.execute(() -> {
            String raw = ExyNovaNative.nativeBenchFlappyAllModesJson(50, DEFAULT_NNC);
            flappyBenchJson = safeParseJson(raw);
            runOnUiThread(() -> {
                flappyBenchBusy = false;
                renderContent(true);
            });
        });
    }

    // -------------------------------------------------------------------------
    // Tab 2: HuggingFace Compatible Model Hub & Safety Models
    // -------------------------------------------------------------------------
    private void renderHfCatalogTab() {
        PersonaTheme t = theme();
        LinearLayout topCard = addCard("HuggingFace Modell-Katalog für Galaxy A56 (Exynos 1580)");

        TextView intro = new TextView(this);
        intro.setText("Alle Modelle & Quantisierungen (Q4_0, Q4_K_M, Q8_0, FP16, INT8), die in 8 GB RAM auf deiner Xclipse 540 GPU, NPU oder Hybrid laufen — inkl. offener Abliterated-Modelle für KI-Sicherheitstests.");
        intro.setTextColor(t.textMuted);
        intro.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        intro.setPadding(0, 0, 0, dp(8));
        topCard.addView(intro);

        if (!downloadStatusText.isEmpty()) {
            addSubNote(topCard, downloadStatusText);
        }

        // Filter row
        HorizontalScrollView fScroll = new HorizontalScrollView(this);
        fScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout fRow = new LinearLayout(this);
        fRow.setOrientation(LinearLayout.HORIZONTAL);
        String[][] filters = {
                {"ALL", "Alle (20)"},
                {"GPU_LLM", "GPU LLMs"},
                {"NPU_VISION", "NPU Vision"},
                {"HYBRID_MM", "Audio/Bild Hybrid"},
                {"SAFETY_RESEARCH", "Abliterated / Security"}
        };
        for (String[] f : filters) {
            Button fb = makeSmallToggleBtn(f[1], hfFilter.equals(f[0]), t);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.rightMargin = dp(5);
            fb.setLayoutParams(lp);
            fb.setOnClickListener(v -> {
                hfFilter = f[0];
                renderContent(false);
            });
            fRow.addView(fb);
        }
        fScroll.addView(fRow);
        topCard.addView(fScroll);

        for (HuggingFaceCatalog.ModelEntry m : HuggingFaceCatalog.getCatalog()) {
            if (!"ALL".equals(hfFilter) && !m.category.equals(hfFilter)) continue;

            LinearLayout mc = addCard(m.name + (m.abliterated ? "  [SAFETY / UNFILTERED]" : ""));
            addKvRow(mc, "Hardware / Quant", m.hardwareTag + " · " + m.quant,
                    m.abliterated ? ACCENT_AMBER : t.accent);
            addKvRow(mc, "Größe / RAM / Speed",
                    m.sizeLabel + " · " + m.ramNeeded + " · " + m.speedEstimate, ACCENT_GREEN);
            addKvRow(mc, "HuggingFace Repo", m.repoId, t.textMuted);

            TextView sum = new TextView(this);
            sum.setText(m.summaryDe);
            sum.setTextColor(t.textPrimary);
            sum.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            sum.setPadding(0, dp(4), 0, dp(8));
            mc.addView(sum);

            LinearLayout btnRow = new LinearLayout(this);
            btnRow.setOrientation(LinearLayout.HORIZONTAL);

            if (!m.directUrl.isEmpty()) {
                Button dlBtn = makeCompactBtn("HERUNTERLADEN", v -> startDirectDownload(m));
                dlBtn.setTextColor(t.canvasBg);
                dlBtn.setBackground(makeRounded(t.accent, t.accent, 8));
                dlBtn.setPadding(dp(11), dp(6), dp(11), dp(6));
                LinearLayout.LayoutParams dpLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                dpLp.rightMargin = dp(6);
                dlBtn.setLayoutParams(dpLp);
                btnRow.addView(dlBtn);
            }

            Button openHfBtn = makePresetBtn("HF öffnen / Repo kopieren", t);
            openHfBtn.setOnClickListener(v -> {
                ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                if (cm != null && !m.repoId.startsWith("Samsung")) {
                    cm.setPrimaryClip(ClipData.newPlainText("hf_repo", m.repoId));
                    Toast.makeText(this, "Kopiert: " + m.repoId, Toast.LENGTH_SHORT).show();
                }
                if (!m.repoId.startsWith("Samsung")) {
                    String repoSlug = m.repoId.split(" ")[0];
                    try {
                        startActivity(new Intent(Intent.ACTION_VIEW,
                                Uri.parse("https://huggingface.co/" + repoSlug)));
                    } catch (Throwable ignored) {
                    }
                }
            });
            btnRow.addView(openHfBtn);
            mc.addView(btnRow);
        }
    }

    private void startDirectDownload(HuggingFaceCatalog.ModelEntry m) {
        downloadStatusText = "Lade " + m.name + " herunter nach models/...";
        renderContent(false);
        executor.execute(() -> {
            String msg;
            try {
                File outFile = new File(modelsDir(), "raw_" + m.localFileName);
                HttpURLConnection conn = (HttpURLConnection) new URL(m.directUrl).openConnection();
                conn.setInstanceFollowRedirects(true);
                conn.setConnectTimeout(15000);
                conn.setReadTimeout(60000);
                int code = conn.getResponseCode();
                if (code >= 200 && code < 300) {
                    long total = 0;
                    try (InputStream in = conn.getInputStream();
                         FileOutputStream fos = new FileOutputStream(outFile)) {
                        byte[] buf = new byte[16384];
                        int n;
                        while ((n = in.read(buf)) > 0) {
                            fos.write(buf, 0, n);
                            total += n;
                        }
                    }
                    msg = String.format(Locale.US, "Download OK: %s (%.2f MB) gespeichert.",
                            outFile.getName(), total / (1024.0 * 1024.0));
                } else {
                    msg = "HTTP " + code + " beim Laden von " + m.directUrl;
                }
                conn.disconnect();
            } catch (Throwable t) {
                msg = "Download-Fehler: " + t.getMessage();
            }
            final String fmsg = msg;
            runOnUiThread(() -> {
                downloadStatusText = fmsg;
                renderContent(false);
            });
        });
    }

    // -------------------------------------------------------------------------
    // Tab 3: TFLite -> .nnc Converter + TargetHw Probe
    // -------------------------------------------------------------------------
    private void renderConverterTab() {
        PersonaTheme t = theme();
        LinearLayout card = addCard("Modell-Übersetzer: TFLite → Samsung ENNC (.nnc)");
        TextView desc = new TextView(this);
        desc.setText("Wandelt ein TensorFlow-Lite Modell (.tflite) in das Samsung ENN-Containerformat (.nnc) um und testet es direkt über /dev/vertex10. Pro-Experiment testet zusätzlich TargetHw=2 (ENN GPU) & TargetHw=1 (ENN NPU).");
        desc.setTextColor(t.textMuted);
        desc.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        desc.setPadding(0, 0, 0, dp(8));
        card.addView(desc);

        LinearLayout presets = new LinearLayout(this);
        presets.setOrientation(LinearLayout.HORIZONTAL);
        presets.setPadding(0, 0, 0, dp(6));
        Button p1 = makePresetBtn("/vendor/etc/mlcata.tflite", t);
        p1.setOnClickListener(v -> { converterInPath = DEFAULT_TFLITE; renderContent(false); });
        presets.addView(p1);
        card.addView(presets);

        EditText inEt = makeStyledInput(converterInPath, t);
        EditText outEt = makeStyledInput(converterOutPath, t);
        card.addView(makeFieldCaption("Eingabe (.tflite)", t));
        card.addView(inEt);
        card.addView(makeFieldCaption("Ausgabe (.nnc)", t));
        card.addView(outEt);

        CheckBox npuCb = new CheckBox(this);
        npuCb.setText("Direkt auf ENN testen (/dev/vertex10)");
        npuCb.setChecked(converterRunOnNpu);
        npuCb.setTextColor(t.textPrimary);
        npuCb.setOnCheckedChangeListener((b, ch) -> converterRunOnNpu = ch);
        card.addView(npuCb);

        Button convBtn = makeCompactBtn(convertBusy ? "ÜBERSETZE..." : "KONVERTIEREN & TESTEN", v -> {
            converterInPath = inEt.getText().toString().trim();
            converterOutPath = outEt.getText().toString().trim();
            triggerConvertTflite(converterInPath, converterOutPath, npuCb.isChecked());
        });
        convBtn.setEnabled(!convertBusy);
        convBtn.setTextColor(t.canvasBg);
        convBtn.setBackground(makeRounded(t.accent, t.accent, 10));
        convBtn.setPadding(dp(14), dp(10), dp(14), dp(10));
        card.addView(convBtn);

        if (convertJson != null) {
            LinearLayout res = addCard("Ergebnis TFL3 → ENNC");
            addKvRow(res, "Format", convertJson.optString("original_magic") + " → " + convertJson.optString("output_magic"), t.accent);
            addKvRow(res, "Details", convertJson.optString("summary"), t.textPrimary);
            addKvRow(res, "ENN Status", convertJson.optString("ret_name", "-") + " (" + convertJson.optInt("ret_code", -1) + ")",
                    convertJson.optBoolean("npu_executed") ? ACCENT_GREEN : ACCENT_AMBER);
            if (!convertJson.optString("run_error").isEmpty()) {
                addSubNote(res, convertJson.optString("run_error"));
            }
        }
    }

    private void triggerConvertTflite(String inPath, String outPath, boolean runOnNpu) {
        if (convertBusy) return;
        convertBusy = true;
        renderContent(false);
        executor.execute(() -> {
            String raw = ExyNovaNative.nativeConvertTfliteToNncJson(inPath, outPath, runOnNpu);
            convertJson = safeParseJson(raw);
            runOnUiThread(() -> {
                convertBusy = false;
                renderContent(true);
            });
        });
    }

    // -------------------------------------------------------------------------
    // Tab 4: Skills Manager
    // -------------------------------------------------------------------------
    private void renderSkillsTab() {
        PersonaTheme t = theme();
        LinearLayout hc = addCard("ExyNova Skills (" + countEnabledSkills() + " / " + skills.size() + " aktiv)");
        TextView info = new TextView(this);
        info.setText("Aktive Skills steuern das Verhalten von Chat-Personas (Codex, Claude Code, DeepSeek, Antigravity, Freebuff CLI).");
        info.setTextColor(t.textMuted);
        info.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        info.setPadding(0, 0, 0, dp(8));
        hc.addView(info);

        Button addBtn = makeCompactBtn("+ EIGENEN SKILL INSTALLIEREN", v -> showInstallSkillDialog());
        addBtn.setTextColor(t.canvasBg);
        addBtn.setBackground(makeRounded(t.accent, t.accent, 10));
        addBtn.setPadding(dp(12), dp(9), dp(12), dp(9));
        hc.addView(addBtn);

        for (SkillItem s : skills) {
            LinearLayout sc = addCard(s.name + (s.custom ? " · CUSTOM" : ""));
            LinearLayout top = new LinearLayout(this);
            top.setOrientation(LinearLayout.HORIZONTAL);
            top.setGravity(Gravity.CENTER_VERTICAL);

            TextView cat = new TextView(this);
            cat.setText(s.id + " · " + s.category);
            cat.setTextColor(t.accent);
            cat.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            cat.setTypeface(Typeface.MONOSPACE);
            cat.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            Switch sw = new Switch(this);
            sw.setChecked(s.enabled);
            sw.setOnCheckedChangeListener((b, ch) -> { s.enabled = ch; saveSkills(); });
            top.addView(cat);
            top.addView(sw);
            sc.addView(top);

            TextView sum = new TextView(this);
            sum.setText(s.summary);
            sum.setTextColor(t.textPrimary);
            sum.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            sum.setPadding(0, dp(4), 0, dp(6));
            sc.addView(sum);
            addSubNote(sc, s.promptInjection);
        }
    }

    // -------------------------------------------------------------------------
    // Tab 5, 6, 7 (PRO Mode): Hardware, Quant-Bench, NPU & IR
    // -------------------------------------------------------------------------
    private void renderOverview() {
        if (probeJson == null) { addCard("Hardware-Werte werden geladen..."); return; }
        PersonaTheme t = theme();
        JSONArray backends = probeJson.optJSONArray("backends");
        if (backends != null) {
            LinearLayout card = addCard("Verifizierte Hardware-Backends");
            for (int i = 0; i < backends.length(); i++) {
                JSONObject b = backends.optJSONObject(i);
                addKvRow(card, b.optString("kind"), b.optString("status") + " · " + b.optString("device"),
                        statusColor(b.optString("status")));
                if (!b.optString("details").isEmpty()) addSubNote(card, b.optString("details"));
            }
        }
        JSONObject vk = probeJson.optJSONObject("vulkan");
        if (vk != null) {
            LinearLayout c = addCard("Xclipse 540 Vulkan 1.3");
            addKvRow(c, "Treiber", vk.optString("driver_info"), t.accent);
            addKvRow(c, "Subgroup / Shared Mem", vk.optInt("subgroup_size") + " / " + vk.optInt("shared_mem_bytes") + " B", ACCENT_GREEN);
            addKvRow(c, "RAM", vk.optString("device_mem_mb") + " MiB", t.textPrimary);
        }
    }

    private void renderQuantBenchTab() {
        PersonaTheme t = theme();
        if (quantJson != null && quantJson.optBoolean("ok")) {
            LinearLayout card = addCard("Quantisierungs-Vergleich (512x512 MatVec auf Galaxy A56)");
            JSONArray arr = quantJson.optJSONArray("results");
            double maxUs = 1.0;
            for (int i = 0; i < arr.length(); i++) {
                maxUs = Math.max(maxUs, arr.optJSONObject(i).optDouble("p50_us", 0.0));
            }
            int[] cols = {ACCENT_RED, ACCENT_AMBER, ACCENT_VIOLET, Color.parseColor("#00E5FF"), ACCENT_GREEN};
            for (int i = 0; i < arr.length(); i++) {
                JSONObject r = arr.optJSONObject(i);
                double us = r.optDouble("p50_us");
                String label = String.format(Locale.US, "%s · %.1f us · %.1fx Speedup · %.1fx kleiner · err %.3f",
                        r.optString("name"), us, r.optDouble("speedup"), r.optDouble("ratio"), r.optDouble("max_err"));
                addMetricBarRow(card, label, us / maxUs, cols[i % cols.length]);
            }
        }
        if (gpuJson != null && gpuJson.optBoolean("ok")) {
            LinearLayout c = addCard("MatMul 256x256 FP32 Peak");
            addKvRow(c, "Vulkan P50", String.format(Locale.US, "%.2f us (%.2f GFLOPS)", gpuJson.optDouble("gpu_p50_us"), gpuJson.optDouble("gpu_gflops")), ACCENT_GREEN);
            addKvRow(c, "Speedup vs CPU", String.format(Locale.US, "%.2fx", gpuJson.optDouble("speedup")), t.accent);
        }
    }

    private void renderNpuAndCompiler() {
        PersonaTheme t = theme();
        if (npuJson != null) {
            LinearLayout card = addCard("Samsung ENN NPU (/dev/vertex10)");
            addKvRow(card, "ENN Version", npuJson.optString("version"), t.textPrimary);
            addKvRow(card, "EnnInitialize()", npuJson.optBoolean("initialized") ? "SUCCESS (0)" : "FAILED",
                    npuJson.optBoolean("initialized") ? ACCENT_GREEN : ACCENT_RED);
            addKvRow(card, "SRIB .nnc Execute", npuJson.optBoolean("executed") + " (" + npuJson.optDouble("exec_ms") + " ms)",
                    npuJson.optBoolean("executed") ? ACCENT_GREEN : ACCENT_RED);
        }
        if (customEnnJson != null && customEnnJson.has("probes")) {
            LinearLayout card = addCard("Synthesized TargetHw ENNC Probe");
            JSONArray ps = customEnnJson.optJSONArray("probes");
            for (int i = 0; i < ps.length(); i++) {
                JSONObject p = ps.optJSONObject(i);
                addKvRow(card, p.optString("file"),
                        "exists=" + p.optBoolean("exists") + " open=" + p.optBoolean("opened")
                                + " exec=" + p.optBoolean("executed") + " (" + p.optString("ret_name", "-") + ")",
                        p.optBoolean("executed") ? ACCENT_GREEN : ACCENT_AMBER);
                if (!p.optString("error").isEmpty()) addSubNote(card, p.optString("error"));
            }
        }
        if (compilerJson != null && compilerJson.optBoolean("ok")) {
            LinearLayout card = addCard("ExyNova IR v1 · Heterogeneous Trace");
            addKvRow(card, "Total Latency", compilerJson.optDouble("total_us") + " us", t.accent);
            JSONArray trs = compilerJson.optJSONArray("traces");
            for (int i = 0; i < trs.length(); i++) {
                JSONObject tr = trs.optJSONObject(i);
                addKvRow(card, tr.optString("node"), tr.optString("actual") + " · " + tr.optDouble("us") + " us", ACCENT_GREEN);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Gateway Chat + Helpers
    // -------------------------------------------------------------------------
    private void runGatewayChat(String prompt, PersonaTheme activeP) {
        String gwUrl = prefs.getString("gw_url", "http://127.0.0.1:8080/v1/chat/completions");
        String gwKey = prefs.getString("gw_key", "");
        String gwModel = prefs.getString("gw_model", "gpt-4o-mini");
        String sysPrompt = buildSystemPromptWithSkills(activeP);
        long t0 = System.nanoTime();
        String thoughtText = "Gateway: " + gwUrl + " (" + gwModel + ")";
        String replyText, meta;
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(gwUrl).openConnection();
            conn.setRequestMethod("POST");
            conn.setConnectTimeout(10000);
            conn.setReadTimeout(30000);
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8");
            boolean isAnth = gwUrl.contains("anthropic") || gwUrl.endsWith("/messages");
            if (!gwKey.isEmpty()) {
                if (isAnth) {
                    conn.setRequestProperty("x-api-key", gwKey);
                    conn.setRequestProperty("anthropic-version", "2023-06-01");
                } else {
                    conn.setRequestProperty("Authorization", "Bearer " + gwKey);
                }
            }
            JSONObject payload = new JSONObject();
            payload.put("model", gwModel);
            JSONArray msgs = new JSONArray();
            if (!isAnth) msgs.put(new JSONObject().put("role", "system").put("content", sysPrompt));
            else { payload.put("max_tokens", 512); payload.put("system", sysPrompt); }
            msgs.put(new JSONObject().put("role", "user").put("content", prompt));
            payload.put("messages", msgs);
            try (OutputStream os = conn.getOutputStream()) {
                os.write(payload.toString().getBytes(StandardCharsets.UTF_8));
            }
            int code = conn.getResponseCode();
            InputStream is = (code >= 200 && code < 300) ? conn.getInputStream() : conn.getErrorStream();
            StringBuilder sb = new StringBuilder();
            if (is != null) {
                try (BufferedReader br = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8))) {
                    String line;
                    while ((line = br.readLine()) != null) sb.append(line).append('\n');
                }
            }
            replyText = sb.toString().trim();
            JSONObject rj = safeParseJson(replyText);
            JSONArray ch = rj.optJSONArray("choices");
            if (ch != null && ch.length() > 0) {
                JSONObject m0 = ch.optJSONObject(0).optJSONObject("message");
                if (m0 != null) replyText = m0.optString("content", replyText);
            }
            meta = String.format(Locale.US, "HTTP %d · %.0f ms", code, (System.nanoTime() - t0) / 1e6);
        } catch (Throwable err) {
            replyText = "Gateway Fehler: " + err.getMessage();
            meta = "Failed";
        } finally {
            if (conn != null) conn.disconnect();
        }
        ChatMessage reply = new ChatMessage(false, "Gateway", thoughtText, gwModel, replyText, meta);
        runOnUiThread(() -> {
            chatBusy = false;
            chatMessages.add(reply);
            renderContent(false);
        });
    }

    private void showGatewayConfigDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(12), dp(18), dp(6));
        EditText urlEt = new EditText(this);
        urlEt.setText(prefs.getString("gw_url", "http://127.0.0.1:8080/v1/chat/completions"));
        EditText keyEt = new EditText(this);
        keyEt.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        keyEt.setText(prefs.getString("gw_key", ""));
        EditText modelEt = new EditText(this);
        modelEt.setText(prefs.getString("gw_model", "gpt-4o-mini"));
        box.addView(makeLabel("Gateway URL")); box.addView(urlEt);
        box.addView(makeLabel("API Key")); box.addView(keyEt);
        box.addView(makeLabel("Model")); box.addView(modelEt);
        new AlertDialog.Builder(this).setTitle("Gateway Config").setView(box)
                .setPositiveButton("Speichern", (d, w) -> {
                    prefs.edit().putString("gw_url", urlEt.getText().toString().trim())
                            .putString("gw_key", keyEt.getText().toString().trim())
                            .putString("gw_model", modelEt.getText().toString().trim()).apply();
                    renderContent(false);
                }).setNegativeButton("Abbrechen", null).show();
    }

    private View buildMessageView(ChatMessage msg, PersonaTheme t) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams wlp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        wlp.bottomMargin = dp(8);
        wrap.setLayoutParams(wlp);

        LinearLayout bubble = new LinearLayout(this);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setBackground(makeRounded(msg.isUser ? t.userBubbleBg : t.assistantBubbleBg, t.border, t.pillComposer ? 16 : 10));
        bubble.setPadding(dp(12), dp(10), dp(12), dp(10));

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setPadding(0, 0, 0, dp(4));
        TextView roleTv = new TextView(this);
        roleTv.setText(msg.isUser ? (t.terminalPrompt ? "user@a56:~$" : "DU")
                : (t.label.toUpperCase(Locale.US) + " · " + msg.modeLabel));
        roleTv.setTextColor(msg.isUser ? t.textMuted : t.accent);
        roleTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        roleTv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        roleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        top.addView(roleTv);

        if (!msg.isUser && t.showStepBadge && !msg.stepBadge.isEmpty()) {
            TextView st = new TextView(this);
            st.setText(msg.stepBadge);
            st.setTextColor(t.canvasBg);
            st.setTextSize(TypedValue.COMPLEX_UNIT_SP, 9);
            st.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
            st.setBackground(makeRounded(t.accent, t.accent, 6));
            st.setPadding(dp(6), dp(2), dp(6), dp(2));
            top.addView(st);
        }
        bubble.addView(top);

        if (!msg.isUser && t.showThoughtBlock && !msg.thought.isEmpty()) {
            LinearLayout tb = new LinearLayout(this);
            tb.setOrientation(LinearLayout.VERTICAL);
            tb.setBackground(makeRounded(t.surfaceAltBg, t.accent, 8));
            tb.setPadding(dp(8), dp(6), dp(8), dp(6));
            TextView th = new TextView(this);
            th.setText("Thought Process: " + msg.thought);
            th.setTextColor(t.textMuted);
            th.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
            th.setTypeface(Typeface.MONOSPACE);
            tb.addView(th);
            bubble.addView(tb);
        }

        String[] parts = msg.body.split("```");
        for (int i = 0; i < parts.length; i++) {
            String seg = parts[i].trim();
            if (seg.isEmpty()) continue;
            boolean code = (i % 2 == 1);
            TextView tv = new TextView(this);
            if (code) {
                int nl = seg.indexOf('\n');
                if (nl > 0 && nl < 16) seg = seg.substring(nl + 1);
                tv.setText(seg);
                tv.setTextColor(t.accent);
                tv.setTypeface(Typeface.MONOSPACE);
                tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
                tv.setBackground(makeRounded(t.surfaceAltBg, t.border, 6));
                tv.setPadding(dp(8), dp(6), dp(8), dp(6));
            } else {
                tv.setText(seg);
                tv.setTextColor(t.textPrimary);
                tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            }
            bubble.addView(tv);
        }

        if (!msg.meta.isEmpty()) {
            TextView m = new TextView(this);
            m.setText(msg.meta);
            m.setTextColor(t.textMuted);
            m.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
            m.setTypeface(Typeface.MONOSPACE);
            m.setPadding(0, dp(5), 0, 0);
            bubble.addView(m);
        }
        wrap.addView(bubble);
        return wrap;
    }

    private void addMetricBarRow(LinearLayout card, String label, double fraction, int barColor) {
        PersonaTheme t = theme();
        TextView lbl = new TextView(this);
        lbl.setText(label);
        lbl.setTextColor(t.textPrimary);
        lbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        lbl.setTypeface(Typeface.MONOSPACE);
        lbl.setPadding(0, dp(4), 0, dp(2));
        card.addView(lbl);

        LinearLayout track = new LinearLayout(this);
        track.setOrientation(LinearLayout.HORIZONTAL);
        track.setBackground(makeRounded(t.surfaceAltBg, t.border, 5));
        LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(10));
        tp.bottomMargin = dp(4);
        track.setLayoutParams(tp);

        float weight = (float) Math.max(0.05, Math.min(1.0, fraction));
        View fill = new View(this);
        fill.setBackground(makeRounded(barColor, barColor, 5));
        fill.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, weight));

        View rest = new View(this);
        rest.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f - weight));

        track.addView(fill);
        track.addView(rest);
        card.addView(track);
    }

    private void showInstallSkillDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(12), dp(18), dp(6));
        EditText idEt = new EditText(this); idEt.setHint("skill-id");
        EditText nameEt = new EditText(this); nameEt.setHint("Name");
        EditText promptEt = new EditText(this); promptEt.setHint("Anweisung...");
        box.addView(idEt); box.addView(nameEt); box.addView(promptEt);
        new AlertDialog.Builder(this).setTitle("Skill installieren").setView(box)
                .setPositiveButton("Installieren", (d, w) -> {
                    String sid = idEt.getText().toString().trim();
                    String sname = nameEt.getText().toString().trim();
                    String spr = promptEt.getText().toString().trim();
                    if (sid.isEmpty()) sid = "custom-" + System.currentTimeMillis();
                    if (sname.isEmpty()) sname = sid;
                    skills.add(new SkillItem(sid, sname, "Custom", spr, spr, true, true));
                    saveSkills();
                    renderContent(true);
                }).setNegativeButton("Abbrechen", null).show();
    }

    private void loadSkills() {
        skills.clear();
        skills.add(new SkillItem("exynos-npu-optimizer", "Exynos NPU Optimizer", "NPU / ENN 2.3.30",
                "Nutzt persistente EnnBufferSet-Sessions auf /dev/vertex10 für 6 ms .nnc Inferenz.",
                "Target ENN 2.3.30 S5E8855 persistent session.", prefs.getBoolean("skill_enabled_exynos-npu-optimizer", true), false));
        skills.add(new SkillItem("vulkan-quant-architect", "Vulkan Q4_0 / Q8_0 / FP16 Architect", "GPU / Xclipse 540",
                "Wählt optimale Wave64 SPIR-V Shader (Q4_0 für Speed, Q8_0 für Präzision).",
                "Align to subgroup=64 and weight-cached Q4_0/Q8_0/FP16 dispatches.", prefs.getBoolean("skill_enabled_vulkan-quant-architect", true), false));
        skills.add(new SkillItem("android-game-ai", "Android Flappy & Game AI", "NDK / Game AI",
                "Hält 60–120 FPS über exynova_game_ai.h & NPU+GPU Pipelines.",
                "Keep frame AI inference below 16 ms budget.", prefs.getBoolean("skill_enabled_android-game-ai", true), false));
        skills.add(new SkillItem("nnc-model-porter", "TFLite -> ENNC Porter", "Compiler",
                "Übersetzt .tflite nach .nnc mit Schema v211 & TargetHw-Analyse.",
                "Validate FlatBuffer vtable & TargetHw slot 9.", prefs.getBoolean("skill_enabled_nnc-model-porter", true), false));
    }

    private void saveSkills() {
        SharedPreferences.Editor ed = prefs.edit();
        for (SkillItem s : skills) {
            if (!s.custom) ed.putBoolean("skill_enabled_" + s.id, s.enabled);
        }
        ed.apply();
    }

    private int countEnabledSkills() {
        int c = 0;
        for (SkillItem s : skills) if (s.enabled) c++;
        return c;
    }

    private String buildSystemPromptWithSkills(PersonaTheme p) {
        StringBuilder sb = new StringBuilder();
        sb.append("You are ").append(p.label).append(" on Galaxy A56 Exynos 1580.\n");
        for (SkillItem s : skills) if (s.enabled) sb.append("- ").append(s.promptInjection).append("\n");
        return sb.toString();
    }

    private LinearLayout addCard(String heading) {
        PersonaTheme t = theme();
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(makeRounded(t.surfaceBg, t.border, 13));
        card.setPadding(dp(13), dp(11), dp(13), dp(11));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(9);
        card.setLayoutParams(lp);
        TextView h = new TextView(this);
        h.setText(heading.toUpperCase(Locale.US));
        h.setTextColor(t.accent);
        h.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        h.setTypeface(t.serifHeader ? Typeface.SERIF : Typeface.DEFAULT_BOLD, Typeface.BOLD);
        h.setPadding(0, 0, 0, dp(6));
        card.addView(h);
        contentStack.addView(card);
        return card;
    }

    private void addKvRow(LinearLayout card, String k, String v, int vc) {
        PersonaTheme t = theme();
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(3), 0, dp(3));
        TextView kt = new TextView(this);
        kt.setText(k); kt.setTextColor(t.textMuted); kt.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        kt.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.85f));
        TextView vt = new TextView(this);
        vt.setText(v); vt.setTextColor(vc); vt.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        vt.setTypeface(Typeface.MONOSPACE); vt.setGravity(Gravity.END);
        vt.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.35f));
        row.addView(kt); row.addView(vt); card.addView(row);
    }

    private void addSubNote(LinearLayout card, String note) {
        PersonaTheme t = theme();
        TextView tv = new TextView(this);
        tv.setText(note); tv.setTextColor(t.textMuted);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        tv.setTypeface(Typeface.MONOSPACE);
        tv.setBackgroundColor(t.surfaceAltBg);
        tv.setPadding(dp(8), dp(5), dp(8), dp(5));
        card.addView(tv);
    }

    private EditText makeStyledInput(String text, PersonaTheme t) {
        EditText et = new EditText(this);
        et.setText(text);
        et.setTextColor(t.textPrimary);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        et.setTypeface(Typeface.MONOSPACE);
        et.setBackground(makeRounded(t.surfaceAltBg, t.border, 8));
        et.setPadding(dp(10), dp(7), dp(10), dp(7));
        et.setSingleLine(true);
        return et;
    }

    private Button makeCompactBtn(String txt, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(txt);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        b.setPadding(dp(10), dp(5), dp(10), dp(5));
        b.setOnClickListener(l);
        return b;
    }

    private Button makeSmallToggleBtn(String text, boolean sel, PersonaTheme t) {
        Button b = makeCompactBtn(text, null);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setTextColor(sel ? t.canvasBg : t.textMuted);
        b.setBackground(makeRounded(sel ? t.accent : t.surfaceAltBg, sel ? t.accent : t.border, 8));
        return b;
    }

    private Button makePresetBtn(String text, PersonaTheme t) {
        Button b = makeCompactBtn(text, null);
        b.setTypeface(Typeface.MONOSPACE);
        b.setTextColor(t.accent);
        b.setBackground(makeRounded(t.surfaceAltBg, t.border, 8));
        return b;
    }

    private TextView makeFieldCaption(String text, PersonaTheme t) {
        TextView tv = new TextView(this);
        tv.setText(text); tv.setTextColor(t.textMuted);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        tv.setPadding(0, dp(6), 0, dp(2));
        return tv;
    }

    private TextView makeLabel(String text) {
        TextView tv = new TextView(this);
        tv.setText(text); tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        return tv;
    }

    private int statusColor(String st) {
        if ("EXECUTION_VERIFIED".equals(st) || "INITIALIZED".equals(st)) return ACCENT_GREEN;
        if ("EXPERIMENTAL".equals(st) || "DETECTED".equals(st) || "ACCESSIBLE".equals(st)) return ACCENT_AMBER;
        if ("ACCESS_DENIED".equals(st) || "UNSUPPORTED".equals(st)) return ACCENT_RED;
        return theme().textPrimary;
    }

    private GradientDrawable makeRounded(int fill, int stroke, int radiusDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fill);
        gd.setStroke(dp(1), stroke);
        gd.setCornerRadius(dp(radiusDp));
        return gd;
    }

    private GradientDrawable makeGradientCard(int c1, int c2, int stroke, int radiusDp) {
        GradientDrawable gd = new GradientDrawable(GradientDrawable.Orientation.TL_BR, new int[]{c1, c2});
        gd.setStroke(dp(1), stroke);
        gd.setCornerRadius(dp(radiusDp));
        return gd;
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private static JSONObject safeParseJson(String raw) {
        try {
            if (raw != null && !raw.trim().isEmpty()) return new JSONObject(raw);
        } catch (Throwable ignored) {}
        JSONObject fb = new JSONObject();
        try { fb.put("ok", false); fb.put("raw", raw == null ? "" : raw); } catch (Throwable ignored) {}
        return fb;
    }

    private static String escapeJsonStr(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "");
    }
}
