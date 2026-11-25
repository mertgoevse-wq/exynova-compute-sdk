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
import android.os.Bundle;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.InputStream;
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
    private static final String PREFS_NAME = "exynova_lab_v4_prefs";
    private static final String DEFAULT_NNC =
            "/vendor/etc/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    private static final String DEFAULT_TFLITE = "/vendor/etc/mlcata.tflite";

    private static final int C_GREEN = Color.parseColor("#10B981");
    private static final int C_CYAN = Color.parseColor("#38BDF8");
    private static final int C_AMBER = Color.parseColor("#F59E0B");
    private static final int C_RED = Color.parseColor("#FB7185");
    private static final int C_VIOLET = Color.parseColor("#A78BFA");

    private static final class PersonaTheme {
        final String id, label, subtitle;
        final int bgCanvas, bgTop, bgCard, bgAlt, border;
        final int userBubble, botBubble, composerBg, accent, textMain, textMuted;
        final boolean serifBot, monoUi;

        PersonaTheme(String id, String label, String subtitle,
                     String bgCanvas, String bgTop, String bgCard, String bgAlt, String border,
                     String userBubble, String botBubble, String composerBg,
                     String accent, String textMain, String textMuted,
                     boolean serifBot, boolean monoUi) {
            this.id = id;
            this.label = label;
            this.subtitle = subtitle;
            this.bgCanvas = Color.parseColor(bgCanvas);
            this.bgTop = Color.parseColor(bgTop);
            this.bgCard = Color.parseColor(bgCard);
            this.bgAlt = Color.parseColor(bgAlt);
            this.border = Color.parseColor(border);
            this.userBubble = Color.parseColor(userBubble);
            this.botBubble = Color.parseColor(botBubble);
            this.composerBg = Color.parseColor(composerBg);
            this.accent = Color.parseColor(accent);
            this.textMain = Color.parseColor(textMain);
            this.textMuted = Color.parseColor(textMuted);
            this.serifBot = serifBot;
            this.monoUi = monoUi;
        }
    }

    private static final PersonaTheme[] THEMES = new PersonaTheme[]{
        new PersonaTheme("codex", "Codex Desktop", "Graphite Slate · Vulkan",
                "#18181B", "#202024", "#242429", "#2D2D33", "#383840",
                "#32343D", "#222328", "#2B2C32", "#10A37F", "#F4F4F5", "#A1A1AA",
                false, false),
        new PersonaTheme("claude", "Claude Code", "Warm Charcoal · Terracotta",
                "#1C1917", "#24201E", "#282320", "#322C28", "#443B35",
                "#3A302B", "#26211E", "#2F2A27", "#D97757", "#FAF5F0", "#B8AEA6",
                true, false),
        new PersonaTheme("deepseek", "DeepSeek", "Deep Navy · Reasoning",
                "#0B1120", "#111A2E", "#131F38", "#1A2847", "#283B63",
                "#1E3A5F", "#121C33", "#18243E", "#4D8EFF", "#F1F5F9", "#94A3B8",
                false, false),
        new PersonaTheme("antigravity", "Antigravity", "Midnight Cyan · Kernel",
                "#090D16", "#0F1626", "#131C31", "#1A2540", "#263659",
                "#183049", "#11192B", "#172136", "#22D3EE", "#F8FAFC", "#94A3B8",
                false, false),
        new PersonaTheme("freebuff", "FreeBuff CLI", "Terminal Obsidian · Matrix",
                "#070B08", "#0B120D", "#0E1811", "#142219", "#1E3626",
                "#12291B", "#0B140E", "#111F16", "#34D399", "#ECFDF5", "#86EFAC",
                false, true)
    };

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private SharedPreferences prefs;

    private int currentTab = 0; // 0=Chat, 1=Zentrale, 2=Spiele, 3=Modelle
    private int themeIdx = 0;
    private boolean proMode = false;
    private int selectedQuant = 1; // 1=Q4_0, 2=Q8_0, 3=FP16
    private String selectedModelPath = "";
    private String activeSkillPrompt = "";
    private String activeSkillName = "Aus";

    // Hardware state discovered honestly on probe
    private boolean gpuOk = false;
    private boolean npuOk = false;
    private String gpuName = "Xclipse 540";
    private String ennVersion = "ENN 2.3";
    private String lastDiagJson = "{}";

    // Root UI containers
    private LinearLayout rootLayout;
    private LinearLayout headerLayout;
    private FrameLayout tabHost;
    private LinearLayout bottomBar;

    // Header pills
    private TextView titleView;
    private TextView personaChip;
    private TextView gpuPill;
    private TextView npuPill;
    private TextView modeTogglePill;

    // Tab views
    private LinearLayout chatPage;
    private ScrollView centerScroll;
    private LinearLayout centerContainer;
    private LinearLayout gamesPage;
    private ScrollView modelsScroll;
    private LinearLayout modelsContainer;

    // Chat views
    private TextView chatModelChip;
    private TextView chatStatusLine;
    private ScrollView chatScroll;
    private LinearLayout chatMessages;
    private EditText chatInput;
    private TextView sendBtn;

    // Zentrale views
    private TextView npuProofBox;
    private TextView quantBenchBox;
    private TextView customNncBox;
    private LinearLayout quantBarsLayout;

    // Spiele views
    private int activeGameIdx = 0; // 0=Flappy, 1=NeonSwarm
    private FlappyBirdView flappyView;
    private NeonSwarmView neonSwarmView;
    private FrameLayout gameStage;
    private TextView gameTabFlappyBtn;
    private TextView gameTabSwarmBtn;
    private LinearLayout flappyControlsRow;
    private LinearLayout swarmControlsRow;
    private Switch flappyAutopilotSwitch;
    private Switch swarmNpuSwitch;
    private TextView gamesBenchStatus;
    private LinearLayout gamesBarsLayout;

    // Modelle filter
    private String catalogFilter = "ALL";
    private LinearLayout modelCardsLayout;

    // Bottom nav items
    private final TextView[] navButtons = new TextView[4];

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        themeIdx = Math.max(0, Math.min(THEMES.length - 1, prefs.getInt("theme_idx", 0)));
        proMode = prefs.getBoolean("pro_mode", false);
        selectedModelPath = prefs.getString("model_path", "");
        activeSkillName = prefs.getString("skill_name", "Aus");
        activeSkillPrompt = prefs.getString("skill_prompt", "");

        if (selectedModelPath.isEmpty() || !new File(selectedModelPath).isFile()) {
            selectedModelPath = findBestLocalModelPath();
        }

        buildUi();
        applyTheme();
        selectTab(0);
        probeHardwareLightweight();
        handleLaunchIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        handleLaunchIntent(intent);
    }

    private File extDir() {
        File d = getExternalFilesDir(null);
        return d != null ? d : getFilesDir();
    }

    private void handleLaunchIntent(Intent intent) {
        if (intent == null) return;
        String autoModel = intent.getStringExtra("auto_model");
        if (autoModel != null && !autoModel.isEmpty()) {
            File f = new File(extDir(), autoModel);
            if (!f.isFile()) f = new File("/data/local/tmp", autoModel);
            if (f.isFile()) {
                selectedModelPath = f.getAbsolutePath();
                refreshChatModelLabel();
            }
        }
        int openTab = intent.getIntExtra("open_tab", -1);
        if (openTab >= 0 && openTab <= 3) {
            selectTab(openTab);
        }
        int openGame = intent.getIntExtra("open_game", -1);
        if (openGame >= 0 && openGame <= 1) {
            switchGame(openGame);
        }
        String autoPrompt = intent.getStringExtra("auto_prompt");
        String preset = intent.getStringExtra("auto_prompt_preset");
        if ("gpu_npu".equals(preset)) {
            autoPrompt = "Erkläre kurz auf Deutsch: Was ist der Unterschied zwischen GPU und NPU im Handy?";
        } else if ("short_en".equals(preset)) {
            autoPrompt = "What is Vulkan compute on a mobile GPU? Answer in 2 short sentences.";
        }
        final int autoMaxTok = intent.getIntExtra("auto_max_tokens", 72);
        if (autoPrompt != null && !autoPrompt.isEmpty()) {
            final String pCopy = autoPrompt;
            chatPage.postDelayed(() -> sendChatMessage(pCopy, autoMaxTok), 400L);
        }
        String autoAction = intent.getStringExtra("auto_action");
        if ("zentrale_demo".equals(autoAction)) {
            selectTab(1);
            rootLayout.postDelayed(() -> {
                runDynamicNpuProof();
                runQuantBench();
                runCustomNncTest();
            }, 300L);
        } else if ("games_demo".equals(autoAction)) {
            selectTab(2);
            switchGame(1);
            swarmNpuSwitch.setChecked(true);
            rootLayout.postDelayed(this::runGamesBenchmark, 300L);
        } else if ("dump_suite".equals(autoAction)) {
            worker.execute(() -> {
                try {
                    ExyNovaNative.nativeInitialize();
                    String qRaw = ExyNovaNative.nativeRunQuantBenchJson(512, 512, 15);
                    String nRaw = ExyNovaNative.nativeVerifyNpuDynamicJson(DEFAULT_NNC);
                    String fRaw = ExyNovaNative.nativeBenchFlappyAllModesJson(25, DEFAULT_NNC);
                    String gRaw = ExyNovaNative.nativeBenchGamesJson(25, DEFAULT_NNC);
                    String nncDir = new File(extDir(), "valid_add_cpu_hw1.nnc").isFile()
                            ? extDir().getAbsolutePath() : "/data/local/tmp";
                    String eRaw = ExyNovaNative.nativeTestEnnCustomGraphsJson(nncDir);

                    JSONObject suite = new JSONObject();
                    suite.put("quant_bench", new JSONObject(qRaw));
                    suite.put("npu_dynamic", new JSONObject(nRaw));
                    suite.put("flappy_4modes", new JSONObject(fRaw));
                    suite.put("games_bench", new JSONObject(gRaw));
                    suite.put("enn_custom", new JSONObject(eRaw));
                    File out = new File(extDir(), "live_report.json");
                    try (FileWriter fw = new FileWriter(out)) {
                        fw.write(suite.toString(2));
                    }
                    lastDiagJson = suite.toString(2);
                    Log.i(TAG, "SUITE_DUMP_DONE -> " + out.getAbsolutePath());
                } catch (Throwable t) {
                    Log.e(TAG, "SUITE_DUMP_ERR", t);
                }
            });
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (currentTab == 2) {
            syncActiveGamePlayback(true);
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        syncActiveGamePlayback(false);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (flappyView != null) flappyView.release();
        if (neonSwarmView != null) neonSwarmView.release();
        worker.shutdownNow();
    }

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }

    private GradientDrawable pillBg(int fillColor, int strokeColor, int radiusDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fillColor);
        if (strokeColor != 0) gd.setStroke(dp(1), strokeColor);
        gd.setCornerRadius(dp(radiusDp));
        return gd;
    }

    private PersonaTheme th() {
        return THEMES[themeIdx];
    }

    private String findBestLocalModelPath() {
        File ed = extDir();
        String[] stems = new String[]{
            "qwen25_05b_q4_0.exyllm",
            "smollm2_135m_q4_0.exyllm",
            "stories42m_q4_0.exyllm",
            "stories15m_q4_0.exyllm",
            "stories15m_q8_0.exyllm"
        };
        File[] dirs = new File[]{ed, getFilesDir(), new File("/data/local/tmp")};
        for (File d : dirs) {
            for (String stem : stems) {
                File f = new File(d, stem);
                if (f.isFile() && f.length() > 1024) {
                    return f.getAbsolutePath();
                }
            }
        }
        return "";
    }

    private List<File> listLocalExyllmFiles() {
        List<File> out = new ArrayList<>();
        File[] dirs = new File[]{extDir(), getFilesDir(), new File("/data/local/tmp")};
        for (File d : dirs) {
            File[] files = d.listFiles();
            if (files == null) continue;
            for (File f : files) {
                if (f.isFile() && f.getName().endsWith(".exyllm") && f.length() > 1024) {
                    out.add(f);
                }
            }
        }
        return out;
    }

    private void buildUi() {
        rootLayout = new LinearLayout(this);
        rootLayout.setOrientation(LinearLayout.VERTICAL);
        rootLayout.setFitsSystemWindows(true);
        rootLayout.setOnApplyWindowInsetsListener((v, insets) -> {
            v.setPadding(insets.getSystemWindowInsetLeft(),
                    insets.getSystemWindowInsetTop(),
                    insets.getSystemWindowInsetRight(),
                    insets.getSystemWindowInsetBottom());
            return insets;
        });

        // 1. Compact Header
        headerLayout = new LinearLayout(this);
        headerLayout.setOrientation(LinearLayout.VERTICAL);
        headerLayout.setPadding(dp(14), dp(10), dp(14), dp(10));

        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);

        titleView = new TextView(this);
        titleView.setText("ExyNova Lab");
        titleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        titleView.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams titleLp = new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        topRow.addView(titleView, titleLp);

        modeTogglePill = new TextView(this);
        modeTogglePill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        modeTogglePill.setPadding(dp(10), dp(4), dp(10), dp(4));
        modeTogglePill.setOnClickListener(v -> {
            proMode = !proMode;
            prefs.edit().putBoolean("pro_mode", proMode).apply();
            refreshHeaderPills();
            Toast.makeText(this, proMode ? "Profi-Ansicht aktiv" : "Einfache Ansicht aktiv",
                    Toast.LENGTH_SHORT).show();
        });
        LinearLayout.LayoutParams modeLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        modeLp.rightMargin = dp(6);
        topRow.addView(modeTogglePill, modeLp);

        personaChip = new TextView(this);
        personaChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        personaChip.setPadding(dp(10), dp(4), dp(10), dp(4));
        personaChip.setOnClickListener(v -> openThemePicker());
        topRow.addView(personaChip);

        headerLayout.addView(topRow);

        // Honest HW Pill row
        LinearLayout hwRow = new LinearLayout(this);
        hwRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams hwRowLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hwRowLp.topMargin = dp(6);

        gpuPill = new TextView(this);
        gpuPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        gpuPill.setPadding(dp(9), dp(3), dp(9), dp(3));
        LinearLayout.LayoutParams gLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        gLp.rightMargin = dp(6);
        hwRow.addView(gpuPill, gLp);

        npuPill = new TextView(this);
        npuPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        npuPill.setPadding(dp(9), dp(3), dp(9), dp(3));
        hwRow.addView(npuPill);

        headerLayout.addView(hwRow, hwRowLp);
        rootLayout.addView(headerLayout);

        // 2. Tab Container
        tabHost = new FrameLayout(this);
        LinearLayout.LayoutParams hostLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        rootLayout.addView(tabHost, hostLp);

        buildChatTab();
        buildCenterTab();
        buildGamesTab();
        buildModelsTab();

        tabHost.addView(chatPage);
        tabHost.addView(centerScroll);
        tabHost.addView(gamesPage);
        tabHost.addView(modelsScroll);

        // 3. Bottom 4-Tab Bar
        bottomBar = new LinearLayout(this);
        bottomBar.setOrientation(LinearLayout.HORIZONTAL);
        bottomBar.setPadding(dp(6), dp(6), dp(6), dp(8));
        String[] labels = new String[]{"Chat", "Zentrale", "Spiele", "Modelle"};
        for (int i = 0; i < 4; i++) {
            final int idx = i;
            TextView tv = new TextView(this);
            tv.setText(labels[i]);
            tv.setGravity(Gravity.CENTER);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            tv.setTypeface(Typeface.DEFAULT_BOLD);
            tv.setPadding(dp(4), dp(8), dp(4), dp(8));
            tv.setOnClickListener(v -> selectTab(idx));
            LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            bLp.leftMargin = dp(3);
            bLp.rightMargin = dp(3);
            bottomBar.addView(tv, bLp);
            navButtons[i] = tv;
        }
        rootLayout.addView(bottomBar);

        setContentView(rootLayout);
    }

    private void buildChatTab() {
        chatPage = new LinearLayout(this);
        chatPage.setOrientation(LinearLayout.VERTICAL);

        // Compact Model Bar
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setPadding(dp(12), dp(8), dp(12), dp(6));

        chatModelChip = new TextView(this);
        chatModelChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        chatModelChip.setPadding(dp(10), dp(6), dp(10), dp(6));
        chatModelChip.setOnClickListener(v -> openModelPickerDialog());
        LinearLayout.LayoutParams mcLp = new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        mcLp.rightMargin = dp(6);
        bar.addView(chatModelChip, mcLp);

        TextView skillBtn = new TextView(this);
        skillBtn.setText("Skills");
        skillBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        skillBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
        skillBtn.setBackgroundDrawable(pillBg(Color.parseColor("#243047"), C_CYAN, 12));
        skillBtn.setTextColor(Color.WHITE);
        skillBtn.setOnClickListener(v -> openSkillDialog());
        bar.addView(skillBtn);

        chatPage.addView(bar);

        chatStatusLine = new TextView(this);
        chatStatusLine.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        chatStatusLine.setPadding(dp(14), dp(0), dp(14), dp(6));
        chatPage.addView(chatStatusLine);

        // Chat stream
        chatScroll = new ScrollView(this);
        chatMessages = new LinearLayout(this);
        chatMessages.setOrientation(LinearLayout.VERTICAL);
        chatMessages.setPadding(dp(12), dp(6), dp(12), dp(12));
        chatScroll.addView(chatMessages);
        LinearLayout.LayoutParams csLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        chatPage.addView(chatScroll, csLp);

        // Starter friendly bubble
        addBotBubble("Hallo! Ich bin dein lokales KI-Modell auf dem Galaxy A56 (Vulkan GPU). "
                + "Tipp oben auf das Modell zum Wechseln oder schreib mir direkt!",
                "Bereit · Xclipse 540 GPU");

        // Quick Prompt Chips
        HorizontalScrollView chipScroll = new HorizontalScrollView(this);
        chipScroll.setHorizontalScrollBarEnabled(false);
        chipScroll.setPadding(dp(10), dp(4), dp(10), dp(4));
        LinearLayout chipRow = new LinearLayout(this);
        chipRow.setOrientation(LinearLayout.HORIZONTAL);
        String[] prompts = new String[]{
            "Erkläre NPU vs GPU in 2 einfachen Sätzen.",
            "Once upon a time, a little robot found",
            "Was kann mein Exynos 1580 gerade?"
        };
        for (String p : prompts) {
            TextView c = new TextView(this);
            c.setText(p.length() > 30 ? p.substring(0, 29) + "..." : p);
            c.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            c.setTextColor(Color.parseColor("#E2E8F0"));
            c.setPadding(dp(10), dp(6), dp(10), dp(6));
            c.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), Color.parseColor("#334155"), 14));
            c.setOnClickListener(v -> sendChatMessage(p));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.rightMargin = dp(6);
            chipRow.addView(c, clp);
        }
        chipScroll.addView(chipRow);
        chatPage.addView(chipScroll);

        // Floating pill composer
        LinearLayout composer = new LinearLayout(this);
        composer.setOrientation(LinearLayout.HORIZONTAL);
        composer.setGravity(Gravity.CENTER_VERTICAL);
        composer.setPadding(dp(12), dp(6), dp(12), dp(10));

        chatInput = new EditText(this);
        chatInput.setHint("Nachricht an lokales Modell...");
        chatInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        chatInput.setPadding(dp(14), dp(10), dp(14), dp(10));
        chatInput.setMaxLines(4);
        LinearLayout.LayoutParams edLp = new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        edLp.rightMargin = dp(8);
        composer.addView(chatInput, edLp);

        sendBtn = new TextView(this);
        sendBtn.setText("Senden");
        sendBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        sendBtn.setTypeface(Typeface.DEFAULT_BOLD);
        sendBtn.setTextColor(Color.WHITE);
        sendBtn.setGravity(Gravity.CENTER);
        sendBtn.setPadding(dp(14), dp(10), dp(14), dp(10));
        sendBtn.setOnClickListener(v -> {
            String msg = chatInput.getText().toString().trim();
            if (!msg.isEmpty()) {
                chatInput.setText("");
                sendChatMessage(msg);
            }
        });
        composer.addView(sendBtn);
        chatPage.addView(composer);
    }

    private void buildCenterTab() {
        centerScroll = new ScrollView(this);
        centerContainer = new LinearLayout(this);
        centerContainer.setOrientation(LinearLayout.VERTICAL);
        centerContainer.setPadding(dp(14), dp(12), dp(14), dp(18));
        centerScroll.addView(centerContainer);

        // Honest Hardware Summary Cards
        addSectionTitle(centerContainer, "Ehrlicher Hardware-Status (Exynos 1580)");
        TextView honestNote = new TextView(this);
        honestNote.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        honestNote.setPadding(dp(12), dp(10), dp(12), dp(10));
        honestNote.setText(
                "• GPU (Xclipse 540 · Vulkan 1.3): Läuft komplett offen für eigene Chatbots (Q4_0/Q8_0/FP16) & Spiele.\n"
                + "• NPU (Samsung ENN 2.3 · /dev/vertex10): Echte Bilderkennung (.nnc) funktioniert live! "
                + "Eigene LLM-.nnc-Dateien brauchen noch Samsungs geschlossenen Offline-Compiler (NCP v26 CMDQ-Maschinencode) — daher keine Fake-NPU-LLMs.");
        honestNote.setBackgroundDrawable(pillBg(Color.parseColor("#162032"), C_AMBER, 12));
        honestNote.setTextColor(Color.parseColor("#E2E8F0"));
        centerContainer.addView(honestNote);

        // 1. Live Dynamic NPU Proof Card
        addSectionTitle(centerContainer, "1 · NPU Live-Beweis (Echtzeit auf /dev/vertex10)");
        Button npuBtn = makeActionButton("NPU Live-Beweis prüfen (Szene A vs B)", C_AMBER);
        centerContainer.addView(npuBtn);

        npuProofBox = makeOutputBox("Noch nicht gestartet. Vergleicht 2 verschiedene Bilder auf der echten Samsung-NPU.");
        centerContainer.addView(npuProofBox);
        npuBtn.setOnClickListener(v -> runDynamicNpuProof());

        // 2. Vulkan Quant Bench Card
        addSectionTitle(centerContainer, "2 · GPU Geschwindigkeits- & Quantisierungs-Test");
        Button qBtn = makeActionButton("Vulkan GPU Benchmark starten (FP32 / FP16 / Q8_0 / Q4_0)", C_CYAN);
        centerContainer.addView(qBtn);

        quantBarsLayout = new LinearLayout(this);
        quantBarsLayout.setOrientation(LinearLayout.VERTICAL);
        quantBarsLayout.setPadding(0, dp(6), 0, dp(4));
        centerContainer.addView(quantBarsLayout);

        quantBenchBox = makeOutputBox("Misst echte Kernel-Zeiten auf der Xclipse 540 GPU (512x512).");
        centerContainer.addView(quantBenchBox);
        qBtn.setOnClickListener(v -> runQuantBench());

        // 3. ENN Custom .nnc & TFLite Probe
        addSectionTitle(centerContainer, "3 · Eigene .nnc & TFLite-Konverter (Technik-Check)");
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        Button nncBtn = makeActionButton("TargetHw 1/2 testen", C_VIOLET);
        Button tflBtn = makeActionButton("TFLite -> .nnc", C_GREEN);
        LinearLayout.LayoutParams l1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        l1.rightMargin = dp(6);
        LinearLayout.LayoutParams l2 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        row.addView(nncBtn, l1);
        row.addView(tflBtn, l2);
        centerContainer.addView(row);

        customNncBox = makeOutputBox("Prüft ENN v211-Dateien im /data/local/tmp Ordner ehrlich gegen den Treiber.");
        centerContainer.addView(customNncBox);
        nncBtn.setOnClickListener(v -> runCustomNncTest());
        tflBtn.setOnClickListener(v -> runTfliteConvertTest());

        // 4. Export Diagnostic JSON
        Button expBtn = makeActionButton("Messwerte exportieren (JSON)", Color.parseColor("#334155"));
        LinearLayout.LayoutParams expLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        expLp.topMargin = dp(12);
        centerContainer.addView(expBtn, expLp);
        expBtn.setOnClickListener(v -> exportDiagnostics());
    }

    private void buildGamesTab() {
        gamesPage = new LinearLayout(this);
        gamesPage.setOrientation(LinearLayout.VERTICAL);
        gamesPage.setPadding(dp(10), dp(8), dp(10), dp(8));

        // Game Switcher
        LinearLayout switcher = new LinearLayout(this);
        switcher.setOrientation(LinearLayout.HORIZONTAL);
        gameTabFlappyBtn = new TextView(this);
        gameTabFlappyBtn.setText("Flappy AI (4 Modi)");
        gameTabFlappyBtn.setGravity(Gravity.CENTER);
        gameTabFlappyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        gameTabFlappyBtn.setTypeface(Typeface.DEFAULT_BOLD);
        gameTabFlappyBtn.setPadding(dp(8), dp(8), dp(8), dp(8));
        gameTabFlappyBtn.setOnClickListener(v -> switchGame(0));

        gameTabSwarmBtn = new TextView(this);
        gameTabSwarmBtn.setText("Neon Swarm (128x KI)");
        gameTabSwarmBtn.setGravity(Gravity.CENTER);
        gameTabSwarmBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        gameTabSwarmBtn.setTypeface(Typeface.DEFAULT_BOLD);
        gameTabSwarmBtn.setPadding(dp(8), dp(8), dp(8), dp(8));
        gameTabSwarmBtn.setOnClickListener(v -> switchGame(1));

        LinearLayout.LayoutParams s1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        s1.rightMargin = dp(6);
        LinearLayout.LayoutParams s2 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        switcher.addView(gameTabFlappyBtn, s1);
        switcher.addView(gameTabSwarmBtn, s2);
        gamesPage.addView(switcher);

        // Controls for Flappy
        flappyControlsRow = new LinearLayout(this);
        flappyControlsRow.setOrientation(LinearLayout.HORIZONTAL);
        flappyControlsRow.setGravity(Gravity.CENTER_VERTICAL);
        flappyControlsRow.setPadding(0, dp(6), 0, dp(4));
        String[] modes = new String[]{"NPU", "NPU+GPU", "GPU", "GPU+NPU"};
        for (int i = 0; i < 4; i++) {
            final int m = i;
            TextView mb = new TextView(this);
            mb.setText(modes[i]);
            mb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            mb.setTextColor(Color.WHITE);
            mb.setGravity(Gravity.CENTER);
            mb.setPadding(dp(6), dp(5), dp(6), dp(5));
            mb.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), C_CYAN, 8));
            mb.setOnClickListener(v -> {
                flappyView.setHardwareMode(m);
                Toast.makeText(this, "Flappy Modus: " + modes[m], Toast.LENGTH_SHORT).show();
            });
            LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            mlp.rightMargin = dp(4);
            flappyControlsRow.addView(mb, mlp);
        }
        flappyAutopilotSwitch = new Switch(this);
        flappyAutopilotSwitch.setText("KI");
        flappyAutopilotSwitch.setTextColor(Color.WHITE);
        flappyAutopilotSwitch.setChecked(true);
        flappyAutopilotSwitch.setOnCheckedChangeListener((b, chk) -> flappyView.setAutopilot(chk));
        flappyControlsRow.addView(flappyAutopilotSwitch);
        gamesPage.addView(flappyControlsRow);

        // Controls for Neon Swarm
        swarmControlsRow = new LinearLayout(this);
        swarmControlsRow.setOrientation(LinearLayout.HORIZONTAL);
        swarmControlsRow.setGravity(Gravity.CENTER_VERTICAL);
        swarmControlsRow.setPadding(0, dp(6), 0, dp(4));
        swarmNpuSwitch = new Switch(this);
        swarmNpuSwitch.setText("NPU Hazard-Scan (/dev/vertex10)");
        swarmNpuSwitch.setTextColor(Color.WHITE);
        swarmNpuSwitch.setChecked(false);
        swarmNpuSwitch.setOnCheckedChangeListener((b, chk) -> neonSwarmView.setUseNpuHazard(chk));
        swarmControlsRow.addView(swarmNpuSwitch, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        Button rstBtn = new Button(this);
        rstBtn.setText("Reset");
        rstBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        rstBtn.setOnClickListener(v -> neonSwarmView.resetSwarm());
        swarmControlsRow.addView(rstBtn);
        gamesPage.addView(swarmControlsRow);

        // Live Game Canvas
        flappyView = new FlappyBirdView(this);
        neonSwarmView = new NeonSwarmView(this);
        gameStage = new FrameLayout(this);
        gameStage.addView(flappyView);
        gameStage.addView(neonSwarmView);
        LinearLayout.LayoutParams stageLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        stageLp.topMargin = dp(4);
        stageLp.bottomMargin = dp(6);
        gamesPage.addView(gameStage, stageLp);

        // Bench Strip at bottom of Games
        Button benchGamesBtn = makeActionButton("Beide Spiele auf Hardware benchmarken (25 Frames/Modus)", C_GREEN);
        gamesPage.addView(benchGamesBtn);
        gamesBenchStatus = new TextView(this);
        gamesBenchStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        gamesBenchStatus.setTextColor(Color.parseColor("#CBD5E1"));
        gamesBenchStatus.setPadding(dp(4), dp(4), dp(4), dp(2));
        gamesPage.addView(gamesBenchStatus);

        gamesBarsLayout = new LinearLayout(this);
        gamesBarsLayout.setOrientation(LinearLayout.VERTICAL);
        gamesPage.addView(gamesBarsLayout);

        benchGamesBtn.setOnClickListener(v -> runGamesBenchmark());
        switchGame(0);
    }

    private void buildModelsTab() {
        modelsScroll = new ScrollView(this);
        modelsContainer = new LinearLayout(this);
        modelsContainer.setOrientation(LinearLayout.VERTICAL);
        modelsContainer.setPadding(dp(14), dp(12), dp(14), dp(18));
        modelsScroll.addView(modelsContainer);

        addSectionTitle(modelsContainer, "Kompatible Modelle für Galaxy A56");
        HorizontalScrollView fs = new HorizontalScrollView(this);
        fs.setHorizontalScrollBarEnabled(false);
        LinearLayout frow = new LinearLayout(this);
        String[][] filters = new String[][]{
            {"ALL", "Alle"},
            {"GPU_LLM", "Chat-LLMs (GPU)"},
            {"NPU_VISION", "NPU Vision"},
            {"HYBRID_MM", "Hybrid"},
            {"SAFETY_RESEARCH", "Uncensored"}
        };
        for (String[] f : filters) {
            TextView tv = new TextView(this);
            tv.setText(f[1]);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            tv.setTextColor(Color.WHITE);
            tv.setPadding(dp(10), dp(6), dp(10), dp(6));
            tv.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), C_CYAN, 12));
            tv.setOnClickListener(v -> {
                catalogFilter = f[0];
                populateCatalogCards();
            });
            LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            flp.rightMargin = dp(6);
            frow.addView(tv, flp);
        }
        fs.addView(frow);
        modelsContainer.addView(fs);

        modelCardsLayout = new LinearLayout(this);
        modelCardsLayout.setOrientation(LinearLayout.VERTICAL);
        modelCardsLayout.setPadding(0, dp(10), 0, 0);
        modelsContainer.addView(modelCardsLayout);
        populateCatalogCards();
    }

    private void populateCatalogCards() {
        modelCardsLayout.removeAllViews();
        List<HuggingFaceCatalog.ModelEntry> entries = HuggingFaceCatalog.getCatalog();
        for (HuggingFaceCatalog.ModelEntry e : entries) {
            if (!"ALL".equals(catalogFilter) && !catalogFilter.equals(e.category)) {
                continue;
            }
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(dp(12), dp(10), dp(12), dp(10));
            int badgeCol = e.abliterated ? C_RED : ("NPU".equals(e.hardwareTag) ? C_AMBER : C_CYAN);
            card.setBackgroundDrawable(pillBg(th().bgCard, badgeCol, 12));

            TextView title = new TextView(this);
            title.setText(e.name + "  [" + e.hardwareTag + " · " + e.quant + "]");
            title.setTextColor(th().textMain);
            title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            title.setTypeface(Typeface.DEFAULT_BOLD);
            card.addView(title);

            TextView meta = new TextView(this);
            meta.setText(e.sizeLabel + " · " + e.ramNeeded + " · ~" + e.speedEstimate);
            meta.setTextColor(badgeCol);
            meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            card.addView(meta);

            TextView desc = new TextView(this);
            desc.setText(e.summaryDe);
            desc.setTextColor(th().textMuted);
            desc.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            desc.setPadding(0, dp(4), 0, dp(6));
            card.addView(desc);

            LinearLayout btnRow = new LinearLayout(this);
            btnRow.setOrientation(LinearLayout.HORIZONTAL);

            File localExt = new File(extDir(), e.localFileName);
            File localPriv = new File(getFilesDir(), e.localFileName);
            File localTmp = new File("/data/local/tmp/" + e.localFileName);
            final File existing = localExt.isFile() ? localExt
                    : (localPriv.isFile() ? localPriv : (localTmp.isFile() ? localTmp : null));

            Button act = new Button(this);
            act.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            if (existing != null) {
                act.setText("Im Chat öffnen");
                act.setOnClickListener(v -> {
                    selectedModelPath = existing.getAbsolutePath();
                    prefs.edit().putString("model_path", selectedModelPath).apply();
                    refreshChatModelLabel();
                    selectTab(0);
                });
            } else {
                act.setText("HuggingFace öffnen");
                act.setOnClickListener(v -> {
                    Intent i = new Intent(Intent.ACTION_VIEW,
                            Uri.parse("https://huggingface.co/" + e.repoId));
                    startActivity(i);
                });
            }
            btnRow.addView(act);
            card.addView(btnRow);

            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.bottomMargin = dp(8);
            modelCardsLayout.addView(card, clp);
        }
    }

    private void selectTab(int idx) {
        currentTab = idx;
        chatPage.setVisibility(idx == 0 ? View.VISIBLE : View.GONE);
        centerScroll.setVisibility(idx == 1 ? View.VISIBLE : View.GONE);
        gamesPage.setVisibility(idx == 2 ? View.VISIBLE : View.GONE);
        modelsScroll.setVisibility(idx == 3 ? View.VISIBLE : View.GONE);
        syncActiveGamePlayback(idx == 2);
        updateNavStyles();
    }

    private void switchGame(int idx) {
        activeGameIdx = idx;
        flappyView.setVisibility(idx == 0 ? View.VISIBLE : View.GONE);
        neonSwarmView.setVisibility(idx == 1 ? View.VISIBLE : View.GONE);
        flappyControlsRow.setVisibility(idx == 0 ? View.VISIBLE : View.GONE);
        swarmControlsRow.setVisibility(idx == 1 ? View.VISIBLE : View.GONE);
        gameTabFlappyBtn.setBackgroundDrawable(pillBg(idx == 0 ? th().accent : th().bgCard, th().border, 10));
        gameTabFlappyBtn.setTextColor(idx == 0 ? Color.BLACK : th().textMain);
        gameTabSwarmBtn.setBackgroundDrawable(pillBg(idx == 1 ? th().accent : th().bgCard, th().border, 10));
        gameTabSwarmBtn.setTextColor(idx == 1 ? Color.BLACK : th().textMain);
        syncActiveGamePlayback(currentTab == 2);
    }

    private void syncActiveGamePlayback(boolean allowPlay) {
        if (!allowPlay) {
            if (flappyView != null) flappyView.pause();
            if (neonSwarmView != null) neonSwarmView.pause();
            return;
        }
        if (activeGameIdx == 0) {
            if (neonSwarmView != null) neonSwarmView.pause();
            if (flappyView != null) flappyView.start();
        } else {
            if (flappyView != null) flappyView.pause();
            if (neonSwarmView != null) neonSwarmView.start();
        }
    }

    private void updateNavStyles() {
        PersonaTheme t = th();
        for (int i = 0; i < 4; i++) {
            boolean act = (i == currentTab);
            navButtons[i].setBackgroundDrawable(
                    pillBg(act ? t.accent : t.bgCard, act ? t.accent : t.border, 10));
            navButtons[i].setTextColor(act ? Color.BLACK : t.textMuted);
        }
    }

    private void applyTheme() {
        PersonaTheme t = th();
        rootLayout.setBackgroundColor(t.bgCanvas);
        headerLayout.setBackgroundColor(t.bgTop);
        bottomBar.setBackgroundColor(t.bgTop);
        titleView.setTextColor(t.textMain);
        titleView.setTypeface(t.monoUi ? Typeface.MONOSPACE : Typeface.DEFAULT_BOLD);

        chatInput.setBackgroundDrawable(pillBg(t.composerBg, t.border, 18));
        chatInput.setTextColor(t.textMain);
        chatInput.setHintTextColor(t.textMuted);
        sendBtn.setBackgroundDrawable(pillBg(t.accent, 0, 16));
        sendBtn.setTextColor(Color.BLACK);

        refreshHeaderPills();
        refreshChatModelLabel();
        updateNavStyles();
    }

    private void refreshHeaderPills() {
        PersonaTheme t = th();
        personaChip.setText(t.label + " ▾");
        personaChip.setTextColor(t.accent);
        personaChip.setBackgroundDrawable(pillBg(t.bgCard, t.accent, 12));

        modeTogglePill.setText(proMode ? "Profi" : "Einfach");
        modeTogglePill.setTextColor(proMode ? C_VIOLET : t.textMain);
        modeTogglePill.setBackgroundDrawable(pillBg(t.bgCard, proMode ? C_VIOLET : t.border, 12));

        gpuPill.setText((gpuOk ? "✓ " : "… ") + "GPU · " + gpuName);
        gpuPill.setTextColor(gpuOk ? C_GREEN : t.textMuted);
        gpuPill.setBackgroundDrawable(pillBg(t.bgCard, gpuOk ? C_GREEN : t.border, 10));

        npuPill.setText((npuOk ? "⚠ " : "… ") + "NPU · " + ennVersion + " (Vision .nnc)");
        npuPill.setTextColor(npuOk ? C_AMBER : t.textMuted);
        npuPill.setBackgroundDrawable(pillBg(t.bgCard, npuOk ? C_AMBER : t.border, 10));
    }

    private void refreshChatModelLabel() {
        PersonaTheme t = th();
        String label = "Demo-LM (Mini 1.2 MB)";
        if (!selectedModelPath.isEmpty()) {
            label = new File(selectedModelPath).getName();
        }
        String qName = selectedQuant == 2 ? "Q8_0" : (selectedQuant == 3 ? "FP16" : "Q4_0");
        chatModelChip.setText("Modell: " + label + " ▾");
        chatModelChip.setTextColor(t.textMain);
        chatModelChip.setBackgroundDrawable(pillBg(t.bgCard, t.border, 12));

        boolean isChatMl = !selectedModelPath.isEmpty() && !label.startsWith("stories");
        chatStatusLine.setTextColor(t.textMuted);
        chatStatusLine.setText(String.format(Locale.US,
                "Vulkan Xclipse 540 (%s) · %s · Skill: %s",
                qName,
                isChatMl ? "ChatML-Prompt aktiv" : "Raw-Completion",
                activeSkillName));
    }

    private void probeHardwareLightweight() {
        worker.execute(() -> {
            try {
                ExyNovaNative.nativeInitialize();
                String raw = ExyNovaNative.nativeProbeAllJson();
                lastDiagJson = raw;
                JSONObject j = new JSONObject(raw);
                JSONObject gpu = j.optJSONObject("gpu");
                JSONObject npu = j.optJSONObject("npu");
                boolean gOk = gpu != null && gpu.optBoolean("ready", false);
                String gName = gpu != null ? gpu.optString("device_name", "Xclipse 540") : "Xclipse 540";
                boolean nOk = npu != null && npu.optBoolean("initialized", false);
                String nVer = npu != null ? npu.optString("enn_version", "ENN 2.3") : "ENN 2.3";
                runOnUiThread(() -> {
                    gpuOk = gOk;
                    npuOk = nOk;
                    if (!gName.isEmpty()) gpuName = gName.replace("Samsung ", "");
                    if (!nVer.isEmpty()) ennVersion = nVer;
                    refreshHeaderPills();
                });
            } catch (Throwable e) {
                Log.e(TAG, "probeHardwareLightweight failed", e);
            }
        });
    }

    private void addUserBubble(String text) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setGravity(Gravity.END);

        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(th().textMain);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        tv.setPadding(dp(14), dp(10), dp(14), dp(10));
        tv.setBackgroundDrawable(pillBg(th().userBubble, th().border, 16));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.leftMargin = dp(44);
        lp.bottomMargin = dp(8);
        wrap.addView(tv, lp);

        chatMessages.addView(wrap);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
    }

    private TextView addBotBubble(String text, String meta) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(14), dp(10), dp(14), dp(10));
        card.setBackgroundDrawable(pillBg(th().botBubble, th().border, 16));

        TextView body = new TextView(this);
        body.setText(text);
        body.setTextColor(th().textMain);
        body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        body.setTypeface(th().serifBot ? Typeface.SERIF : Typeface.DEFAULT);
        card.addView(body);

        TextView foot = new TextView(this);
        foot.setText(meta);
        foot.setTextColor(th().textMuted);
        foot.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        foot.setPadding(0, dp(6), 0, 0);
        card.addView(foot);

        card.setOnLongClickListener(v -> {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("ExyNova Chat", body.getText()));
                Toast.makeText(this, "Antwort kopiert", Toast.LENGTH_SHORT).show();
            }
            return true;
        });

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.rightMargin = dp(24);
        lp.bottomMargin = dp(10);
        chatMessages.addView(card, lp);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
        return body;
    }

    private String formatPromptForModel(String userText) {
        String name = selectedModelPath.isEmpty() ? "" : new File(selectedModelPath).getName();
        boolean isChatMl = !name.isEmpty() && !name.startsWith("stories");
        if (!isChatMl) {
            return userText;
        }
        String sys = activeSkillPrompt.isEmpty()
                ? "Du bist ExyNova, ein präziser deutscher KI-Assistent auf dem Samsung Galaxy A56."
                : activeSkillPrompt;
        return "<|im_start|>system\n" + sys + "<|im_end|>\n"
                + "<|im_start|>user\n" + userText + "<|im_end|>\n"
                + "<|im_start|>assistant\n";
    }

    private void sendChatMessage(String userText) {
        sendChatMessage(userText, 72);
    }

    private void sendChatMessage(String userText, final int maxTokens) {
        addUserBubble(userText);
        final TextView pending = addBotBubble("Denkt nach auf Vulkan Xclipse 540...", "Inferenz läuft");
        final String formattedPrompt = formatPromptForModel(userText);
        final String modelCopy = selectedModelPath;
        final int qCopy = selectedQuant;

        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeRunLlmModelJson(
                        modelCopy, formattedPrompt, maxTokens, 0.2f, qCopy, false);
                JSONObject j = new JSONObject(raw);
                if (!j.optBoolean("ok", false)) {
                    String err = j.optString("error", "Unbekannter Fehler");
                    runOnUiThread(() -> {
                        pending.setText("Fehler: " + err);
                        Log.i(TAG, "CHAT_DONE");
                    });
                    return;
                }
                String gen = j.optString("text", "").trim();
                gen = gen.replace("<|im_end|>", "").replace("<|endoftext|>", "").trim();
                final String finalGen = gen.isEmpty() ? "(Keine Tokens generiert)" : gen;
                final double tps = j.optDouble("tokens_per_sec", 0.0);
                final int toks = j.optInt("tokens_generated", 0);
                final double decMs = j.optDouble("decode_ms", 0.0);
                final String qName = j.optString("quant", "Q4_0");
                final boolean vk = j.optBoolean("used_vulkan_gpu", false);
                runOnUiThread(() -> {
                    pending.setText(finalGen);
                    LinearLayout parent = (LinearLayout) pending.getParent();
                    if (parent != null && parent.getChildCount() > 1) {
                        TextView foot = (TextView) parent.getChildAt(1);
                        foot.setText(String.format(Locale.US,
                                "%.2f tok/s · %d Tokens · %.0f ms · %s %s",
                                tps, toks, decMs, vk ? "Vulkan GPU" : "CPU", qName));
                    }
                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                    Log.i(TAG, "CHAT_DONE");
                });
            } catch (Throwable e) {
                runOnUiThread(() -> {
                    pending.setText("Fehler: " + e.getMessage());
                    Log.i(TAG, "CHAT_DONE");
                });
            }
        });
    }

    private void runDynamicNpuProof() {
        npuProofBox.setText("Führe 2 reale Szenen auf /dev/vertex10 aus...");
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeVerifyNpuDynamicJson(DEFAULT_NNC);
                JSONObject j = new JSONObject(raw);
                boolean ok = j.optBoolean("ok", false);
                String text = String.format(Locale.US,
                        "Ergebnis: %s\n"
                        + "NPU-Knoten: %s (%d Bytes Input -> %d Bytes Output)\n"
                        + "Szene A (Objekt oben)  : %.2f ms · Hash %s · Schwerpunkt Y=%.3f\n"
                        + "Szene B (Objekt unten) : %.2f ms · Hash %s · Schwerpunkt Y=%.3f\n"
                        + "Mittlerer Bild-Unterschied: %.5f  (Differieren=%s)",
                        ok ? "ECHTE NPU-BERECHNUNG BEWIESEN" : ("Fehlgeschlagen: " + j.optString("error")),
                        j.optString("device", "/dev/vertex10"),
                        j.optInt("in_bytes", 0),
                        j.optInt("out_bytes", 0),
                        j.optDouble("exec_a_ms", 0.0),
                        j.optString("out_fnv1a_a", "-"),
                        j.optDouble("centroid_a", 0.5),
                        j.optDouble("exec_b_ms", 0.0),
                        j.optString("out_fnv1a_b", "-"),
                        j.optDouble("centroid_b", 0.5),
                        j.optDouble("mean_abs_diff", 0.0),
                        j.optBoolean("outputs_differ", false) ? "JA" : "NEIN");
                runOnUiThread(() -> npuProofBox.setText(text));
            } catch (Throwable e) {
                runOnUiThread(() -> npuProofBox.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void runQuantBench() {
        quantBenchBox.setText("Benchmark läuft auf Xclipse 540...");
        quantBarsLayout.removeAllViews();
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeRunQuantBenchJson(512, 512, 15);
                lastDiagJson = raw;
                JSONObject j = new JSONObject(raw);
                JSONArray arr = j.optJSONArray("results");
                StringBuilder sb = new StringBuilder();
                double maxUs = 1.0;
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        maxUs = Math.max(maxUs, arr.getJSONObject(i).optDouble("p50_us", 1.0));
                    }
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject r = arr.getJSONObject(i);
                        sb.append(String.format(Locale.US,
                                "%-12s %7.1f µs  (%4.2fx Speedup · MaxErr %.4f)\n",
                                r.optString("name"), r.optDouble("p50_us"),
                                r.optDouble("speedup"), r.optDouble("max_err")));
                    }
                }
                final double maxUsFinal = maxUs;
                runOnUiThread(() -> {
                    quantBenchBox.setText(sb.toString().trim());
                    if (arr != null) {
                        for (int i = 0; i < arr.length(); i++) {
                            JSONObject r = arr.optJSONObject(i);
                            if (r == null) continue;
                            double us = r.optDouble("p50_us", 0.0);
                            double sp = r.optDouble("speedup", 1.0);
                            String nm = r.optString("name");
                            int col = nm.contains("Q4") ? C_GREEN : (nm.contains("Q8") ? C_CYAN : C_AMBER);
                            addMetricBar(quantBarsLayout, nm, us / maxUsFinal,
                                    String.format(Locale.US, "%.1f µs (%.2fx)", us, sp), col);
                        }
                    }
                });
            } catch (Throwable e) {
                runOnUiThread(() -> quantBenchBox.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void runCustomNncTest() {
        customNncBox.setText("Teste TargetHw=1/2 .nnc FlatBuffer gegen Samsung ENN...");
        worker.execute(() -> {
            try {
                String nncDir = new File(extDir(), "valid_add_cpu_hw1.nnc").isFile()
                        ? extDir().getAbsolutePath() : "/data/local/tmp";
                String raw = ExyNovaNative.nativeTestEnnCustomGraphsJson(nncDir);
                JSONObject j = new JSONObject(raw);
                JSONArray arr = j.optJSONArray("probes");
                StringBuilder sb = new StringBuilder();
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject p = arr.getJSONObject(i);
                        if (!p.optBoolean("exists", false)) continue;
                        sb.append(String.format(Locale.US,
                                "%s -> open:%s  exec:%s  (%s)\n",
                                p.optString("file"),
                                p.optBoolean("opened") ? "OK" : "FAIL",
                                p.optBoolean("executed") ? "OK" : "FAIL",
                                p.optString("error", p.optString("ret_name", ""))));
                    }
                }
                final String out = sb.length() == 0
                        ? "Keine .nnc-Testdateien unter /data/local/tmp gefunden." : sb.toString().trim();
                runOnUiThread(() -> customNncBox.setText(out));
            } catch (Throwable e) {
                runOnUiThread(() -> customNncBox.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void runTfliteConvertTest() {
        customNncBox.setText("Konvertiere " + DEFAULT_TFLITE + " -> .nnc...");
        worker.execute(() -> {
            try {
                String outPath = new File(getFilesDir(), "mlcata_converted.nnc").getAbsolutePath();
                String raw = ExyNovaNative.nativeConvertTfliteToNncJson(DEFAULT_TFLITE, outPath, true);
                JSONObject j = new JSONObject(raw);
                String txt = String.format(Locale.US,
                        "TFLite Konverter: %s\nGröße: %d B -> %d B\nENN Open: %s · Exec: %s\nHinweis: %s",
                        j.optBoolean("ok") ? "OK" : "Fehler",
                        j.optInt("input_bytes", 0), j.optInt("output_bytes", 0),
                        j.optBoolean("npu_opened") ? "OK" : "Abgelehnt",
                        j.optBoolean("npu_executed") ? "OK" : "Abgelehnt",
                        j.optString("run_error", j.optString("summary", "")));
                runOnUiThread(() -> customNncBox.setText(txt));
            } catch (Throwable e) {
                runOnUiThread(() -> customNncBox.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void runGamesBenchmark() {
        gamesBenchStatus.setText("Benchmark läuft (Flappy AI 4 Modi + Neon Swarm 128x KI)...");
        gamesBarsLayout.removeAllViews();
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeBenchGamesJson(25, DEFAULT_NNC);
                JSONObject j = new JSONObject(raw);
                JSONArray fl = j.optJSONArray("flappy");
                JSONArray sw = j.optJSONArray("neon_swarm");
                double maxMs = 1.0;
                if (fl != null) {
                    for (int i = 0; i < fl.length(); i++) {
                        maxMs = Math.max(maxMs, fl.getJSONObject(i).optDouble("mean_total_ms", 1.0));
                    }
                }
                if (sw != null) {
                    for (int i = 0; i < sw.length(); i++) {
                        maxMs = Math.max(maxMs, sw.getJSONObject(i).optDouble("mean_total_ms", 1.0));
                    }
                }
                final double capMs = maxMs;
                runOnUiThread(() -> {
                    gamesBenchStatus.setText("25 Frames je Modus auf echter Hardware gemessen:");
                    if (fl != null) {
                        for (int i = 0; i < fl.length(); i++) {
                            JSONObject o = fl.optJSONObject(i);
                            if (o == null) continue;
                            double ms = o.optDouble("mean_total_ms", 0.0);
                            double hz = o.optDouble("hz", 0.0);
                            addMetricBar(gamesBarsLayout, "Flappy · " + o.optString("mode"),
                                    ms / capMs, String.format(Locale.US, "%.2f ms (%.0f Hz)", ms, hz), C_CYAN);
                        }
                    }
                    if (sw != null) {
                        for (int i = 0; i < sw.length(); i++) {
                            JSONObject o = sw.optJSONObject(i);
                            if (o == null) continue;
                            double ms = o.optDouble("mean_total_ms", 0.0);
                            double hz = o.optDouble("hz", 0.0);
                            addMetricBar(gamesBarsLayout, "Swarm · " + o.optString("mode"),
                                    ms / capMs, String.format(Locale.US, "%.2f ms (%.0f Hz)", ms, hz), C_GREEN);
                        }
                    }
                });
            } catch (Throwable e) {
                runOnUiThread(() -> gamesBenchStatus.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void exportDiagnostics() {
        try {
            File f = new File(getFilesDir(), "exynova_diag.json");
            try (FileWriter fw = new FileWriter(f)) {
                fw.write(lastDiagJson);
            }
            Toast.makeText(this, "Gespeichert: " + f.getAbsolutePath(), Toast.LENGTH_LONG).show();
        } catch (Throwable e) {
            Toast.makeText(this, "Export-Fehler: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    private void openThemePicker() {
        String[] items = new String[THEMES.length];
        for (int i = 0; i < THEMES.length; i++) {
            items[i] = THEMES[i].label + " — " + THEMES[i].subtitle;
        }
        new AlertDialog.Builder(this)
                .setTitle("Oberflächen-Design wählen")
                .setItems(items, (d, which) -> {
                    themeIdx = which;
                    prefs.edit().putInt("theme_idx", themeIdx).apply();
                    applyTheme();
                })
                .show();
    }

    private void openModelPickerDialog() {
        List<File> files = listLocalExyllmFiles();
        List<String> labels = new ArrayList<>();
        final List<String> paths = new ArrayList<>();
        labels.add("Eingebautes Demo-LM (1.2 MB)");
        paths.add("");
        for (File f : files) {
            labels.add(String.format(Locale.US, "%s (%.1f MB)", f.getName(), f.length() / (1024.0 * 1024.0)));
            paths.add(f.getAbsolutePath());
        }
        new AlertDialog.Builder(this)
                .setTitle("Lokales KI-Modell wählen")
                .setItems(labels.toArray(new String[0]), (d, which) -> {
                    selectedModelPath = paths.get(which);
                    prefs.edit().putString("model_path", selectedModelPath).apply();
                    refreshChatModelLabel();
                })
                .show();
    }

    private void openSkillDialog() {
        final String[][] skills = new String[][]{
            {"Aus (Standard)", ""},
            {"Erklärer (Alltags-Beispiele)", "Erkläre alles extrem einfach für Einsteiger mit Alltagsbeispielen auf Deutsch."},
            {"Exynos Kernel-Engineer", "Antworte präzise zu Vulkan, SPIR-V, ENN .nnc und ARM64 auf dem Galaxy A56."},
            {"Kurz-Coach", "Antworte in maximal 3 klaren Stichpunkten auf Deutsch."}
        };
        String[] labels = new String[skills.length];
        for (int i = 0; i < skills.length; i++) labels[i] = skills[i][0];
        new AlertDialog.Builder(this)
                .setTitle("Chat-Skill aktivieren")
                .setItems(labels, (d, which) -> {
                    activeSkillName = skills[which][0];
                    activeSkillPrompt = skills[which][1];
                    prefs.edit().putString("skill_name", activeSkillName)
                            .putString("skill_prompt", activeSkillPrompt).apply();
                    refreshChatModelLabel();
                })
                .show();
    }

    private void addSectionTitle(LinearLayout parent, String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(C_CYAN);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(0, dp(14), 0, dp(6));
        parent.addView(tv);
    }

    private Button makeActionButton(String text, int accentCol) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(Color.WHITE);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        b.setAllCaps(false);
        b.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), accentCol, 10));
        b.setPadding(dp(10), dp(8), dp(10), dp(8));
        return b;
    }

    private TextView makeOutputBox(String initial) {
        TextView tv = new TextView(this);
        tv.setText(initial);
        tv.setTextColor(Color.parseColor("#E2E8F0"));
        tv.setTypeface(Typeface.MONOSPACE);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        tv.setPadding(dp(12), dp(10), dp(12), dp(10));
        tv.setBackgroundDrawable(pillBg(Color.parseColor("#0D1526"), Color.parseColor("#24324D"), 10));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(6);
        tv.setLayoutParams(lp);
        return tv;
    }

    private void addMetricBar(LinearLayout parent, String label, double ratio, String valText, int color) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.VERTICAL);
        row.setPadding(0, dp(3), 0, dp(3));

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        TextView l = new TextView(this);
        l.setText(label);
        l.setTextColor(Color.parseColor("#E2E8F0"));
        l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        hdr.addView(l, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView v = new TextView(this);
        v.setText(valText);
        v.setTextColor(color);
        v.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        v.setTypeface(Typeface.MONOSPACE);
        hdr.addView(v);
        row.addView(hdr);

        FrameLayout track = new FrameLayout(this);
        track.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), 0, 4));
        View fill = new View(this);
        fill.setBackgroundDrawable(pillBg(color, 0, 4));
        float r = (float) Math.max(0.06, Math.min(1.0, ratio));
        track.post(() -> {
            int tw = track.getWidth();
            if (tw > 0) {
                fill.setLayoutParams(new FrameLayout.LayoutParams(
                        Math.max(dp(10), Math.round(tw * r)), dp(7)));
            }
        });
        track.addView(fill, new FrameLayout.LayoutParams(dp(40), dp(7)));
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(7));
        tlp.topMargin = dp(2);
        row.addView(track, tlp);
        parent.addView(row);
    }
}
