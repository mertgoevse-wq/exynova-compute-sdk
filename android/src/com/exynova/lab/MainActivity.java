package com.exynova.lab;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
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
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {
    private static final String TAG = "ExyNovaLab";
    private static final String PREFS_NAME = "exynova_lab_v6_prefs";
    private static final int REQ_PICK_IMAGE = 7001;

    private static final String NNC_HUMANSEG =
            "/system/cameradata/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    private static final String NNC_SID =
            "/system/cameradata/portrait_data/SRIB_SID_INT16_V018_ex8845_enn200b.nnc";
    private static final String NNC_UPSCALER =
            "/vendor/etc/midas/SRIBMidas_aiUPSCALER_2X_V210_FP16_rose.nnc";
    private static final String NNC_DEBLUR =
            "/vendor/etc/midas/SRIBMidas_aiDEBLUR_V140_INT16_rose.nnc";

    private static final int C_GREEN = Color.parseColor("#10A37F");
    private static final int C_CYAN = Color.parseColor("#38BDF8");
    private static final int C_AMBER = Color.parseColor("#F59E0B");
    private static final int C_VIOLET = Color.parseColor("#A78BFA");
    private static final int C_RED = Color.parseColor("#EF4444");

    private static final class PersonaTheme {
        final String id, label;
        final int bgCanvas, bgTop, bgCard, border;
        final int userBubble, botCodeBg, composerBg, accent, textMain, textMuted;
        final boolean serifBot;

        PersonaTheme(String id, String label,
                     String bgCanvas, String bgTop, String bgCard, String border,
                     String userBubble, String botCodeBg, String composerBg,
                     String accent, String textMain, String textMuted, boolean serifBot) {
            this.id = id;
            this.label = label;
            this.bgCanvas = Color.parseColor(bgCanvas);
            this.bgTop = Color.parseColor(bgTop);
            this.bgCard = Color.parseColor(bgCard);
            this.border = Color.parseColor(border);
            this.userBubble = Color.parseColor(userBubble);
            this.botCodeBg = Color.parseColor(botCodeBg);
            this.composerBg = Color.parseColor(composerBg);
            this.accent = Color.parseColor(accent);
            this.textMain = Color.parseColor(textMain);
            this.textMuted = Color.parseColor(textMuted);
            this.serifBot = serifBot;
        }
    }

    private static final PersonaTheme[] THEMES = new PersonaTheme[]{
        new PersonaTheme("chatgpt", "ChatGPT / Codex", "#212121", "#171717", "#2B2B2B", "#3A3A3A",
                "#2F2F2F", "#171717", "#2F2F2F", "#10A37F", "#ECECEC", "#9B9B9B", false),
        new PersonaTheme("claude", "Claude", "#1F1E1B", "#171614", "#2B2823", "#3E3830",
                "#322E27", "#171614", "#2B2823", "#D97757", "#F5EFE6", "#A9A195", true),
        new PersonaTheme("deepseek", "DeepSeek", "#101624", "#0B101B", "#182238", "#273759",
                "#1E2E4E", "#0C1220", "#182238", "#4D6BFE", "#EDF2FF", "#94A3B8", false),
        new PersonaTheme("antigravity", "Antigravity", "#0B0F19", "#070A12", "#141C2E", "#253552",
                "#172A45", "#090E1A", "#151F33", "#22D3EE", "#F8FAFC", "#94A3B8", false),
        new PersonaTheme("freebuff", "Freebuff CLI", "#111315", "#0B0D0E", "#1A1E21", "#2D363D",
                "#1F262B", "#0B0D0E", "#1A1E21", "#84CC16", "#ECFCCB", "#8CA38A", false)
    };

    private static final class SkillDef {
        final String id, title, summary, promptRule;
        SkillDef(String id, String title, String summary, String promptRule) {
            this.id = id;
            this.title = title;
            this.summary = summary;
            this.promptRule = promptRule;
        }
    }

    private static final List<SkillDef> BUILTIN_SKILLS = Arrays.asList(
        new SkillDef("de-clear", "Deutsch & Struktur", "Klare Sätze mit Aufzählungen ohne unnötiges Füllwort.",
                "Antworte präzise auf Deutsch und nutze kurze Absätze oder Bullet-Points."),
        new SkillDef("exynos-npu", "Exynos NPU Experte", "Kennt /dev/vertex10, ENN 2.3.30 und Sister-.nnc-Modelle.",
                "Berücksichtige bei Hardware-Fragen die Samsung Exynos 1580 ENN 2.3.30 NPU (/dev/vertex10)."),
        new SkillDef("vulkan-rdna", "Vulkan RDNA3 Coder", "Optimiert Compute-Kernels auf Xclipse 540 Wave64 & Q4_0.",
                "Bevorzuge bei GPU-Code saubere GLSL/Vulkan-Compute-Beispiele mit Wave64-Fokus."),
        new SkillDef("concise-code", "Praxis-Code", "Liefert direkt ausführbare Codebeispiele mit kurzer Erklärung.",
                "Gib bei Codefragen zuerst lauffähigen Code und danach 2 kurze Hinweise."),
        new SkillDef("evidence-strict", "Nur echte Messwerte", "Erfindet keine Benchmarks oder Zahlen.",
                "Nenne niemals geschätzte Hardwarewerte als Fakt; bleibe strikt bei gemessenen Werten.")
    );

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean isGenerating = new AtomicBoolean(false);
    private SharedPreferences prefs;
    private ChatSessionStore sessionStore;
    private ChatSessionStore.ChatSession activeSession;
    private final Set<String> activeSkillIds = new LinkedHashSet<>();

    private int currentTab = 0; // 0=Chat, 1=Bild&NPU, 2=Spiele, 3=System
    private int themeIdx = 0;
    private String selectedModelPath = "";
    private boolean visionModeActive = false;

    // Honest HW status
    private boolean gpuOk = false;
    private boolean npuOk = false;

    // Root & Chrome
    private FrameLayout rootFrame;
    private LinearLayout mainColumn, headerLayout, drawerPanel, drawerNavList, drawerHistoryList;
    private FrameLayout tabHost;
    private View drawerScrim;
    private TextView topModelTitle, topNewChatBtn, topMenuBtn, drawerThemeChip, drawerHwStatus;
    private final TextView[] drawerNavBtns = new TextView[4];

    // Tab 0: ChatGPT Chat
    private LinearLayout chatPage, emptyStateView, chatMessages, attachmentBar;
    private ScrollView chatScroll;
    private TextView emptyTitleView, emptySubView, attachmentChip, npuAttachPill, sendStopBtn;
    private EditText chatInput;

    // Tab 1: Bild & NPU Studio
    private ScrollView studioScroll;
    private LinearLayout studioContainer;
    private String selectedNncPath = NNC_HUMANSEG;
    private int studioSceneId = 0;
    private int[] customStudioPixels = null;
    private Bitmap lastStudioOutputBmp = null;
    private TextView studioModelChip, studioSpeedPill, studioResultBox;
    private ImageView studioBeforeView, studioAfterView;

    // Tab 2: Spiele
    private LinearLayout gamesPage, flappyControlsRow, swarmControlsRow, gamesBarsLayout;
    private int activeGameIdx = 0;
    private FlappyBirdView flappyView;
    private NeonSwarmView neonSwarmView;
    private TextView gameTabFlappyBtn, gameTabSwarmBtn, gamesBenchStatus;
    private Switch flappyAutopilotSwitch, swarmNpuSwitch;

    // Tab 3: Modelle, Skills & System
    private ScrollView sysScroll;
    private LinearLayout sysContainer, quantBarsLayout, skillCardsLayout, modelCardsLayout;
    private TextView sysOutBox;
    private String catalogFilter = "ALL";
    private final List<TextView> filterChips = new ArrayList<>();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);

        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        themeIdx = Math.max(0, Math.min(THEMES.length - 1, prefs.getInt("theme_idx", 0)));
        selectedModelPath = prefs.getString("model_path", "");
        if (selectedModelPath.isEmpty() || !new File(selectedModelPath).isFile()) {
            selectedModelPath = findBestLocalModelPath();
        }
        String savedSkills = prefs.getString("active_skills", "de-clear,evidence-strict");
        if (!savedSkills.isEmpty()) {
            for (String s : savedSkills.split(",")) {
                if (!s.trim().isEmpty()) activeSkillIds.add(s.trim());
            }
        }

        sessionStore = new ChatSessionStore(getFilesDir());
        List<ChatSessionStore.ChatSession> existing = sessionStore.getSessions();
        activeSession = existing.isEmpty() ? sessionStore.createNewSession() : existing.get(0);

        buildUi();
        applyTheme();
        loadSessionIntoChatUi(activeSession);
        selectTab(0);
        probeHardwareLightweight();
        handleLaunchIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        handleLaunchIntent(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (currentTab == 2) syncActiveGamePlayback(true);
    }

    @Override
    protected void onPause() {
        super.onPause();
        syncActiveGamePlayback(false);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        ExyNovaNative.nativeCancelLlm();
        if (flappyView != null) flappyView.release();
        if (neonSwarmView != null) neonSwarmView.release();
        worker.shutdownNow();
    }

    @Override
    public void onBackPressed() {
        if (drawerPanel != null && drawerPanel.getVisibility() == View.VISIBLE) {
            toggleDrawer(false);
            return;
        }
        if (currentTab != 0) {
            selectTab(0);
            return;
        }
        super.onBackPressed();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_IMAGE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            final Uri uri = data.getData();
            worker.execute(() -> {
                try (InputStream is = getContentResolver().openInputStream(uri)) {
                    Bitmap src = BitmapFactory.decodeStream(is);
                    if (src != null) {
                        Bitmap scaled = Bitmap.createScaledBitmap(src, 256, 256, true);
                        int[] px = new int[256 * 256];
                        scaled.getPixels(px, 0, 256, 0, 0, 256, 256);
                        customStudioPixels = px;
                        runOnUiThread(() -> {
                            visionModeActive = true;
                            refreshAttachmentBar();
                            Toast.makeText(this, "Foto geladen — NPU+GPU bereit!", Toast.LENGTH_SHORT).show();
                            if (currentTab == 1) runNpuStudio();
                        });
                    }
                } catch (Throwable e) {
                    runOnUiThread(() -> Toast.makeText(this, "Foto-Fehler: " + e.getMessage(), Toast.LENGTH_SHORT).show());
                }
            });
        }
    }

    private File extDir() {
        File d = getExternalFilesDir(null);
        return d != null ? d : getFilesDir();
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

    private void handleLaunchIntent(Intent intent) {
        if (intent == null) return;
        String autoModel = intent.getStringExtra("auto_model");
        if (autoModel != null && !autoModel.isEmpty()) {
            File f = PathSafetyGuard.resolveContainedFileName(
                    autoModel, extDir(), getFilesDir(), new File("/data/local/tmp"));
            if (f != null) {
                selectedModelPath = f.getAbsolutePath();
                refreshHeaderModelTitle();
            }
        }
        int openTab = intent.getIntExtra("open_tab", -1);
        if (openTab >= 0 && openTab <= 3) selectTab(openTab);
        int openGame = intent.getIntExtra("open_game", -1);
        if (openGame >= 0 && openGame <= 1) switchGame(openGame);

        String autoNnc = intent.getStringExtra("auto_nnc");
        if (autoNnc != null && !autoNnc.isEmpty()) {
            String safeNnc = PathSafetyGuard.resolveContainedPath(
                    autoNnc,
                    new File("/system/cameradata/portrait_data"),
                    new File("/vendor/etc/portrait_data"),
                    new File("/vendor/etc/midas"),
                    new File("/vendor/etc/saiv"),
                    extDir(),
                    new File("/data/local/tmp"));
            if (!safeNnc.isEmpty()) {
                selectedNncPath = safeNnc;
                if (studioModelChip != null) studioModelChip.setText("NPU-Modell: " + new File(selectedNncPath).getName() + " ▾");
            }
        }

        String preset = intent.getStringExtra("auto_prompt_preset");
        String autoPrompt = intent.getStringExtra("auto_prompt");
        if ("gpu_npu_de".equals(preset)) {
            autoPrompt = "Was ist der Unterschied zwischen einer GPU und einer NPU im Smartphone?";
        }
        final int autoMaxTok = intent.getIntExtra("auto_max_tokens", 160);
        if (autoPrompt != null && !autoPrompt.isEmpty()) {
            final String pCopy = autoPrompt;
            chatPage.postDelayed(() -> sendChatMessage(pCopy, autoMaxTok), 350L);
        }

        String autoAction = intent.getStringExtra("auto_action");
        if (intent.getBooleanExtra("open_drawer", false)) {
            rootFrame.postDelayed(() -> toggleDrawer(true), 250L);
        }
        if ("studio_demo".equals(autoAction)) {
            selectTab(1);
            mainColumn.postDelayed(this::runNpuStudio, 300L);
        } else if ("vision_chat_demo".equals(autoAction)) {
            selectTab(0);
            visionModeActive = true;
            refreshAttachmentBar();
            chatPage.postDelayed(() -> sendVisionChatMessage("Was sieht die NPU auf dem Bild?"), 350L);
        } else if ("games_demo".equals(autoAction)) {
            selectTab(2);
            switchGame(1);
            swarmNpuSwitch.setChecked(true);
            mainColumn.postDelayed(this::runGamesBenchmark, 300L);
        } else if ("system_demo".equals(autoAction)) {
            selectTab(3);
            mainColumn.postDelayed(this::runSisterProbe, 300L);
        } else if ("dump_suite".equals(autoAction)) {
            worker.execute(() -> {
                try {
                    ExyNovaNative.nativeInitialize();
                    String qRaw = ExyNovaNative.nativeRunQuantBenchJson(512, 512, 15);
                    String nRaw = ExyNovaNative.nativeVerifyNpuDynamicJson(NNC_HUMANSEG);
                    int[] dummyImg = new int[256 * 256 * 2];
                    String stRaw = ExyNovaNative.nativeRunNpuImageStudioJson(NNC_HUMANSEG, 0, null, dummyImg);
                    String sRaw = ExyNovaNative.nativeProbeSisterModelsJson(extDir().getAbsolutePath());
                    String gRaw = ExyNovaNative.nativeBenchGamesJson(25, NNC_HUMANSEG);
                    String eRaw = ExyNovaNative.nativeTestEnnCustomGraphsJson(extDir().getAbsolutePath());

                    JSONObject suite = new JSONObject();
                    suite.put("quant_bench", new JSONObject(qRaw));
                    suite.put("npu_dynamic", new JSONObject(nRaw));
                    suite.put("sister_probe", new JSONObject(sRaw));
                    suite.put("games_bench", new JSONObject(gRaw));
                    suite.put("enn_custom", new JSONObject(eRaw));
                    suite.put("studio_humanseg", new JSONObject(stRaw));
                    File out = new File(extDir(), "live_report.json");
                    try (FileWriter fw = new FileWriter(out)) {
                        fw.write(suite.toString(2));
                    }
                    Log.i(TAG, "SUITE_DUMP_DONE -> " + out.getAbsolutePath());
                } catch (Throwable t) {
                    Log.e(TAG, "SUITE_DUMP_ERR", t);
                }
            });
        }

        if (intent.getBooleanExtra("run_hybrid_bench", false)) {
            runHybridBenchFromIntent(intent);
        }
    }

    private void runHybridBenchFromIntent(Intent intent) {
        final String reqModel = intent.getStringExtra("hybrid_model");
        final String reqNnc = intent.getStringExtra("hybrid_nnc");
        final String rawPrompt = intent.getStringExtra("hybrid_prompt");
        final int maxTok = intent.getIntExtra("hybrid_max_tokens", 32);

        String resolvedModel = selectedModelPath;
        String safetyErr = "";
        if (reqModel != null && !reqModel.trim().isEmpty()) {
            File byName = PathSafetyGuard.resolveContainedFileName(
                    reqModel, extDir(), getFilesDir(), new File("/data/local/tmp"));
            if (byName != null) {
                resolvedModel = byName.getAbsolutePath();
            } else {
                String contained = PathSafetyGuard.resolveContainedPath(
                        reqModel, extDir(), getFilesDir(), new File("/data/local/tmp"));
                if (!contained.isEmpty()) {
                    resolvedModel = contained;
                } else {
                    safetyErr = "Rejected hybrid_model outside allowed directories";
                }
            }
        } else if (resolvedModel.isEmpty()) {
            List<File> localModels = listLocalExyllmFiles();
            if (!localModels.isEmpty()) {
                resolvedModel = localModels.get(0).getAbsolutePath();
            }
        }

        String resolvedNnc = selectedNncPath;
        if (reqNnc != null && !reqNnc.trim().isEmpty()) {
            String safeNnc = PathSafetyGuard.resolveContainedPath(
                    reqNnc,
                    new File("/system/cameradata/portrait_data"),
                    new File("/vendor/etc/portrait_data"),
                    new File("/vendor/etc/midas"),
                    new File("/vendor/etc/saiv"),
                    extDir(),
                    getFilesDir(),
                    new File("/data/local/tmp"));
            if (!safeNnc.isEmpty()) {
                resolvedNnc = safeNnc;
            } else if (safetyErr.isEmpty()) {
                safetyErr = "Rejected hybrid_nnc outside allowed directories";
            }
        }

        final String modelFinal = resolvedModel;
        final String nncFinal = resolvedNnc;
        final String promptFinal = (rawPrompt != null && !rawPrompt.trim().isEmpty())
                ? PathSafetyGuard.sanitizeChatInput(rawPrompt)
                : "Explain NPU and GPU co-execution in one sentence.";
        final String preErr = safetyErr;

        worker.execute(() -> {
            File outFile = new File(extDir(), "hybrid_bench_latest.json");
            try {
                JSONObject json;
                if (!preErr.isEmpty()) {
                    json = new JSONObject();
                    json.put("ok", false);
                    json.put("npu_executed", false);
                    json.put("error", preErr);
                } else {
                    ExyNovaNative.nativeInitialize();
                    File cacheDir = new File(getCacheDir(), "npu_v4_cache");
                    if (!cacheDir.exists()) {
                        cacheDir.mkdirs();
                    }
                    String raw = ExyNovaNative.nativeRunHybridV4Json(
                            modelFinal, nncFinal, promptFinal, maxTok, cacheDir.getAbsolutePath());
                    json = new JSONObject(raw);
                }
                try (FileWriter fw = new FileWriter(outFile)) {
                    fw.write(json.toString(2));
                }
                Log.i(TAG, "HYBRID_BENCH_DONE -> " + outFile.getAbsolutePath());
                final String pretty = json.toString(2);
                runOnUiThread(() -> {
                    if (sysOutBox != null) {
                        sysOutBox.setText(pretty);
                    }
                });
            } catch (Throwable t) {
                Log.e(TAG, "HYBRID_BENCH_ERR", t);
                try {
                    JSONObject errJson = new JSONObject();
                    errJson.put("ok", false);
                    errJson.put("npu_executed", false);
                    errJson.put("error", String.valueOf(t.getMessage()));
                    try (FileWriter fw = new FileWriter(outFile)) {
                        fw.write(errJson.toString(2));
                    }
                } catch (Throwable ignored) {
                }
            }
        });
    }

    private String findBestLocalModelPath() {
        String[] stems = new String[]{
            "qwen25_15b_q4_0.exyllm",
            "qwen25_05b_q8_0.exyllm",
            "qwen25_05b_q4_0.exyllm",
            "smollm2_135m_q4_0.exyllm",
            "stories42m_q4_0.exyllm",
            "stories15m_q4_0.exyllm"
        };
        File[] dirs = new File[]{extDir(), getFilesDir(), new File("/data/local/tmp")};
        for (File d : dirs) {
            for (String stem : stems) {
                File f = new File(d, stem);
                if (f.isFile() && f.length() > 1024) return f.getAbsolutePath();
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
                if (f.isFile() && f.getName().endsWith(".exyllm") && f.length() > 1024) out.add(f);
            }
        }
        return out;
    }

    private String shortModelLabel() {
        if (selectedModelPath.isEmpty()) return "Demo-LM";
        String n = new File(selectedModelPath).getName();
        if (n.contains("qwen25_15b")) return "Qwen2.5 1.5B";
        if (n.contains("qwen25_05b")) return "Qwen2.5 0.5B";
        if (n.contains("qwen25_coder")) return "Qwen Coder";
        if (n.contains("smollm2_135m")) return "SmolLM2 135M";
        if (n.contains("smollm2_360m")) return "SmolLM2 360M";
        if (n.contains("stories42m")) return "TinyStories 42M";
        if (n.contains("stories15m")) return "TinyStories 15M";
        return n.replace(".exyllm", "");
    }

    private String activeSkillsPromptExtra() {
        if (activeSkillIds.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        for (SkillDef sk : BUILTIN_SKILLS) {
            if (activeSkillIds.contains(sk.id)) {
                sb.append("- ").append(sk.promptRule).append("\n");
            }
        }
        return sb.toString().trim();
    }

    private void buildUi() {
        rootFrame = new FrameLayout(this);
        rootFrame.setFitsSystemWindows(true);
        rootFrame.setOnApplyWindowInsetsListener((v, insets) -> {
            v.setPadding(insets.getSystemWindowInsetLeft(),
                    insets.getSystemWindowInsetTop(),
                    insets.getSystemWindowInsetRight(),
                    insets.getSystemWindowInsetBottom());
            return insets;
        });

        mainColumn = new LinearLayout(this);
        mainColumn.setOrientation(LinearLayout.VERTICAL);

        // ChatGPT-minimal top header
        headerLayout = new LinearLayout(this);
        headerLayout.setOrientation(LinearLayout.HORIZONTAL);
        headerLayout.setGravity(Gravity.CENTER_VERTICAL);
        headerLayout.setPadding(dp(10), dp(8), dp(10), dp(8));

        topMenuBtn = new TextView(this);
        topMenuBtn.setText("☰");
        topMenuBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        topMenuBtn.setGravity(Gravity.CENTER);
        topMenuBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
        topMenuBtn.setOnClickListener(v -> toggleDrawer(true));
        headerLayout.addView(topMenuBtn);

        LinearLayout centerWrap = new LinearLayout(this);
        centerWrap.setGravity(Gravity.CENTER);
        topModelTitle = new TextView(this);
        topModelTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        topModelTitle.setTypeface(Typeface.DEFAULT_BOLD);
        topModelTitle.setPadding(dp(12), dp(6), dp(12), dp(6));
        topModelTitle.setOnClickListener(v -> openModelPickerDialog());
        centerWrap.addView(topModelTitle);
        headerLayout.addView(centerWrap, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        topNewChatBtn = new TextView(this);
        topNewChatBtn.setText("✎");
        topNewChatBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        topNewChatBtn.setGravity(Gravity.CENTER);
        topNewChatBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
        topNewChatBtn.setOnClickListener(v -> {
            if (currentTab != 0) {
                selectTab(0);
            } else {
                startFreshChatSession();
            }
        });
        headerLayout.addView(topNewChatBtn);
        mainColumn.addView(headerLayout);

        tabHost = new FrameLayout(this);
        mainColumn.addView(tabHost, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        buildChatTab();
        buildStudioTab();
        buildGamesTab();
        buildSystemTab();

        tabHost.addView(chatPage);
        tabHost.addView(studioScroll);
        tabHost.addView(gamesPage);
        tabHost.addView(sysScroll);

        rootFrame.addView(mainColumn, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        buildLeftDrawer();
        setContentView(rootFrame);
    }

    private void buildLeftDrawer() {
        drawerScrim = new View(this);
        drawerScrim.setBackgroundColor(Color.parseColor("#99000000"));
        drawerScrim.setVisibility(View.GONE);
        drawerScrim.setOnClickListener(v -> toggleDrawer(false));
        rootFrame.addView(drawerScrim, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        drawerPanel = new LinearLayout(this);
        drawerPanel.setOrientation(LinearLayout.VERTICAL);
        drawerPanel.setPadding(dp(14), dp(14), dp(14), dp(14));
        drawerPanel.setVisibility(View.GONE);
        drawerPanel.setClickable(true);

        LinearLayout brandRow = new LinearLayout(this);
        brandRow.setOrientation(LinearLayout.HORIZONTAL);
        brandRow.setGravity(Gravity.CENTER_VERTICAL);
        brandRow.setPadding(dp(4), dp(2), dp(4), dp(10));
        ImageView logoImg = new ImageView(this);
        logoImg.setImageResource(R.drawable.exynova_logo);
        LinearLayout.LayoutParams logoLp = new LinearLayout.LayoutParams(dp(28), dp(28));
        logoLp.rightMargin = dp(10);
        brandRow.addView(logoImg, logoLp);
        TextView brand = new TextView(this);
        brand.setText("ExyNova Studio");
        brand.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        brand.setTypeface(Typeface.DEFAULT_BOLD);
        brand.setTextColor(Color.WHITE);
        brandRow.addView(brand);
        drawerPanel.addView(brandRow);

        TextView newBtn = new TextView(this);
        newBtn.setText("＋  Neuer Chat");
        newBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        newBtn.setTypeface(Typeface.DEFAULT_BOLD);
        newBtn.setTextColor(Color.BLACK);
        newBtn.setGravity(Gravity.CENTER_VERTICAL);
        newBtn.setPadding(dp(14), dp(10), dp(14), dp(10));
        newBtn.setBackgroundDrawable(pillBg(C_GREEN, 0, 12));
        newBtn.setOnClickListener(v -> {
            toggleDrawer(false);
            selectTab(0);
            startFreshChatSession();
        });
        LinearLayout.LayoutParams nLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        nLp.bottomMargin = dp(12);
        drawerPanel.addView(newBtn, nLp);

        drawerNavList = new LinearLayout(this);
        drawerNavList.setOrientation(LinearLayout.VERTICAL);
        String[] navLabels = new String[]{
            "💬  KI-Chat (Qwen / Llama)",
            "🖼  Bild & NPU Studio",
            "🎮  Spiele (Flappy & Swarm)",
            "⚙  Modelle, Skills & System"
        };
        for (int i = 0; i < 4; i++) {
            final int idx = i;
            TextView tv = new TextView(this);
            tv.setText(navLabels[i]);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            tv.setPadding(dp(12), dp(9), dp(12), dp(9));
            tv.setOnClickListener(v -> {
                toggleDrawer(false);
                selectTab(idx);
            });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.bottomMargin = dp(4);
            drawerNavList.addView(tv, lp);
            drawerNavBtns[i] = tv;
        }
        drawerPanel.addView(drawerNavList);

        TextView histHdr = new TextView(this);
        histHdr.setText("LETZTE CHATS");
        histHdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        histHdr.setTypeface(Typeface.DEFAULT_BOLD);
        histHdr.setTextColor(Color.parseColor("#888888"));
        histHdr.setPadding(dp(6), dp(12), dp(6), dp(6));
        drawerPanel.addView(histHdr);

        ScrollView hScroll = new ScrollView(this);
        drawerHistoryList = new LinearLayout(this);
        drawerHistoryList.setOrientation(LinearLayout.VERTICAL);
        hScroll.addView(drawerHistoryList);
        drawerPanel.addView(hScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        drawerThemeChip = new TextView(this);
        drawerThemeChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        drawerThemeChip.setPadding(dp(10), dp(8), dp(10), dp(8));
        drawerThemeChip.setOnClickListener(v -> openThemePicker());
        LinearLayout.LayoutParams tLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        tLp.topMargin = dp(8);
        drawerPanel.addView(drawerThemeChip, tLp);

        drawerHwStatus = new TextView(this);
        drawerHwStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        drawerHwStatus.setPadding(dp(6), dp(8), dp(6), dp(2));
        drawerPanel.addView(drawerHwStatus);

        FrameLayout.LayoutParams dpLp = new FrameLayout.LayoutParams(
                dp(286), FrameLayout.LayoutParams.MATCH_PARENT);
        dpLp.gravity = Gravity.START;
        rootFrame.addView(drawerPanel, dpLp);
    }

    private void toggleDrawer(boolean open) {
        if (open) refreshDrawerHistory();
        drawerScrim.setVisibility(open ? View.VISIBLE : View.GONE);
        drawerPanel.setVisibility(open ? View.VISIBLE : View.GONE);
    }

    private void refreshDrawerHistory() {
        drawerHistoryList.removeAllViews();
        PersonaTheme t = th();
        for (ChatSessionStore.ChatSession s : sessionStore.getSessions()) {
            boolean isCur = (activeSession != null && s.id.equals(activeSession.id));
            TextView tv = new TextView(this);
            tv.setText(s.title);
            tv.setSingleLine(true);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            tv.setTextColor(isCur ? t.accent : t.textMain);
            tv.setPadding(dp(10), dp(8), dp(10), dp(8));
            tv.setBackgroundDrawable(pillBg(isCur ? t.bgCard : Color.TRANSPARENT, 0, 8));
            tv.setOnClickListener(v -> {
                activeSession = s;
                ExyNovaNative.nativeResetChatKvCache();
                loadSessionIntoChatUi(s);
                toggleDrawer(false);
                selectTab(0);
            });
            tv.setOnLongClickListener(v -> {
                new AlertDialog.Builder(this)
                        .setTitle("Chat löschen?")
                        .setMessage(s.title)
                        .setPositiveButton("Löschen", (d, w) -> {
                            sessionStore.deleteSession(s.id);
                            if (activeSession != null && activeSession.id.equals(s.id)) {
                                List<ChatSessionStore.ChatSession> rest = sessionStore.getSessions();
                                activeSession = rest.isEmpty() ? sessionStore.createNewSession() : rest.get(0);
                                loadSessionIntoChatUi(activeSession);
                            }
                            refreshDrawerHistory();
                        })
                        .setNegativeButton("Abbrechen", null)
                        .show();
                return true;
            });
            drawerHistoryList.addView(tv);
        }
    }

    private void buildChatTab() {
        chatPage = new LinearLayout(this);
        chatPage.setOrientation(LinearLayout.VERTICAL);

        FrameLayout bodyArea = new FrameLayout(this);

        // ChatGPT Empty State (center greeting + 4 clean suggestion cards)
        emptyStateView = new LinearLayout(this);
        emptyStateView.setOrientation(LinearLayout.VERTICAL);
        emptyStateView.setGravity(Gravity.CENTER);
        emptyStateView.setPadding(dp(20), dp(24), dp(20), dp(16));

        TextView orb = new TextView(this);
        orb.setText("✦");
        orb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22);
        orb.setGravity(Gravity.CENTER);
        orb.setTextColor(Color.WHITE);
        orb.setBackgroundDrawable(pillBg(C_GREEN, 0, 24));
        LinearLayout.LayoutParams oLp = new LinearLayout.LayoutParams(dp(46), dp(46));
        oLp.bottomMargin = dp(14);
        emptyStateView.addView(orb, oLp);

        emptyTitleView = new TextView(this);
        emptyTitleView.setText("Wie kann ich dir helfen?");
        emptyTitleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 21);
        emptyTitleView.setTypeface(Typeface.DEFAULT_BOLD);
        emptyTitleView.setGravity(Gravity.CENTER);
        emptyStateView.addView(emptyTitleView);

        emptySubView = new TextView(this);
        emptySubView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        emptySubView.setGravity(Gravity.CENTER);
        emptySubView.setPadding(dp(12), dp(6), dp(12), dp(18));
        emptyStateView.addView(emptySubView);

        String[][] prompts = new String[][]{
            {"GPU vs. NPU", "Was ist der Unterschied zwischen GPU und NPU im Handy?"},
            {"Bild per NPU", "VISION::Beschreibe was die NPU auf dem Bild erkannt hat."},
            {"Python-Helfer", "Schreibe ein kurzes Python-Skript, das Zahlen sortiert."},
            {"Offline-KI", "Nenne 3 Vorteile von lokaler KI direkt auf dem Smartphone."}
        };
        for (int r = 0; r < 2; r++) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            for (int c = 0; c < 2; c++) {
                final String title = prompts[r * 2 + c][0];
                final String body = prompts[r * 2 + c][1];
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setPadding(dp(12), dp(11), dp(12), dp(11));
                card.setBackgroundDrawable(pillBg(Color.parseColor("#2A2A2A"), Color.parseColor("#3B3B3B"), 14));
                TextView t1 = new TextView(this);
                t1.setText(title);
                t1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
                t1.setTypeface(Typeface.DEFAULT_BOLD);
                t1.setTextColor(Color.WHITE);
                card.addView(t1);
                TextView t2 = new TextView(this);
                String preview = body.replace("VISION::", "NPU+GPU: ");
                t2.setText(preview.length() > 38 ? preview.substring(0, 37) + "…" : preview);
                t2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
                t2.setTextColor(Color.parseColor("#9B9B9B"));
                t2.setPadding(0, dp(3), 0, 0);
                card.addView(t2);
                card.setOnClickListener(v -> {
                    if (body.startsWith("VISION::")) {
                        visionModeActive = true;
                        refreshAttachmentBar();
                        sendVisionChatMessage(body.substring(8));
                    } else {
                        sendChatMessage(body, 180);
                    }
                });
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                        0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
                if (c == 0) clp.rightMargin = dp(8);
                row.addView(card, clp);
            }
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            rlp.bottomMargin = dp(8);
            emptyStateView.addView(row, rlp);
        }

        chatScroll = new ScrollView(this);
        chatMessages = new LinearLayout(this);
        chatMessages.setOrientation(LinearLayout.VERTICAL);
        chatMessages.setPadding(dp(16), dp(8), dp(16), dp(14));
        chatScroll.addView(chatMessages);

        bodyArea.addView(emptyStateView);
        bodyArea.addView(chatScroll);
        chatPage.addView(bodyArea, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        // Optional Attachment Pill above Composer
        attachmentBar = new LinearLayout(this);
        attachmentBar.setOrientation(LinearLayout.HORIZONTAL);
        attachmentBar.setPadding(dp(14), dp(2), dp(14), dp(4));
        attachmentBar.setVisibility(View.GONE);
        attachmentChip = new TextView(this);
        attachmentChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        attachmentChip.setTextColor(Color.BLACK);
        attachmentChip.setTypeface(Typeface.DEFAULT_BOLD);
        attachmentChip.setPadding(dp(10), dp(4), dp(10), dp(4));
        attachmentChip.setBackgroundDrawable(pillBg(C_AMBER, 0, 12));
        attachmentChip.setOnClickListener(v -> {
            visionModeActive = false;
            refreshAttachmentBar();
        });
        attachmentBar.addView(attachmentChip);
        chatPage.addView(attachmentBar);

        // Floating Pill Composer (ChatGPT Mobile style)
        LinearLayout compOuter = new LinearLayout(this);
        compOuter.setPadding(dp(12), dp(4), dp(12), dp(10));

        LinearLayout compPill = new LinearLayout(this);
        compPill.setOrientation(LinearLayout.HORIZONTAL);
        compPill.setGravity(Gravity.BOTTOM);
        compPill.setPadding(dp(8), dp(6), dp(8), dp(6));

        TextView plusBtn = new TextView(this);
        plusBtn.setText("＋");
        plusBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        plusBtn.setGravity(Gravity.CENTER);
        plusBtn.setTextColor(Color.WHITE);
        plusBtn.setOnClickListener(v -> openComposerMenu());
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(dp(34), dp(36));
        compPill.addView(plusBtn, pLp);

        npuAttachPill = new TextView(this);
        npuAttachPill.setText("NPU");
        npuAttachPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        npuAttachPill.setTypeface(Typeface.DEFAULT_BOLD);
        npuAttachPill.setGravity(Gravity.CENTER);
        npuAttachPill.setPadding(dp(8), dp(5), dp(8), dp(5));
        npuAttachPill.setOnClickListener(v -> {
            visionModeActive = !visionModeActive;
            refreshAttachmentBar();
        });
        LinearLayout.LayoutParams nvLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, dp(30));
        nvLp.bottomMargin = dp(3);
        nvLp.rightMargin = dp(4);
        compPill.addView(npuAttachPill, nvLp);

        chatInput = new EditText(this);
        chatInput.setHint("Nachricht an ExyNova…");
        chatInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        chatInput.setBackgroundColor(Color.TRANSPARENT);
        chatInput.setPadding(dp(6), dp(7), dp(6), dp(7));
        chatInput.setMaxLines(5);
        compPill.addView(chatInput, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        sendStopBtn = new TextView(this);
        sendStopBtn.setText("↑");
        sendStopBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        sendStopBtn.setTypeface(Typeface.DEFAULT_BOLD);
        sendStopBtn.setGravity(Gravity.CENTER);
        sendStopBtn.setOnClickListener(v -> onSendOrStopClicked());
        compPill.addView(sendStopBtn, new LinearLayout.LayoutParams(dp(36), dp(36)));

        compOuter.addView(compPill, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        chatPage.addView(compOuter);
    }

    private void refreshAttachmentBar() {
        PersonaTheme t = th();
        if (visionModeActive) {
            attachmentBar.setVisibility(View.VISIBLE);
            String src = (customStudioPixels != null) ? "Eigenes Foto" : (studioSceneId == 0 ? "Szene: Figur" : "Szene: Kristall");
            attachmentChip.setText("🖼 NPU+GPU Vision (" + src + " · " + new File(selectedNncPath).getName() + ")   ✕");
            npuAttachPill.setBackgroundDrawable(pillBg(C_AMBER, 0, 10));
            npuAttachPill.setTextColor(Color.BLACK);
        } else {
            attachmentBar.setVisibility(View.GONE);
            npuAttachPill.setBackgroundDrawable(pillBg(t.bgTop, t.border, 10));
            npuAttachPill.setTextColor(t.textMuted);
        }
    }

    private void openComposerMenu() {
        String[] opts = new String[]{
            "📷 Foto aus Galerie für NPU+GPU wählen",
            "🎨 NPU-Testbild «Figur» anhängen",
            "💎 NPU-Testbild «Kristall» anhängen",
            "🧩 Aktive KI-Skills wählen (" + activeSkillIds.size() + ")",
            "✨ Neuen Chat starten"
        };
        new AlertDialog.Builder(this)
                .setTitle("Aktionen & Anhänge")
                .setItems(opts, (d, w) -> {
                    if (w == 0) {
                        Intent i = new Intent(Intent.ACTION_GET_CONTENT);
                        i.setType("image/*");
                        startActivityForResult(Intent.createChooser(i, "Foto wählen"), REQ_PICK_IMAGE);
                    } else if (w == 1) {
                        studioSceneId = 0; customStudioPixels = null; visionModeActive = true;
                        refreshAttachmentBar();
                    } else if (w == 2) {
                        studioSceneId = 1; customStudioPixels = null; visionModeActive = true;
                        refreshAttachmentBar();
                    } else if (w == 3) {
                        openSkillsQuickDialog();
                    } else {
                        startFreshChatSession();
                    }
                })
                .show();
    }

    private void openSkillsQuickDialog() {
        String[] titles = new String[BUILTIN_SKILLS.size()];
        boolean[] checked = new boolean[BUILTIN_SKILLS.size()];
        for (int i = 0; i < BUILTIN_SKILLS.size(); i++) {
            titles[i] = BUILTIN_SKILLS.get(i).title;
            checked[i] = activeSkillIds.contains(BUILTIN_SKILLS.get(i).id);
        }
        new AlertDialog.Builder(this)
                .setTitle("Aktive KI-Skills")
                .setMultiChoiceItems(titles, checked, (d, which, isChecked) -> {
                    String id = BUILTIN_SKILLS.get(which).id;
                    if (isChecked) activeSkillIds.add(id); else activeSkillIds.remove(id);
                })
                .setPositiveButton("Speichern", (d, w) -> {
                    saveActiveSkills();
                    populateSkillsCards();
                    refreshHeaderModelTitle();
                })
                .show();
    }

    private void saveActiveSkills() {
        StringBuilder sb = new StringBuilder();
        for (String id : activeSkillIds) {
            if (sb.length() > 0) sb.append(",");
            sb.append(id);
        }
        prefs.edit().putString("active_skills", sb.toString()).apply();
    }

    private void onSendOrStopClicked() {
        if (isGenerating.get()) {
            ExyNovaNative.nativeCancelLlm();
            Toast.makeText(this, "Wird gestoppt...", Toast.LENGTH_SHORT).show();
            return;
        }
        String msg = chatInput.getText().toString().trim();
        if (msg.isEmpty() && visionModeActive) {
            msg = "Beschreibe was die NPU auf dem Bild erkannt hat.";
        }
        if (msg.isEmpty()) return;
        chatInput.setText("");
        if (visionModeActive) {
            sendVisionChatMessage(msg);
        } else {
            sendChatMessage(msg, 220);
        }
    }

    private void updateGeneratingUi(boolean active) {
        isGenerating.set(active);
        if (sendStopBtn != null) {
            sendStopBtn.setText(active ? "■" : "↑");
            sendStopBtn.setBackgroundDrawable(pillBg(active ? C_RED : th().accent, 0, 18));
            sendStopBtn.setTextColor(active ? Color.WHITE : Color.BLACK);
        }
    }

    private void startFreshChatSession() {
        if (isGenerating.get()) ExyNovaNative.nativeCancelLlm();
        ExyNovaNative.nativeResetChatKvCache();
        activeSession = sessionStore.createNewSession();
        loadSessionIntoChatUi(activeSession);
    }

    private void loadSessionIntoChatUi(ChatSessionStore.ChatSession s) {
        chatMessages.removeAllViews();
        for (ChatSessionStore.ChatTurn t : s.turns) {
            if ("user".equals(t.role)) {
                addUserBubble(t.vision ? ("[NPU-Bild + Frage] " + t.text) : t.text);
            } else {
                AssistantViews av = addAssistantRow(t.vision ? (shortModelLabel() + " · NPU+GPU") : shortModelLabel(), t.meta);
                renderAssistantText(av, t.text);
            }
        }
        syncEmptyStateVisibility();
    }

    private void syncEmptyStateVisibility() {
        boolean empty = (activeSession == null || activeSession.turns.isEmpty());
        emptyStateView.setVisibility(empty ? View.VISIBLE : View.GONE);
        chatScroll.setVisibility(empty ? View.GONE : View.VISIBLE);
    }

    private void addUserBubble(String text) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setGravity(Gravity.END);
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(th().textMain);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        tv.setLineSpacing(0f, 1.2f);
        tv.setPadding(dp(14), dp(10), dp(14), dp(10));
        tv.setBackgroundDrawable(pillBg(th().userBubble, 0, 18));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.leftMargin = dp(48);
        lp.bottomMargin = dp(14);
        wrap.addView(tv, lp);
        chatMessages.addView(wrap);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
    }

    private static final class AssistantViews {
        TextView thoughtBox;
        LinearLayout contentStack;
        TextView primaryBody;
        TextView metaLine;
        TextView regenBtn;
        String latestRaw = "";
    }

    private AssistantViews addAssistantRow(String headerLabel, String initialMeta) {
        PersonaTheme t = th();
        AssistantViews av = new AssistantViews();

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.TOP);

        TextView avatar = new TextView(this);
        avatar.setText("✦");
        avatar.setGravity(Gravity.CENTER);
        avatar.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        avatar.setTextColor(Color.BLACK);
        avatar.setBackgroundDrawable(pillBg(t.accent, 0, 14));
        LinearLayout.LayoutParams avLp = new LinearLayout.LayoutParams(dp(26), dp(26));
        avLp.rightMargin = dp(10);
        avLp.topMargin = dp(2);
        row.addView(avatar, avLp);

        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        TextView hdr = new TextView(this);
        hdr.setText(headerLabel);
        hdr.setTextColor(t.textMain);
        hdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        hdr.setTypeface(Typeface.DEFAULT_BOLD);
        hdr.setPadding(0, dp(2), 0, dp(4));
        col.addView(hdr);

        av.thoughtBox = new TextView(this);
        av.thoughtBox.setVisibility(View.GONE);
        av.thoughtBox.setTextColor(t.textMuted);
        av.thoughtBox.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        av.thoughtBox.setPadding(dp(10), dp(7), dp(10), dp(7));
        av.thoughtBox.setBackgroundDrawable(pillBg(t.botCodeBg, t.border, 10));
        LinearLayout.LayoutParams thLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        thLp.bottomMargin = dp(6);
        col.addView(av.thoughtBox, thLp);

        av.contentStack = new LinearLayout(this);
        av.contentStack.setOrientation(LinearLayout.VERTICAL);
        av.primaryBody = new TextView(this);
        av.primaryBody.setTextColor(t.textMain);
        av.primaryBody.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        av.primaryBody.setLineSpacing(0f, 1.24f);
        av.primaryBody.setTypeface(t.serifBot ? Typeface.SERIF : Typeface.DEFAULT);
        av.contentStack.addView(av.primaryBody);
        col.addView(av.contentStack);

        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        actions.setGravity(Gravity.CENTER_VERTICAL);
        actions.setPadding(0, dp(6), 0, dp(4));

        TextView copyBtn = new TextView(this);
        copyBtn.setText("Kopieren");
        copyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        copyBtn.setTextColor(t.textMuted);
        copyBtn.setPadding(0, dp(2), dp(12), dp(2));
        copyBtn.setOnClickListener(v -> {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("ExyNova", av.latestRaw));
                Toast.makeText(this, "Kopiert", Toast.LENGTH_SHORT).show();
            }
        });
        actions.addView(copyBtn);

        av.regenBtn = new TextView(this);
        av.regenBtn.setText("↻ Neu");
        av.regenBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        av.regenBtn.setTextColor(t.textMuted);
        av.regenBtn.setPadding(0, dp(2), dp(12), dp(2));
        av.regenBtn.setOnClickListener(v -> regenerateLastTurn());
        actions.addView(av.regenBtn);

        av.metaLine = new TextView(this);
        av.metaLine.setText(initialMeta == null ? "" : initialMeta);
        av.metaLine.setTextColor(t.textMuted);
        av.metaLine.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        actions.addView(av.metaLine, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        col.addView(actions);
        row.addView(col, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        rLp.bottomMargin = dp(18);
        chatMessages.addView(row, rLp);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
        return av;
    }

    private void renderAssistantText(AssistantViews av, String raw) {
        av.latestRaw = raw;
        PersonaTheme t = th();
        String body = raw;
        int ts = raw.indexOf("<think>");
        int te = raw.indexOf("</think>");
        if (ts >= 0 && te > ts) {
            String thought = raw.substring(ts + 7, te).trim();
            body = (raw.substring(0, ts) + raw.substring(te + 8)).trim();
            av.thoughtBox.setText("💭 Gedankengang:\n" + thought);
            av.thoughtBox.setVisibility(View.VISIBLE);
        } else if (ts >= 0 && te < 0) {
            av.thoughtBox.setText("💭 Denkt nach...\n" + raw.substring(ts + 7).trim());
            av.thoughtBox.setVisibility(View.VISIBLE);
            body = "";
        } else {
            av.thoughtBox.setVisibility(View.GONE);
        }

        // Render code fences cleanly when complete blocks appear
        av.contentStack.removeAllViews();
        if (!body.contains("```")) {
            av.primaryBody.setText(body);
            av.contentStack.addView(av.primaryBody);
            return;
        }
        String[] parts = body.split("```", -1);
        for (int i = 0; i < parts.length; i++) {
            String seg = parts[i].trim();
            if (seg.isEmpty()) continue;
            TextView tv = new TextView(this);
            tv.setTextColor(t.textMain);
            if ((i % 2) == 1) {
                // Code block
                int nl = seg.indexOf('\n');
                if (nl > 0 && nl < 18 && !seg.substring(0, nl).contains(" ")) {
                    seg = seg.substring(nl + 1);
                }
                tv.setText(seg);
                tv.setTypeface(Typeface.MONOSPACE);
                tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
                tv.setPadding(dp(12), dp(9), dp(12), dp(9));
                tv.setBackgroundDrawable(pillBg(t.botCodeBg, t.border, 10));
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                lp.topMargin = dp(4);
                lp.bottomMargin = dp(6);
                av.contentStack.addView(tv, lp);
            } else {
                tv.setText(seg);
                tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
                tv.setLineSpacing(0f, 1.24f);
                tv.setTypeface(t.serifBot ? Typeface.SERIF : Typeface.DEFAULT);
                av.contentStack.addView(tv);
            }
        }
    }

    private void regenerateLastTurn() {
        if (isGenerating.get() || activeSession == null || activeSession.turns.isEmpty()) return;
        int last = activeSession.turns.size() - 1;
        if ("assistant".equals(activeSession.turns.get(last).role)) {
            activeSession.turns.remove(last);
        }
        if (activeSession.turns.isEmpty()) return;
        ChatSessionStore.ChatTurn uTurn = activeSession.turns.remove(activeSession.turns.size() - 1);
        sessionStore.touchAndSave(activeSession);
        ExyNovaNative.nativeResetChatKvCache();
        loadSessionIntoChatUi(activeSession);
        if (uTurn.vision) {
            sendVisionChatMessage(uTurn.text);
        } else {
            sendChatMessage(uTurn.text, 220);
        }
    }

    private void sendChatMessage(String userText, final int maxTokens) {
        if (isGenerating.get()) return;
        String safeUserText = PathSafetyGuard.sanitizeChatInput(userText);
        SkillCommandHelper.ParsedCommand cmd = SkillCommandHelper.parse(safeUserText);
        if (cmd != null) {
            if ("help".equals(cmd.command) || "skills".equals(cmd.command)) {
                sessionStore.recordTurn(activeSession, "user", safeUserText, "", false);
                syncEmptyStateVisibility();
                addUserBubble(safeUserText);
                AssistantViews avCmd = addAssistantRow("ExyNova CLI", "Lokale Befehle");
                String txt = SkillCommandHelper.helpText();
                renderAssistantText(avCmd, txt);
                sessionStore.recordTurn(activeSession, "assistant", txt, "command", false);
                return;
            }
            if ("clear".equals(cmd.command)) {
                startFreshChatSession();
                return;
            }
            if ("npu".equals(cmd.command)) {
                selectTab(1);
                mainColumn.post(this::runNpuStudio);
                return;
            }
            if ("bench".equals(cmd.command)) {
                selectTab(2);
                return;
            }
            if ("system".equals(cmd.command)) {
                selectTab(3);
                return;
            }
            if ("vibe".equals(cmd.command) && !cmd.arg.isEmpty()) {
                safeUserText = "Generate clean, self-contained HTML/CSS/JS or code for: " + cmd.arg;
            }
        }
        userText = safeUserText;
        sessionStore.recordTurn(activeSession, "user", userText, "", false);
        syncEmptyStateVisibility();
        addUserBubble(userText);

        final AssistantViews av = addAssistantRow(shortModelLabel(), "Vulkan Xclipse 540 läuft…");
        renderAssistantText(av, "▌");
        updateGeneratingUi(true);

        final String modelCopy = selectedModelPath;
        final String modelName = modelCopy.isEmpty() ? "" : new File(modelCopy).getName();
        final String prompt = ChatSessionStore.buildChatMlPrompt(
                activeSession, modelName, activeSkillsPromptExtra(), 1600);
        final StringBuilder streamBuf = new StringBuilder();

        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeStreamLlmModelJson(
                        modelCopy, prompt, maxTokens, 0.1f, 1,
                        (piece, count) -> {
                            if (piece != null && !piece.isEmpty()) {
                                streamBuf.append(piece);
                                final String snap = streamBuf.toString();
                                runOnUiThread(() -> {
                                    renderAssistantText(av, snap + " ▌");
                                    av.metaLine.setText(count + " Tokens…");
                                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                                });
                            }
                        });
                JSONObject j = new JSONObject(raw);
                String gen = j.optString("text", streamBuf.toString())
                        .replace("<|im_end|>", "").replace("<|endoftext|>", "").trim();
                final boolean ok = j.optBoolean("ok", false);
                final boolean stopped = j.optBoolean("stopped_early", false);
                final String finalMsg = ok ? (gen.isEmpty() ? "(Keine Ausgabe)" : gen) : ("Fehler: " + j.optString("error"));
                final double tps = j.optDouble("tokens_per_sec", 0.0);
                final int toks = j.optInt("tokens_generated", 0);
                final int kv = j.optInt("cached_prefix_tokens", 0);
                final String qName = j.optString("quant", "Q4_0");
                final String meta = String.format(Locale.US,
                        "%.2f tok/s · %d Tok%s · GPU %s%s",
                        tps, toks, kv > 0 ? (" · KV+" + kv) : "", qName, stopped ? " [Gestoppt]" : "");

                if (ok) sessionStore.recordTurn(activeSession, "assistant", finalMsg, meta, false);
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    renderAssistantText(av, finalMsg);
                    av.metaLine.setText(meta);
                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                    Log.i(TAG, "CHAT_DONE");
                });
            } catch (Throwable e) {
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    renderAssistantText(av, "Fehler: " + e.getMessage());
                    Log.i(TAG, "CHAT_DONE");
                });
            }
        });
    }

    private void sendVisionChatMessage(String question) {
        if (isGenerating.get()) return;
        sessionStore.recordTurn(activeSession, "user", question, "", true);
        syncEmptyStateVisibility();
        addUserBubble("[NPU-Bild + Frage] " + question);

        final AssistantViews av = addAssistantRow(shortModelLabel() + " · NPU+GPU", "Stufe 1: NPU /dev/vertex10…");
        renderAssistantText(av, "▌");
        updateGeneratingUi(true);

        final String modelCopy = selectedModelPath;
        final String nncCopy = selectedNncPath;
        final int sceneCopy = studioSceneId;
        final int[] customCopy = customStudioPixels;
        final String sysExtra = activeSkillsPromptExtra();
        final StringBuilder streamBuf = new StringBuilder();

        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeStreamNpuVisionChatJson(
                        nncCopy, modelCopy, sceneCopy, customCopy, sysExtra, question, 180, 0.1f,
                        (piece, count) -> {
                            if (piece != null && !piece.isEmpty()) {
                                streamBuf.append(piece);
                                final String snap = streamBuf.toString();
                                runOnUiThread(() -> {
                                    renderAssistantText(av, snap + " ▌");
                                    av.metaLine.setText("NPU OK -> " + count + " Tokens…");
                                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                                });
                            }
                        });
                JSONObject j = new JSONObject(raw);
                String gen = j.optString("text", streamBuf.toString())
                        .replace("<|im_end|>", "").replace("<|endoftext|>", "").trim();
                final boolean ok = j.optBoolean("ok", false);
                final String finalMsg = ok ? gen : ("Fehler: " + j.optString("error"));
                final double npuMs = j.optDouble("npu_ms", 0.0);
                final double sp = j.optDouble("speedup_x", 1.0);
                final double tps = j.optDouble("tokens_per_sec", 0.0);
                final String meta = String.format(Locale.US,
                        "NPU %.1f ms (%.1fx vs CPU) -> Vulkan LLM %.2f tok/s", npuMs, sp, tps);

                if (ok) sessionStore.recordTurn(activeSession, "assistant", finalMsg, meta, true);
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    renderAssistantText(av, finalMsg);
                    av.metaLine.setText(meta);
                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                    Log.i(TAG, "CHAT_DONE");
                });
            } catch (Throwable e) {
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    renderAssistantText(av, "Fehler: " + e.getMessage());
                    Log.i(TAG, "CHAT_DONE");
                });
            }
        });
    }

    private void buildStudioTab() {
        studioScroll = new ScrollView(this);
        studioContainer = new LinearLayout(this);
        studioContainer.setOrientation(LinearLayout.VERTICAL);
        studioContainer.setPadding(dp(14), dp(10), dp(14), dp(18));
        studioScroll.addView(studioContainer);

        addTitle(studioContainer, "NPU Bild-Studio (Echte .nnc & Schwester-Modelle)");

        studioModelChip = new TextView(this);
        studioModelChip.setText("NPU-Modell: SRIB_HumanSeg (A55 Sister .nnc) ▾");
        studioModelChip.setTextColor(Color.WHITE);
        studioModelChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        studioModelChip.setPadding(dp(12), dp(9), dp(12), dp(9));
        studioModelChip.setBackgroundDrawable(pillBg(Color.parseColor("#2A2A2A"), C_AMBER, 10));
        studioModelChip.setOnClickListener(v -> openNncPickerDialog());
        studioContainer.addView(studioModelChip);

        LinearLayout srow = new LinearLayout(this);
        srow.setOrientation(LinearLayout.HORIZONTAL);
        srow.setPadding(0, dp(8), 0, dp(8));
        Button sc0 = makeBtn("Figur", C_CYAN);
        Button sc1 = makeBtn("Kristall", C_CYAN);
        Button scPick = makeBtn("Eigenes Foto", C_VIOLET);
        sc0.setOnClickListener(v -> { studioSceneId = 0; customStudioPixels = null; runNpuStudio(); });
        sc1.setOnClickListener(v -> { studioSceneId = 1; customStudioPixels = null; runNpuStudio(); });
        scPick.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_GET_CONTENT);
            i.setType("image/*");
            startActivityForResult(Intent.createChooser(i, "Bild wählen"), REQ_PICK_IMAGE);
        });
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        slp.rightMargin = dp(5);
        srow.addView(sc0, slp);
        srow.addView(sc1, slp);
        srow.addView(scPick, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(srow);

        Button runBtn = makeBtn("Auf Samsung NPU (/dev/vertex10) ausführen", C_GREEN);
        runBtn.setOnClickListener(v -> runNpuStudio());
        studioContainer.addView(runBtn);

        studioSpeedPill = new TextView(this);
        studioSpeedPill.setText("Bereit: Misst echte Samsung NPU vs ARM64 Conv2D-Referenz.");
        studioSpeedPill.setTextColor(C_AMBER);
        studioSpeedPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        studioSpeedPill.setTypeface(Typeface.DEFAULT_BOLD);
        studioSpeedPill.setPadding(dp(4), dp(8), dp(4), dp(6));
        studioContainer.addView(studioSpeedPill);

        LinearLayout imgs = new LinearLayout(this);
        imgs.setOrientation(LinearLayout.HORIZONTAL);
        studioBeforeView = new ImageView(this);
        studioAfterView = new ImageView(this);
        studioBeforeView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        studioAfterView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        studioBeforeView.setBackgroundColor(Color.parseColor("#171717"));
        studioAfterView.setBackgroundColor(Color.parseColor("#171717"));

        LinearLayout.LayoutParams ilp1 = new LinearLayout.LayoutParams(0, dp(165), 1f);
        ilp1.rightMargin = dp(6);
        LinearLayout.LayoutParams ilp2 = new LinearLayout.LayoutParams(0, dp(165), 1f);
        imgs.addView(studioBeforeView, ilp1);
        imgs.addView(studioAfterView, ilp2);
        studioContainer.addView(imgs);

        LinearLayout caps = new LinearLayout(this);
        caps.setOrientation(LinearLayout.HORIZONTAL);
        TextView c1 = new TextView(this); c1.setText("Eingabebild"); c1.setGravity(Gravity.CENTER); c1.setTextColor(Color.parseColor("#9B9B9B")); c1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        TextView c2 = new TextView(this); c2.setText("NPU Output (/dev/vertex10)"); c2.setGravity(Gravity.CENTER); c2.setTextColor(C_GREEN); c2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        caps.addView(c1, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        caps.addView(c2, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(caps);

        LinearLayout actRow = new LinearLayout(this);
        actRow.setOrientation(LinearLayout.HORIZONTAL);
        actRow.setPadding(0, dp(8), 0, dp(2));
        Button savePngBtn = makeBtn("💾 PNG speichern", C_CYAN);
        Button askChatBtn = makeBtn("💬 Im Chat über Bild fragen", C_AMBER);
        savePngBtn.setOnClickListener(v -> saveLastStudioPng());
        askChatBtn.setOnClickListener(v -> {
            visionModeActive = true;
            refreshAttachmentBar();
            selectTab(0);
            chatInput.requestFocus();
        });
        actRow.addView(savePngBtn, slp);
        actRow.addView(askChatBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(actRow);

        studioResultBox = makeBox("Tippe oben auf ein Modell oder «Auf Samsung NPU ausführen».");
        studioContainer.addView(studioResultBox);
    }

    private void saveLastStudioPng() {
        if (lastStudioOutputBmp == null) {
            Toast.makeText(this, "Bitte zuerst ein NPU-Bild erzeugen.", Toast.LENGTH_SHORT).show();
            return;
        }
        File out = new File(extDir(), "npu_studio_" + System.currentTimeMillis() + ".png");
        try (FileOutputStream fos = new FileOutputStream(out)) {
            lastStudioOutputBmp.compress(Bitmap.CompressFormat.PNG, 100, fos);
            Toast.makeText(this, "Gespeichert: " + out.getName(), Toast.LENGTH_LONG).show();
        } catch (Throwable e) {
            Toast.makeText(this, "Speicherfehler: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    private void buildGamesTab() {
        gamesPage = new LinearLayout(this);
        gamesPage.setOrientation(LinearLayout.VERTICAL);
        gamesPage.setPadding(dp(10), dp(6), dp(10), dp(6));

        LinearLayout sw = new LinearLayout(this);
        gameTabFlappyBtn = makeGameTab("Flappy AI (4 Modi)");
        gameTabSwarmBtn = makeGameTab("Neon Swarm (128x KI)");
        gameTabFlappyBtn.setOnClickListener(v -> switchGame(0));
        gameTabSwarmBtn.setOnClickListener(v -> switchGame(1));
        LinearLayout.LayoutParams g1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        g1.rightMargin = dp(6);
        sw.addView(gameTabFlappyBtn, g1);
        sw.addView(gameTabSwarmBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        gamesPage.addView(sw);

        flappyControlsRow = new LinearLayout(this);
        flappyControlsRow.setGravity(Gravity.CENTER_VERTICAL);
        flappyControlsRow.setPadding(0, dp(4), 0, dp(4));
        String[] modes = new String[]{"NPU", "NPU+GPU", "GPU", "GPU+NPU"};
        for (int i = 0; i < 4; i++) {
            final int m = i;
            TextView mb = new TextView(this);
            mb.setText(modes[i]);
            mb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            mb.setTextColor(Color.WHITE);
            mb.setGravity(Gravity.CENTER);
            mb.setPadding(dp(4), dp(5), dp(4), dp(5));
            mb.setBackgroundDrawable(pillBg(Color.parseColor("#2A2A2A"), C_CYAN, 8));
            mb.setOnClickListener(v -> flappyView.setHardwareMode(m));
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

        swarmControlsRow = new LinearLayout(this);
        swarmControlsRow.setGravity(Gravity.CENTER_VERTICAL);
        swarmControlsRow.setPadding(0, dp(4), 0, dp(4));
        swarmNpuSwitch = new Switch(this);
        swarmNpuSwitch.setText("NPU Hazard-Scan (/dev/vertex10)");
        swarmNpuSwitch.setTextColor(Color.WHITE);
        swarmNpuSwitch.setOnCheckedChangeListener((b, chk) -> neonSwarmView.setUseNpuHazard(chk));
        swarmControlsRow.addView(swarmNpuSwitch, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        Button rst = new Button(this);
        rst.setText("Reset");
        rst.setOnClickListener(v -> neonSwarmView.resetSwarm());
        swarmControlsRow.addView(rst);
        gamesPage.addView(swarmControlsRow);

        flappyView = new FlappyBirdView(this);
        neonSwarmView = new NeonSwarmView(this);
        FrameLayout stage = new FrameLayout(this);
        stage.addView(flappyView);
        stage.addView(neonSwarmView);
        LinearLayout.LayoutParams stLp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f);
        stLp.bottomMargin = dp(5);
        gamesPage.addView(stage, stLp);

        Button benchBtn = makeBtn("Beide Spiele benchmarken (25 Frames/Modus)", C_GREEN);
        benchBtn.setOnClickListener(v -> runGamesBenchmark());
        gamesPage.addView(benchBtn);
        gamesBenchStatus = new TextView(this);
        gamesBenchStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        gamesBenchStatus.setTextColor(Color.parseColor("#CBD5E1"));
        gamesPage.addView(gamesBenchStatus);
        gamesBarsLayout = new LinearLayout(this);
        gamesBarsLayout.setOrientation(LinearLayout.VERTICAL);
        gamesPage.addView(gamesBarsLayout);
        switchGame(0);
    }

    private void buildSystemTab() {
        sysScroll = new ScrollView(this);
        sysContainer = new LinearLayout(this);
        sysContainer.setOrientation(LinearLayout.VERTICAL);
        sysContainer.setPadding(dp(14), dp(10), dp(14), dp(18));
        sysScroll.addView(sysContainer);

        addTitle(sysContainer, "Hardware & Schwester-.nnc Prüfstand");
        LinearLayout row = new LinearLayout(this);
        Button bSis = makeBtn("Schwester-.nnc", C_AMBER);
        Button bGpu = makeBtn("GPU Speed-Test", C_CYAN);
        Button bAdd = makeBtn("Eigene .nnc", C_VIOLET);
        bSis.setOnClickListener(v -> runSisterProbe());
        bGpu.setOnClickListener(v -> runQuantBench());
        bAdd.setOnClickListener(v -> runCustomNncTest());
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        blp.rightMargin = dp(5);
        row.addView(bSis, blp);
        row.addView(bGpu, blp);
        row.addView(bAdd, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        sysContainer.addView(row);

        quantBarsLayout = new LinearLayout(this);
        quantBarsLayout.setOrientation(LinearLayout.VERTICAL);
        quantBarsLayout.setPadding(0, dp(6), 0, dp(2));
        sysContainer.addView(quantBarsLayout);

        sysOutBox = makeBox("Wähle einen Hardware-Check oder lade unten Modelle.");
        sysContainer.addView(sysOutBox);

        addTitle(sysContainer, "KI-Skills (werden im Chat mitgegeben)");
        skillCardsLayout = new LinearLayout(this);
        skillCardsLayout.setOrientation(LinearLayout.VERTICAL);
        sysContainer.addView(skillCardsLayout);
        populateSkillsCards();

        addTitle(sysContainer, "Modelle & In-App-Downloader (Galaxy A56)");
        HorizontalScrollView filterScroll = new HorizontalScrollView(this);
        filterScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout frow = new LinearLayout(this);
        String[][] cats = new String[][]{
            {"ALL", "Alle"},
            {"GPU_LLM", "GPU Chat"},
            {"NPU_VISION", "NPU Vision"},
            {"SAFETY_RESEARCH", "Safety / Abliterated"}
        };
        for (String[] cat : cats) {
            final String code = cat[0];
            TextView ch = new TextView(this);
            ch.setText(cat[1]);
            ch.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            ch.setPadding(dp(10), dp(6), dp(10), dp(6));
            ch.setOnClickListener(v -> {
                catalogFilter = code;
                updateFilterChips();
                populateCatalogCards();
            });
            LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            flp.rightMargin = dp(6);
            flp.bottomMargin = dp(8);
            frow.addView(ch, flp);
            filterChips.add(ch);
        }
        filterScroll.addView(frow);
        sysContainer.addView(filterScroll);

        modelCardsLayout = new LinearLayout(this);
        modelCardsLayout.setOrientation(LinearLayout.VERTICAL);
        sysContainer.addView(modelCardsLayout);
        updateFilterChips();
        populateCatalogCards();
    }

    private void updateFilterChips() {
        String[] codes = new String[]{"ALL", "GPU_LLM", "NPU_VISION", "SAFETY_RESEARCH"};
        PersonaTheme t = th();
        for (int i = 0; i < filterChips.size() && i < codes.length; i++) {
            boolean act = codes[i].equals(catalogFilter);
            filterChips.get(i).setBackgroundDrawable(pillBg(act ? t.accent : t.bgCard, t.border, 12));
            filterChips.get(i).setTextColor(act ? Color.BLACK : t.textMain);
        }
    }

    private void populateSkillsCards() {
        skillCardsLayout.removeAllViews();
        PersonaTheme t = th();
        for (SkillDef sk : BUILTIN_SKILLS) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(dp(10), dp(8), dp(10), dp(8));
            row.setBackgroundDrawable(pillBg(t.bgCard, t.border, 10));

            LinearLayout col = new LinearLayout(this);
            col.setOrientation(LinearLayout.VERTICAL);
            TextView tv1 = new TextView(this);
            tv1.setText(sk.title);
            tv1.setTextColor(t.textMain);
            tv1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            tv1.setTypeface(Typeface.DEFAULT_BOLD);
            col.addView(tv1);
            TextView tv2 = new TextView(this);
            tv2.setText(sk.summary);
            tv2.setTextColor(t.textMuted);
            tv2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
            col.addView(tv2);
            row.addView(col, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            Switch sw = new Switch(this);
            sw.setChecked(activeSkillIds.contains(sk.id));
            sw.setOnCheckedChangeListener((b, chk) -> {
                if (chk) activeSkillIds.add(sk.id); else activeSkillIds.remove(sk.id);
                saveActiveSkills();
                refreshHeaderModelTitle();
            });
            row.addView(sw);

            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.bottomMargin = dp(6);
            skillCardsLayout.addView(row, lp);
        }
    }

    private void populateCatalogCards() {
        modelCardsLayout.removeAllViews();
        PersonaTheme t = th();
        for (HuggingFaceCatalog.ModelEntry e : HuggingFaceCatalog.getCatalog()) {
            if (!"ALL".equals(catalogFilter) && !catalogFilter.equals(e.category)) continue;
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(dp(11), dp(9), dp(11), dp(9));
            int badgeCol = e.abliterated ? C_VIOLET : ("NPU".equals(e.hardwareTag) ? C_AMBER : C_CYAN);
            card.setBackgroundDrawable(pillBg(t.bgCard, badgeCol, 12));

            TextView title = new TextView(this);
            title.setText(e.name + "  [" + e.hardwareTag + " · " + e.quant + "]");
            title.setTextColor(t.textMain);
            title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
            title.setTypeface(Typeface.DEFAULT_BOLD);
            card.addView(title);

            TextView meta = new TextView(this);
            meta.setText(e.sizeLabel + " · " + e.ramNeeded + " · " + e.speedEstimate);
            meta.setTextColor(C_GREEN);
            meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
            card.addView(meta);

            TextView d = new TextView(this);
            d.setText(e.summaryDe);
            d.setTextColor(t.textMuted);
            d.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            d.setPadding(0, dp(3), 0, dp(6));
            card.addView(d);

            File fExt = new File(extDir(), e.localFileName);
            File fTmp = new File("/data/local/tmp", e.localFileName);
            File localHit = fExt.isFile() ? fExt : (fTmp.isFile() ? fTmp : null);

            if ("NPU".equals(e.hardwareTag)) {
                Button openStudio = makeBtn("Im Bild & NPU Studio testen", C_AMBER);
                openStudio.setOnClickListener(v -> {
                    if (e.localFileName.contains("SID")) selectedNncPath = NNC_SID;
                    else if (e.localFileName.contains("UPSCALER")) selectedNncPath = NNC_UPSCALER;
                    else selectedNncPath = NNC_HUMANSEG;
                    studioModelChip.setText("NPU-Modell: " + e.name + " ▾");
                    selectTab(1);
                    runNpuStudio();
                });
                card.addView(openStudio);
            } else if (localHit != null) {
                Button openB = makeBtn("✓ Auf Handy — im Chat laden", C_GREEN);
                openB.setOnClickListener(v -> {
                    selectedModelPath = localHit.getAbsolutePath();
                    prefs.edit().putString("model_path", selectedModelPath).apply();
                    refreshHeaderModelTitle();
                    selectTab(0);
                });
                card.addView(openB);
            } else if (!e.directUrl.isEmpty()) {
                final Button dlBtn = makeBtn("⬇ Direkt herunterladen & konvertieren", C_CYAN);
                dlBtn.setOnClickListener(v -> downloadAndConvertDirectModel(e, dlBtn));
                card.addView(dlBtn);
            } else {
                Button copyCmd = makeBtn("📋 PC-Export-Befehl kopieren", C_VIOLET);
                copyCmd.setOnClickListener(v -> {
                    String cmd = "python tools/download_hf_llm.py --preset " + e.presetFlag + " --quant q4_0";
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) {
                        cm.setPrimaryClip(ClipData.newPlainText("ExyNova CLI", cmd));
                        Toast.makeText(this, "Kopiert: " + cmd, Toast.LENGTH_LONG).show();
                    }
                });
                card.addView(copyCmd);
            }
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.bottomMargin = dp(8);
            modelCardsLayout.addView(card, lp);
        }
    }

    private void downloadAndConvertDirectModel(HuggingFaceCatalog.ModelEntry e, Button btn) {
        btn.setEnabled(false);
        btn.setText("Starte Download...");
        worker.execute(() -> {
            File binFile = new File(extDir(), "_tmp_" + e.presetFlag + ".bin");
            File tokFile = new File(extDir(), "_tmp_llama2_tok.bin");
            File outExy = new File(extDir(), e.localFileName);
            try {
                downloadUrlToFile(e.directUrl, binFile, pct ->
                        runOnUiThread(() -> btn.setText("Lade Gewichte... " + pct + "%")));
                if (!e.tokenizerUrl.isEmpty() && !tokFile.isFile()) {
                    runOnUiThread(() -> btn.setText("Lade Tokenizer..."));
                    downloadUrlToFile(e.tokenizerUrl, tokFile, null);
                }
                runOnUiThread(() -> btn.setText("Konvertiere zu .exyllm Q4_0..."));
                String resRaw = ExyNovaNative.nativeConvertKarpathyBinToExyllmJson(
                        binFile.getAbsolutePath(),
                        tokFile.isFile() ? tokFile.getAbsolutePath() : "",
                        outExy.getAbsolutePath(),
                        2);
                JSONObject j = new JSONObject(resRaw);
                binFile.delete();
                if (j.optBoolean("ok", false)) {
                    selectedModelPath = outExy.getAbsolutePath();
                    prefs.edit().putString("model_path", selectedModelPath).apply();
                    runOnUiThread(() -> {
                        refreshHeaderModelTitle();
                        populateCatalogCards();
                        Toast.makeText(this, e.name + " bereit im Chat!", Toast.LENGTH_LONG).show();
                    });
                } else {
                    String err = j.optString("error", "Konvertierungsfehler");
                    runOnUiThread(() -> {
                        btn.setEnabled(true);
                        btn.setText("Fehler — erneut versuchen");
                        sysOutBox.setText(err);
                    });
                }
            } catch (Throwable ex) {
                binFile.delete();
                runOnUiThread(() -> {
                    btn.setEnabled(true);
                    btn.setText("⬇ Erneut versuchen (" + ex.getClass().getSimpleName() + ")");
                    sysOutBox.setText("Download-Fehler: " + ex.getMessage());
                });
            }
        });
    }

    private interface ProgressListener {
        void onProgress(int percent);
    }

    private void downloadUrlToFile(String urlStr, File dst, ProgressListener pl) throws Exception {
        if (!PathSafetyGuard.isAllowedHttpsUrl(urlStr)) {
            throw new SecurityException("Blocked non-HTTPS download URL");
        }
        HttpURLConnection conn = (HttpURLConnection) new URL(urlStr).openConnection();
        conn.setInstanceFollowRedirects(true);
        conn.setConnectTimeout(15000);
        conn.setReadTimeout(30000);
        int code = conn.getResponseCode();
        if (code >= 400) throw new IllegalStateException("HTTP " + code);
        long total = conn.getContentLengthLong();
        try (InputStream in = new BufferedInputStream(conn.getInputStream());
             FileOutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[32768];
            long readSum = 0;
            int lastPct = -1;
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                readSum += n;
                if (pl != null && total > 0) {
                    int pct = (int) ((readSum * 100L) / total);
                    if (pct != lastPct) {
                        lastPct = pct;
                        pl.onProgress(pct);
                    }
                }
            }
        } finally {
            conn.disconnect();
        }
    }

    private TextView makeGameTab(String label) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setGravity(Gravity.CENTER);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(dp(8), dp(7), dp(8), dp(7));
        return tv;
    }

    private void selectTab(int idx) {
        currentTab = idx;
        chatPage.setVisibility(idx == 0 ? View.VISIBLE : View.GONE);
        studioScroll.setVisibility(idx == 1 ? View.VISIBLE : View.GONE);
        gamesPage.setVisibility(idx == 2 ? View.VISIBLE : View.GONE);
        sysScroll.setVisibility(idx == 3 ? View.VISIBLE : View.GONE);
        if (topNewChatBtn != null) {
            topNewChatBtn.setText(idx == 0 ? "✎" : "Chat");
            topNewChatBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, idx == 0 ? 17 : 13);
        }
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
            if (drawerNavBtns[i] == null) continue;
            drawerNavBtns[i].setBackgroundDrawable(pillBg(act ? t.bgCard : Color.TRANSPARENT, act ? t.accent : 0, 10));
            drawerNavBtns[i].setTextColor(act ? t.accent : t.textMain);
        }
    }

    private void applyTheme() {
        PersonaTheme t = th();
        rootFrame.setBackgroundColor(t.bgCanvas);
        mainColumn.setBackgroundColor(t.bgCanvas);
        headerLayout.setBackgroundColor(t.bgTop);
        drawerPanel.setBackgroundColor(t.bgTop);
        topMenuBtn.setTextColor(t.textMain);
        topNewChatBtn.setTextColor(t.textMain);
        emptyTitleView.setTextColor(t.textMain);
        emptySubView.setTextColor(t.textMuted);

        View compPill = (View) chatInput.getParent();
        compPill.setBackgroundDrawable(pillBg(t.composerBg, t.border, 26));
        chatInput.setTextColor(t.textMain);
        chatInput.setHintTextColor(t.textMuted);

        updateGeneratingUi(isGenerating.get());
        refreshAttachmentBar();
        refreshHeaderModelTitle();
        updateNavStyles();
        if (skillCardsLayout != null) populateSkillsCards();
        if (modelCardsLayout != null) {
            updateFilterChips();
            populateCatalogCards();
        }
        if (activeSession != null) loadSessionIntoChatUi(activeSession);
    }

    private void refreshHeaderModelTitle() {
        PersonaTheme t = th();
        String hwBadge = (gpuOk && npuOk) ? " · GPU+NPU" : (gpuOk ? " · GPU" : "");
        topModelTitle.setText(shortModelLabel() + hwBadge + " ▾");
        topModelTitle.setTextColor(t.textMain);
        topModelTitle.setBackgroundDrawable(pillBg(t.bgCard, t.border, 16));

        emptySubView.setText("Modell: " + shortModelLabel() + " · " + activeSkillIds.size() + " Skills aktiv · 100% Lokal");
        if (drawerThemeChip != null) {
            drawerThemeChip.setText("Design: " + t.label + " ▾");
            drawerThemeChip.setTextColor(t.accent);
            drawerThemeChip.setBackgroundDrawable(pillBg(t.bgCard, t.accent, 10));
        }
        if (drawerHwStatus != null) {
            drawerHwStatus.setText(String.format(Locale.US, "Hardware: GPU %s · NPU %s",
                    gpuOk ? "✓ Xclipse 540" : "…", npuOk ? "✓ ENN /dev/vertex10" : "…"));
            drawerHwStatus.setTextColor(t.textMuted);
        }
    }

    private void probeHardwareLightweight() {
        worker.execute(() -> {
            try {
                ExyNovaNative.nativeInitialize();
                String raw = ExyNovaNative.nativeProbeAllJson();
                JSONObject j = new JSONObject(raw);
                JSONObject ennObj = j.optJSONObject("enn");
                boolean gOk = j.optBoolean("gpu_verified", false) || (j.optJSONObject("vulkan") != null);
                boolean nOk = j.optBoolean("npu_verified", false)
                        || (ennObj != null && ennObj.optBoolean("initialized", false))
                        || new File(NNC_HUMANSEG).canRead();
                runOnUiThread(() -> { gpuOk = gOk; npuOk = nOk; refreshHeaderModelTitle(); });
            } catch (Throwable e) {
                Log.e(TAG, "probe failed", e);
            }
        });
    }

    private void runNpuStudio() {
        studioSpeedPill.setText("NPU (/dev/vertex10) rechnet...");
        final String nncCopy = selectedNncPath;
        final int scCopy = studioSceneId;
        final int[] customCopy = customStudioPixels;
        worker.execute(() -> {
            try {
                int[] outArgb = new int[256 * 256 * 2];
                String raw = ExyNovaNative.nativeRunNpuImageStudioJson(nncCopy, scCopy, customCopy, outArgb);
                JSONObject j = new JSONObject(raw);
                boolean ok = j.optBoolean("ok", false);
                if (ok) {
                    Bitmap bBefore = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888);
                    Bitmap bAfter = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888);
                    bBefore.setPixels(outArgb, 0, 256, 0, 0, 256, 256);
                    bAfter.setPixels(outArgb, 256 * 256, 256, 0, 0, 256, 256);
                    lastStudioOutputBmp = bAfter;
                    double npuMs = j.optDouble("npu_ms", 0.0);
                    double cpuMs = j.optDouble("cpu_ms", 0.0);
                    double sp = j.optDouble("speedup_x", 1.0);
                    String sum = j.optString("summary_de");
                    String hash = j.optString("out_hash");
                    runOnUiThread(() -> {
                        studioBeforeView.setImageBitmap(bBefore);
                        studioAfterView.setImageBitmap(bAfter);
                        studioSpeedPill.setText(String.format(Locale.US,
                                "✓ NPU %.2f ms vs CPU %.1f ms  →  %.1fx", npuMs, cpuMs, sp));
                        studioResultBox.setText(sum + "\nOutput-Hash: " + hash);
                        Log.i(TAG, "STUDIO_DONE");
                    });
                } else {
                    String err = j.optString("error");
                    runOnUiThread(() -> {
                        studioSpeedPill.setText("Fehler: " + err);
                        studioResultBox.setText(err);
                    });
                }
            } catch (Throwable e) {
                runOnUiThread(() -> studioSpeedPill.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void openNncPickerDialog() {
        List<String> labels = new ArrayList<>();
        final List<String> paths = new ArrayList<>();
        labels.add("Portrait-Freisteller (A55 ex8845 · 1.3 MB)"); paths.add(NNC_HUMANSEG);
        labels.add("Tiefen-Fokus / Saliency (A55 SID · 53 MB)"); paths.add(NNC_SID);
        labels.add("2X Super-Resolution (Rose Upscaler · 40 MB)"); paths.add(NNC_UPSCALER);
        labels.add("Schärfen / Deblur (Rose Deblur · 45 MB)"); paths.add(NNC_DEBLUR);

        File[] files = extDir().listFiles();
        if (files != null) {
            for (File f : files) {
                if (f.isFile() && f.getName().endsWith(".nnc")) {
                    labels.add("Eigene Datei: " + f.getName());
                    paths.add(f.getAbsolutePath());
                }
            }
        }
        new AlertDialog.Builder(this)
                .setTitle("Samsung NPU (.nnc) Modell wählen")
                .setItems(labels.toArray(new String[0]), (d, w) -> {
                    selectedNncPath = paths.get(w);
                    studioModelChip.setText("NPU-Modell: " + labels.get(w) + " ▾");
                    runNpuStudio();
                })
                .show();
    }

    private void runSisterProbe() {
        sysOutBox.setText("Prüfe alle A55/Rose/Santa-Schwester-.nnc-Modelle auf Samsung ENN 2.3...");
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeProbeSisterModelsJson(extDir().getAbsolutePath());
                JSONObject j = new JSONObject(raw);
                JSONArray arr = j.optJSONArray("models");
                StringBuilder sb = new StringBuilder();
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject m = arr.getJSONObject(i);
                        sb.append(String.format(Locale.US, "%s [%s]\n  -> %s | exec=%.2f ms (in=%d B, out=%d B)\n",
                                m.optString("name"), m.optString("tag"),
                                m.optBoolean("executed") ? "✓ LÄUFT AUF NPU" : ("✗ " + m.optString("error")),
                                m.optDouble("exec_ms", 0.0), m.optInt("in_bytes", 0), m.optInt("out_bytes", 0)));
                    }
                }
                runOnUiThread(() -> sysOutBox.setText(sb.toString().trim()));
            } catch (Throwable e) {
                runOnUiThread(() -> sysOutBox.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void runQuantBench() {
        sysOutBox.setText("Benchmark läuft auf Xclipse 540...");
        quantBarsLayout.removeAllViews();
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeRunQuantBenchJson(512, 512, 15);
                JSONObject j = new JSONObject(raw);
                JSONArray arr = j.optJSONArray("results");
                double maxUs = 1.0;
                StringBuilder sb = new StringBuilder();
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        maxUs = Math.max(maxUs, arr.getJSONObject(i).optDouble("p50_us", 1.0));
                    }
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject r = arr.getJSONObject(i);
                        sb.append(String.format(Locale.US, "%-12s %7.1f µs (%.2fx)\n",
                                r.optString("name"), r.optDouble("p50_us"), r.optDouble("speedup")));
                    }
                }
                final double cap = maxUs;
                runOnUiThread(() -> {
                    sysOutBox.setText(sb.toString().trim());
                    if (arr != null) {
                        for (int i = 0; i < arr.length(); i++) {
                            JSONObject r = arr.optJSONObject(i);
                            if (r == null) continue;
                            double us = r.optDouble("p50_us", 0.0);
                            double sp = r.optDouble("speedup", 1.0);
                            String nm = r.optString("name");
                            addMetricBar(quantBarsLayout, nm, us / cap,
                                    String.format(Locale.US, "%.1f µs (%.2fx)", us, sp),
                                    nm.contains("Q4") ? C_GREEN : (nm.contains("Q8") ? C_CYAN : C_AMBER));
                        }
                    }
                });
            } catch (Throwable e) {
                runOnUiThread(() -> sysOutBox.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void runCustomNncTest() {
        sysOutBox.setText("Teste selbstgebaute ENNC v211 (.nnc) Dateien...");
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeTestEnnCustomGraphsJson(extDir().getAbsolutePath());
                JSONObject j = new JSONObject(raw);
                JSONArray arr = j.optJSONArray("probes");
                StringBuilder sb = new StringBuilder();
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject p = arr.getJSONObject(i);
                        if (!p.optBoolean("exists", false)) continue;
                        sb.append(String.format(Locale.US, "%s -> open:%s exec:%s (%.2f ms) %s\n",
                                p.optString("file"),
                                p.optBoolean("opened") ? "OK" : "FAIL",
                                p.optBoolean("executed") ? "OK" : "FAIL",
                                p.optDouble("exec_ms", 0.0),
                                p.optString("error", p.optString("ret_name", ""))));
                    }
                }
                runOnUiThread(() -> sysOutBox.setText(sb.length() == 0 ? "Keine Testdateien in App-Ordner." : sb.toString().trim()));
            } catch (Throwable e) {
                runOnUiThread(() -> sysOutBox.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void runGamesBenchmark() {
        gamesBenchStatus.setText("Benchmark läuft (Flappy AI + Neon Swarm 128x)...");
        gamesBarsLayout.removeAllViews();
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeBenchGamesJson(25, NNC_HUMANSEG);
                JSONObject j = new JSONObject(raw);
                JSONArray fl = j.optJSONArray("flappy");
                JSONArray sw = j.optJSONArray("neon_swarm");
                double maxMs = 1.0;
                if (fl != null) for (int i = 0; i < fl.length(); i++) maxMs = Math.max(maxMs, fl.getJSONObject(i).optDouble("mean_total_ms", 1.0));
                if (sw != null) for (int i = 0; i < sw.length(); i++) maxMs = Math.max(maxMs, sw.getJSONObject(i).optDouble("mean_total_ms", 1.0));
                final double cap = maxMs;
                runOnUiThread(() -> {
                    gamesBenchStatus.setText("25 Frames/Modus live gemessen:");
                    if (fl != null) for (int i = 0; i < fl.length(); i++) {
                        JSONObject o = fl.optJSONObject(i); if (o == null) continue;
                        double ms = o.optDouble("mean_total_ms", 0.0);
                        addMetricBar(gamesBarsLayout, "Flappy · " + o.optString("mode"), ms / cap,
                                String.format(Locale.US, "%.2f ms (%.0f Hz)", ms, o.optDouble("hz")), C_CYAN);
                    }
                    if (sw != null) for (int i = 0; i < sw.length(); i++) {
                        JSONObject o = sw.optJSONObject(i); if (o == null) continue;
                        double ms = o.optDouble("mean_total_ms", 0.0);
                        addMetricBar(gamesBarsLayout, "Swarm · " + o.optString("mode"), ms / cap,
                                String.format(Locale.US, "%.2f ms (%.0f Hz)", ms, o.optDouble("hz")), C_GREEN);
                    }
                });
            } catch (Throwable e) {
                runOnUiThread(() -> gamesBenchStatus.setText("Fehler: " + e.getMessage()));
            }
        });
    }

    private void openThemePicker() {
        String[] items = new String[THEMES.length];
        for (int i = 0; i < THEMES.length; i++) items[i] = THEMES[i].label;
        new AlertDialog.Builder(this).setTitle("Chat-Design wählen").setItems(items, (d, w) -> {
            themeIdx = w;
            prefs.edit().putInt("theme_idx", themeIdx).apply();
            applyTheme();
        }).show();
    }

    private void openModelPickerDialog() {
        List<File> files = listLocalExyllmFiles();
        List<String> labels = new ArrayList<>();
        final List<String> paths = new ArrayList<>();
        labels.add("Demo-LM (Mini)"); paths.add("");
        for (File f : files) {
            labels.add(String.format(Locale.US, "%s (%.0f MB)", f.getName(), f.length() / (1024.0 * 1024.0)));
            paths.add(f.getAbsolutePath());
        }
        new AlertDialog.Builder(this).setTitle("Chat-Modell wählen").setItems(labels.toArray(new String[0]), (d, w) -> {
            selectedModelPath = paths.get(w);
            prefs.edit().putString("model_path", selectedModelPath).apply();
            ExyNovaNative.nativeResetChatKvCache();
            refreshHeaderModelTitle();
        }).show();
    }

    private void addTitle(LinearLayout parent, String text) {
        TextView tv = new TextView(this);
        tv.setText(text); tv.setTextColor(C_CYAN); tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD); tv.setPadding(0, dp(10), 0, dp(6));
        parent.addView(tv);
    }

    private Button makeBtn(String text, int col) {
        Button b = new Button(this);
        b.setText(text); b.setTextColor(Color.WHITE); b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        b.setAllCaps(false); b.setBackgroundDrawable(pillBg(Color.parseColor("#2A2A2A"), col, 10));
        b.setPadding(dp(8), dp(7), dp(8), dp(7));
        return b;
    }

    private TextView makeBox(String init) {
        TextView tv = new TextView(this);
        tv.setText(init); tv.setTextColor(Color.parseColor("#ECECEC"));
        tv.setTypeface(Typeface.MONOSPACE); tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        tv.setPadding(dp(10), dp(8), dp(10), dp(8));
        tv.setBackgroundDrawable(pillBg(Color.parseColor("#171717"), Color.parseColor("#333333"), 10));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(8);
        tv.setLayoutParams(lp);
        return tv;
    }

    private void addMetricBar(LinearLayout parent, String label, double ratio, String val, int color) {
        LinearLayout row = new LinearLayout(this); row.setOrientation(LinearLayout.VERTICAL); row.setPadding(0, dp(2), 0, dp(2));
        LinearLayout hdr = new LinearLayout(this);
        TextView l = new TextView(this); l.setText(label); l.setTextColor(Color.parseColor("#ECECEC")); l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        hdr.addView(l, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        TextView v = new TextView(this); v.setText(val); v.setTextColor(color); v.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11); v.setTypeface(Typeface.MONOSPACE);
        hdr.addView(v); row.addView(hdr);

        FrameLayout track = new FrameLayout(this); track.setBackgroundDrawable(pillBg(Color.parseColor("#2A2A2A"), 0, 4));
        View fill = new View(this); fill.setBackgroundDrawable(pillBg(color, 0, 4));
        float r = (float) Math.max(0.06, Math.min(1.0, ratio));
        track.post(() -> { int tw = track.getWidth(); if (tw > 0) fill.setLayoutParams(new FrameLayout.LayoutParams(Math.max(dp(10), Math.round(tw * r)), dp(6))); });
        track.addView(fill, new FrameLayout.LayoutParams(dp(40), dp(6)));
        row.addView(track, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(6)));
        parent.addView(row);
    }
}
