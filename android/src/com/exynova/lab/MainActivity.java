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

import java.io.File;
import java.io.FileWriter;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "ExyNovaLab";
    private static final String PREFS_NAME = "exynova_lab_v5_prefs";
    private static final int REQ_PICK_IMAGE = 7001;

    private static final String NNC_HUMANSEG =
            "/system/cameradata/portrait_data/SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc";
    private static final String NNC_SID =
            "/system/cameradata/portrait_data/SRIB_SID_INT16_V018_ex8845_enn200b.nnc";
    private static final String NNC_UPSCALER =
            "/vendor/etc/midas/SRIBMidas_aiUPSCALER_2X_V210_FP16_rose.nnc";
    private static final String DEFAULT_TFLITE = "/vendor/etc/mlcata.tflite";

    private static final int C_GREEN = Color.parseColor("#10B981");
    private static final int C_CYAN = Color.parseColor("#38BDF8");
    private static final int C_AMBER = Color.parseColor("#F59E0B");
    private static final int C_VIOLET = Color.parseColor("#A78BFA");

    private static final class PersonaTheme {
        final String id, label;
        final int bgCanvas, bgTop, bgCard, border;
        final int userBubble, botBubble, composerBg, accent, textMain, textMuted;
        final boolean serifBot;

        PersonaTheme(String id, String label,
                     String bgCanvas, String bgTop, String bgCard, String border,
                     String userBubble, String botBubble, String composerBg,
                     String accent, String textMain, String textMuted, boolean serifBot) {
            this.id = id;
            this.label = label;
            this.bgCanvas = Color.parseColor(bgCanvas);
            this.bgTop = Color.parseColor(bgTop);
            this.bgCard = Color.parseColor(bgCard);
            this.border = Color.parseColor(border);
            this.userBubble = Color.parseColor(userBubble);
            this.botBubble = Color.parseColor(botBubble);
            this.composerBg = Color.parseColor(composerBg);
            this.accent = Color.parseColor(accent);
            this.textMain = Color.parseColor(textMain);
            this.textMuted = Color.parseColor(textMuted);
            this.serifBot = serifBot;
        }
    }

    private static final PersonaTheme[] THEMES = new PersonaTheme[]{
        new PersonaTheme("codex", "Codex", "#18181B", "#202024", "#242429", "#383840",
                "#32343D", "#222328", "#2B2C32", "#10A37F", "#F4F4F5", "#A1A1AA", false),
        new PersonaTheme("claude", "Claude", "#1C1917", "#24201E", "#282320", "#443B35",
                "#3A302B", "#26211E", "#2F2A27", "#D97757", "#FAF5F0", "#B8AEA6", true),
        new PersonaTheme("deepseek", "DeepSeek", "#0B1120", "#111A2E", "#131F38", "#283B63",
                "#1E3A5F", "#121C33", "#18243E", "#4D8EFF", "#F1F5F9", "#94A3B8", false),
        new PersonaTheme("antigravity", "Antigravity", "#090D16", "#0F1626", "#131C31", "#263659",
                "#183049", "#11192B", "#172136", "#22D3EE", "#F8FAFC", "#94A3B8", false)
    };

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private SharedPreferences prefs;

    private int currentTab = 0; // 0=Chat, 1=Bild&NPU, 2=Spiele, 3=System
    private int themeIdx = 0;
    private String selectedModelPath = "";

    // Honest HW status
    private boolean gpuOk = false;
    private boolean npuOk = false;
    private String lastDiagJson = "{}";

    // Top/Bottom views
    private LinearLayout rootLayout, headerLayout, bottomBar;
    private FrameLayout tabHost;
    private TextView titleView, personaChip, gpuPill, npuPill;
    private final TextView[] navButtons = new TextView[4];

    // Tab 0: Chat
    private LinearLayout chatPage, chatMessages;
    private TextView chatModelChip, chatStatusLine, sendBtn, visionSendBtn;
    private ScrollView chatScroll;
    private EditText chatInput;

    // Tab 1: Bild & NPU Studio
    private ScrollView studioScroll;
    private LinearLayout studioContainer;
    private String selectedNncPath = NNC_HUMANSEG;
    private int studioSceneId = 0;
    private int[] customStudioPixels = null;
    private TextView studioModelChip, studioSpeedPill, studioResultBox;
    private ImageView studioBeforeView, studioAfterView;

    // Tab 2: Spiele
    private LinearLayout gamesPage, flappyControlsRow, swarmControlsRow, gamesBarsLayout;
    private int activeGameIdx = 0;
    private FlappyBirdView flappyView;
    private NeonSwarmView neonSwarmView;
    private TextView gameTabFlappyBtn, gameTabSwarmBtn, gamesBenchStatus;
    private Switch flappyAutopilotSwitch, swarmNpuSwitch;

    // Tab 3: System & Zoo
    private ScrollView sysScroll;
    private LinearLayout sysContainer, quantBarsLayout, modelCardsLayout;
    private TextView sysOutBox;
    private String catalogFilter = "ALL";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        themeIdx = Math.max(0, Math.min(THEMES.length - 1, prefs.getInt("theme_idx", 0)));
        selectedModelPath = prefs.getString("model_path", "");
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
        if (flappyView != null) flappyView.release();
        if (neonSwarmView != null) neonSwarmView.release();
        worker.shutdownNow();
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
                            Toast.makeText(this, "Foto geladen — starte NPU!", Toast.LENGTH_SHORT).show();
                            runNpuStudio();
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
            File f = new File(extDir(), autoModel);
            if (!f.isFile()) f = new File("/data/local/tmp", autoModel);
            if (f.isFile()) {
                selectedModelPath = f.getAbsolutePath();
                refreshChatModelLabel();
            }
        }
        int openTab = intent.getIntExtra("open_tab", -1);
        if (openTab >= 0 && openTab <= 3) selectTab(openTab);
        int openGame = intent.getIntExtra("open_game", -1);
        if (openGame >= 0 && openGame <= 1) switchGame(openGame);

        String autoNnc = intent.getStringExtra("auto_nnc");
        if (autoNnc != null && !autoNnc.isEmpty()) {
            selectedNncPath = autoNnc;
            if (studioModelChip != null) studioModelChip.setText("NPU-Modell: " + new File(selectedNncPath).getName() + " ▾");
        }

        String preset = intent.getStringExtra("auto_prompt_preset");
        String autoPrompt = intent.getStringExtra("auto_prompt");
        if ("gpu_npu_de".equals(preset)) {
            autoPrompt = "Was ist der Unterschied zwischen einer GPU und einer NPU im Smartphone?";
        }
        final int autoMaxTok = intent.getIntExtra("auto_max_tokens", 120);
        if (autoPrompt != null && !autoPrompt.isEmpty()) {
            final String pCopy = autoPrompt;
            chatPage.postDelayed(() -> sendChatMessage(pCopy, autoMaxTok), 350L);
        }

        String autoAction = intent.getStringExtra("auto_action");
        if ("studio_demo".equals(autoAction)) {
            selectTab(1);
            rootLayout.postDelayed(this::runNpuStudio, 300L);
        } else if ("vision_chat_demo".equals(autoAction)) {
            selectTab(0);
            chatPage.postDelayed(() -> sendVisionChatMessage("Was sieht die NPU auf dem Bild?"), 350L);
        } else if ("games_demo".equals(autoAction)) {
            selectTab(2);
            switchGame(1);
            swarmNpuSwitch.setChecked(true);
            rootLayout.postDelayed(this::runGamesBenchmark, 300L);
        } else if ("system_demo".equals(autoAction)) {
            selectTab(3);
            rootLayout.postDelayed(this::runSisterProbe, 300L);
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
                    lastDiagJson = suite.toString(2);
                    Log.i(TAG, "SUITE_DUMP_DONE -> " + out.getAbsolutePath());
                } catch (Throwable t) {
                    Log.e(TAG, "SUITE_DUMP_ERR", t);
                }
            });
        }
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

        // Compact single-row header + mini HW status
        headerLayout = new LinearLayout(this);
        headerLayout.setOrientation(LinearLayout.VERTICAL);
        headerLayout.setPadding(dp(14), dp(8), dp(14), dp(8));

        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);

        titleView = new TextView(this);
        titleView.setText("ExyNova");
        titleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        titleView.setTypeface(Typeface.DEFAULT_BOLD);
        topRow.addView(titleView, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        gpuPill = makeTinyChip("GPU …");
        npuPill = makeTinyChip("NPU …");
        LinearLayout.LayoutParams gpLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        gpLp.rightMargin = dp(5);
        topRow.addView(gpuPill, gpLp);
        topRow.addView(npuPill, gpLp);

        personaChip = new TextView(this);
        personaChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        personaChip.setPadding(dp(9), dp(4), dp(9), dp(4));
        personaChip.setOnClickListener(v -> openThemePicker());
        topRow.addView(personaChip);

        headerLayout.addView(topRow);
        rootLayout.addView(headerLayout);

        // Main Tab Host
        tabHost = new FrameLayout(this);
        rootLayout.addView(tabHost, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        buildChatTab();
        buildStudioTab();
        buildGamesTab();
        buildSystemTab();

        tabHost.addView(chatPage);
        tabHost.addView(studioScroll);
        tabHost.addView(gamesPage);
        tabHost.addView(sysScroll);

        // Clean 4-Tab Bottom Navigation
        bottomBar = new LinearLayout(this);
        bottomBar.setOrientation(LinearLayout.HORIZONTAL);
        bottomBar.setPadding(dp(6), dp(6), dp(6), dp(8));
        String[] labels = new String[]{"Chat", "Bild & NPU", "Spiele", "System"};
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

    private TextView makeTinyChip(String txt) {
        TextView tv = new TextView(this);
        tv.setText(txt);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        tv.setPadding(dp(8), dp(4), dp(8), dp(4));
        return tv;
    }

    private void buildChatTab() {
        chatPage = new LinearLayout(this);
        chatPage.setOrientation(LinearLayout.VERTICAL);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setPadding(dp(12), dp(6), dp(12), dp(2));

        chatModelChip = new TextView(this);
        chatModelChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        chatModelChip.setPadding(dp(10), dp(6), dp(10), dp(6));
        chatModelChip.setOnClickListener(v -> openModelPickerDialog());
        bar.addView(chatModelChip, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        chatPage.addView(bar);

        chatStatusLine = new TextView(this);
        chatStatusLine.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        chatStatusLine.setPadding(dp(14), dp(2), dp(14), dp(4));
        chatPage.addView(chatStatusLine);

        chatScroll = new ScrollView(this);
        chatMessages = new LinearLayout(this);
        chatMessages.setOrientation(LinearLayout.VERTICAL);
        chatMessages.setPadding(dp(12), dp(6), dp(12), dp(10));
        chatScroll.addView(chatMessages);
        chatPage.addView(chatScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        addBotBubble("Bereit auf deiner Xclipse 540 GPU + Samsung NPU.\n"
                + "• Tippe eine Frage für das lokale KI-Modell,\n"
                + "• oder drücke «NPU+GPU», damit die NPU zuerst das Bild scannt!",
                "Lokal · Offline · Keine Cloud");

        // 2 quick prompt chips
        HorizontalScrollView chips = new HorizontalScrollView(this);
        chips.setHorizontalScrollBarEnabled(false);
        chips.setPadding(dp(12), dp(2), dp(12), dp(4));
        LinearLayout crow = new LinearLayout(this);
        String[] quick = new String[]{
            "Was ist der Unterschied zwischen einer GPU und einer NPU im Smartphone?",
            "Nenne 3 Vorteile von lokaler KI auf dem Handy."
        };
        for (String q : quick) {
            TextView c = new TextView(this);
            c.setText(q.length() > 34 ? q.substring(0, 33) + "…" : q);
            c.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            c.setTextColor(Color.parseColor("#E2E8F0"));
            c.setPadding(dp(10), dp(5), dp(10), dp(5));
            c.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), Color.parseColor("#334155"), 12));
            c.setOnClickListener(v -> sendChatMessage(q, 140));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.rightMargin = dp(6);
            crow.addView(c, clp);
        }
        chips.addView(crow);
        chatPage.addView(chips);

        // Composer
        LinearLayout comp = new LinearLayout(this);
        comp.setOrientation(LinearLayout.HORIZONTAL);
        comp.setGravity(Gravity.CENTER_VERTICAL);
        comp.setPadding(dp(10), dp(4), dp(10), dp(8));

        chatInput = new EditText(this);
        chatInput.setHint("Frag Qwen / SmolLM2...");
        chatInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        chatInput.setPadding(dp(12), dp(9), dp(12), dp(9));
        chatInput.setMaxLines(3);
        LinearLayout.LayoutParams edLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        edLp.rightMargin = dp(6);
        comp.addView(chatInput, edLp);

        visionSendBtn = new TextView(this);
        visionSendBtn.setText("NPU+GPU");
        visionSendBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        visionSendBtn.setTypeface(Typeface.DEFAULT_BOLD);
        visionSendBtn.setTextColor(Color.BLACK);
        visionSendBtn.setPadding(dp(10), dp(9), dp(10), dp(9));
        visionSendBtn.setBackgroundDrawable(pillBg(C_AMBER, 0, 14));
        visionSendBtn.setOnClickListener(v -> {
            String msg = chatInput.getText().toString().trim();
            if (msg.isEmpty()) msg = "Beschreibe was die NPU im Bild erkannt hat.";
            chatInput.setText("");
            sendVisionChatMessage(msg);
        });
        LinearLayout.LayoutParams vsLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        vsLp.rightMargin = dp(6);
        comp.addView(visionSendBtn, vsLp);

        sendBtn = new TextView(this);
        sendBtn.setText("Senden");
        sendBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        sendBtn.setTypeface(Typeface.DEFAULT_BOLD);
        sendBtn.setPadding(dp(12), dp(9), dp(12), dp(9));
        sendBtn.setOnClickListener(v -> {
            String msg = chatInput.getText().toString().trim();
            if (!msg.isEmpty()) {
                chatInput.setText("");
                sendChatMessage(msg, 160);
            }
        });
        comp.addView(sendBtn);
        chatPage.addView(comp);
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
        studioModelChip.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), C_AMBER, 10));
        studioModelChip.setOnClickListener(v -> openNncPickerDialog());
        studioContainer.addView(studioModelChip);

        // Scene chips + Photo picker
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
        studioSpeedPill.setText("Bereit: Vergleicht NPU gegen ARM64-CPU direkt auf deinem A56.");
        studioSpeedPill.setTextColor(C_AMBER);
        studioSpeedPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        studioSpeedPill.setTypeface(Typeface.DEFAULT_BOLD);
        studioSpeedPill.setPadding(dp(4), dp(8), dp(4), dp(6));
        studioContainer.addView(studioSpeedPill);

        // Side-by-side Before / After bitmaps
        LinearLayout imgs = new LinearLayout(this);
        imgs.setOrientation(LinearLayout.HORIZONTAL);
        studioBeforeView = new ImageView(this);
        studioAfterView = new ImageView(this);
        studioBeforeView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        studioAfterView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        studioBeforeView.setBackgroundColor(Color.parseColor("#0D1526"));
        studioAfterView.setBackgroundColor(Color.parseColor("#0D1526"));

        LinearLayout.LayoutParams ilp1 = new LinearLayout.LayoutParams(0, dp(165), 1f);
        ilp1.rightMargin = dp(6);
        LinearLayout.LayoutParams ilp2 = new LinearLayout.LayoutParams(0, dp(165), 1f);
        imgs.addView(studioBeforeView, ilp1);
        imgs.addView(studioAfterView, ilp2);
        studioContainer.addView(imgs);

        LinearLayout caps = new LinearLayout(this);
        caps.setOrientation(LinearLayout.HORIZONTAL);
        TextView c1 = new TextView(this); c1.setText("Eingabebild"); c1.setGravity(Gravity.CENTER); c1.setTextColor(Color.parseColor("#94A3B8")); c1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        TextView c2 = new TextView(this); c2.setText("NPU Output (/dev/vertex10)"); c2.setGravity(Gravity.CENTER); c2.setTextColor(C_GREEN); c2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        caps.addView(c1, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        caps.addView(c2, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(caps);

        studioResultBox = makeBox("Tippe oben auf ein Modell oder «Auf Samsung NPU ausführen».");
        studioContainer.addView(studioResultBox);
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
            mb.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), C_CYAN, 8));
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
        Button bSis = makeBtn("Schwester-.nnc Zoo", C_AMBER);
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

        sysOutBox = makeBox("Wähle einen Hardware-Check oder lade unten ein HuggingFace-Modell.");
        sysContainer.addView(sysOutBox);

        addTitle(sysContainer, "Kompatible Modelle (Galaxy A56)");
        modelCardsLayout = new LinearLayout(this);
        modelCardsLayout.setOrientation(LinearLayout.VERTICAL);
        sysContainer.addView(modelCardsLayout);
        populateCatalogCards();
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

    private void populateCatalogCards() {
        modelCardsLayout.removeAllViews();
        for (HuggingFaceCatalog.ModelEntry e : HuggingFaceCatalog.getCatalog()) {
            if (!"ALL".equals(catalogFilter) && !catalogFilter.equals(e.category)) continue;
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(dp(10), dp(8), dp(10), dp(8));
            int badgeCol = "NPU".equals(e.hardwareTag) ? C_AMBER : C_CYAN;
            card.setBackgroundDrawable(pillBg(th().bgCard, badgeCol, 10));

            TextView t = new TextView(this);
            t.setText(e.name + "  [" + e.hardwareTag + " · " + e.quant + "]");
            t.setTextColor(th().textMain);
            t.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            card.addView(t);

            TextView d = new TextView(this);
            d.setText(e.sizeLabel + " · " + e.summaryDe);
            d.setTextColor(th().textMuted);
            d.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            card.addView(d);

            File fExt = new File(extDir(), e.localFileName);
            if (fExt.isFile()) {
                Button openB = new Button(this);
                openB.setText("Im Chat laden");
                openB.setOnClickListener(v -> {
                    selectedModelPath = fExt.getAbsolutePath();
                    prefs.edit().putString("model_path", selectedModelPath).apply();
                    refreshChatModelLabel();
                    selectTab(0);
                });
                card.addView(openB);
            }
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.bottomMargin = dp(6);
            modelCardsLayout.addView(card, lp);
        }
    }

    private void selectTab(int idx) {
        currentTab = idx;
        chatPage.setVisibility(idx == 0 ? View.VISIBLE : View.GONE);
        studioScroll.setVisibility(idx == 1 ? View.VISIBLE : View.GONE);
        gamesPage.setVisibility(idx == 2 ? View.VISIBLE : View.GONE);
        sysScroll.setVisibility(idx == 3 ? View.VISIBLE : View.GONE);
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
            navButtons[i].setBackgroundDrawable(pillBg(act ? t.accent : t.bgCard, act ? t.accent : t.border, 10));
            navButtons[i].setTextColor(act ? Color.BLACK : t.textMuted);
        }
    }

    private void applyTheme() {
        PersonaTheme t = th();
        rootLayout.setBackgroundColor(t.bgCanvas);
        headerLayout.setBackgroundColor(t.bgTop);
        bottomBar.setBackgroundColor(t.bgTop);
        titleView.setTextColor(t.textMain);
        chatInput.setBackgroundDrawable(pillBg(t.composerBg, t.border, 16));
        chatInput.setTextColor(t.textMain);
        chatInput.setHintTextColor(t.textMuted);
        sendBtn.setBackgroundDrawable(pillBg(t.accent, 0, 14));
        sendBtn.setTextColor(Color.BLACK);
        refreshHeaderPills();
        refreshChatModelLabel();
        updateNavStyles();
    }

    private void refreshHeaderPills() {
        PersonaTheme t = th();
        personaChip.setText(t.label + " ▾");
        personaChip.setTextColor(t.accent);
        personaChip.setBackgroundDrawable(pillBg(t.bgCard, t.accent, 10));

        gpuPill.setText(gpuOk ? "GPU ✓" : "GPU …");
        gpuPill.setTextColor(gpuOk ? C_GREEN : t.textMuted);
        gpuPill.setBackgroundDrawable(pillBg(t.bgCard, gpuOk ? C_GREEN : t.border, 10));

        npuPill.setText(npuOk ? "NPU ✓" : "NPU …");
        npuPill.setTextColor(npuOk ? C_AMBER : t.textMuted);
        npuPill.setBackgroundDrawable(pillBg(t.bgCard, npuOk ? C_AMBER : t.border, 10));
    }

    private void refreshChatModelLabel() {
        PersonaTheme t = th();
        String label = selectedModelPath.isEmpty() ? "Demo-LM (Mini)" : new File(selectedModelPath).getName();
        chatModelChip.setText("Modell: " + label + " ▾");
        chatModelChip.setTextColor(t.textMain);
        chatModelChip.setBackgroundDrawable(pillBg(t.bgCard, t.border, 12));

        boolean isChatMl = !selectedModelPath.isEmpty() && !label.startsWith("stories");
        chatStatusLine.setTextColor(t.textMuted);
        chatStatusLine.setText(isChatMl
                ? "Vulkan Xclipse 540 · ChatML · Wort-BPE + FP16-Emb aktiv"
                : "Vulkan Xclipse 540 · Raw-Completion");
    }

    private void probeHardwareLightweight() {
        worker.execute(() -> {
            try {
                ExyNovaNative.nativeInitialize();
                String raw = ExyNovaNative.nativeProbeAllJson();
                lastDiagJson = raw;
                JSONObject j = new JSONObject(raw);
                JSONObject ennObj = j.optJSONObject("enn");
                boolean gOk = j.optBoolean("gpu_verified", false) || (j.optJSONObject("vulkan") != null);
                boolean nOk = j.optBoolean("npu_verified", false)
                        || (ennObj != null && ennObj.optBoolean("initialized", false))
                        || new File(NNC_HUMANSEG).canRead();
                runOnUiThread(() -> { gpuOk = gOk; npuOk = nOk; refreshHeaderPills(); });
            } catch (Throwable e) {
                Log.e(TAG, "probe failed", e);
            }
        });
    }

    private void addUserBubble(String text) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setGravity(Gravity.END);
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(th().textMain);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        tv.setPadding(dp(13), dp(9), dp(13), dp(9));
        tv.setBackgroundDrawable(pillBg(th().userBubble, th().border, 15));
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
        card.setPadding(dp(13), dp(9), dp(13), dp(9));
        card.setBackgroundDrawable(pillBg(th().botBubble, th().border, 15));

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
        foot.setPadding(0, dp(5), 0, 0);
        card.addView(foot);

        card.setOnLongClickListener(v -> {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("ExyNova", body.getText()));
                Toast.makeText(this, "Kopiert", Toast.LENGTH_SHORT).show();
            }
            return true;
        });

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.rightMargin = dp(20);
        lp.bottomMargin = dp(10);
        chatMessages.addView(card, lp);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
        return body;
    }

    private String formatPromptForModel(String userText) {
        String name = selectedModelPath.isEmpty() ? "" : new File(selectedModelPath).getName();
        if (name.isEmpty() || name.startsWith("stories")) return userText;
        return "<|im_start|>system\nDu bist ein hilfreicher deutscher Assistent auf einem Samsung Galaxy A56. Antworte klar und in vollständigen Sätzen.<|im_end|>\n"
                + "<|im_start|>user\n" + userText + "<|im_end|>\n<|im_start|>assistant\n";
    }

    private void sendChatMessage(String userText, final int maxTokens) {
        addUserBubble(userText);
        final TextView pending = addBotBubble("Rechnet auf Vulkan Xclipse 540...", "Inferenz läuft");
        final String prompt = formatPromptForModel(userText);
        final String modelCopy = selectedModelPath;

        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeRunLlmModelJson(modelCopy, prompt, maxTokens, 0.1f, 1, false);
                JSONObject j = new JSONObject(raw);
                String gen = j.optString("text", "").replace("<|im_end|>", "").replace("<|endoftext|>", "").trim();
                final String msg = j.optBoolean("ok", false)
                        ? (gen.isEmpty() ? "(Keine Ausgabe)" : gen)
                        : ("Fehler: " + j.optString("error"));
                final double tps = j.optDouble("tokens_per_sec", 0.0);
                final int toks = j.optInt("tokens_generated", 0);
                final double decMs = j.optDouble("decode_ms", 0.0);
                final String qName = j.optString("quant", "Q4_0");
                runOnUiThread(() -> {
                    pending.setText(msg);
                    LinearLayout parent = (LinearLayout) pending.getParent();
                    if (parent != null && parent.getChildCount() > 1) {
                        ((TextView) parent.getChildAt(1)).setText(String.format(Locale.US,
                                "%.2f tok/s · %d Tokens · %.1f s · Vulkan GPU %s", tps, toks, decMs / 1000.0, qName));
                    }
                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                    Log.i(TAG, "CHAT_DONE");
                });
            } catch (Throwable e) {
                runOnUiThread(() -> { pending.setText("Fehler: " + e.getMessage()); Log.i(TAG, "CHAT_DONE"); });
            }
        });
    }

    private void sendVisionChatMessage(String question) {
        addUserBubble("[NPU-Bild + Frage] " + question);
        final TextView pending = addBotBubble("Stufe 1: NPU analysiert Szene -> Stufe 2: Qwen antwortet...", "Hybrid NPU+GPU läuft");
        final String modelCopy = selectedModelPath;
        final String nncCopy = selectedNncPath;
        final int sceneCopy = studioSceneId;

        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeRunNpuVisionChatJson(nncCopy, modelCopy, sceneCopy, question, 140, 0.1f);
                JSONObject j = new JSONObject(raw);
                String gen = j.optString("text", "").replace("<|im_end|>", "").replace("<|endoftext|>", "").trim();
                final String msg = j.optBoolean("ok", false) ? gen : ("Fehler: " + j.optString("error"));
                final double npuMs = j.optDouble("npu_ms", 0.0);
                final double sp = j.optDouble("speedup_x", 1.0);
                final double tps = j.optDouble("tokens_per_sec", 0.0);
                runOnUiThread(() -> {
                    pending.setText(msg);
                    LinearLayout parent = (LinearLayout) pending.getParent();
                    if (parent != null && parent.getChildCount() > 1) {
                        ((TextView) parent.getChildAt(1)).setText(String.format(Locale.US,
                                "NPU %.1f ms (%.1fx vs CPU) -> Vulkan LLM %.2f tok/s", npuMs, sp, tps));
                    }
                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                    Log.i(TAG, "CHAT_DONE");
                });
            } catch (Throwable e) {
                runOnUiThread(() -> { pending.setText("Fehler: " + e.getMessage()); Log.i(TAG, "CHAT_DONE"); });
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
                    double npuMs = j.optDouble("npu_ms", 0.0);
                    double cpuMs = j.optDouble("cpu_ms", 0.0);
                    double sp = j.optDouble("speedup_x", 1.0);
                    String sum = j.optString("summary_de");
                    String hash = j.optString("out_hash");
                    runOnUiThread(() -> {
                        studioBeforeView.setImageBitmap(bBefore);
                        studioAfterView.setImageBitmap(bAfter);
                        studioSpeedPill.setText(String.format(Locale.US,
                                "✓ NPU %.2f ms vs CPU %.1f ms  →  %.1fx schneller!", npuMs, cpuMs, sp));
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
                lastDiagJson = raw;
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
                lastDiagJson = raw;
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
        new AlertDialog.Builder(this).setTitle("Design").setItems(items, (d, w) -> {
            themeIdx = w; prefs.edit().putInt("theme_idx", themeIdx).apply(); applyTheme();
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
            selectedModelPath = paths.get(w); prefs.edit().putString("model_path", selectedModelPath).apply(); refreshChatModelLabel();
        }).show();
    }

    private void addTitle(LinearLayout parent, String text) {
        TextView tv = new TextView(this);
        tv.setText(text); tv.setTextColor(C_CYAN); tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD); tv.setPadding(0, dp(8), 0, dp(6));
        parent.addView(tv);
    }

    private Button makeBtn(String text, int col) {
        Button b = new Button(this);
        b.setText(text); b.setTextColor(Color.WHITE); b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        b.setAllCaps(false); b.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), col, 10));
        b.setPadding(dp(8), dp(7), dp(8), dp(7));
        return b;
    }

    private TextView makeBox(String init) {
        TextView tv = new TextView(this);
        tv.setText(init); tv.setTextColor(Color.parseColor("#E2E8F0"));
        tv.setTypeface(Typeface.MONOSPACE); tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        tv.setPadding(dp(10), dp(8), dp(10), dp(8));
        tv.setBackgroundDrawable(pillBg(Color.parseColor("#0D1526"), Color.parseColor("#24324D"), 10));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(8);
        tv.setLayoutParams(lp);
        return tv;
    }

    private void addMetricBar(LinearLayout parent, String label, double ratio, String val, int color) {
        LinearLayout row = new LinearLayout(this); row.setOrientation(LinearLayout.VERTICAL); row.setPadding(0, dp(2), 0, dp(2));
        LinearLayout hdr = new LinearLayout(this);
        TextView l = new TextView(this); l.setText(label); l.setTextColor(Color.parseColor("#E2E8F0")); l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        hdr.addView(l, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        TextView v = new TextView(this); v.setText(val); v.setTextColor(color); v.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11); v.setTypeface(Typeface.MONOSPACE);
        hdr.addView(v); row.addView(hdr);

        FrameLayout track = new FrameLayout(this); track.setBackgroundDrawable(pillBg(Color.parseColor("#1E293B"), 0, 4));
        View fill = new View(this); fill.setBackgroundDrawable(pillBg(color, 0, 4));
        float r = (float) Math.max(0.06, Math.min(1.0, ratio));
        track.post(() -> { int tw = track.getWidth(); if (tw > 0) fill.setLayoutParams(new FrameLayout.LayoutParams(Math.max(dp(10), Math.round(tw * r)), dp(6))); });
        track.addView(fill, new FrameLayout.LayoutParams(dp(40), dp(6)));
        row.addView(track, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(6)));
        parent.addView(row);
    }
}
