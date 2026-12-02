package com.exynova.lab;

import android.animation.ValueAnimator;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.LayerDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.text.TextUtils;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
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
import java.util.regex.Pattern;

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

    // Calm slate + one teal accent. The previous palette used five saturated
    // accents at once, which is what made the app read as overloaded.
    private static final int C_BG = Color.parseColor("#0B0D10");
    private static final int C_TOP = Color.parseColor("#0E1116");
    private static final int C_CARD = Color.parseColor("#12161C");
    private static final int C_CARD_ELEV = Color.parseColor("#171C23");
    private static final int C_BORDER = Color.parseColor("#232A33");
    private static final int C_HIGHLIGHT = Color.parseColor("#2C3540");
    private static final int C_CPU = Color.parseColor("#E0B15E");
    private static final int C_GPU = Color.parseColor("#5AC8E8");
    private static final int C_NPU = Color.parseColor("#4ADE9B");
    private static final int C_TURBO = Color.parseColor("#2DD4BF");
    private static final int C_CORAL = Color.parseColor("#2DD4BF");
    private static final int C_GREEN = Color.parseColor("#4ADE9B");
    private static final int C_CYAN = Color.parseColor("#5AC8E8");
    private static final int C_AMBER = Color.parseColor("#E0B15E");
    private static final int C_VIOLET = Color.parseColor("#9BA8F0");
    private static final int C_RED = Color.parseColor("#F27D7D");
    private static final int C_TEXT_MAIN = Color.parseColor("#EEF1F5");
    private static final int C_TEXT_MUTED = Color.parseColor("#8B95A3");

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
        new PersonaTheme("exynova", "ExyNova Instrument", "#07090D", "#0A0E14", "#0F141C", "#1E293B",
                "#151C28", "#090D12", "#0F141C", "#06B6D4", "#F1F5F9", "#94A3B8", false),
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
    private boolean qaEvalMode = false;

    // Honest HW status
    private boolean gpuOk = false;
    private boolean npuOk = false;

    // Root & Chrome
    private FrameLayout rootFrame;
    private LinearLayout mainColumn, headerLayout, bottomNavBar, drawerPanel, drawerNavList, drawerHistoryList;
    private FrameLayout tabHost;
    private View drawerScrim, headerDivider, instrumentDivider, bottomNavDivider;
    private HardwareInstrumentBar hardwareInstrumentBar;
    private TextView topModelTitle, topNewChatBtn, topMenuBtn, drawerThemeChip, drawerHwStatus;
    private final TextView[] drawerNavBtns = new TextView[4];
    private final TextView[] bottomNavBtns = new TextView[4];
    private final View[] tabViews = new View[4];

    // Tab 0: ChatGPT Chat
    private LinearLayout chatPage, emptyStateView, welcomeCard, chatMessages, attachmentBar;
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
    private TextView studioModelChip, studioSpeedPill, studioResultBox, studioAfterPlaceholder, studioAfterCaption;

    // Multimodal evidence (measured pixels) + procedural art/animation.
    private static final int ART_SIZE = 320;
    private TextView studioEvidenceBox;
    private String lastEvidencePrompt = null;
    private ImageView artView;
    private EditText artPromptInput;
    private Bitmap artBitmap;
    private int artStyle = 0;
    private float artPhase = 0f;
    private long lastArtRenderMs = 0L;
    private ValueAnimator artAnimator;
    private final int[] artPixels = new int[ART_SIZE * ART_SIZE];
    private ImageView studioBeforeView, studioAfterView;
    private OrbitalPulseLoaderView studioLoader;

    // Tab 2: Arena (6-Mode Flappy AI + Neon Swarm + 6-Mode Matrix)
    private ScrollView gamesScroll;
    private LinearLayout gamesPage, flappyControlsRow, swarmControlsRow, gamesBarsLayout;
    private int activeGameIdx = 0;
    private int activeFlappyMode = 5;
    private FlappyBirdView flappyView;
    private NeonSwarmView neonSwarmView;
    private TextView gameTabFlappyBtn, gameTabSwarmBtn, gamesBenchStatus;
    private OrbitalPulseLoaderView gamesBenchLoader;
    private final TextView[] flappyModeBtns = new TextView[6];
    private Switch flappyAutopilotSwitch, swarmNpuSwitch;
    private SixModeMatrixCard arenaMatrixCard;

    // Tab 3: Modelle, Skills & System
    private ScrollView sysScroll;
    private LinearLayout sysContainer, quantBarsLayout, skillCardsLayout, modelCardsLayout;
    private TextView sysOutBox, sysHwBadge;
    private TextView onnxResultView;
    private OrbitalPulseLoaderView sysLoader;
    private Button sysHybridBenchBtn;
    private SixModeMatrixCard sysMatrixCard;
    private String catalogFilter = "ALL";
    private final List<TextView> filterChips = new ArrayList<>();
    private long lastBarTelemetryMs = 0L;

    private interface ChatReplyCallback {
        void onFinished(boolean ok, String replyText, double tokensPerSec, int tokensGenerated, double wallMs);
    }

    private static final class SixModeMatrixCard {
        LinearLayout root;
        Button runBtn;
        OrbitalPulseLoaderView loader;
        TextView statusView;
        LinearLayout rowsContainer;
    }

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
        setIntent(intent);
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
                        lastEvidencePrompt = null;
                        runOnUiThread(() -> {
                            visionModeActive = true;
                            if (studioEvidenceBox != null) {
                                studioEvidenceBox.setText("Neues Foto geladen — ins Bild tippen, um eine Region zu messen.");
                            }
                            refreshAttachmentBar();
                            if (studioBeforeView != null) {
                                studioBeforeView.setImageBitmap(renderScenePreviewBitmap(studioSceneId, customStudioPixels));
                            }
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
        if (strokeColor != 0) gd.setStroke(Math.max(1, dp(1)), strokeColor);
        gd.setCornerRadius(dp(radiusDp));
        return gd;
    }

    /**
     * Machined Hardware Instrument card surface: crisp 1dp outer bezel (#1E293B or accent)
     * plus subtle inner top-edge highlight (#273244).
     */
    private Drawable machinedCardBg(int fillColor, int bezelColor, int radiusDp) {
        GradientDrawable outer = new GradientDrawable();
        outer.setColor(fillColor);
        outer.setStroke(Math.max(1, dp(1)), bezelColor != 0 ? bezelColor : C_BORDER);
        outer.setCornerRadius(dp(radiusDp));

        GradientDrawable inner = new GradientDrawable();
        inner.setColor(Color.TRANSPARENT);
        inner.setStroke(Math.max(1, dp(1)), Color.argb(95, 39, 50, 68));
        inner.setCornerRadius(dp(Math.max(2, radiusDp - 1)));

        LayerDrawable ld = new LayerDrawable(new Drawable[]{outer, inner});
        int inset = Math.max(1, dp(1));
        ld.setLayerInset(1, inset, inset, inset, inset);
        return ld;
    }

    private TextView makeMonoBadge(String text, int accentColor) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(accentColor);
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f);
        tv.setSingleLine(true);
        tv.setPadding(dp(7), dp(3), dp(7), dp(3));
        tv.setBackground(pillBg(C_CARD_ELEV, accentColor, 6));
        return tv;
    }

    private View createInstrumentAssetView(String drawableName, int sizeDp, boolean isDial) {
        int resId = getResources().getIdentifier(drawableName, "drawable", getPackageName());
        if (resId != 0) {
            Bitmap bmp = BitmapFactory.decodeResource(getResources(), resId);
            if (bmp != null) {
                ImageView iv = new ImageView(this);
                iv.setImageBitmap(bmp);
                iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
                iv.setBackground(pillBg(C_CARD_ELEV, C_HIGHLIGHT, isDial ? sizeDp / 2 : 12));
                iv.setClipToOutline(true);
                return iv;
            }
        }
        return new InstrumentEmblemFallbackView(this, isDial);
    }

    private static final class InstrumentEmblemFallbackView extends View {
        private final boolean isDial;
        private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF oval = new RectF();

        InstrumentEmblemFallbackView(Context ctx, boolean isDial) {
            super(ctx);
            this.isDial = isDial;
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float w = getWidth();
            float h = getHeight();
            if (w <= 0f || h <= 0f) return;
            float cx = w * 0.5f;
            float cy = h * 0.5f;
            float r = Math.min(w, h) * 0.45f;

            p.setStyle(Paint.Style.FILL);
            p.setColor(C_CARD_ELEV);
            if (isDial) {
                canvas.drawCircle(cx, cy, r, p);
            } else {
                oval.set(cx - r, cy - r, cx + r, cy + r);
                canvas.drawRoundRect(oval, r * 0.35f, r * 0.35f, p);
            }

            p.setStyle(Paint.Style.STROKE);
            p.setStrokeWidth(Math.max(1.5f, r * 0.08f));
            p.setColor(C_HIGHLIGHT);
            if (isDial) {
                canvas.drawCircle(cx, cy, r, p);
            } else {
                canvas.drawRoundRect(oval, r * 0.35f, r * 0.35f, p);
            }

            oval.set(cx - r * 0.72f, cy - r * 0.72f, cx + r * 0.72f, cy + r * 0.72f);
            p.setStrokeWidth(Math.max(2f, r * 0.14f));
            p.setStrokeCap(Paint.Cap.ROUND);
            p.setColor(C_CPU);
            canvas.drawArc(oval, -140f, 82f, false, p);
            p.setColor(C_GPU);
            canvas.drawArc(oval, -20f, 88f, false, p);
            p.setColor(C_NPU);
            canvas.drawArc(oval, 100f, 92f, false, p);

            p.setStyle(Paint.Style.FILL);
            p.setColor(C_TURBO);
            canvas.drawCircle(cx, cy, r * 0.20f, p);
        }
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

        if (intent.getBooleanExtra("run_six_mode_bench", false)) {
            if (openTab < 0) selectTab(3);
            final String smModel = intent.getStringExtra("six_mode_model");
            final String smNnc = intent.getStringExtra("six_mode_nnc");
            final int smFrames = intent.getIntExtra("six_mode_frames", 25);
            mainColumn.postDelayed(() -> runSixModeMatrixBench(smModel, smNnc, smFrames), 300L);
        }

        if (intent.getBooleanExtra("run_qa_eval", false)) {
            runQaEvalFromIntent(intent);
        }

        if (intent.getBooleanExtra("run_onnx_bench", false)) {
            final String plan = intent.getStringExtra("onnx_plan");
            final int iters = intent.getIntExtra("onnx_iters", 20);
            mainColumn.postDelayed(() -> runOnnxBench(plan, iters), 300L);
        }

        if (intent.getBooleanExtra("run_onnx_turbo", false)) {
            final String plan = intent.getStringExtra("onnx_plan");
            final String nnc = intent.getStringExtra("onnx_nnc");
            final int iters = intent.getIntExtra("onnx_iters", 10);
            final String mode = intent.getStringExtra("onnx_mode");
            mainColumn.postDelayed(() -> runOnnxTurbo(plan, nnc, iters, mode), 300L);
        }
    }

    private String resolveSafeModelForIntent(String reqModel) {
        if (reqModel != null && !reqModel.trim().isEmpty()) {
            File byName = PathSafetyGuard.resolveContainedFileName(
                    reqModel, extDir(), getFilesDir(), new File("/data/local/tmp"));
            if (byName != null) return byName.getAbsolutePath();
            String contained = PathSafetyGuard.resolveContainedPath(
                    reqModel, extDir(), getFilesDir(), new File("/data/local/tmp"));
            if (!contained.isEmpty()) return contained;
        }
        if (selectedModelPath != null && !selectedModelPath.isEmpty() && new File(selectedModelPath).isFile()) {
            return selectedModelPath;
        }
        return findBestLocalModelPath();
    }

    private void runQaEvalFromIntent(Intent intent) {
        final String reqModel = intent.getStringExtra("qa_model");
        final String resolved = resolveSafeModelForIntent(reqModel);
        if (!resolved.isEmpty()) {
            selectedModelPath = resolved;
            prefs.edit().putString("model_path", selectedModelPath).apply();
            refreshHeaderModelTitle();
        }
        selectTab(0);
        startFreshChatSession();
        qaEvalMode = true;

        final String[][] suite = new String[][]{
            {"Was ist die Hauptstadt von Frankreich? Antworte in einem kurzen Satz.", "Paris"},
            {"Was ist 12 mal 8? Nenne genau das Ergebnis.", "96"},
            {"Welcher Planet in unserem Sonnensystem wird als der rote Planet bezeichnet?", "Mars"},
            {"Erkläre in einem kurzen Satz den Unterschied zwischen einer GPU und einer NPU im Smartphone.", "Prozessor|Grafik|Neural|KI"}
        };
        final JSONArray resultsArr = new JSONArray();
        final long evalStartNs = System.nanoTime();
        final int qaMaxTokens = Math.max(16, intent.getIntExtra("qa_max_tokens", 96));
        chatPage.postDelayed(() -> runQaStep(suite, 0, resultsArr, evalStartNs, qaMaxTokens), 380L);
    }

    private void runQaStep(final String[][] suite, final int idx,
                           final JSONArray resultsArr, final long evalStartNs, final int maxTokens) {
        if (idx >= suite.length) {
            finalizeQaEval(suite.length, resultsArr, evalStartNs);
            return;
        }
        final String question = suite[idx][0];
        final String expectedRegex = suite[idx][1];
        sendChatMessage(question, maxTokens, 0.0f, (ok, replyText, tps, tokensGen, wallMs) -> {
            boolean matched = false;
            if (ok && replyText != null) {
                matched = Pattern.compile(expectedRegex, Pattern.CASE_INSENSITIVE).matcher(replyText).find();
            }
            try {
                JSONObject item = new JSONObject();
                item.put("index", idx + 1);
                item.put("question", question);
                item.put("expected_pattern", expectedRegex);
                item.put("matched", matched);
                item.put("ok", ok);
                item.put("reply", replyText == null ? "" : replyText);
                item.put("tokens_generated", tokensGen);
                item.put("tokens_per_sec", tps);
                item.put("wall_ms", wallMs);
                resultsArr.put(item);
            } catch (Throwable ignored) {
            }
            chatPage.postDelayed(() -> runQaStep(suite, idx + 1, resultsArr, evalStartNs, maxTokens), 200L);
        });
    }

    private void finalizeQaEval(int total, JSONArray resultsArr, long evalStartNs) {
        qaEvalMode = false;
        int passed = 0;
        for (int i = 0; i < resultsArr.length(); i++) {
            JSONObject o = resultsArr.optJSONObject(i);
            if (o != null && o.optBoolean("matched", false)) passed++;
        }
        double totalSec = (System.nanoTime() - evalStartNs) / 1e9;
        String modelName = selectedModelPath.isEmpty() ? "Demo-LM" : new File(selectedModelPath).getName();
        JSONObject report = new JSONObject();
        try {
            report.put("ok", passed == total && total > 0);
            report.put("model", modelName);
            report.put("passed", passed);
            report.put("total", total);
            report.put("pass_rate", total > 0 ? (passed / (double) total) : 0.0);
            report.put("total_sec", totalSec);
            report.put("temperature", 0.0);
            report.put("timestamp_ms", System.currentTimeMillis());
            report.put("results", resultsArr);
            File outFile = new File(extDir(), "qa_eval_latest.json");
            try (FileWriter fw = new FileWriter(outFile)) {
                fw.write(report.toString(2));
            }
            Log.i(TAG, "QA_EVAL_DONE (" + passed + "/" + total + ") -> " + outFile.getAbsolutePath());
        } catch (Throwable t) {
            Log.e(TAG, "QA_EVAL_ERR", t);
        }
        renderQaScorecard(modelName, passed, total, totalSec, resultsArr);
    }

    private void renderQaScorecard(String modelName, int passed, int total, double totalSec, JSONArray resultsArr) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(14), dp(12), dp(14), dp(12));
        boolean allOk = (passed == total && total > 0);
        card.setBackground(machinedCardBg(C_CARD, allOk ? C_NPU : C_AMBER, 14));

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(this);
        title.setText(String.format(Locale.US, "LIVE Q&A SCORECARD · %d/%d PASS", passed, total));
        title.setTextColor(allOk ? C_NPU : C_AMBER);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        title.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        hdr.addView(title, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        hdr.addView(makeMonoBadge(String.format(Locale.US, "%.1fs · T=0.0", totalSec), C_GPU));
        card.addView(hdr);

        TextView sub = new TextView(this);
        sub.setText("MODEL: " + modelName);
        sub.setTextColor(C_TEXT_MUTED);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
        sub.setTypeface(Typeface.MONOSPACE);
        sub.setPadding(0, dp(3), 0, dp(8));
        card.addView(sub);

        for (int i = 0; i < resultsArr.length(); i++) {
            JSONObject r = resultsArr.optJSONObject(i);
            if (r == null) continue;
            boolean ok = r.optBoolean("matched", false);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(dp(8), dp(6), dp(8), dp(6));
            row.setBackground(pillBg(C_CARD_ELEV, ok ? C_NPU : C_RED, 8));

            TextView badge = makeMonoBadge(ok ? "PASS" : "FAIL", ok ? C_NPU : C_RED);
            LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            bLp.rightMargin = dp(8);
            row.addView(badge, bLp);

            TextView qTv = new TextView(this);
            String q = r.optString("question", "");
            if (q.length() > 38) q = q.substring(0, 37) + "…";
            qTv.setText("Q" + r.optInt("index", i + 1) + ": " + q);
            qTv.setTextColor(C_TEXT_MAIN);
            qTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
            row.addView(qTv, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            TextView stat = new TextView(this);
            stat.setText(String.format(Locale.US, "%.1f tok/s", r.optDouble("tokens_per_sec", 0.0)));
            stat.setTextColor(C_GPU);
            stat.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
            stat.setTypeface(Typeface.MONOSPACE);
            row.addView(stat);

            LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            rLp.bottomMargin = dp(5);
            card.addView(row, rLp);
        }

        LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        cLp.topMargin = dp(6);
        cLp.bottomMargin = dp(16);
        chatMessages.addView(card, cLp);
        MotionAnimator.animateCardEntrance(card, 0);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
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
        // A benchmark run must not inherit accumulated project skills: they inject
        // jargon that a small model then hallucinates into unrelated answers.
        if (qaEvalMode) {
            return "Beantworte ausschliesslich die gestellte Frage. Erfinde keine Begriffe und keine Quellen. "
                    + "Maximal zwei kurze, sachliche Saetze.";
        }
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

        // Cohesive Dark OLED top header with ExyNova brand icon
        headerLayout = new LinearLayout(this);
        headerLayout.setOrientation(LinearLayout.HORIZONTAL);
        headerLayout.setGravity(Gravity.CENTER_VERTICAL);
        headerLayout.setPadding(dp(10), dp(8), dp(10), dp(8));

        topMenuBtn = new TextView(this);
        topMenuBtn.setText("☰");
        topMenuBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        topMenuBtn.setGravity(Gravity.CENTER);
        topMenuBtn.setPadding(dp(8), dp(6), dp(8), dp(6));
        topMenuBtn.setOnClickListener(v -> toggleDrawer(true));
        headerLayout.addView(topMenuBtn);

        ImageView headerLogo = new ImageView(this);
        headerLogo.setImageResource(R.drawable.exynova_logo);
        headerLogo.setScaleType(ImageView.ScaleType.CENTER_CROP);
        headerLogo.setBackgroundDrawable(pillBg(C_CARD, C_BORDER, 8));
        headerLogo.setClipToOutline(true);
        headerLogo.setOnClickListener(v -> toggleDrawer(true));
        LinearLayout.LayoutParams hLogoLp = new LinearLayout.LayoutParams(dp(28), dp(28));
        hLogoLp.leftMargin = dp(4);
        hLogoLp.rightMargin = dp(8);
        headerLayout.addView(headerLogo, hLogoLp);

        LinearLayout centerWrap = new LinearLayout(this);
        centerWrap.setGravity(Gravity.CENTER);
        topModelTitle = new TextView(this);
        topModelTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        topModelTitle.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        topModelTitle.setSingleLine(true);
        topModelTitle.setEllipsize(TextUtils.TruncateAt.END);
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

        headerDivider = new View(this);
        headerDivider.setBackgroundColor(C_BORDER);
        mainColumn.addView(headerDivider, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(1))));

        // The oscilloscope strip used to sit above every screen. It duplicated
        // the Lab page and consumed ~70dp on a phone, so it is kept constructed
        // (other code updates it) but no longer occupies the layout.
        hardwareInstrumentBar = new HardwareInstrumentBar(this);
        hardwareInstrumentBar.setOnModePillClickListener(v -> selectTab(3));

        tabHost = new FrameLayout(this);
        mainColumn.addView(tabHost, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        buildChatTab();
        buildStudioTab();
        buildGamesTab();
        buildSystemTab();

        tabViews[0] = chatPage;
        tabViews[1] = studioScroll;
        tabViews[2] = gamesScroll;
        tabViews[3] = sysScroll;

        tabHost.addView(chatPage);
        tabHost.addView(studioScroll);
        tabHost.addView(gamesScroll);
        tabHost.addView(sysScroll);

        // Sleek Bottom Navigation Bar anchored at bottom of mainColumn
        bottomNavDivider = new View(this);
        bottomNavDivider.setBackgroundColor(C_BORDER);
        mainColumn.addView(bottomNavDivider, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(1))));

        bottomNavBar = new LinearLayout(this);
        bottomNavBar.setOrientation(LinearLayout.HORIZONTAL);
        bottomNavBar.setGravity(Gravity.CENTER_VERTICAL);
        bottomNavBar.setPadding(dp(8), dp(6), dp(8), dp(8));
        // Three destinations. Arena stays reachable from the drawer, the Lab
        // page owns hardware, QA and the on-device ONNX bench.
        String[] bottomLabels = new String[]{"Chat", "Studio", "Labor"};
        int[] bottomTabs = new int[]{0, 1, 3};
        for (int i = 0; i < 3; i++) {
            final int idx = bottomTabs[i];
            TextView navBtn = new TextView(this);
            navBtn.setText(bottomLabels[i]);
            navBtn.setGravity(Gravity.CENTER);
            navBtn.setSingleLine(true);
            navBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
            navBtn.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
            navBtn.setPadding(dp(4), dp(9), dp(4), dp(9));
            MotionAnimator.attachTactilePress(navBtn);
            navBtn.setOnClickListener(v -> selectTab(idx));
            LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            if (i < 2) bLp.rightMargin = dp(6);
            bottomNavBar.addView(navBtn, bLp);
            bottomNavBtns[idx] = navBtn;
        }
        mainColumn.addView(bottomNavBar, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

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
        logoImg.setScaleType(ImageView.ScaleType.CENTER_CROP);
        logoImg.setBackgroundDrawable(pillBg(C_CARD, C_BORDER, 8));
        logoImg.setClipToOutline(true);
        LinearLayout.LayoutParams logoLp = new LinearLayout.LayoutParams(dp(28), dp(28));
        logoLp.rightMargin = dp(10);
        brandRow.addView(logoImg, logoLp);
        TextView brand = new TextView(this);
        brand.setText("ExyNova Studio");
        brand.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        brand.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        brand.setTextColor(C_TEXT_MAIN);
        brandRow.addView(brand);
        drawerPanel.addView(brandRow);

        TextView newBtn = new TextView(this);
        newBtn.setText("＋  Neuer Chat");
        newBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        newBtn.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        newBtn.setTextColor(C_BG);
        newBtn.setGravity(Gravity.CENTER_VERTICAL);
        newBtn.setPadding(dp(14), dp(10), dp(14), dp(10));
        newBtn.setBackgroundDrawable(pillBg(C_CORAL, 0, 12));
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

        // Precision Hardware Instrument Welcome Hero Card + 1-tap Slash-Command chips
        emptyStateView = new LinearLayout(this);
        emptyStateView.setOrientation(LinearLayout.VERTICAL);
        emptyStateView.setGravity(Gravity.CENTER);
        emptyStateView.setPadding(dp(14), dp(14), dp(14), dp(12));

        welcomeCard = new LinearLayout(this);
        welcomeCard.setOrientation(LinearLayout.VERTICAL);
        welcomeCard.setPadding(dp(16), dp(16), dp(16), dp(14));
        welcomeCard.setBackground(machinedCardBg(C_CARD, C_BORDER, 16));

        LinearLayout welcomeHdr = new LinearLayout(this);
        welcomeHdr.setOrientation(LinearLayout.HORIZONTAL);
        welcomeHdr.setGravity(Gravity.CENTER_VERTICAL);

        View turboEmblem = createInstrumentAssetView("exynova_turbo_emblem", 44, false);
        LinearLayout.LayoutParams wlLp = new LinearLayout.LayoutParams(dp(44), dp(44));
        wlLp.rightMargin = dp(12);
        welcomeHdr.addView(turboEmblem, wlLp);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        emptyTitleView = new TextView(this);
        emptyTitleView.setText("EXYNOVA INSTRUMENT");
        emptyTitleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        emptyTitleView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        emptyTitleView.setTextColor(C_TEXT_MAIN);
        titleCol.addView(emptyTitleView);

        emptySubView = new TextView(this);
        emptySubView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        emptySubView.setTypeface(Typeface.MONOSPACE);
        emptySubView.setTextColor(C_TEXT_MUTED);
        emptySubView.setPadding(0, dp(2), 0, 0);
        titleCol.addView(emptySubView);
        welcomeHdr.addView(titleCol, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        View dialView = createInstrumentAssetView("exynova_instrument_dial", 34, true);
        welcomeHdr.addView(dialView, new LinearLayout.LayoutParams(dp(34), dp(34)));
        welcomeCard.addView(welcomeHdr);

        // Hardware channel badge strip inside empty-state hero card
        LinearLayout heroChannelRow = new LinearLayout(this);
        heroChannelRow.setOrientation(LinearLayout.HORIZONTAL);
        heroChannelRow.setPadding(0, dp(10), 0, dp(2));
        TextView bCpu = makeMonoBadge("CPU · ARM64", C_CPU);
        TextView bGpu = makeMonoBadge("GPU · XCLIPSE 540", C_GPU);
        TextView bNpu = makeMonoBadge("NPU · ENN 2.3", C_NPU);
        LinearLayout.LayoutParams bcLp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        bcLp.rightMargin = dp(6);
        heroChannelRow.addView(bCpu, bcLp);
        LinearLayout.LayoutParams bgLp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        bgLp.rightMargin = dp(6);
        heroChannelRow.addView(bGpu, bgLp);
        heroChannelRow.addView(bNpu);
        welcomeCard.addView(heroChannelRow);

        TextView cmdHdr = new TextView(this);
        cmdHdr.setText("INSTRUMENT-BEFEHLE");
        cmdHdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f);
        cmdHdr.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        cmdHdr.setTextColor(C_TEXT_MUTED);
        cmdHdr.setPadding(0, dp(12), 0, dp(6));
        welcomeCard.addView(cmdHdr);

        LinearLayout slashRow = new LinearLayout(this);
        slashRow.setOrientation(LinearLayout.HORIZONTAL);
        String[] slashCmds = new String[]{"/help", "/bench", "/npu", "/hybrid"};
        for (int i = 0; i < slashCmds.length; i++) {
            final String cmdText = slashCmds[i];
            TextView chip = new TextView(this);
            chip.setText(cmdText);
            chip.setSingleLine(true);
            chip.setGravity(Gravity.CENTER);
            chip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
            chip.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
            chip.setTextColor(i == 3 ? C_TURBO : C_GPU);
            chip.setPadding(dp(6), dp(8), dp(6), dp(8));
            chip.setBackground(machinedCardBg(C_CARD_ELEV, i == 3 ? C_TURBO : C_BORDER, 9));
            MotionAnimator.attachTactilePress(chip);
            chip.setOnClickListener(v -> sendChatMessage(cmdText, 0));
            LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            if (i < slashCmds.length - 1) cLp.rightMargin = dp(6);
            slashRow.addView(chip, cLp);
        }
        welcomeCard.addView(slashRow);

        String[][] prompts = new String[][]{
            {"GPU vs. NPU", "Was ist der Unterschied zwischen GPU und NPU im Handy?"},
            {"Bild per NPU", "VISION::Beschreibe was die NPU auf dem Bild erkannt hat."},
            {"Python-Helfer", "Schreibe ein kurzes Python-Skript, das Zahlen sortiert."},
            {"Offline-KI", "Nenne 3 Vorteile von lokaler KI direkt auf dem Smartphone."}
        };
        LinearLayout promptSpacer = new LinearLayout(this);
        promptSpacer.setOrientation(LinearLayout.VERTICAL);
        promptSpacer.setPadding(0, dp(12), 0, 0);
        for (int r = 0; r < 2; r++) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            for (int c = 0; c < 2; c++) {
                final String title = prompts[r * 2 + c][0];
                final String body = prompts[r * 2 + c][1];
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setPadding(dp(11), dp(9), dp(11), dp(9));
                card.setBackground(machinedCardBg(C_CARD_ELEV, C_BORDER, 11));
                MotionAnimator.attachTactilePress(card);
                TextView t1 = new TextView(this);
                t1.setText(title);
                t1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
                t1.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
                t1.setTextColor(C_TEXT_MAIN);
                card.addView(t1);
                TextView t2 = new TextView(this);
                String preview = body.replace("VISION::", "NPU+GPU: ");
                t2.setText(preview.length() > 34 ? preview.substring(0, 33) + "…" : preview);
                t2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
                t2.setTypeface(Typeface.SANS_SERIF);
                t2.setTextColor(C_TEXT_MUTED);
                t2.setPadding(0, dp(2), 0, 0);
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
            if (r == 0) rlp.bottomMargin = dp(8);
            promptSpacer.addView(row, rlp);
        }
        welcomeCard.addView(promptSpacer);
        MotionAnimator.animateCardEntrance(welcomeCard, 0);
        emptyStateView.addView(welcomeCard, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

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
        attachmentChip.setTextColor(C_GREEN);
        attachmentChip.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        attachmentChip.setPadding(dp(10), dp(5), dp(10), dp(5));
        attachmentChip.setBackgroundDrawable(pillBg(C_CARD_ELEV, C_GREEN, 12));
        attachmentChip.setOnClickListener(v -> {
            visionModeActive = false;
            refreshAttachmentBar();
        });
        attachmentBar.addView(attachmentChip);
        chatPage.addView(attachmentBar);

        // Floating Pill Composer
        LinearLayout compOuter = new LinearLayout(this);
        compOuter.setPadding(dp(12), dp(4), dp(12), dp(10));

        LinearLayout compPill = new LinearLayout(this);
        compPill.setOrientation(LinearLayout.HORIZONTAL);
        compPill.setGravity(Gravity.BOTTOM);
        compPill.setPadding(dp(8), dp(6), dp(8), dp(6));

        TextView plusBtn = new TextView(this);
        plusBtn.setText("＋");
        plusBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        plusBtn.setTypeface(Typeface.SANS_SERIF);
        plusBtn.setGravity(Gravity.CENTER);
        plusBtn.setTextColor(C_TEXT_MAIN);
        plusBtn.setOnClickListener(v -> openComposerMenu());
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(dp(34), dp(36));
        compPill.addView(plusBtn, pLp);

        npuAttachPill = new TextView(this);
        npuAttachPill.setText("NPU");
        npuAttachPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        npuAttachPill.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        npuAttachPill.setGravity(Gravity.CENTER);
        npuAttachPill.setPadding(dp(9), dp(5), dp(9), dp(5));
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
        chatInput.setTypeface(Typeface.SANS_SERIF);
        chatInput.setBackgroundColor(Color.TRANSPARENT);
        chatInput.setPadding(dp(6), dp(7), dp(6), dp(7));
        chatInput.setMaxLines(5);
        compPill.addView(chatInput, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        sendStopBtn = new TextView(this);
        sendStopBtn.setText("↑");
        sendStopBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
        sendStopBtn.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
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
            String ev = (lastEvidencePrompt != null) ? " · Evidenz" : "";
            attachmentChip.setText("🖼 NPU Vision aktiv (" + src + ev + " · " + new File(selectedNncPath).getName() + ")   ✕");
            attachmentChip.setBackgroundDrawable(pillBg(C_CARD_ELEV, C_GREEN, 12));
            attachmentChip.setTextColor(C_GREEN);
            npuAttachPill.setText("NPU ON");
            npuAttachPill.setBackgroundDrawable(pillBg(C_GREEN, Color.parseColor("#86EFAC"), 10));
            npuAttachPill.setTextColor(C_BG);
        } else {
            attachmentBar.setVisibility(View.GONE);
            npuAttachPill.setText("NPU");
            npuAttachPill.setBackgroundDrawable(pillBg(t.bgTop, t.border, 10));
            npuAttachPill.setTextColor(t.textMuted);
        }
        if (topModelTitle != null) refreshHeaderModelTitle();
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

    private static String stripSpecialTokens(String s) {
        if (s == null || s.isEmpty()) return "";
        return s.replace("<|im_start|>assistant\n", "")
                .replace("<|im_start|>assistant", "")
                .replace("<|im_start|>", "")
                .replace("<|im_end|>", "")
                .replace("<|endoftext|>", "")
                .replace("<s>", "")
                .replace("</s>", "");
    }

    private void addUserBubble(String text) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setGravity(Gravity.END);
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(th().textMain);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        tv.setTypeface(Typeface.SANS_SERIF);
        tv.setLineSpacing(0f, 1.24f);
        tv.setPadding(dp(14), dp(10), dp(14), dp(10));
        tv.setBackground(machinedCardBg(th().userBubble, th().border, 16));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.leftMargin = dp(48);
        lp.bottomMargin = dp(14);
        wrap.addView(tv, lp);
        chatMessages.addView(wrap);
        MotionAnimator.animateBubblePopIn(wrap, true);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
    }

    private static final class AssistantViews {
        OrbitalPulseLoaderView orbitalLoader;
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

        LinearLayout hdrRow = new LinearLayout(this);
        hdrRow.setOrientation(LinearLayout.HORIZONTAL);
        hdrRow.setGravity(Gravity.CENTER_VERTICAL);
        hdrRow.setPadding(0, dp(2), 0, dp(4));

        TextView hdr = new TextView(this);
        hdr.setText(headerLabel);
        hdr.setTextColor(t.textMain);
        hdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        hdr.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        hdrRow.addView(hdr, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        av.orbitalLoader = new OrbitalPulseLoaderView(this);
        av.orbitalLoader.setVisibility(View.GONE);
        av.orbitalLoader.setActive(false);
        hdrRow.addView(av.orbitalLoader, new LinearLayout.LayoutParams(dp(22), dp(22)));
        col.addView(hdrRow);

        av.thoughtBox = new TextView(this);
        av.thoughtBox.setVisibility(View.GONE);
        av.thoughtBox.setTextColor(t.textMuted);
        av.thoughtBox.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        av.thoughtBox.setTypeface(Typeface.SANS_SERIF);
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
        av.primaryBody.setLineSpacing(0f, 1.26f);
        av.primaryBody.setTypeface(Typeface.SANS_SERIF);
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
        MotionAnimator.animateBubblePopIn(row, false);
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
        return av;
    }

    private void renderAssistantText(AssistantViews av, String raw) {
        String cleaned = stripSpecialTokens(raw);
        av.latestRaw = cleaned;
        PersonaTheme t = th();
        String body = cleaned;
        int ts = cleaned.indexOf("<think>");
        int te = cleaned.indexOf("</think>");
        if (ts >= 0 && te > ts) {
            String thought = cleaned.substring(ts + 7, te).trim();
            body = (cleaned.substring(0, ts) + cleaned.substring(te + 8)).trim();
            av.thoughtBox.setText("💭 Gedankengang:\n" + thought);
            av.thoughtBox.setVisibility(View.VISIBLE);
        } else if (ts >= 0 && te < 0) {
            av.thoughtBox.setText("💭 Denkt nach...\n" + cleaned.substring(ts + 7).trim());
            av.thoughtBox.setVisibility(View.VISIBLE);
            body = "";
        } else {
            av.thoughtBox.setVisibility(View.GONE);
        }

        // Render code fences cleanly when complete blocks appear
        av.contentStack.removeAllViews();
        if (!body.contains("```")) {
            av.primaryBody.setTypeface(Typeface.SANS_SERIF);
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
                tv.setLineSpacing(0f, 1.26f);
                tv.setTypeface(Typeface.SANS_SERIF);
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
        sendChatMessage(userText, maxTokens, 0.1f, null);
    }

    private void sendChatMessage(String userText, final int maxTokens, final float temperature,
                                 final ChatReplyCallback onComplete) {
        if (isGenerating.get()) {
            if (onComplete != null) onComplete.onFinished(false, "", 0.0, 0, 0.0);
            return;
        }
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
                if (onComplete != null) onComplete.onFinished(true, txt, 0.0, 0, 0.0);
                return;
            }
            if ("clear".equals(cmd.command)) {
                startFreshChatSession();
                if (onComplete != null) onComplete.onFinished(true, "", 0.0, 0, 0.0);
                return;
            }
            if ("npu".equals(cmd.command)) {
                selectTab(1);
                mainColumn.post(this::runNpuStudio);
                if (onComplete != null) onComplete.onFinished(true, "", 0.0, 0, 0.0);
                return;
            }
            if ("bench".equals(cmd.command)) {
                selectTab(2);
                if (onComplete != null) onComplete.onFinished(true, "", 0.0, 0, 0.0);
                return;
            }
            if ("system".equals(cmd.command)) {
                selectTab(3);
                if (onComplete != null) onComplete.onFinished(true, "", 0.0, 0, 0.0);
                return;
            }
            if ("hybrid".equals(cmd.command)) {
                selectTab(3);
                mainColumn.post(this::runHybridV4Bench);
                if (onComplete != null) onComplete.onFinished(true, "", 0.0, 0, 0.0);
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
        if (av.orbitalLoader != null) {
            av.orbitalLoader.setVisibility(View.VISIBLE);
            av.orbitalLoader.setActive(true);
        }
        av.metaLine.setTypeface(Typeface.MONOSPACE);
        renderAssistantText(av, "▌");
        updateGeneratingUi(true);
        if (hardwareInstrumentBar != null) {
            hardwareInstrumentBar.setLiveActivity(false, true, false,
                    temperature <= 0.05f ? "GPU GREEDY" : "GPU Q4_0", C_GPU);
        }

        final String modelCopy = selectedModelPath;
        final String modelName = modelCopy.isEmpty() ? "" : new File(modelCopy).getName();
        // Tool grounding: a deterministic calculator expert answers simple arithmetic
        // before the LLM speaks, so a quantized model cannot silently get it wrong.
        final String calcHint = LocalCalcExpert.hintFor(userText);
        final String extraPrompt = (calcHint == null ? "" : calcHint + "\n") + activeSkillsPromptExtra();
        final String prompt = ChatSessionStore.buildChatMlPrompt(
                activeSession, modelName, extraPrompt, 1600);
        final StringBuilder streamBuf = new StringBuilder();
        final long t0 = System.nanoTime();

        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeStreamLlmModelJson(
                        modelCopy, prompt, maxTokens, temperature, 1,
                        (piece, count) -> {
                            if (piece != null && !piece.isEmpty()) {
                                streamBuf.append(piece);
                                final String snap = streamBuf.toString();
                                runOnUiThread(() -> {
                                    renderAssistantText(av, snap + " ▌");
                                    av.metaLine.setText(count + " Tok…");
                                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                                });
                            }
                        });
                final double wallMs = (System.nanoTime() - t0) / 1e6;
                JSONObject j = new JSONObject(raw);
                String gen = stripSpecialTokens(j.optString("text", streamBuf.toString())).trim();
                final boolean ok = j.optBoolean("ok", false);
                final boolean stopped = j.optBoolean("stopped_early", false);
                final String finalMsg = ok ? (gen.isEmpty() ? "(Keine Ausgabe)" : gen) : ("Fehler: " + j.optString("error"));
                final double tps = j.optDouble("tokens_per_sec", 0.0);
                final int toks = j.optInt("tokens_generated", 0);
                final int kv = j.optInt("cached_prefix_tokens", 0);
                final String qName = j.optString("quant", "Q4_0");
                final double gpuStepMs = j.optDouble("ms_per_token", (toks > 0 ? wallMs / toks : wallMs));
                final double cpuAssistMs = j.optDouble("cpu_ms", 0.0);
                final String meta = String.format(Locale.US,
                        "%.2f tok/s · %d Tok%s · GPU %s%s",
                        tps, toks, kv > 0 ? (" · KV+" + kv) : "", qName, stopped ? " [Gestoppt]" : "");

                if (ok) sessionStore.recordTurn(activeSession, "assistant", finalMsg, meta, false);
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    if (av.orbitalLoader != null) {
                        av.orbitalLoader.setActive(false);
                        av.orbitalLoader.setVisibility(View.GONE);
                    }
                    if (hardwareInstrumentBar != null) {
                        hardwareInstrumentBar.updateTelemetry(cpuAssistMs, gpuStepMs, 0.0, "GPU " + qName, C_GPU);
                    }
                    renderAssistantText(av, finalMsg);
                    av.metaLine.setText(meta);
                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                    Log.i(TAG, "CHAT_DONE");
                    if (onComplete != null) onComplete.onFinished(ok, finalMsg, tps, toks, wallMs);
                });
            } catch (Throwable e) {
                final double wallMs = (System.nanoTime() - t0) / 1e6;
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    if (av.orbitalLoader != null) {
                        av.orbitalLoader.setActive(false);
                        av.orbitalLoader.setVisibility(View.GONE);
                    }
                    renderAssistantText(av, "Fehler: " + e.getMessage());
                    Log.i(TAG, "CHAT_DONE");
                    if (onComplete != null) onComplete.onFinished(false, "", 0.0, 0, wallMs);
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
        if (av.orbitalLoader != null) {
            av.orbitalLoader.setVisibility(View.VISIBLE);
            av.orbitalLoader.setActive(true);
        }
        av.metaLine.setTypeface(Typeface.MONOSPACE);
        renderAssistantText(av, "▌");
        updateGeneratingUi(true);
        if (hardwareInstrumentBar != null) {
            hardwareInstrumentBar.setLiveActivity(false, true, true, "GPU+NPU", C_NPU);
        }

        final String modelCopy = selectedModelPath;
        final String nncCopy = selectedNncPath;
        final int sceneCopy = studioSceneId;
        final int[] customCopy = customStudioPixels;
        // Ground the LLM in values measured from the actual pixels. Without an OCR/detector
        // model these are the only honest visual facts available on-device.
        final String sysExtra = activeSkillsPromptExtra()
                + (lastEvidencePrompt != null ? "\n\n" + lastEvidencePrompt : "");
        final StringBuilder streamBuf = new StringBuilder();
        final long t0 = System.nanoTime();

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
                                    av.metaLine.setText("NPU OK -> " + count + " Tok…");
                                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                                });
                            }
                        });
                final double wallMs = (System.nanoTime() - t0) / 1e6;
                JSONObject j = new JSONObject(raw);
                String gen = stripSpecialTokens(j.optString("text", streamBuf.toString())).trim();
                final boolean ok = j.optBoolean("ok", false);
                final String finalMsg = ok ? gen : ("Fehler: " + j.optString("error"));
                final double npuMs = j.optDouble("npu_ms", 0.0);
                final double sp = j.optDouble("speedup_x", 1.0);
                final double tps = j.optDouble("tokens_per_sec", 0.0);
                final double gpuMs = tps > 0.0 ? (1000.0 / tps) : Math.max(0.0, wallMs - npuMs);
                final String meta = String.format(Locale.US,
                        "NPU %.1f ms (%.1fx vs CPU) -> Vulkan LLM %.2f tok/s", npuMs, sp, tps);

                if (ok) sessionStore.recordTurn(activeSession, "assistant", finalMsg, meta, true);
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    if (av.orbitalLoader != null) {
                        av.orbitalLoader.setActive(false);
                        av.orbitalLoader.setVisibility(View.GONE);
                    }
                    if (hardwareInstrumentBar != null) {
                        hardwareInstrumentBar.updateTelemetry(0.0, gpuMs, npuMs, "GPU+NPU", C_NPU);
                    }
                    renderAssistantText(av, finalMsg);
                    av.metaLine.setText(meta);
                    chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
                    Log.i(TAG, "CHAT_DONE");
                });
            } catch (Throwable e) {
                runOnUiThread(() -> {
                    updateGeneratingUi(false);
                    if (av.orbitalLoader != null) {
                        av.orbitalLoader.setActive(false);
                        av.orbitalLoader.setVisibility(View.GONE);
                    }
                    renderAssistantText(av, "Fehler: " + e.getMessage());
                    Log.i(TAG, "CHAT_DONE");
                });
            }
        });
    }

    private Bitmap renderScenePreviewBitmap(int sceneId, int[] custom256) {
        final int w = 256, h = 256;
        int[] px = new int[w * h];
        if (custom256 != null && custom256.length >= w * h) {
            System.arraycopy(custom256, 0, px, 0, w * h);
        } else {
            for (int y = 0; y < h; y++) {
                float ny = y / (float) h;
                for (int x = 0; x < w; x++) {
                    float nx = x / (float) w;
                    float r = 0.08f + 0.14f * ny;
                    float g = 0.12f + 0.25f * (1.0f - ny);
                    float b = 0.28f + 0.30f * nx;
                    if (sceneId == 0) {
                        if (((int) (nx * 16.0f + ny * 16.0f)) % 2 == 0) b += 0.05f;
                        float dxHead = nx - 0.50f;
                        float dyHead = ny - 0.34f;
                        boolean inHead = (dxHead * dxHead + dyHead * dyHead) < 0.017f;
                        boolean inBody = (Math.abs(nx - 0.50f) < (0.16f + 0.14f * Math.max(0.0f, ny - 0.48f)))
                                && ny >= 0.47f && ny <= 0.92f;
                        if (inHead || inBody) {
                            r = 0.92f - 0.2f * ny;
                            g = 0.72f - 0.2f * Math.abs(dxHead);
                            b = 0.56f;
                        }
                    } else {
                        int cx = (int) (nx * 24.0f);
                        int cy = (int) (ny * 24.0f);
                        float stripe = ((cx + cy) & 1) != 0 ? 0.12f : 0.0f;
                        r += stripe; g += stripe; b += stripe;
                        float manh = Math.abs(nx - 0.50f) + Math.abs(ny - 0.48f);
                        if (manh < 0.26f) {
                            r = 0.10f + 0.85f * (1.0f - manh * 3.0f);
                            g = 0.85f;
                            b = 0.95f;
                        }
                    }
                    int ir = Math.max(0, Math.min(255, Math.round(Math.max(0.0f, Math.min(1.0f, r)) * 255.0f)));
                    int ig = Math.max(0, Math.min(255, Math.round(Math.max(0.0f, Math.min(1.0f, g)) * 255.0f)));
                    int ib = Math.max(0, Math.min(255, Math.round(Math.max(0.0f, Math.min(1.0f, b)) * 255.0f)));
                    px[y * w + x] = 0xFF000000 | (ir << 16) | (ig << 8) | ib;
                }
            }
        }
        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        bmp.setPixels(px, 0, w, 0, 0, w, h);
        return bmp;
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
        studioModelChip.setTextColor(C_TEXT_MAIN);
        studioModelChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        studioModelChip.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        studioModelChip.setPadding(dp(12), dp(10), dp(12), dp(10));
        studioModelChip.setBackground(machinedCardBg(C_CARD, C_BORDER, 12));
        MotionAnimator.attachTactilePress(studioModelChip);
        studioModelChip.setOnClickListener(v -> openNncPickerDialog());
        studioContainer.addView(studioModelChip);

        // Crisp hardware metric pill bar
        LinearLayout metricPills = new LinearLayout(this);
        metricPills.setOrientation(LinearLayout.HORIZONTAL);
        metricPills.setPadding(0, dp(8), 0, dp(2));
        TextView pillEnn = makeMonoBadge("ENN 2.3.30 · /dev/vertex10", C_NPU);
        LinearLayout.LayoutParams peLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        peLp.rightMargin = dp(6);
        metricPills.addView(pillEnn, peLp);

        TextView pillArch = makeMonoBadge("S5E8855 · INT8 / INT16", C_GPU);
        metricPills.addView(pillArch);
        studioContainer.addView(metricPills);

        LinearLayout srow = new LinearLayout(this);
        srow.setOrientation(LinearLayout.HORIZONTAL);
        srow.setPadding(0, dp(8), 0, dp(8));
        Button sc0 = makeBtn("Figur", C_CARD);
        Button sc1 = makeBtn("Kristall", C_CARD);
        Button scPick = makeBtn("Eigenes Foto", C_CARD);
        sc0.setOnClickListener(v -> {
            studioSceneId = 0;
            customStudioPixels = null;
            studioBeforeView.setImageBitmap(renderScenePreviewBitmap(0, null));
            runNpuStudio();
        });
        sc1.setOnClickListener(v -> {
            studioSceneId = 1;
            customStudioPixels = null;
            studioBeforeView.setImageBitmap(renderScenePreviewBitmap(1, null));
            runNpuStudio();
        });
        scPick.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_GET_CONTENT);
            i.setType("image/*");
            startActivityForResult(Intent.createChooser(i, "Bild wählen"), REQ_PICK_IMAGE);
        });
        LinearLayout.LayoutParams s0Lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        s0Lp.rightMargin = dp(6);
        LinearLayout.LayoutParams s1Lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        s1Lp.rightMargin = dp(6);
        srow.addView(sc0, s0Lp);
        srow.addView(sc1, s1Lp);
        srow.addView(scPick, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(srow);

        Button runBtn = makePrimaryBtn("Auf Samsung NPU (/dev/vertex10) ausführen", C_NPU);
        runBtn.setOnClickListener(v -> runNpuStudio());
        studioContainer.addView(runBtn);

        LinearLayout studioStatusRow = new LinearLayout(this);
        studioStatusRow.setOrientation(LinearLayout.HORIZONTAL);
        studioStatusRow.setGravity(Gravity.CENTER_VERTICAL);
        studioStatusRow.setPadding(dp(2), dp(10), dp(2), dp(8));

        studioLoader = new OrbitalPulseLoaderView(this);
        studioLoader.setVisibility(View.GONE);
        studioLoader.setActive(false);
        LinearLayout.LayoutParams slLp = new LinearLayout.LayoutParams(dp(22), dp(22));
        slLp.rightMargin = dp(8);
        studioStatusRow.addView(studioLoader, slLp);

        studioSpeedPill = new TextView(this);
        studioSpeedPill.setText("Bereit: Misst echte Samsung NPU vs ARM64 Conv2D-Referenz.");
        studioSpeedPill.setTextColor(C_GPU);
        studioSpeedPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        studioSpeedPill.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        studioStatusRow.addView(studioSpeedPill, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(studioStatusRow);

        LinearLayout imgs = new LinearLayout(this);
        imgs.setOrientation(LinearLayout.HORIZONTAL);

        FrameLayout beforeCard = new FrameLayout(this);
        beforeCard.setBackgroundDrawable(pillBg(C_CARD, C_BORDER, 12));
        beforeCard.setClipToOutline(true);
        studioBeforeView = new ImageView(this);
        studioBeforeView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        studioBeforeView.setImageBitmap(renderScenePreviewBitmap(0, null));
        beforeCard.addView(studioBeforeView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        FrameLayout afterCard = new FrameLayout(this);
        afterCard.setBackgroundDrawable(pillBg(C_CARD, C_BORDER, 12));
        afterCard.setClipToOutline(true);
        studioAfterView = new ImageView(this);
        studioAfterView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        afterCard.addView(studioAfterView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        studioAfterPlaceholder = new TextView(this);
        studioAfterPlaceholder.setText("NPU-Ausgabe\nnoch nicht gestartet");
        studioAfterPlaceholder.setGravity(Gravity.CENTER);
        studioAfterPlaceholder.setTextColor(C_TEXT_MUTED);
        studioAfterPlaceholder.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        studioAfterPlaceholder.setTypeface(Typeface.SANS_SERIF);
        studioAfterPlaceholder.setPadding(dp(10), dp(10), dp(10), dp(10));
        afterCard.addView(studioAfterPlaceholder, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        LinearLayout.LayoutParams ilp1 = new LinearLayout.LayoutParams(0, dp(165), 1f);
        ilp1.rightMargin = dp(8);
        LinearLayout.LayoutParams ilp2 = new LinearLayout.LayoutParams(0, dp(165), 1f);
        imgs.addView(beforeCard, ilp1);
        imgs.addView(afterCard, ilp2);
        studioContainer.addView(imgs);

        LinearLayout caps = new LinearLayout(this);
        caps.setOrientation(LinearLayout.HORIZONTAL);
        caps.setPadding(0, dp(6), 0, dp(2));
        TextView c1 = new TextView(this);
        c1.setText("Eingabebild (Figur 256×256)");
        c1.setGravity(Gravity.CENTER);
        c1.setTextColor(C_TEXT_MUTED);
        c1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        c1.setTypeface(Typeface.SANS_SERIF);
        studioAfterCaption = new TextView(this);
        studioAfterCaption.setText("Wartet auf NPU-Ausführung…");
        studioAfterCaption.setGravity(Gravity.CENTER);
        studioAfterCaption.setTextColor(C_TEXT_MUTED);
        studioAfterCaption.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        studioAfterCaption.setTypeface(Typeface.SANS_SERIF);
        caps.addView(c1, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        caps.addView(studioAfterCaption, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(caps);

        LinearLayout actRow = new LinearLayout(this);
        actRow.setOrientation(LinearLayout.HORIZONTAL);
        actRow.setPadding(0, dp(10), 0, dp(2));
        Button savePngBtn = makeBtn("💾 PNG speichern", C_CARD);
        Button askChatBtn = makeBtn("💬 Im Chat fragen", C_CARD);
        savePngBtn.setOnClickListener(v -> saveLastStudioPng());
        askChatBtn.setOnClickListener(v -> {
            visionModeActive = true;
            refreshAttachmentBar();
            selectTab(0);
            chatInput.requestFocus();
        });
        LinearLayout.LayoutParams aLp1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        aLp1.rightMargin = dp(6);
        actRow.addView(savePngBtn, aLp1);
        actRow.addView(askChatBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(actRow);

        studioResultBox = makeBox("Tippe oben auf ein Modell oder «Auf Samsung NPU ausführen».");
        studioContainer.addView(studioResultBox);

        // --- Tap-to-inspect: real measured pixel evidence for the selected photo ---
        TextView evidenceHint = new TextView(this);
        evidenceHint.setText("🎯 Tippe ins Bild, um die Objektregion zu messen");
        evidenceHint.setTextColor(C_TEXT_MAIN);
        evidenceHint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        evidenceHint.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        evidenceHint.setPadding(dp(2), dp(14), dp(2), dp(2));
        studioContainer.addView(evidenceHint);

        TextView evidenceSub = new TextView(this);
        evidenceSub.setText("Gemessene Fakten (Helligkeit, Palette, Kanten, Region) gehen als Evidenz an das LLM. "
                + "OCR/Detektor/Caption sind ohne eigenes ONNX-Modell ehrlich als «nicht verfügbar» markiert.");
        evidenceSub.setTextColor(C_TEXT_MUTED);
        evidenceSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        evidenceSub.setTypeface(Typeface.SANS_SERIF);
        evidenceSub.setPadding(dp(2), dp(2), dp(2), dp(6));
        studioContainer.addView(evidenceSub);

        studioEvidenceBox = makeBox("Noch keine Region gemessen. Foto laden und ins Bild tippen.");
        studioContainer.addView(studioEvidenceBox);

        if (studioBeforeView != null) {
            studioBeforeView.setOnTouchListener((v, ev) -> {
                if (ev.getAction() != MotionEvent.ACTION_UP) return true;
                int[] px = studioInputPixels();
                if (px == null) return true;
                float vw = Math.max(1, v.getWidth());
                float vh = Math.max(1, v.getHeight());
                float scale = Math.min(vw / 256f, vh / 256f);
                float left = (vw - 256f * scale) * 0.5f;
                float top = (vh - 256f * scale) * 0.5f;
                int bx = Math.round((ev.getX() - left) / scale);
                int by = Math.round((ev.getY() - top) / scale);
                bx = Math.max(0, Math.min(255, bx));
                by = Math.max(0, Math.min(255, by));
                runStudioEvidence(px, bx, by);
                return true;
            });
        }

        // --- Procedural art generation + animation (honest: CPU, not diffusion) ---
        TextView artTitle = new TextView(this);
        artTitle.setText("ExyNova Art · generativ & animiert");
        artTitle.setTextColor(C_TEXT_MAIN);
        artTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        artTitle.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        artTitle.setPadding(dp(2), dp(18), dp(2), dp(2));
        studioContainer.addView(artTitle);

        TextView artSub = new TextView(this);
        artSub.setText("Prozedural (Seed = Prompt + Stil, Animation variiert nur die Phase) — kein Diffusion-Modell, keine erfundene Qualität.");
        artSub.setTextColor(C_TEXT_MUTED);
        artSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        artSub.setTypeface(Typeface.SANS_SERIF);
        artSub.setPadding(dp(2), dp(2), dp(2), dp(6));
        studioContainer.addView(artSub);

        artPromptInput = new EditText(this);
        artPromptInput.setText("exynova aurora");
        artPromptInput.setSingleLine(true);
        artPromptInput.setTextColor(C_TEXT_MAIN);
        artPromptInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        artPromptInput.setTypeface(Typeface.MONOSPACE);
        artPromptInput.setPadding(dp(10), dp(6), dp(10), dp(6));
        artPromptInput.setBackground(machinedCardBg(C_CARD, C_BORDER, 10));
        studioContainer.addView(artPromptInput);

        LinearLayout artStyles = new LinearLayout(this);
        artStyles.setOrientation(LinearLayout.HORIZONTAL);
        artStyles.setPadding(0, dp(6), 0, dp(6));
        String[] styleNames = new String[]{"Aurora", "Ember", "Ocean", "Mono"};
        for (int si = 0; si < styleNames.length; si++) {
            final int styleIdx = si;
            Button sb = makeBtn(styleNames[si], C_CARD);
            sb.setOnClickListener(v -> {
                artStyle = styleIdx;
                artPhase = 0f;
                renderArtFrame();
                Toast.makeText(this, "Stil: " + styleNames[styleIdx], Toast.LENGTH_SHORT).show();
            });
            LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            if (si < styleNames.length - 1) slp.rightMargin = dp(4);
            artStyles.addView(sb, slp);
        }
        studioContainer.addView(artStyles);

        artView = new ImageView(this);
        artView.setScaleType(ImageView.ScaleType.CENTER_CROP);
        artView.setBackground(pillBg(C_CARD, C_BORDER, 12));
        artView.setClipToOutline(true);
        artBitmap = Bitmap.createBitmap(ART_SIZE, ART_SIZE, Bitmap.Config.ARGB_8888);
        artView.setImageBitmap(artBitmap);
        studioContainer.addView(artView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(240)));

        LinearLayout artRow = new LinearLayout(this);
        artRow.setOrientation(LinearLayout.HORIZONTAL);
        artRow.setPadding(0, dp(8), 0, dp(2));
        Button artPlay = makeBtn("▶ Animieren", C_CARD);
        Button artSave = makeBtn("💾 Frame speichern", C_CARD);
        artPlay.setOnClickListener(v -> {
            if (artAnimator != null && artAnimator.isRunning()) {
                artAnimator.cancel();
                artAnimator = null;
                artPlay.setText("▶ Animieren");
            } else {
                artPlay.setText("⏸ Pause");
                startArtAnimation();
            }
        });
        artSave.setOnClickListener(v -> saveArtFrame());
        LinearLayout.LayoutParams ar1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        ar1.rightMargin = dp(6);
        artRow.addView(artPlay, ar1);
        artRow.addView(artSave, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        studioContainer.addView(artRow);

        renderArtFrame();
    }

    /** 256x256 ARGB of whatever the Studio is currently showing (photo or synthetic scene). */
    private int[] studioInputPixels() {
        if (customStudioPixels != null && customStudioPixels.length == 256 * 256) {
            return customStudioPixels;
        }
        Bitmap b = renderScenePreviewBitmap(studioSceneId, null);
        if (b == null) return null;
        int[] px = new int[256 * 256];
        b.getPixels(px, 0, 256, 0, 0, 256, 256);
        return px;
    }

    private void runStudioEvidence(final int[] px, final int tapX, final int tapY) {
        studioEvidenceBox.setText("Messe Region (" + tapX + ", " + tapY + ") …");
        worker.execute(() -> {
            String raw;
            try {
                raw = ExyNovaNative.nativeAnalyzeImageArgbJson(px, 256, 256, tapX, tapY);
            } catch (Throwable e) {
                raw = "{\"ok\":false,\"error\":\"" + e.getMessage() + "\"}";
            }
            final String rawFinal = raw;
            runOnUiThread(() -> renderEvidence(rawFinal, tapX, tapY));
        });
    }

    private void renderEvidence(String raw, int tapX, int tapY) {
        try {
            JSONObject j = new JSONObject(raw);
            if (!j.optBoolean("ok", false)) {
                studioEvidenceBox.setText("Messung fehlgeschlagen: " + j.optString("error"));
                return;
            }
            JSONObject m = j.optJSONObject("measured");
            JSONObject tap = j.optJSONObject("tap");
            JSONArray pal = j.optJSONArray("palette");
            String mainColor = (pal != null && pal.length() > 0) ? pal.optJSONObject(0).optString("hex", "?") : "?";
            StringBuilder sb = new StringBuilder();
            sb.append("📐 Bild ").append(j.optInt("width")).append("×").append(j.optInt("height"));
            if (m != null) {
                sb.append(" · Helligkeit ").append(String.format(Locale.US, "%.2f", m.optDouble("brightness")))
                  .append(" (").append(m.optString("tone")).append(")")
                  .append(" · Kontrast ").append(String.format(Locale.US, "%.2f", m.optDouble("contrast")))
                  .append(" · Detail ").append(m.optString("detail"));
                sb.append("\nPalette: ");
                if (pal != null) {
                    for (int i = 0; i < Math.min(4, pal.length()); i++) {
                        JSONObject p = pal.optJSONObject(i);
                        sb.append(p.optString("hex")).append(" ")
                          .append(Math.round(p.optDouble("share") * 100)).append("%  ");
                    }
                }
            }
            if (tap != null) {
                sb.append("\n🎯 Region (").append(tapX).append(", ").append(tapY).append("): Helligkeit ")
                  .append(String.format(Locale.US, "%.2f", tap.optDouble("brightness")))
                  .append(" · Kanten ").append(String.format(Locale.US, "%.0f%%", tap.optDouble("edges") * 100))
                  .append(" · Farbe ").append(tap.optString("dominant_color"))
                  .append(" (").append(Math.round(tap.optDouble("dominant_share") * 100)).append("%)")
                  .append(" · Detail ").append(tap.optString("detail"));
            }
            sb.append("\nSemantik: OCR/Detektor/Caption nicht verfügbar (kein Modell) — Werte sind gemessen.");
            studioEvidenceBox.setText(sb.toString());
            String prompt = j.optString("evidence_prompt", "");
            lastEvidencePrompt = prompt.isEmpty() ? null : prompt;
            visionModeActive = true;
            refreshAttachmentBar();
        } catch (Throwable e) {
            studioEvidenceBox.setText("Evidenz-Parse-Fehler: " + e.getMessage() + "\n" + raw);
        }
    }

    private void startArtAnimation() {
        if (artBitmap == null) return;
        if (artAnimator != null && artAnimator.isRunning()) return;
        artAnimator = ValueAnimator.ofFloat(artPhase, artPhase + 1f);
        artAnimator.setDuration(9000L);
        artAnimator.setRepeatCount(ValueAnimator.INFINITE);
        artAnimator.setRepeatMode(ValueAnimator.RESTART);
        artAnimator.setInterpolator(new android.view.animation.LinearInterpolator());
        artAnimator.addUpdateListener(a -> {
            Object v = a.getAnimatedValue();
            if (!(v instanceof Float)) return;
            artPhase = ((Float) v) % 1f;
            long now = System.currentTimeMillis();
            if (now - lastArtRenderMs < 55L) return;
            lastArtRenderMs = now;
            renderArtFrame();
        });
        artAnimator.start();
    }

    private void renderArtFrame() {
        if (artBitmap == null || artView == null) return;
        String p = (artPromptInput != null) ? artPromptInput.getText().toString().trim() : "exynova";
        if (p.isEmpty()) p = "exynova";
        try {
            ExyNovaNative.nativeGenerateArtFrame(artPixels, ART_SIZE, ART_SIZE, p, artStyle, artPhase);
            artBitmap.setPixels(artPixels, 0, ART_SIZE, 0, 0, ART_SIZE, ART_SIZE);
            artView.invalidate();
        } catch (Throwable e) {
            Log.w(TAG, "art frame failed: " + e.getMessage());
        }
    }

    private void saveArtFrame() {
        if (artBitmap == null) return;
        File out = new File(extDir(), "exynova_art_" + artStyle + "_" + System.currentTimeMillis() + ".png");
        try (FileOutputStream fos = new FileOutputStream(out)) {
            artBitmap.compress(Bitmap.CompressFormat.PNG, 100, fos);
            Toast.makeText(this, "Art gespeichert: " + out.getName(), Toast.LENGTH_LONG).show();
        } catch (Throwable e) {
            Toast.makeText(this, "Speicherfehler: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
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

    private void updateFlappyModePills(int activeMode) {
        activeFlappyMode = Math.max(0, Math.min(5, activeMode));
        int[] activeColors = new int[]{
            C_CPU,                          // 0: CPU
            C_GPU,                          // 1: GPU
            C_NPU,                          // 2: NPU
            Color.parseColor("#FB923C"),    // 3: CPU+GPU
            Color.parseColor("#2DD4BF"),    // 4: GPU+NPU
            C_TURBO                         // 5: TURBO (CPU+GPU+NPU)
        };
        for (int i = 0; i < 6; i++) {
            TextView mb = flappyModeBtns[i];
            if (mb == null) continue;
            boolean act = (i == activeFlappyMode);
            mb.setBackground(pillBg(act ? activeColors[i] : C_CARD, act ? activeColors[i] : C_BORDER, 9));
            mb.setTextColor(act ? C_BG : C_TEXT_MUTED);
            mb.setTypeface(Typeface.MONOSPACE, act ? Typeface.BOLD : Typeface.NORMAL);
        }
    }

    private void buildGamesTab() {
        gamesScroll = new ScrollView(this);
        gamesPage = new LinearLayout(this);
        gamesPage.setOrientation(LinearLayout.VERTICAL);
        gamesPage.setPadding(dp(12), dp(8), dp(12), dp(18));
        gamesScroll.addView(gamesPage);

        LinearLayout sw = new LinearLayout(this);
        gameTabFlappyBtn = makeGameTab("Flappy AI (6 Modi)");
        gameTabSwarmBtn = makeGameTab("Neon Swarm (128x KI)");
        MotionAnimator.attachTactilePress(gameTabFlappyBtn);
        MotionAnimator.attachTactilePress(gameTabSwarmBtn);
        gameTabFlappyBtn.setOnClickListener(v -> switchGame(0));
        gameTabSwarmBtn.setOnClickListener(v -> switchGame(1));
        LinearLayout.LayoutParams g1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        g1.rightMargin = dp(6);
        sw.addView(gameTabFlappyBtn, g1);
        sw.addView(gameTabSwarmBtn, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        gamesPage.addView(sw);

        flappyControlsRow = new LinearLayout(this);
        flappyControlsRow.setOrientation(LinearLayout.VERTICAL);
        flappyControlsRow.setPadding(0, dp(8), 0, dp(6));

        String[] modes = new String[]{"CPU", "GPU", "NPU", "CPU+GPU", "GPU+NPU", "TURBO 3-PU"};
        for (int r = 0; r < 2; r++) {
            LinearLayout mRow = new LinearLayout(this);
            mRow.setOrientation(LinearLayout.HORIZONTAL);
            for (int c = 0; c < 3; c++) {
                final int m = r * 3 + c;
                TextView mb = new TextView(this);
                mb.setText(modes[m]);
                mb.setSingleLine(true);
                mb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
                mb.setGravity(Gravity.CENTER);
                mb.setPadding(dp(4), dp(7), dp(4), dp(7));
                MotionAnimator.attachTactilePress(mb);
                mb.setOnClickListener(v -> {
                    flappyView.setHardwareMode(m);
                    updateFlappyModePills(m);
                });
                LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
                if (c < 2) mlp.rightMargin = dp(5);
                mRow.addView(mb, mlp);
                flappyModeBtns[m] = mb;
            }
            LinearLayout.LayoutParams rowLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            rowLp.bottomMargin = dp(5);
            flappyControlsRow.addView(mRow, rowLp);
        }

        LinearLayout autoRow = new LinearLayout(this);
        autoRow.setOrientation(LinearLayout.HORIZONTAL);
        autoRow.setGravity(Gravity.CENTER_VERTICAL);
        TextView autoLbl = makeMonoBadge("6-MODUS KI-STEUERUNG", C_TURBO);
        autoRow.addView(autoLbl);
        autoRow.addView(new View(this), new LinearLayout.LayoutParams(0, 1, 1f));
        flappyAutopilotSwitch = new Switch(this);
        flappyAutopilotSwitch.setText("KI Autopilot");
        flappyAutopilotSwitch.setTextColor(C_TEXT_MAIN);
        flappyAutopilotSwitch.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        flappyAutopilotSwitch.setChecked(true);
        flappyAutopilotSwitch.setOnCheckedChangeListener((b, chk) -> flappyView.setAutopilot(chk));
        autoRow.addView(flappyAutopilotSwitch);
        flappyControlsRow.addView(autoRow);

        gamesPage.addView(flappyControlsRow);
        updateFlappyModePills(5);

        swarmControlsRow = new LinearLayout(this);
        swarmControlsRow.setGravity(Gravity.CENTER_VERTICAL);
        swarmControlsRow.setPadding(0, dp(6), 0, dp(6));
        swarmNpuSwitch = new Switch(this);
        swarmNpuSwitch.setText("NPU Hazard-Scan (/dev/vertex10)");
        swarmNpuSwitch.setTextColor(C_TEXT_MAIN);
        swarmNpuSwitch.setOnCheckedChangeListener((b, chk) -> neonSwarmView.setUseNpuHazard(chk));
        swarmControlsRow.addView(swarmNpuSwitch, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        Button rst = makeBtn("Reset", C_CARD);
        rst.setOnClickListener(v -> neonSwarmView.resetSwarm());
        swarmControlsRow.addView(rst);
        gamesPage.addView(swarmControlsRow);

        flappyView = new FlappyBirdView(this);
        flappyView.setHardwareMode(5);
        flappyView.setTelemetryListener((mode, score, best, cpuMs, gpuMs, npuMs, totalMs, swarmAgree, autopilot) -> {
            long now = System.currentTimeMillis();
            if (now - lastBarTelemetryMs < 180L || currentTab != 2 || activeGameIdx != 0) return;
            lastBarTelemetryMs = now;
            final String[] names = new String[]{"CPU", "GPU", "NPU", "CPU+GPU", "GPU+NPU", "TURBO 3-PU"};
            final int[] cols = new int[]{C_CPU, C_GPU, C_NPU, Color.parseColor("#FB923C"), Color.parseColor("#2DD4BF"), C_TURBO};
            int mIdx = Math.max(0, Math.min(5, mode));
            runOnUiThread(() -> {
                if (hardwareInstrumentBar != null && !isGenerating.get()) {
                    hardwareInstrumentBar.updateTelemetry(cpuMs, gpuMs, npuMs, names[mIdx], cols[mIdx]);
                }
            });
        });

        neonSwarmView = new NeonSwarmView(this);
        neonSwarmView.setTelemetryListener((gpuMs, npuMs, totalMs, npuActive, collected, fps) -> {
            long now = System.currentTimeMillis();
            if (now - lastBarTelemetryMs < 180L || currentTab != 2 || activeGameIdx != 1) return;
            lastBarTelemetryMs = now;
            runOnUiThread(() -> {
                if (hardwareInstrumentBar != null && !isGenerating.get()) {
                    hardwareInstrumentBar.updateTelemetry(0.0, gpuMs, npuMs,
                            npuActive ? "GPU+NPU" : "GPU SWARM", npuActive ? C_NPU : C_GPU);
                }
            });
        });

        FrameLayout stage = new FrameLayout(this);
        stage.setBackground(machinedCardBg(C_CARD, C_BORDER, 12));
        stage.setClipToOutline(true);
        stage.addView(flappyView);
        stage.addView(neonSwarmView);
        LinearLayout.LayoutParams stLp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(310));
        stLp.bottomMargin = dp(8);
        gamesPage.addView(stage, stLp);

        Button benchBtn = makePrimaryBtn("Beide Spiele benchmarken (25 Frames/Modus)", C_GPU);
        benchBtn.setOnClickListener(v -> runGamesBenchmark());
        gamesPage.addView(benchBtn);

        LinearLayout benchStatusRow = new LinearLayout(this);
        benchStatusRow.setOrientation(LinearLayout.HORIZONTAL);
        benchStatusRow.setGravity(Gravity.CENTER_VERTICAL);
        benchStatusRow.setPadding(0, dp(6), 0, dp(2));
        gamesBenchLoader = new OrbitalPulseLoaderView(this);
        gamesBenchLoader.setVisibility(View.GONE);
        gamesBenchLoader.setActive(false);
        LinearLayout.LayoutParams glLp = new LinearLayout.LayoutParams(dp(20), dp(20));
        glLp.rightMargin = dp(8);
        benchStatusRow.addView(gamesBenchLoader, glLp);

        gamesBenchStatus = new TextView(this);
        gamesBenchStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        gamesBenchStatus.setTypeface(Typeface.MONOSPACE);
        gamesBenchStatus.setTextColor(C_TEXT_MUTED);
        benchStatusRow.addView(gamesBenchStatus, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        gamesPage.addView(benchStatusRow);

        gamesBarsLayout = new LinearLayout(this);
        gamesBarsLayout.setOrientation(LinearLayout.VERTICAL);
        gamesPage.addView(gamesBarsLayout);

        arenaMatrixCard = buildSixModeMatrixCard();
        LinearLayout.LayoutParams amLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        amLp.topMargin = dp(10);
        gamesPage.addView(arenaMatrixCard.root, amLp);

        switchGame(0);
    }

    private LinearLayout buildOnnxCard() {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(14), dp(12), dp(14), dp(12));
        card.setBackground(machinedCardBg(C_CARD, C_BORDER, 14));

        TextView title = new TextView(this);
        title.setText("ONNX auf dem Gerät");
        title.setTextColor(C_TEXT_MAIN);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        title.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        card.addView(title);

        TextView sub = new TextView(this);
        sub.setText("Kompilierter .exyndev-Plan · CPU (NEON/Threads) · Vulkan GPU · Batch-Split");
        sub.setTextColor(C_TEXT_MUTED);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        sub.setPadding(0, dp(3), 0, dp(8));
        sub.setLineSpacing(0f, 1.2f);
        card.addView(sub);

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        Button bench = makeBtn("CPU / GPU messen", C_CARD_ELEV);
        bench.setOnClickListener(v -> runOnnxBenchFromUi());
        LinearLayout.LayoutParams b1 = new LinearLayout.LayoutParams(0,
                LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        b1.rightMargin = dp(6);
        row.addView(bench, b1);
        Button turbo = makeBtn("NPU + GPU parallel", C_CARD_ELEV);
        turbo.setOnClickListener(v -> runOnnxTurboFromUi());
        row.addView(turbo, new LinearLayout.LayoutParams(0,
                LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        card.addView(row);

        onnxResultView = new TextView(this);
        onnxResultView.setText("Noch keine Messung. Plan nach " + extDir().getAbsolutePath() + " legen.");
        onnxResultView.setTextColor(C_TEXT_MUTED);
        onnxResultView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
        onnxResultView.setTypeface(Typeface.MONOSPACE);
        onnxResultView.setPadding(0, dp(8), 0, dp(2));
        onnxResultView.setTextIsSelectable(true);
        card.addView(onnxResultView);
        return card;
    }

    private String resolveOnnxPlan(String requested) {
        if (requested != null && !requested.trim().isEmpty()) {
            File direct = new File(requested);
            if (direct.isFile()) return direct.getAbsolutePath();
            File byName = new File(extDir(), direct.getName());
            if (byName.isFile()) return byName.getAbsolutePath();
        }
        File fallback = new File(extDir(), "mobilenetv2-7.exyndev");
        if (fallback.isFile()) return fallback.getAbsolutePath();
        File mnist = new File(extDir(), "mnist-12-b8.exyndev");
        return mnist.isFile() ? mnist.getAbsolutePath() : "";
    }

    private void runOnnxBenchFromUi() {
        runOnnxBench(resolveOnnxPlan(null), 20);
    }

    private void runOnnxTurboFromUi() {
        runOnnxTurbo(resolveOnnxPlan(null), NNC_HUMANSEG, 10, "hybrid");
    }

    private void writeEvidence(String name, String json) {
        try (FileWriter fw = new FileWriter(new File(extDir(), name))) {
            fw.write(json);
        } catch (Throwable t) {
            Log.w(TAG, "evidence write failed: " + name, t);
        }
    }

    // The Lab shows a four-line readout, not a JSON wall; the full report is
    // written to onnx_bench.json / onnx_turbo.json for evidence.
    // The Lab shows a four-line readout, not a JSON wall; the full report is
    // written to onnx_bench.json / onnx_turbo.json for evidence.
    // The Lab shows a four-line readout, not a JSON wall; the full report is
    // written to onnx_bench.json / onnx_turbo.json for evidence.
    private String prettyJson(String raw) {
        try {
            JSONObject root = new JSONObject(raw);
            if (!root.optBoolean("ok", false)) {
                return "Fehlgeschlagen: " + root.optString("error", "unbekannt");
            }
            StringBuilder sb = new StringBuilder();
            if (root.has("modes")) {
                sb.append(root.optString("plan").replaceAll(".*/", ""))
                        .append(" · batch ").append(root.optInt("batch"))
                        .append(" · ").append(root.optInt("nodes")).append(" Knoten\n");
                org.json.JSONArray modes = root.optJSONArray("modes");
                for (int i = 0; modes != null && i < modes.length(); i++) {
                    JSONObject m = modes.optJSONObject(i);
                    if (m == null) continue;
                    sb.append(m.optString("mode")).append("  ");
                    if (!m.optBoolean("ok", false)) {
                        sb.append("— ").append(m.optString("error", "nicht verfügbar"));
                    } else {
                        sb.append(String.format(java.util.Locale.US, "%.2f ms", m.optDouble("best_ms")));
                        double s = m.optDouble("speedup_vs_scalar", 0.0);
                        if (s > 0.0) sb.append(String.format(java.util.Locale.US, "  ·  %.2fx", s));
                    }
                    sb.append("\n");
                }
                if (root.has("npu_note")) sb.append("NPU: ").append(root.optString("npu_note"));
            } else {
                sb.append("sequenziell ").append(String.format(java.util.Locale.US, "%.1f ms", root.optDouble("seq_ms")))
                        .append("  →  parallel ").append(String.format(java.util.Locale.US, "%.1f ms", root.optDouble("par_ms")))
                        .append(String.format(java.util.Locale.US, "  ·  %.2fx", root.optDouble("speedup")))
                        .append("\nONNX ").append(root.optString("onnx_mode"))
                        .append(" · ENN ").append(String.format(java.util.Locale.US, "%.1f ms", root.optDouble("enn_seq_ms")))
                        .append("\n").append(root.optString("npu_note"));
            }
            return sb.toString().trim();
        } catch (Throwable t) {
            return raw;
        }
    }

    private void runOnnxBench(String planPath, int iters) {
        final String plan = resolveOnnxPlan(planPath);
        selectTab(3);
        if (plan.isEmpty()) {
            if (onnxResultView != null) onnxResultView.setText("Kein .exyndev-Plan gefunden.");
            return;
        }
        if (onnxResultView != null) onnxResultView.setText("ONNX läuft: " + new File(plan).getName() + " …");
        worker.execute(() -> {
            String raw;
            try {
                ExyNovaNative.nativeInitialize();
                raw = ExyNovaNative.nativeRunOnnxBenchJson(plan, iters, 0);
                writeEvidence("onnx_bench.json", raw);
            } catch (Throwable t) {
                raw = "{\"ok\":false,\"error\":\"" + t.getClass().getSimpleName() + "\"}";
                Log.e(TAG, "ONNX_BENCH_ERR", t);
            }
            final String out = raw;
            Log.i(TAG, "ONNX_BENCH " + out);
            runOnUiThread(() -> {
                if (onnxResultView != null) onnxResultView.setText(prettyJson(out));
            });
        });
    }

    private void runOnnxTurbo(String planPath, String nncPath, int iters, String mode) {
        final String plan = resolveOnnxPlan(planPath);
        final String nnc = nncPath == null || nncPath.isEmpty() ? NNC_HUMANSEG : nncPath;
        final String useMode = mode == null || mode.isEmpty() ? "hybrid" : mode;
        selectTab(3);
        if (plan.isEmpty()) {
            if (onnxResultView != null) onnxResultView.setText("Kein .exyndev-Plan gefunden.");
            return;
        }
        if (onnxResultView != null) onnxResultView.setText("Turbo läuft: ONNX + ENN parallel …");
        worker.execute(() -> {
            String raw;
            try {
                ExyNovaNative.nativeInitialize();
                raw = ExyNovaNative.nativeRunOnnxTurboJson(plan, nnc, iters, useMode);
                writeEvidence("onnx_turbo.json", raw);
            } catch (Throwable t) {
                raw = "{\"ok\":false,\"error\":\"" + t.getClass().getSimpleName() + "\"}";
                Log.e(TAG, "ONNX_TURBO_ERR", t);
            }
            final String out = raw;
            Log.i(TAG, "ONNX_TURBO " + out);
            runOnUiThread(() -> {
                if (onnxResultView != null) onnxResultView.setText(prettyJson(out));
            });
        });
    }

    private void buildSystemTab() {
        sysScroll = new ScrollView(this);
        sysContainer = new LinearLayout(this);
        sysContainer.setOrientation(LinearLayout.VERTICAL);
        sysContainer.setPadding(dp(14), dp(10), dp(14), dp(22));
        sysScroll.addView(sysContainer);

        // Precision Hardware Instrument Hero Card with Nano Banana assets
        LinearLayout hwCard = new LinearLayout(this);
        hwCard.setOrientation(LinearLayout.VERTICAL);
        hwCard.setPadding(dp(14), dp(12), dp(14), dp(12));
        hwCard.setBackground(machinedCardBg(C_CARD, C_BORDER, 14));
        LinearLayout.LayoutParams hwLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hwLp.topMargin = dp(4);
        hwLp.bottomMargin = dp(8);

        LinearLayout hwHdr = new LinearLayout(this);
        hwHdr.setOrientation(LinearLayout.HORIZONTAL);
        hwHdr.setGravity(Gravity.CENTER_VERTICAL);

        View dialThumb = createInstrumentAssetView("exynova_instrument_dial", 38, true);
        LinearLayout.LayoutParams dtLp = new LinearLayout.LayoutParams(dp(38), dp(38));
        dtLp.rightMargin = dp(10);
        hwHdr.addView(dialThumb, dtLp);

        LinearLayout hwTitleCol = new LinearLayout(this);
        hwTitleCol.setOrientation(LinearLayout.VERTICAL);
        TextView hwTitle = new TextView(this);
        hwTitle.setText("HARDWARE-TELEMETRIE · A56");
        hwTitle.setTextColor(C_TEXT_MAIN);
        hwTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        hwTitle.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        hwTitleCol.addView(hwTitle);

        TextView hwSub = new TextView(this);
        hwSub.setText("EXYNOS 1580 · S5E8855");
        hwSub.setTextColor(C_TEXT_MUTED);
        hwSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
        hwSub.setTypeface(Typeface.MONOSPACE);
        hwTitleCol.addView(hwSub);
        hwHdr.addView(hwTitleCol, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        sysHwBadge = new TextView(this);
        sysHwBadge.setText("PRÜFE HW…");
        sysHwBadge.setTextColor(C_NPU);
        sysHwBadge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
        sysHwBadge.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        sysHwBadge.setPadding(dp(8), dp(4), dp(8), dp(4));
        sysHwBadge.setBackground(pillBg(C_CARD_ELEV, C_NPU, 8));
        hwHdr.addView(sysHwBadge);
        hwCard.addView(hwHdr);

        TextView hwLines = new TextView(this);
        hwLines.setText(
                "• CPU: ARM Cortex-A720/A520 (FP32 / Q4_0 Coop-Split)\n"
                + "• GPU: Vulkan Xclipse 540 (RDNA3 Wave64 · Q4_0 / Q8_0)\n"
                + "• NPU: Samsung ENN 2.3.30 · /dev/vertex10 (Sister .nnc + NPU0)\n"
                + "• BLK-05: Arbitrary LLM NPU Codegen BLOCKED (S5E8855 Microcode)");
        hwLines.setTextColor(C_TEXT_MUTED);
        hwLines.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        hwLines.setTypeface(Typeface.MONOSPACE);
        hwLines.setLineSpacing(0f, 1.28f);
        hwLines.setPadding(0, dp(8), 0, dp(10));
        hwCard.addView(hwLines);

        sysHybridBenchBtn = makePrimaryBtn("Hybrid-Bench · NPU + GPU", C_TURBO);
        sysHybridBenchBtn.setOnClickListener(v -> runHybridV4Bench());
        hwCard.addView(sysHybridBenchBtn);
        sysContainer.addView(hwCard, hwLp);

        LinearLayout.LayoutParams onnxLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        onnxLp.bottomMargin = dp(8);
        sysContainer.addView(buildOnnxCard(), onnxLp);

        // Prominent 6-Modus Turbo Matrix Card
        sysMatrixCard = buildSixModeMatrixCard();
        LinearLayout.LayoutParams smLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        smLp.bottomMargin = dp(8);
        sysContainer.addView(sysMatrixCard.root, smLp);

        addTitle(sysContainer, "HARDWARE & SCHWESTER-.NNC PRÜFSTAND");
        LinearLayout row = new LinearLayout(this);
        Button bSis = makeBtn("Schwester-.nnc", C_CARD);
        Button bGpu = makeBtn("GPU Speed-Test", C_CARD);
        Button bAdd = makeBtn("Eigene .nnc", C_CARD);
        bSis.setOnClickListener(v -> runSisterProbe());
        bGpu.setOnClickListener(v -> runQuantBench());
        bAdd.setOnClickListener(v -> runCustomNncTest());
        LinearLayout.LayoutParams b1Lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        b1Lp.rightMargin = dp(6);
        LinearLayout.LayoutParams b2Lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        b2Lp.rightMargin = dp(6);
        row.addView(bSis, b1Lp);
        row.addView(bGpu, b2Lp);
        row.addView(bAdd, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        sysContainer.addView(row);

        LinearLayout sysLoadRow = new LinearLayout(this);
        sysLoadRow.setOrientation(LinearLayout.HORIZONTAL);
        sysLoadRow.setGravity(Gravity.CENTER_VERTICAL);
        sysLoadRow.setPadding(0, dp(6), 0, 0);
        sysLoader = new OrbitalPulseLoaderView(this);
        sysLoader.setVisibility(View.GONE);
        sysLoader.setActive(false);
        sysLoadRow.addView(sysLoader, new LinearLayout.LayoutParams(dp(24), dp(24)));
        sysContainer.addView(sysLoadRow);

        quantBarsLayout = new LinearLayout(this);
        quantBarsLayout.setOrientation(LinearLayout.VERTICAL);
        quantBarsLayout.setPadding(0, dp(6), 0, dp(2));
        sysContainer.addView(quantBarsLayout);

        sysOutBox = makeBox("Wähle einen Hardware-Check, «6-Modus Turbo Matrix» oder «Hybrid v4 Bench».");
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
            card.setPadding(dp(12), dp(10), dp(12), dp(10));
            card.setBackgroundDrawable(pillBg(t.bgCard, t.border, 12));

            TextView title = new TextView(this);
            title.setText(e.name + "  [" + e.hardwareTag + " · " + e.quant + "]");
            title.setTextColor(t.textMain);
            title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
            title.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
            card.addView(title);

            TextView meta = new TextView(this);
            meta.setText(e.sizeLabel + " · " + e.ramNeeded + " · " + e.speedEstimate);
            meta.setTextColor(C_GREEN);
            meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
            meta.setTypeface(Typeface.SANS_SERIF);
            card.addView(meta);

            TextView d = new TextView(this);
            d.setText(e.summaryDe);
            d.setTextColor(t.textMuted);
            d.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            d.setTypeface(Typeface.SANS_SERIF);
            d.setPadding(0, dp(3), 0, dp(8));
            card.addView(d);

            File fExt = new File(extDir(), e.localFileName);
            File fTmp = new File("/data/local/tmp", e.localFileName);
            File localHit = fExt.isFile() ? fExt : (fTmp.isFile() ? fTmp : null);

            if ("NPU".equals(e.hardwareTag)) {
                Button openStudio = makeBtn("Im Bild & NPU Studio testen", C_CARD_ELEV);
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
                Button openB = makePrimaryBtn("✓ Auf Handy — im Chat laden", C_GREEN);
                openB.setOnClickListener(v -> {
                    selectedModelPath = localHit.getAbsolutePath();
                    prefs.edit().putString("model_path", selectedModelPath).apply();
                    refreshHeaderModelTitle();
                    selectTab(0);
                });
                card.addView(openB);
            } else if (!e.directUrl.isEmpty()) {
                final Button dlBtn = makeBtn("⬇ Direkt herunterladen & konvertieren", C_CARD_ELEV);
                dlBtn.setOnClickListener(v -> downloadAndConvertDirectModel(e, dlBtn));
                card.addView(dlBtn);
            } else {
                Button copyCmd = makeBtn("📋 PC-Export-Befehl kopieren", C_CARD_ELEV);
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
        int prevIdx = currentTab;
        currentTab = idx;
        View fromView = (prevIdx >= 0 && prevIdx < 4) ? tabViews[prevIdx] : null;
        View toView = (idx >= 0 && idx < 4) ? tabViews[idx] : null;
        for (int i = 0; i < 4; i++) {
            if (tabViews[i] != null && i != idx && i != prevIdx) {
                tabViews[i].setVisibility(View.GONE);
            }
        }
        MotionAnimator.transitionTab(fromView, toView, prevIdx, idx);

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
            if (drawerNavBtns[i] != null) {
                drawerNavBtns[i].setBackgroundDrawable(pillBg(act ? t.bgCard : Color.TRANSPARENT, act ? t.accent : 0, 10));
                drawerNavBtns[i].setTextColor(act ? t.accent : t.textMain);
            }
            if (bottomNavBtns[i] != null) {
                bottomNavBtns[i].setBackground(act
                        ? machinedCardBg(C_CARD_ELEV, t.accent, 10)
                        : pillBg(Color.TRANSPARENT, 0, 10));
                bottomNavBtns[i].setTextColor(act ? t.accent : t.textMuted);
                bottomNavBtns[i].setTypeface(Typeface.MONOSPACE, act ? Typeface.BOLD : Typeface.NORMAL);
            }
        }
    }

    private void applyTheme() {
        PersonaTheme t = th();
        rootFrame.setBackgroundColor(t.bgCanvas);
        mainColumn.setBackgroundColor(t.bgCanvas);
        headerLayout.setBackgroundColor(t.bgTop);
        if (headerDivider != null) headerDivider.setBackgroundColor(t.border);
        if (instrumentDivider != null) instrumentDivider.setBackgroundColor(t.border);
        if (bottomNavDivider != null) bottomNavDivider.setBackgroundColor(t.border);
        if (bottomNavBar != null) bottomNavBar.setBackgroundColor(t.bgTop);
        drawerPanel.setBackgroundColor(t.bgTop);
        topMenuBtn.setTextColor(t.textMain);
        topNewChatBtn.setTextColor(t.textMain);
        emptyTitleView.setTextColor(t.textMain);
        emptySubView.setTextColor(t.textMuted);
        if (welcomeCard != null) welcomeCard.setBackground(machinedCardBg(t.bgCard, t.border, 16));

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
        String hwBadge = visionModeActive ? " · Vulkan GPU · NPU Vision" : " · Vulkan GPU";
        topModelTitle.setText(shortModelLabel() + hwBadge + " ▾");
        topModelTitle.setTextColor(t.textMain);
        topModelTitle.setBackgroundDrawable(pillBg(t.bgCard, t.border, 16));

        emptySubView.setText("Vulkan GPU · " + shortModelLabel() + " · " + activeSkillIds.size() + " Skills aktiv");
        if (sysHwBadge != null) {
            if (gpuOk && npuOk) {
                sysHwBadge.setText("✓ Vulkan + ENN");
                sysHwBadge.setTextColor(C_GREEN);
                sysHwBadge.setBackgroundDrawable(pillBg(C_CARD_ELEV, C_GREEN, 10));
            } else if (gpuOk) {
                sysHwBadge.setText("Vulkan OK");
                sysHwBadge.setTextColor(C_CYAN);
                sysHwBadge.setBackgroundDrawable(pillBg(C_CARD_ELEV, C_CYAN, 10));
            } else {
                sysHwBadge.setText("Prüfe HW…");
                sysHwBadge.setTextColor(C_TEXT_MUTED);
                sysHwBadge.setBackgroundDrawable(pillBg(C_CARD_ELEV, C_BORDER, 10));
            }
        }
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
        studioSpeedPill.setText("NPU (/dev/vertex10) rechnet…");
        if (studioLoader != null) {
            studioLoader.setVisibility(View.VISIBLE);
            studioLoader.setActive(true);
        }
        if (hardwareInstrumentBar != null) {
            hardwareInstrumentBar.setLiveActivity(false, false, true, "NPU ENN", C_NPU);
        }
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
                        if (studioLoader != null) {
                            studioLoader.setActive(false);
                            studioLoader.setVisibility(View.GONE);
                        }
                        if (hardwareInstrumentBar != null) {
                            hardwareInstrumentBar.updateTelemetry(cpuMs, 0.0, npuMs, "NPU ENN", C_NPU);
                        }
                        studioBeforeView.setImageBitmap(bBefore);
                        studioAfterView.setImageBitmap(bAfter);
                        if (studioAfterPlaceholder != null) studioAfterPlaceholder.setVisibility(View.GONE);
                        if (studioAfterCaption != null) {
                            studioAfterCaption.setText(String.format(Locale.US, "✓ NPU Output (%.2f ms)", npuMs));
                            studioAfterCaption.setTextColor(C_GREEN);
                        }
                        studioSpeedPill.setText(String.format(Locale.US,
                                "✓ NPU %.2f ms vs CPU %.1f ms  →  %.1fx", npuMs, cpuMs, sp));
                        studioSpeedPill.setTextColor(C_GREEN);
                        studioResultBox.setText(sum + "\nOutput-Hash: " + hash);
                        Log.i(TAG, "STUDIO_DONE");
                    });
                } else {
                    String err = j.optString("error");
                    runOnUiThread(() -> {
                        if (studioLoader != null) {
                            studioLoader.setActive(false);
                            studioLoader.setVisibility(View.GONE);
                        }
                        studioSpeedPill.setText("Fehler: " + err);
                        studioSpeedPill.setTextColor(C_RED);
                        if (studioAfterCaption != null) {
                            studioAfterCaption.setText("NPU-Ausführung fehlgeschlagen");
                            studioAfterCaption.setTextColor(C_RED);
                        }
                        studioResultBox.setText(err);
                    });
                }
            } catch (Throwable e) {
                runOnUiThread(() -> {
                    if (studioLoader != null) {
                        studioLoader.setActive(false);
                        studioLoader.setVisibility(View.GONE);
                    }
                    studioSpeedPill.setText("Fehler: " + e.getMessage());
                    studioSpeedPill.setTextColor(C_RED);
                });
            }
        });
    }

    private void runHybridV4Bench() {
        if (sysOutBox != null) {
            sysOutBox.setText("Starte Hybrid v4 Bench (NPU0 + Vulkan GPU)...");
        }
        if (sysHybridBenchBtn != null) {
            sysHybridBenchBtn.setEnabled(false);
        }
        setSysLoaderActive(true);
        if (hardwareInstrumentBar != null) {
            hardwareInstrumentBar.setLiveActivity(false, true, true, "HYBRID V4", C_NPU);
        }
        String modelCandidate = selectedModelPath;
        if (modelCandidate == null || modelCandidate.isEmpty()) {
            List<File> localModels = listLocalExyllmFiles();
            if (!localModels.isEmpty()) {
                modelCandidate = localModels.get(0).getAbsolutePath();
            }
        }
        final String modelFinal = (modelCandidate == null) ? "" : modelCandidate;
        final String nncFinal = (selectedNncPath == null || selectedNncPath.isEmpty()) ? NNC_HUMANSEG : selectedNncPath;

        worker.execute(() -> {
            File outFile = new File(extDir(), "hybrid_bench_latest.json");
            try {
                ExyNovaNative.nativeInitialize();
                File cacheDir = new File(getCacheDir(), "npu_v4_cache");
                if (!cacheDir.exists()) {
                    cacheDir.mkdirs();
                }
                String raw = ExyNovaNative.nativeRunHybridV4Json(
                        modelFinal, nncFinal,
                        "Explain NPU and GPU co-execution in one sentence.",
                        32, cacheDir.getAbsolutePath());
                JSONObject json = new JSONObject(raw);
                try (FileWriter fw = new FileWriter(outFile)) {
                    fw.write(json.toString(2));
                }
                final String pretty = json.toString(2);
                final double npuMs = json.optDouble("npu_exec_ms", 0.0);
                final double gpuMs = json.optDouble("gpu_prefill_ms", 0.0) + json.optDouble("gpu_decode_ms", 0.0);
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    if (sysHybridBenchBtn != null) sysHybridBenchBtn.setEnabled(true);
                    if (sysOutBox != null) sysOutBox.setText(pretty);
                    if (hardwareInstrumentBar != null) {
                        hardwareInstrumentBar.updateTelemetry(0.0, gpuMs, npuMs, "HYBRID V4", C_NPU);
                    }
                    Log.i(TAG, "HYBRID_BENCH_DONE -> " + outFile.getAbsolutePath());
                });
            } catch (Throwable t) {
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    if (sysHybridBenchBtn != null) sysHybridBenchBtn.setEnabled(true);
                    if (sysOutBox != null) sysOutBox.setText("Hybrid v4 Fehler: " + t.getMessage());
                });
            }
        });
    }

    private void setSysLoaderActive(boolean active) {
        if (sysLoader != null) {
            sysLoader.setVisibility(active ? View.VISIBLE : View.GONE);
            sysLoader.setActive(active);
        }
    }

    private SixModeMatrixCard buildSixModeMatrixCard() {
        SixModeMatrixCard card = new SixModeMatrixCard();
        card.root = new LinearLayout(this);
        card.root.setOrientation(LinearLayout.VERTICAL);
        card.root.setPadding(dp(14), dp(12), dp(14), dp(12));
        card.root.setBackground(machinedCardBg(C_CARD, C_BORDER, 14));

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);

        View emblem = createInstrumentAssetView("exynova_turbo_emblem", 36, false);
        LinearLayout.LayoutParams emLp = new LinearLayout.LayoutParams(dp(36), dp(36));
        emLp.rightMargin = dp(10);
        hdr.addView(emblem, emLp);

        LinearLayout tCol = new LinearLayout(this);
        tCol.setOrientation(LinearLayout.VERTICAL);
        TextView title = new TextView(this);
        title.setText("6-MODUS TURBO MATRIX");
        title.setTextColor(C_TEXT_MAIN);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        title.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tCol.addView(title);

        TextView sub = new TextView(this);
        sub.setText("CPU · GPU · NPU · CPU+GPU · GPU+NPU · TURBO 3-PU");
        sub.setTextColor(C_TEXT_MUTED);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f);
        sub.setTypeface(Typeface.MONOSPACE);
        tCol.addView(sub);
        hdr.addView(tCol, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        card.loader = new OrbitalPulseLoaderView(this);
        card.loader.setVisibility(View.GONE);
        card.loader.setActive(false);
        hdr.addView(card.loader, new LinearLayout.LayoutParams(dp(26), dp(26)));
        card.root.addView(hdr);

        card.runBtn = makePrimaryBtn("⚡ 6-Modus Turbo Matrix starten", C_TURBO);
        card.runBtn.setTextColor(Color.WHITE);
        LinearLayout.LayoutParams btnLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        btnLp.topMargin = dp(10);
        card.runBtn.setOnClickListener(v -> runSixModeMatrixBench(null, null, 25));
        card.root.addView(card.runBtn, btnLp);

        card.statusView = new TextView(this);
        card.statusView.setText("Bereit: Misst alle 6 Prozessor-Modi (AI-Matrix + Flappy 6-Mode) auf echter Hardware.");
        card.statusView.setTextColor(C_TEXT_MUTED);
        card.statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        card.statusView.setTypeface(Typeface.MONOSPACE);
        card.statusView.setPadding(0, dp(8), 0, dp(4));
        card.root.addView(card.statusView);

        card.rowsContainer = new LinearLayout(this);
        card.rowsContainer.setOrientation(LinearLayout.VERTICAL);
        card.root.addView(card.rowsContainer);

        return card;
    }

    private void setSixModeCardsBusy(boolean busy, String msg) {
        SixModeMatrixCard[] cards = new SixModeMatrixCard[]{arenaMatrixCard, sysMatrixCard};
        for (SixModeMatrixCard c : cards) {
            if (c == null) continue;
            if (c.runBtn != null) c.runBtn.setEnabled(!busy);
            if (c.loader != null) {
                c.loader.setVisibility(busy ? View.VISIBLE : View.GONE);
                c.loader.setActive(busy);
            }
            if (c.statusView != null && msg != null) {
                c.statusView.setText(msg);
            }
        }
    }

    private void runSixModeMatrixBench(String reqModel, String reqNnc, int flappyFrames) {
        setSixModeCardsBusy(true, "Läuft: Messe 6 Hardware-Modi (CPU/GPU/NPU/Coop/Turbo 3-PU)…");
        if (hardwareInstrumentBar != null) {
            hardwareInstrumentBar.setLiveActivity(true, true, true, "TURBO 3-PU", C_TURBO);
        }
        final String modelFinal = resolveSafeModelForIntent(reqModel);
        String nncCandidate = (selectedNncPath == null || selectedNncPath.isEmpty()) ? NNC_HUMANSEG : selectedNncPath;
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
            if (!safeNnc.isEmpty()) nncCandidate = safeNnc;
        }
        final String nncFinal = nncCandidate;
        final int frames = (flappyFrames > 0 && flappyFrames <= 120) ? flappyFrames : 25;

        worker.execute(() -> {
            File outFile = new File(extDir(), "six_mode_bench_latest.json");
            try {
                ExyNovaNative.nativeInitialize();
                String raw = ExyNovaNative.nativeRunSixModeMatrixJson(modelFinal, nncFinal, frames);
                JSONObject json = new JSONObject(raw);
                try (FileWriter fw = new FileWriter(outFile)) {
                    fw.write(json.toString(2));
                }
                final String pretty = json.toString(2);
                runOnUiThread(() -> {
                    setSixModeCardsBusy(false, json.optBoolean("ok", true)
                            ? "✓ 6-Modus Matrix live gemessen (" + frames + " Flappy Frames/Modus)"
                            : "⚠ Abgeschlossen mit Hinweisen");
                    renderSixModeMatrixIntoCard(arenaMatrixCard, json);
                    renderSixModeMatrixIntoCard(sysMatrixCard, json);
                    if (sysOutBox != null) sysOutBox.setText(pretty);
                    updateInstrumentBarFromSixMode(json);
                    Log.i(TAG, "SIX_MODE_BENCH_DONE -> " + outFile.getAbsolutePath());
                });
            } catch (Throwable t) {
                try {
                    JSONObject err = new JSONObject();
                    err.put("ok", false);
                    err.put("error", String.valueOf(t.getMessage()));
                    try (FileWriter fw = new FileWriter(outFile)) {
                        fw.write(err.toString(2));
                    }
                } catch (Throwable ignored) {
                }
                runOnUiThread(() -> {
                    setSixModeCardsBusy(false, "Fehler: " + t.getMessage());
                    if (sysOutBox != null) sysOutBox.setText("6-Modus Matrix Fehler: " + t.getMessage());
                });
            }
        });
    }

    private void updateInstrumentBarFromSixMode(JSONObject json) {
        if (hardwareInstrumentBar == null || json == null) return;
        JSONArray ai = json.optJSONArray("ai_modes");
        JSONObject turbo = null;
        if (ai != null && ai.length() > 0) {
            turbo = ai.optJSONObject(ai.length() - 1);
        }
        if (turbo == null) {
            JSONArray fl = json.optJSONArray("flappy_modes");
            if (fl != null && fl.length() > 0) turbo = fl.optJSONObject(fl.length() - 1);
        }
        if (turbo != null) {
            double cpuMs = turbo.optDouble("cpu_ms", turbo.optDouble("mean_cpu_ms", 0.0));
            double gpuMs = turbo.optDouble("gpu_ms", turbo.optDouble("mean_gpu_ms", 0.0));
            double npuMs = turbo.optDouble("npu_ms", turbo.optDouble("mean_npu_ms", 0.0));
            hardwareInstrumentBar.updateTelemetry(cpuMs, gpuMs, npuMs, "TURBO 3-PU", C_TURBO);
        }
    }

    private void renderSixModeMatrixIntoCard(SixModeMatrixCard card, JSONObject json) {
        if (card == null || card.rowsContainer == null || json == null) return;
        card.rowsContainer.removeAllViews();

        JSONArray aiModes = json.optJSONArray("ai_modes");
        JSONArray flappyModes = json.optJSONArray("flappy_modes");

        if (aiModes != null && aiModes.length() > 0) {
            TextView aiHdr = makeMonoBadge("AI CO-EXECUTION MATRIX (6 MODI)", C_GPU);
            LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            hLp.topMargin = dp(6);
            hLp.bottomMargin = dp(6);
            card.rowsContainer.addView(aiHdr, hLp);

            double maxWall = 1.0;
            for (int i = 0; i < aiModes.length(); i++) {
                JSONObject o = aiModes.optJSONObject(i);
                if (o != null) maxWall = Math.max(maxWall, o.optDouble("wall_ms", 1.0));
            }
            for (int i = 0; i < aiModes.length(); i++) {
                JSONObject o = aiModes.optJSONObject(i);
                if (o == null) continue;
                // The 3-PU mode name is wide enough to wrap the metric line;
                // show its product name in the matrix.
                String name = o.optString("mode", "Mode " + i).replace("CPU+GPU+NPU", "TURBO");
                boolean ok = o.optBoolean("ok", true);
                double wallMs = o.optDouble("wall_ms", 0.0);
                double cpuMs = o.optDouble("cpu_ms", 0.0);
                double gpuMs = o.optDouble("gpu_ms", 0.0);
                double npuMs = o.optDouble("npu_ms", 0.0);
                double gain = o.optDouble("concurrency_gain_x", 1.0);
                // Keep the units honest: only LLM modes report tok/s; the NPU row
                // measures a separate NNC workload and reports ops/s.
                double tokPerSec = o.optDouble("tok_per_sec", 0.0);
                double opsPerSec = o.optDouble("ops_per_sec", 0.0);
                String rateLabel = tokPerSec > 0.0
                        ? String.format(Locale.US, " [%.1f tok/s]", tokPerSec)
                        : (opsPerSec > 0.0 ? String.format(Locale.US, " [%.1f ops/s]", opsPerSec) : "");
                // active_units is a JSON array; optString() would print ["NPU"] and
                // the label wrapped it again as [["NPU"]]. Show the measured wall time
                // for modes without a token rate instead.
                double wall = o.optDouble("wall_ms", 0.0);
                int col = colorForModeLabel(name);

                String valStr = ok
                        ? String.format(Locale.US, "%.1fms · %.1fx · C%.1f/G%.1f/N%.1f",
                                wallMs, gain, cpuMs, gpuMs, npuMs)
                        : ("ERR: " + o.optString("error", "fail"));
                addMetricBar(card.rowsContainer,
                        name + (rateLabel.isEmpty() ? String.format(Locale.US, " [%.1f ms]", wall) : rateLabel),
                        wallMs / maxWall, valStr, ok ? col : C_RED);
            }
        }

        if (flappyModes != null && flappyModes.length() > 0) {
            TextView flHdr = makeMonoBadge("FLAPPY AI 6-MODUS REAKTIONSZEIT", C_TURBO);
            LinearLayout.LayoutParams fLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            fLp.topMargin = dp(10);
            fLp.bottomMargin = dp(6);
            card.rowsContainer.addView(flHdr, fLp);

            double maxMs = 1.0;
            for (int i = 0; i < flappyModes.length(); i++) {
                JSONObject o = flappyModes.optJSONObject(i);
                if (o != null) maxMs = Math.max(maxMs, o.optDouble("mean_total_ms", 1.0));
            }
            for (int i = 0; i < flappyModes.length(); i++) {
                JSONObject o = flappyModes.optJSONObject(i);
                if (o == null) continue;
                // The 3-PU mode name is wide enough to wrap the metric line;
                // show its product name in the matrix.
                String name = o.optString("mode", "Mode " + i).replace("CPU+GPU+NPU", "TURBO");
                double totMs = o.optDouble("mean_total_ms", 0.0);
                double reactMs = o.optDouble("reaction_ms", totMs);
                double cpuMs = o.optDouble("mean_cpu_ms", 0.0);
                double gpuMs = o.optDouble("mean_gpu_ms", 0.0);
                double npuMs = o.optDouble("mean_npu_ms", 0.0);
                double hz = o.optDouble("hz", 0.0);
                int col = colorForModeLabel(name);
                addMetricBar(card.rowsContainer,
                        "Flappy · " + name,
                        totMs / maxMs,
                        String.format(Locale.US, "Reakt %.2fms (%.0fHz) C%.1f/G%.1f/N%.1f",
                                reactMs, hz, cpuMs, gpuMs, npuMs),
                        col);
            }
        }
        MotionAnimator.animateCardEntrance(card.rowsContainer, 0);
    }

    private int colorForModeLabel(String label) {
        if (label == null) return C_GPU;
        String u = label.toUpperCase(Locale.US);
        if (u.contains("TURBO") || (u.contains("CPU") && u.contains("GPU") && u.contains("NPU"))) return C_TURBO;
        if (u.contains("GPU") && u.contains("NPU")) return Color.parseColor("#2DD4BF");
        if (u.contains("CPU") && u.contains("GPU")) return Color.parseColor("#FB923C");
        if (u.contains("NPU")) return C_NPU;
        if (u.contains("GPU")) return C_GPU;
        if (u.contains("CPU")) return C_CPU;
        return C_GPU;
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
        setSysLoaderActive(true);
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
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    sysOutBox.setText(sb.toString().trim());
                });
            } catch (Throwable e) {
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    sysOutBox.setText("Fehler: " + e.getMessage());
                });
            }
        });
    }

    private void runQuantBench() {
        sysOutBox.setText("Benchmark läuft auf Xclipse 540...");
        quantBarsLayout.removeAllViews();
        setSysLoaderActive(true);
        if (hardwareInstrumentBar != null) {
            hardwareInstrumentBar.setLiveActivity(false, true, false, "GPU BENCH", C_GPU);
        }
        worker.execute(() -> {
            try {
                String raw = ExyNovaNative.nativeRunQuantBenchJson(512, 512, 15);
                JSONObject j = new JSONObject(raw);
                JSONArray arr = j.optJSONArray("results");
                double maxUs = 1.0;
                double q4Ms = 0.0;
                StringBuilder sb = new StringBuilder();
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        maxUs = Math.max(maxUs, arr.getJSONObject(i).optDouble("p50_us", 1.0));
                    }
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject r = arr.getJSONObject(i);
                        double p50 = r.optDouble("p50_us");
                        if (r.optString("name").contains("Q4")) q4Ms = p50 / 1000.0;
                        sb.append(String.format(Locale.US, "%-12s %7.1f µs (%.2fx)\n",
                                r.optString("name"), p50, r.optDouble("speedup")));
                    }
                }
                final double cap = maxUs;
                final double finalQ4Ms = q4Ms;
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    sysOutBox.setText(sb.toString().trim());
                    if (hardwareInstrumentBar != null && finalQ4Ms > 0.0) {
                        hardwareInstrumentBar.updateTelemetry(0.0, finalQ4Ms, 0.0, "GPU Q4_0", C_GPU);
                    }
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
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    sysOutBox.setText("Fehler: " + e.getMessage());
                });
            }
        });
    }

    private void runCustomNncTest() {
        sysOutBox.setText("Teste selbstgebaute ENNC v211 (.nnc) Dateien...");
        setSysLoaderActive(true);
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
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    sysOutBox.setText(sb.length() == 0 ? "Keine Testdateien in App-Ordner." : sb.toString().trim());
                });
            } catch (Throwable e) {
                runOnUiThread(() -> {
                    setSysLoaderActive(false);
                    sysOutBox.setText("Fehler: " + e.getMessage());
                });
            }
        });
    }

    private void runGamesBenchmark() {
        gamesBenchStatus.setText("Benchmark läuft (Flappy AI + Neon Swarm 128x)...");
        gamesBarsLayout.removeAllViews();
        if (gamesBenchLoader != null) {
            gamesBenchLoader.setVisibility(View.VISIBLE);
            gamesBenchLoader.setActive(true);
        }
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
                    if (gamesBenchLoader != null) {
                        gamesBenchLoader.setActive(false);
                        gamesBenchLoader.setVisibility(View.GONE);
                    }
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
                runOnUiThread(() -> {
                    if (gamesBenchLoader != null) {
                        gamesBenchLoader.setActive(false);
                        gamesBenchLoader.setVisibility(View.GONE);
                    }
                    gamesBenchStatus.setText("Fehler: " + e.getMessage());
                });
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
        tv.setText(text);
        tv.setTextColor(C_CYAN);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        tv.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        tv.setPadding(0, dp(12), 0, dp(6));
        parent.addView(tv);
    }

    private Button makeBtn(String text, int bgColor) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(C_TEXT_MAIN);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        b.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        b.setAllCaps(false);
        b.setBackground(machinedCardBg(bgColor == 0 ? C_CARD : bgColor, C_BORDER, 10));
        b.setPadding(dp(10), dp(8), dp(10), dp(8));
        MotionAnimator.attachTactilePress(b);
        return b;
    }

    private Button makePrimaryBtn(String text, int fillColor) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(C_BG);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        b.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        b.setAllCaps(false);
        b.setBackground(machinedCardBg(fillColor, fillColor, 12));
        b.setPadding(dp(12), dp(10), dp(12), dp(10));
        MotionAnimator.attachTactilePress(b);
        return b;
    }

    private TextView makeBox(String init) {
        TextView tv = new TextView(this);
        tv.setText(init);
        tv.setTextColor(C_TEXT_MAIN);
        tv.setTypeface(Typeface.MONOSPACE);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        tv.setLineSpacing(0f, 1.25f);
        tv.setPadding(dp(14), dp(12), dp(14), dp(12));
        tv.setBackground(machinedCardBg(C_CARD, C_BORDER, 12));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(8);
        tv.setLayoutParams(lp);
        return tv;
    }

    private void addMetricBar(LinearLayout parent, String label, double ratio, String val, int color) {
        LinearLayout row = new LinearLayout(this); row.setOrientation(LinearLayout.VERTICAL); row.setPadding(0, dp(2), 0, dp(2));
        LinearLayout hdr = new LinearLayout(this);
        TextView l = new TextView(this); l.setText(label); l.setTextColor(C_TEXT_MAIN); l.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        hdr.addView(l, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        TextView v = new TextView(this); v.setText(val); v.setTextColor(color); v.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11); v.setTypeface(Typeface.MONOSPACE);
        hdr.addView(v); row.addView(hdr);

        FrameLayout track = new FrameLayout(this); track.setBackgroundDrawable(pillBg(C_CARD_ELEV, 0, 4));
        View fill = new View(this); fill.setBackgroundDrawable(pillBg(color, 0, 4));
        float r = (float) Math.max(0.06, Math.min(1.0, ratio));
        track.post(() -> { int tw = track.getWidth(); if (tw > 0) fill.setLayoutParams(new FrameLayout.LayoutParams(Math.max(dp(10), Math.round(tw * r)), dp(6))); });
        track.addView(fill, new FrameLayout.LayoutParams(dp(40), dp(6)));
        row.addView(track, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(6)));
        parent.addView(row);
    }
}
