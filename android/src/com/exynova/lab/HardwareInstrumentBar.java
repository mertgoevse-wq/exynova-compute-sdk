package com.exynova.lab;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.Locale;

/**
 * Precision horizontal oscilloscope-style telemetry strip pinned below the header:
 * 3 color-coded animated micro-gauges (CPU Amber, GPU Cyan, NPU Emerald) + active MODE pill
 * + exynova_instrument_dial thumbnail (resolved safely via getIdentifier with Canvas fallback).
 */
public class HardwareInstrumentBar extends LinearLayout {
    public static final int COLOR_CPU = Color.parseColor("#F59E0B");
    public static final int COLOR_GPU = Color.parseColor("#06B6D4");
    public static final int COLOR_NPU = Color.parseColor("#10B981");
    public static final int COLOR_TURBO = Color.parseColor("#A855F7");

    private static final int C_STRIP_BG = Color.parseColor("#0A0E14");
    private static final int C_CARD_IN = Color.parseColor("#0F141C");
    private static final int C_BEZEL = Color.parseColor("#1E293B");
    private static final int C_HIGHLIGHT = Color.parseColor("#273244");
    private static final int C_TEXT_MUTED = Color.parseColor("#94A3B8");

    private final DialThumbnailView dialThumb;
    private final GaugeStripView gaugeStrip;
    private final TextView modePill;

    private double cpuMs = 0.0;
    private double gpuMs = 0.0;
    private double npuMs = 0.0;
    private float targetCpuRatio = 0.08f;
    private float targetGpuRatio = 0.14f;
    private float targetNpuRatio = 0.08f;
    private float animCpuRatio = 0.08f;
    private float animGpuRatio = 0.14f;
    private float animNpuRatio = 0.08f;
    private boolean cpuActive = false;
    private boolean gpuActive = false;
    private boolean npuActive = false;

    private ValueAnimator barAnimator;

    public HardwareInstrumentBar(Context context) {
        super(context);
        setOrientation(HORIZONTAL);
        setGravity(Gravity.CENTER_VERTICAL);
        setBackgroundColor(C_STRIP_BG);
        setPadding(dp(10), dp(6), dp(10), dp(6));

        dialThumb = new DialThumbnailView(context);
        LayoutParams dLp = new LayoutParams(dp(28), dp(28));
        dLp.rightMargin = dp(8);
        addView(dialThumb, dLp);

        gaugeStrip = new GaugeStripView(context);
        LayoutParams gLp = new LayoutParams(0, dp(30), 1f);
        gLp.rightMargin = dp(8);
        addView(gaugeStrip, gLp);

        modePill = new TextView(context);
        modePill.setText("IDLE");
        modePill.setTextColor(COLOR_TURBO);
        modePill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f);
        modePill.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        modePill.setSingleLine(true);
        modePill.setGravity(Gravity.CENTER);
        modePill.setPadding(dp(8), dp(4), dp(8), dp(4));
        modePill.setBackground(makePill(C_CARD_IN, COLOR_TURBO, 8));
        MotionAnimator.attachTactilePress(modePill);
        addView(modePill, new LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT));
    }

    public void setOnModePillClickListener(OnClickListener listener) {
        modePill.setOnClickListener(listener);
        dialThumb.setOnClickListener(listener);
    }

    public void updateTelemetry(double cpuMs, double gpuMs, double npuMs, String modeLabel, int modeColor) {
        this.cpuMs = Math.max(0.0, cpuMs);
        this.gpuMs = Math.max(0.0, gpuMs);
        this.npuMs = Math.max(0.0, npuMs);
        this.cpuActive = this.cpuMs > 0.001;
        this.gpuActive = this.gpuMs > 0.001;
        this.npuActive = this.npuMs > 0.001;

        double scaleCap = Math.max(8.0, Math.max(this.cpuMs, Math.max(this.gpuMs, this.npuMs)) * 1.18);
        float nextCpu = this.cpuActive ? clampRatio((float) (this.cpuMs / scaleCap)) : 0.05f;
        float nextGpu = this.gpuActive ? clampRatio((float) (this.gpuMs / scaleCap)) : 0.05f;
        float nextNpu = this.npuActive ? clampRatio((float) (this.npuMs / scaleCap)) : 0.05f;

        applyModePill(modeLabel, modeColor);
        animateBarsTo(nextCpu, nextGpu, nextNpu);
    }

    public void setLiveActivity(boolean cpuOn, boolean gpuOn, boolean npuOn, String modeLabel, int modeColor) {
        this.cpuActive = cpuOn;
        this.gpuActive = gpuOn;
        this.npuActive = npuOn;
        applyModePill(modeLabel, modeColor);
        animateBarsTo(cpuOn ? 0.62f : 0.06f, gpuOn ? 0.78f : 0.06f, npuOn ? 0.72f : 0.06f);
    }

    private void applyModePill(String modeLabel, int modeColor) {
        String label = (modeLabel == null || modeLabel.trim().isEmpty()) ? "TURBO 3-PU" : modeLabel.trim().toUpperCase(Locale.US);
        int col = (modeColor == 0) ? COLOR_TURBO : modeColor;
        modePill.setText(label);
        modePill.setTextColor(col);
        modePill.setBackground(makePill(C_CARD_IN, col, 8));
        dialThumb.setAccentColor(col);
    }

    private void animateBarsTo(float cpuR, float gpuR, float npuR) {
        final float startCpu = animCpuRatio;
        final float startGpu = animGpuRatio;
        final float startNpu = animNpuRatio;
        targetCpuRatio = cpuR;
        targetGpuRatio = gpuR;
        targetNpuRatio = npuR;

        if (barAnimator != null) barAnimator.cancel();
        barAnimator = ValueAnimator.ofFloat(0f, 1f);
        barAnimator.setDuration(240L);
        barAnimator.setInterpolator(MotionAnimator.EMPHASIZED_INTERPOLATOR);
        barAnimator.addUpdateListener(anim -> {
            float f = (float) anim.getAnimatedValue();
            animCpuRatio = startCpu + (targetCpuRatio - startCpu) * f;
            animGpuRatio = startGpu + (targetGpuRatio - startGpu) * f;
            animNpuRatio = startNpu + (targetNpuRatio - startNpu) * f;
            gaugeStrip.invalidate();
        });
        barAnimator.start();
    }

    private static float clampRatio(float v) {
        return Math.max(0.08f, Math.min(1.0f, v));
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable makePill(int fill, int stroke, int radDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fill);
        gd.setStroke(Math.max(1, dp(1)), stroke);
        gd.setCornerRadius(dp(radDp));
        return gd;
    }

    private final class GaugeStripView extends View {
        private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint bezelPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint gridPaint = new Paint();
        private final Paint barPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint labelPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint valPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF rect = new RectF();

        GaugeStripView(Context ctx) {
            super(ctx);
            bgPaint.setColor(C_CARD_IN);
            bezelPaint.setStyle(Paint.Style.STROKE);
            bezelPaint.setStrokeWidth(1.5f);
            bezelPaint.setColor(C_BEZEL);
            gridPaint.setColor(Color.argb(40, 39, 50, 68));
            gridPaint.setStrokeWidth(1f);

            labelPaint.setTypeface(Typeface.MONOSPACE);
            labelPaint.setFakeBoldText(true);
            labelPaint.setTextSize(dpF(9f));

            valPaint.setTypeface(Typeface.MONOSPACE);
            valPaint.setTextSize(dpF(9f));
            valPaint.setTextAlign(Paint.Align.RIGHT);
        }

        private float dpF(float v) {
            return v * getResources().getDisplayMetrics().density;
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float w = getWidth();
            float h = getHeight();
            if (w <= 0f || h <= 0f) return;

            float gap = dpF(6f);
            float colW = (w - gap * 2f) / 3f;
            float r = dpF(5f);

            drawChannel(canvas, 0f, colW, h, r, "CPU", cpuMs, animCpuRatio, cpuActive, COLOR_CPU);
            drawChannel(canvas, colW + gap, colW, h, r, "GPU", gpuMs, animGpuRatio, gpuActive, COLOR_GPU);
            drawChannel(canvas, (colW + gap) * 2f, colW, h, r, "NPU", npuMs, animNpuRatio, npuActive, COLOR_NPU);
        }

        private void drawChannel(Canvas canvas, float x0, float cw, float h, float r,
                                 String tag, double ms, float ratio, boolean active, int col) {
            rect.set(x0, 0.5f, x0 + cw, h - 0.5f);
            canvas.drawRoundRect(rect, r, r, bgPaint);
            canvas.drawRoundRect(rect, r, r, bezelPaint);

            // Subtle oscilloscope tick marks
            for (int t = 1; t < 4; t++) {
                float tx = x0 + cw * (t * 0.25f);
                canvas.drawLine(tx, h * 0.62f, tx, h - dpF(3f), gridPaint);
            }

            float padX = dpF(5f);
            float textY = h * 0.44f;

            // Status dot + channel label
            barPaint.setColor(col);
            barPaint.setAlpha(active ? 255 : 110);
            canvas.drawCircle(x0 + padX + dpF(2.2f), textY - dpF(3f), dpF(2.2f), barPaint);

            labelPaint.setColor(active ? col : C_TEXT_MUTED);
            canvas.drawText(tag, x0 + padX + dpF(6.5f), textY, labelPaint);

            // Tabular monospace ms readout
            valPaint.setColor(active ? Color.parseColor("#F1F5F9") : C_TEXT_MUTED);
            String valStr = ms > 0.0005 ? String.format(Locale.US, ms >= 100.0 ? "%.0fms" : "%.1fms", ms) : "--ms";
            canvas.drawText(valStr, x0 + cw - padX, textY, valPaint);

            // Animated micro-gauge bar
            float barTop = h - dpF(7.5f);
            float barBot = h - dpF(3.5f);
            float trackW = Math.max(dpF(10f), cw - padX * 2f);
            rect.set(x0 + padX, barTop, x0 + padX + trackW, barBot);
            barPaint.setColor(C_HIGHLIGHT);
            barPaint.setAlpha(200);
            canvas.drawRoundRect(rect, dpF(2f), dpF(2f), barPaint);

            float fillW = Math.max(dpF(3f), trackW * Math.max(0.05f, Math.min(1f, ratio)));
            rect.set(x0 + padX, barTop, x0 + padX + fillW, barBot);
            barPaint.setColor(col);
            barPaint.setAlpha(active ? 245 : 120);
            canvas.drawRoundRect(rect, dpF(2f), dpF(2f), barPaint);
        }
    }

    /**
     * Loads exynova_instrument_dial safely via getIdentifier() or renders a precision Canvas dial fallback.
     */
    private static final class DialThumbnailView extends ImageView {
        private final boolean hasDrawable;
        private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint tickPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint needlePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF oval = new RectF();
        private int accentColor = COLOR_TURBO;

        DialThumbnailView(Context ctx) {
            super(ctx);
            int resId = ctx.getResources().getIdentifier("exynova_instrument_dial", "drawable", ctx.getPackageName());
            if (resId != 0) {
                Bitmap bmp = BitmapFactory.decodeResource(ctx.getResources(), resId);
                if (bmp != null) {
                    setImageBitmap(bmp);
                    setScaleType(ScaleType.CENTER_CROP);
                    setClipToOutline(true);
                    GradientDrawable frame = new GradientDrawable();
                    frame.setShape(GradientDrawable.OVAL);
                    frame.setColor(C_CARD_IN);
                    frame.setStroke(2, C_HIGHLIGHT);
                    setBackground(frame);
                    hasDrawable = true;
                    return;
                }
            }
            hasDrawable = false;
            ringPaint.setStyle(Paint.Style.STROKE);
            tickPaint.setStyle(Paint.Style.STROKE);
            tickPaint.setColor(C_HIGHLIGHT);
            needlePaint.setStyle(Paint.Style.STROKE);
            needlePaint.setStrokeCap(Paint.Cap.ROUND);
        }

        void setAccentColor(int col) {
            this.accentColor = col;
            if (!hasDrawable) invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            if (hasDrawable) return;
            float w = getWidth();
            float h = getHeight();
            if (w <= 0f || h <= 0f) return;

            float cx = w * 0.5f;
            float cy = h * 0.5f;
            float r = Math.min(w, h) * 0.44f;

            ringPaint.setStyle(Paint.Style.FILL);
            ringPaint.setColor(C_CARD_IN);
            canvas.drawCircle(cx, cy, r, ringPaint);

            ringPaint.setStyle(Paint.Style.STROKE);
            ringPaint.setStrokeWidth(2f);
            ringPaint.setColor(C_BEZEL);
            canvas.drawCircle(cx, cy, r, ringPaint);

            oval.set(cx - r * 0.78f, cy - r * 0.78f, cx + r * 0.78f, cy + r * 0.78f);
            ringPaint.setStrokeWidth(2.6f);
            ringPaint.setColor(COLOR_NPU);
            canvas.drawArc(oval, 135f, 95f, false, ringPaint);
            ringPaint.setColor(COLOR_GPU);
            canvas.drawArc(oval, 232f, 95f, false, ringPaint);
            ringPaint.setColor(COLOR_CPU);
            canvas.drawArc(oval, 330f, 70f, false, ringPaint);

            needlePaint.setColor(accentColor);
            needlePaint.setStrokeWidth(2.4f);
            canvas.drawLine(cx, cy, cx + r * 0.48f, cy - r * 0.36f, needlePaint);

            ringPaint.setStyle(Paint.Style.FILL);
            ringPaint.setColor(Color.parseColor("#F1F5F9"));
            canvas.drawCircle(cx, cy, r * 0.14f, ringPaint);
        }
    }
}
