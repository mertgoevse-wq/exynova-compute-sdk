package com.exynova.lab;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;
import android.view.animation.LinearInterpolator;

/**
 * Custom 60fps Canvas 3-concentric-arc orbital phase loader (CPU / GPU / NPU rings)
 * rotating at harmonic angular velocities. Replaces any stock ProgressBar.
 */
public class OrbitalPulseLoaderView extends View {
    private static final int COLOR_CPU = Color.parseColor("#F59E0B");   // Amber
    private static final int COLOR_GPU = Color.parseColor("#06B6D4");   // Cyan
    private static final int COLOR_NPU = Color.parseColor("#10B981");   // Emerald
    private static final int COLOR_TURBO = Color.parseColor("#A855F7"); // Violet
    private static final int COLOR_TRACK = Color.parseColor("#1E293B"); // Bezel track

    private final Paint trackPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint arcPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint corePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF oval = new RectF();

    private ValueAnimator phaseAnimator;
    private float phaseDeg = 0f;
    private boolean running = true;

    public OrbitalPulseLoaderView(Context context) {
        super(context);
        trackPaint.setStyle(Paint.Style.STROKE);
        trackPaint.setColor(COLOR_TRACK);

        arcPaint.setStyle(Paint.Style.STROKE);
        arcPaint.setStrokeCap(Paint.Cap.ROUND);

        corePaint.setStyle(Paint.Style.FILL);
        corePaint.setColor(COLOR_TURBO);
    }

    private float dp(float v) {
        return v * getResources().getDisplayMetrics().density;
    }

    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        int def = Math.round(dp(28f));
        int w = resolveSize(def, widthMeasureSpec);
        int h = resolveSize(def, heightMeasureSpec);
        int s = Math.min(w, h);
        setMeasuredDimension(s, s);
    }

    public void setActive(boolean active) {
        this.running = active;
        if (active && getVisibility() == VISIBLE && isAttachedToWindow()) {
            startAnim();
        } else {
            stopAnim();
        }
        invalidate();
    }

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        if (running && getVisibility() == VISIBLE) {
            startAnim();
        }
    }

    @Override
    protected void onDetachedFromWindow() {
        stopAnim();
        super.onDetachedFromWindow();
    }

    @Override
    protected void onVisibilityChanged(View changedView, int visibility) {
        super.onVisibilityChanged(changedView, visibility);
        if (visibility == VISIBLE && running && isAttachedToWindow()) {
            startAnim();
        } else {
            stopAnim();
        }
    }

    private void startAnim() {
        if (phaseAnimator != null && phaseAnimator.isRunning()) return;
        phaseAnimator = ValueAnimator.ofFloat(0f, 3600f);
        phaseAnimator.setDuration(12000L);
        phaseAnimator.setRepeatCount(ValueAnimator.INFINITE);
        phaseAnimator.setInterpolator(new LinearInterpolator());
        phaseAnimator.addUpdateListener(anim -> {
            phaseDeg = (float) anim.getAnimatedValue();
            invalidate();
        });
        phaseAnimator.start();
    }

    private void stopAnim() {
        if (phaseAnimator != null) {
            phaseAnimator.cancel();
            phaseAnimator = null;
        }
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth();
        float h = getHeight();
        if (w <= 0f || h <= 0f) return;

        float cx = w * 0.5f;
        float cy = h * 0.5f;
        float maxR = Math.min(w, h) * 0.45f;
        float stroke = Math.max(dp(1.6f), maxR * 0.14f);

        trackPaint.setStrokeWidth(Math.max(1f, stroke * 0.55f));
        arcPaint.setStrokeWidth(stroke);

        // 1. Outer orbital ring: CPU (Amber, 1.0x harmonic)
        float rOuter = maxR - stroke * 0.5f;
        oval.set(cx - rOuter, cy - rOuter, cx + rOuter, cy + rOuter);
        canvas.drawOval(oval, trackPaint);
        arcPaint.setColor(COLOR_CPU);
        canvas.drawArc(oval, phaseDeg % 360f, 118f, false, arcPaint);

        // 2. Middle orbital ring: GPU (Cyan, -1.618x golden counter-rotation)
        float rMid = rOuter * 0.69f;
        oval.set(cx - rMid, cy - rMid, cx + rMid, cy + rMid);
        canvas.drawOval(oval, trackPaint);
        arcPaint.setColor(COLOR_GPU);
        float gpuStart = (-phaseDeg * 1.618f + 90f) % 360f;
        canvas.drawArc(oval, gpuStart, 138f, false, arcPaint);

        // 3. Inner orbital ring: NPU (Emerald, +2.414x silver-ratio harmonic)
        float rInner = rOuter * 0.40f;
        oval.set(cx - rInner, cy - rInner, cx + rInner, cy + rInner);
        canvas.drawOval(oval, trackPaint);
        arcPaint.setColor(COLOR_NPU);
        float npuStart = (phaseDeg * 2.414f + 210f) % 360f;
        canvas.drawArc(oval, npuStart, 152f, false, arcPaint);

        // Core harmonic pulse dot
        float pulse = 0.72f + 0.28f * (float) Math.sin(Math.toRadians(phaseDeg * 3.0f));
        corePaint.setAlpha(Math.round(180 + 75 * pulse));
        canvas.drawCircle(cx, cy, Math.max(dp(1.5f), maxR * 0.11f * pulse), corePaint);
    }
}
