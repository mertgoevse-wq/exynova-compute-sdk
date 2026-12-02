package com.exynova.lab;

import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.view.MotionEvent;
import android.view.View;
import android.view.animation.PathInterpolator;

/**
 * Pure Android SDK Material-Motion helpers for the ExyNova Precision Hardware Instrument UI.
 */
public final class MotionAnimator {
    public static final PathInterpolator EMPHASIZED_INTERPOLATOR =
            new PathInterpolator(0.2f, 0.0f, 0.0f, 1.0f);

    private MotionAnimator() {}

    private static float dp(View v, float dp) {
        return dp * v.getResources().getDisplayMetrics().density;
    }

    /**
     * Smooth Shared-Axis X/Z transition between top-level tab views.
     */
    public static void transitionTab(View fromView, View toView, int fromIdx, int toIdx) {
        if (toView == null) return;
        if (fromView == toView) {
            toView.animate().cancel();
            toView.setVisibility(View.VISIBLE);
            toView.setAlpha(1f);
            toView.setTranslationX(0f);
            toView.setScaleX(1f);
            toView.setScaleY(1f);
            return;
        }

        final int dir = (toIdx >= fromIdx) ? 1 : -1;
        final float enterShift = dp(toView, 22f) * dir;
        final float exitShift = dp(toView, 16f) * -dir;

        if (fromView != null && fromView.getVisibility() == View.VISIBLE) {
            fromView.animate().cancel();
            fromView.animate()
                    .alpha(0f)
                    .translationX(exitShift)
                    .scaleX(0.985f)
                    .scaleY(0.985f)
                    .setDuration(150L)
                    .setInterpolator(EMPHASIZED_INTERPOLATOR)
                    .setListener(new AnimatorListenerAdapter() {
                        @Override
                        public void onAnimationEnd(Animator animation) {
                            fromView.setVisibility(View.GONE);
                            fromView.setAlpha(1f);
                            fromView.setTranslationX(0f);
                            fromView.setScaleX(1f);
                            fromView.setScaleY(1f);
                            fromView.animate().setListener(null);
                        }
                    })
                    .start();
        } else if (fromView != null) {
            fromView.setVisibility(View.GONE);
        }

        toView.animate().cancel();
        toView.animate().setListener(null);
        toView.setVisibility(View.VISIBLE);
        toView.setAlpha(0f);
        toView.setTranslationX(enterShift);
        toView.setScaleX(0.985f);
        toView.setScaleY(0.985f);
        toView.animate()
                .alpha(1f)
                .translationX(0f)
                .scaleX(1f)
                .scaleY(1f)
                .setDuration(240L)
                .setInterpolator(EMPHASIZED_INTERPOLATOR)
                .start();
    }

    /**
     * Staggered fade + upward lift entrance for instrument cards and matrix rows.
     */
    public static void animateCardEntrance(View card, int index) {
        if (card == null) return;
        card.animate().cancel();
        card.setAlpha(0f);
        card.setTranslationY(dp(card, 14f));
        long delay = Math.min(Math.max(0, index) * 45L, 270L);
        card.animate()
                .alpha(1f)
                .translationY(0f)
                .setStartDelay(delay)
                .setDuration(250L)
                .setInterpolator(EMPHASIZED_INTERPOLATOR)
                .start();
    }

    /**
     * Tactile pop-in for incoming user & assistant chat bubbles.
     */
    public static void animateBubblePopIn(View bubble, boolean isUser) {
        if (bubble == null) return;
        bubble.animate().cancel();
        bubble.setAlpha(0f);
        bubble.setTranslationY(dp(bubble, 10f));
        bubble.setTranslationX(dp(bubble, isUser ? 10f : -10f));
        bubble.setScaleX(0.97f);
        bubble.setScaleY(0.97f);
        bubble.animate()
                .alpha(1f)
                .translationY(0f)
                .translationX(0f)
                .scaleX(1f)
                .scaleY(1f)
                .setDuration(190L)
                .setInterpolator(EMPHASIZED_INTERPOLATOR)
                .start();
    }

    /**
     * Attaches subtle 0.97f tactile press scale feedback without consuming click events.
     */
    public static void attachTactilePress(View target) {
        if (target == null) return;
        target.setOnTouchListener((v, event) -> {
            int action = event.getActionMasked();
            if (action == MotionEvent.ACTION_DOWN) {
                v.animate().cancel();
                v.animate()
                        .scaleX(0.97f)
                        .scaleY(0.97f)
                        .setDuration(75L)
                        .setInterpolator(EMPHASIZED_INTERPOLATOR)
                        .start();
            } else if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
                v.animate().cancel();
                v.animate()
                        .scaleX(1f)
                        .scaleY(1f)
                        .setDuration(130L)
                        .setInterpolator(EMPHASIZED_INTERPOLATOR)
                        .start();
            }
            return false;
        });
    }
}
