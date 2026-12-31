package com.nasikh.offlineocr

import android.annotation.SuppressLint
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator

/**
 * Interactive spring-physics touch feedback & smooth entrance animations
 * so every button and Liquid Glass card feels alive and responsive.
 */
object MotionEffects {

    @SuppressLint("ClickableViewAccessibility")
    fun applyLiquidSpring(view: View, pressedScale: Float = 0.94f) {
        view.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                    v.animate()
                        .scaleX(pressedScale)
                        .scaleY(pressedScale)
                        .alpha(0.92f)
                        .setDuration(110L)
                        .setInterpolator(DecelerateInterpolator())
                        .start()
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    v.animate()
                        .scaleX(1f)
                        .scaleY(1f)
                        .alpha(1f)
                        .setDuration(240L)
                        .setInterpolator(OvershootInterpolator(2.2f))
                        .start()
                }
            }
            false // Keep normal click listeners working
        }
    }

    fun animateEntrance(view: View, delayMs: Long = 0L, translateYDp: Float = 26f) {
        val px = translateYDp * view.resources.displayMetrics.density
        view.alpha = 0f
        view.translationY = px
        view.animate()
            .alpha(1f)
            .translationY(0f)
            .setStartDelay(delayMs)
            .setDuration(480L)
            .setInterpolator(DecelerateInterpolator(1.8f))
            .start()
    }

    fun pulsePop(view: View) {
        view.animate()
            .scaleX(1.06f)
            .scaleY(1.06f)
            .setDuration(140L)
            .withEndAction {
                view.animate()
                    .scaleX(1f)
                    .scaleY(1f)
                    .setDuration(220L)
                    .setInterpolator(OvershootInterpolator(2f))
                    .start()
            }
            .start()
    }
}
