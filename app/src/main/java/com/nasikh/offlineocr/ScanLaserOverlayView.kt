package com.nasikh.offlineocr

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View
import android.view.animation.AccelerateDecelerateInterpolator

/**
 * Animated glowing cyan laser sweep overlay displayed while the AI model scans a photo.
 */
class ScanLaserOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var progress = 0f
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#38BDF8")
        strokeWidth = 6f
    }
    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)

    private val animator = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 1400L
        repeatCount = ValueAnimator.INFINITE
        repeatMode = ValueAnimator.REVERSE
        interpolator = AccelerateDecelerateInterpolator()
        addUpdateListener {
            progress = it.animatedValue as Float
            invalidate()
        }
    }

    fun startScanning() {
        visibility = VISIBLE
        if (!animator.isStarted) animator.start()
    }

    fun stopScanning() {
        animator.cancel()
        visibility = GONE
    }

    override fun onDetachedFromWindow() {
        animator.cancel()
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        val y = h * (0.08f + 0.84f * progress)
        val bandH = 85f

        glowPaint.shader = LinearGradient(
            0f,
            y - bandH,
            0f,
            y + bandH,
            intArrayOf(
                Color.TRANSPARENT,
                Color.argb(120, 56, 189, 248),
                Color.argb(165, 99, 102, 241),
                Color.TRANSPARENT
            ),
            floatArrayOf(0f, 0.45f, 0.55f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawRect(0f, y - bandH, w, y + bandH, glowPaint)
        canvas.drawLine(0f, y, w, y, linePaint)
    }
}
