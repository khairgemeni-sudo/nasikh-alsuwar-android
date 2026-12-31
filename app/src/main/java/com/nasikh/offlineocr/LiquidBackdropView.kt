package com.nasikh.offlineocr

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View
import android.view.animation.LinearInterpolator
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Animated Liquid Glass ambient light-orb background.
 * Softly drifts translucent electric-blue, aqua-mint, and lavender orbs behind frosted glass cards.
 */
class LiquidBackdropView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var phase = 0f
    private var darkMode = false

    private val animator = ValueAnimator.ofFloat(0f, (2.0 * PI).toFloat()).apply {
        duration = 14_000L
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener {
            phase = it.animatedValue as Float
            invalidate()
        }
    }

    fun setDarkTheme(dark: Boolean) {
        darkMode = dark
        invalidate()
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        if (!animator.isStarted) animator.start()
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

        canvas.drawColor(if (darkMode) Color.parseColor("#081020") else Color.parseColor("#E9EFF7"))

        // Orb 1: Electric Blue
        drawOrb(
            canvas,
            cx = w * (0.20f + 0.14f * cos(phase)),
            cy = h * (0.16f + 0.08f * sin(phase)),
            radius = w * 0.58f,
            centerColor = if (darkMode) Color.argb(125, 37, 99, 235) else Color.argb(75, 59, 130, 246)
        )

        // Orb 2: Luminous Mint / Cyan
        drawOrb(
            canvas,
            cx = w * (0.82f + 0.12f * sin(phase * 1.1f)),
            cy = h * (0.36f + 0.10f * cos(phase * 0.9f)),
            radius = w * 0.55f,
            centerColor = if (darkMode) Color.argb(115, 6, 182, 212) else Color.argb(85, 45, 212, 191)
        )

        // Orb 3: Iridescent Violet / Indigo
        drawOrb(
            canvas,
            cx = w * (0.45f + 0.18f * cos(phase * 0.8f + 1.4f)),
            cy = h * (0.78f + 0.09f * sin(phase * 1.2f)),
            radius = w * 0.62f,
            centerColor = if (darkMode) Color.argb(110, 99, 102, 241) else Color.argb(65, 139, 92, 246)
        )
    }

    private fun drawOrb(canvas: Canvas, cx: Float, cy: Float, radius: Float, centerColor: Int) {
        paint.shader = RadialGradient(
            cx,
            cy,
            radius,
            intArrayOf(centerColor, Color.TRANSPARENT),
            floatArrayOf(0f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawCircle(cx, cy, radius, paint)
    }
}
