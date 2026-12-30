package com.nasikh.offlineocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Interactive full-screen overlay that displays a frozen in-memory screenshot
 * and lets the user drag a selection rectangle to OCR a specific region.
 */
class SelectionOverlayView(
    context: Context,
    private val screenshot: Bitmap,
    private val onSelectionChanged: (hasSelection: Boolean) -> Unit
) : View(context) {

    private val dimPaint = Paint().apply {
        color = Color.argb(135, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#14B8A6")
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }

    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }

    private var startX = 0f
    private var startY = 0f
    private val selectionRect = RectF()
    private var hasSelection = false

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        // Draw frozen screen bitmap to fill view
        val destRect = Rect(0, 0, width, height)
        canvas.drawBitmap(screenshot, null, destRect, null)

        if (!hasSelection) {
            canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), dimPaint)
            return
        }

        // Dim areas outside the selection box
        canvas.drawRect(0f, 0f, width.toFloat(), selectionRect.top, dimPaint)
        canvas.drawRect(0f, selectionRect.bottom, width.toFloat(), height.toFloat(), dimPaint)
        canvas.drawRect(0f, selectionRect.top, selectionRect.left, selectionRect.bottom, dimPaint)
        canvas.drawRect(selectionRect.right, selectionRect.top, width.toFloat(), selectionRect.bottom, dimPaint)

        // Draw selection border & corner dots
        canvas.drawRect(selectionRect, borderPaint)
        val r = 10f
        canvas.drawCircle(selectionRect.left, selectionRect.top, r, cornerPaint)
        canvas.drawCircle(selectionRect.right, selectionRect.top, r, cornerPaint)
        canvas.drawCircle(selectionRect.left, selectionRect.bottom, r, cornerPaint)
        canvas.drawCircle(selectionRect.right, selectionRect.bottom, r, cornerPaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.action) {
            MotionEvent.ACTION_DOWN -> {
                startX = event.x.coerceIn(0f, width.toFloat())
                startY = event.y.coerceIn(0f, height.toFloat())
                selectionRect.set(startX, startY, startX, startY)
                hasSelection = false
                onSelectionChanged(false)
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                val curX = event.x.coerceIn(0f, width.toFloat())
                val curY = event.y.coerceIn(0f, height.toFloat())
                selectionRect.set(
                    min(startX, curX),
                    min(startY, curY),
                    max(startX, curX),
                    max(startY, curY)
                )
                hasSelection = abs(curX - startX) > 24f && abs(curY - startY) > 24f
                onSelectionChanged(hasSelection)
                invalidate()
                return true
            }

            MotionEvent.ACTION_UP -> {
                val curX = event.x.coerceIn(0f, width.toFloat())
                val curY = event.y.coerceIn(0f, height.toFloat())
                selectionRect.set(
                    min(startX, curX),
                    min(startY, curY),
                    max(startX, curX),
                    max(startY, curY)
                )
                hasSelection = abs(curX - startX) > 24f && abs(curY - startY) > 24f
                onSelectionChanged(hasSelection)
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    /**
     * Returns a cropped copy of the screenshot matching the selected rectangle,
     * mapped accurately to the screenshot's pixel dimensions.
     */
    fun getSelectedBitmap(): Bitmap? {
        if (!hasSelection || width == 0 || height == 0) return null
        val scaleX = screenshot.width.toFloat() / width.toFloat()
        val scaleY = screenshot.height.toFloat() / height.toFloat()

        val left = (selectionRect.left * scaleX).toInt().coerceIn(0, screenshot.width - 1)
        val top = (selectionRect.top * scaleY).toInt().coerceIn(0, screenshot.height - 1)
        val right = (selectionRect.right * scaleX).toInt().coerceIn(left + 1, screenshot.width)
        val bottom = (selectionRect.bottom * scaleY).toInt().coerceIn(top + 1, screenshot.height)

        return Bitmap.createBitmap(screenshot, left, top, right - left, bottom - top)
    }
}
