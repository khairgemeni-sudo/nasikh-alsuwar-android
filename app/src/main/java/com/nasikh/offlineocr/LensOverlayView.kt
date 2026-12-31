package com.nasikh.offlineocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs

/**
 * Google-Lens-style interactive word-level overlay view in Liquid Glass style.
 * - Single tap any highlighted word/number to select or deselect it immediately.
 * - Double tap any word to select or deselect the entire line.
 * - Drag across multiple words/lines to sweep-select them together.
 * - Always returns selected text in natural BiDi reading order.
 */
class LensOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var sourceBitmap: Bitmap? = null
    private var blocks: List<OcrTextBlock> = emptyList()
    private var ocrWidth: Int = 1
    private var ocrHeight: Int = 1
    private var fillViewMode: Boolean = false

    private val selectedIds = LinkedHashSet<Int>()
    private val mappedRects = mutableListOf<RectF>()
    private val imageDestRect = RectF()

    var onSelectionChanged: ((List<OcrTextBlock>) -> Unit)? = null
    var onEmptyTap: (() -> Unit)? = null

    private val unselectedFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(72, 255, 255, 255)
        style = Paint.Style.FILL
    }

    private val unselectedStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = dp(1.4f)
    }

    private val selectedFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(145, 37, 99, 235)
        style = Paint.Style.FILL
    }

    private val selectedStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#7DD3FC")
        style = Paint.Style.STROKE
        strokeWidth = dp(2.4f)
    }

    private val dimScrimPaint = Paint().apply {
        color = Color.argb(36, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val cornerRadius = dp(6f)
    private val touchPad = dp(6f)

    private var downX = 0f
    private var downY = 0f
    private var isDraggingSelection = false
    private val dragVisitedIds = HashSet<Int>()
    private var lastTapBlockId = -1
    private var lastTapTimeMs = 0L

    fun setImageAndBlocks(
        bitmap: Bitmap?,
        detectedBlocks: List<OcrTextBlock>,
        imageWidth: Int,
        imageHeight: Int,
        fillView: Boolean = false
    ) {
        sourceBitmap = bitmap
        blocks = detectedBlocks
        ocrWidth = imageWidth.coerceAtLeast(1)
        ocrHeight = imageHeight.coerceAtLeast(1)
        fillViewMode = fillView
        selectedIds.clear()
        recomputeMappedRects()
        invalidate()
        notifySelectionChanged()
    }

    fun setImageOnly(bitmap: Bitmap?) {
        sourceBitmap = bitmap
        blocks = emptyList()
        selectedIds.clear()
        recomputeMappedRects()
        invalidate()
    }

    fun selectAll() {
        selectedIds.clear()
        blocks.forEach { selectedIds.add(it.id) }
        invalidate()
        notifySelectionChanged()
    }

    fun clearSelection() {
        selectedIds.clear()
        invalidate()
        notifySelectionChanged()
    }

    fun isAllSelected(): Boolean = blocks.isNotEmpty() && selectedIds.size == blocks.size

    fun getSelectedBlocks(): List<OcrTextBlock> =
        blocks.filter { it.id in selectedIds }

    fun getSelectedText(): String =
        OfflineOcrEngine.reconstructReadingOrder(getSelectedBlocks())

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        recomputeMappedRects()
    }

    private fun recomputeMappedRects() {
        mappedRects.clear()
        val bmp = sourceBitmap ?: return
        if (width <= 0 || height <= 0 || bmp.width <= 0 || bmp.height <= 0) return

        if (fillViewMode) {
            imageDestRect.set(0f, 0f, width.toFloat(), height.toFloat())
        } else {
            val viewAspect = width.toFloat() / height.toFloat()
            val bmpAspect = bmp.width.toFloat() / bmp.height.toFloat()
            if (bmpAspect > viewAspect) {
                val drawH = width / bmpAspect
                val top = (height - drawH) / 2f
                imageDestRect.set(0f, top, width.toFloat(), top + drawH)
            } else {
                val drawW = height * bmpAspect
                val left = (width - drawW) / 2f
                imageDestRect.set(left, 0f, left + drawW, height.toFloat())
            }
        }

        val scaleX = imageDestRect.width() / ocrWidth.toFloat()
        val scaleY = imageDestRect.height() / ocrHeight.toFloat()
        val pad = dp(2.0f)

        for (block in blocks) {
            val left = (imageDestRect.left + block.box.left * scaleX - pad)
                .coerceIn(imageDestRect.left, imageDestRect.right)
            val top = (imageDestRect.top + block.box.top * scaleY - pad)
                .coerceIn(imageDestRect.top, imageDestRect.bottom)
            val right = (imageDestRect.left + block.box.right * scaleX + pad)
                .coerceIn(left + dp(6f), imageDestRect.right)
            val bottom = (imageDestRect.top + block.box.bottom * scaleY + pad)
                .coerceIn(top + dp(6f), imageDestRect.bottom)
            mappedRects.add(RectF(left, top, right, bottom))
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val bmp = sourceBitmap ?: return
        if (bmp.isRecycled) return

        if (imageDestRect.isEmpty) {
            recomputeMappedRects()
        }

        canvas.drawBitmap(bmp, null, imageDestRect, null)

        if (blocks.isEmpty()) return

        canvas.drawRect(imageDestRect, dimScrimPaint)

        for (i in blocks.indices) {
            if (i >= mappedRects.size) break
            val rect = mappedRects[i]
            val selected = blocks[i].id in selectedIds
            if (selected) {
                canvas.drawRoundRect(rect, cornerRadius, cornerRadius, selectedFillPaint)
                canvas.drawRoundRect(rect, cornerRadius, cornerRadius, selectedStrokePaint)
            } else {
                canvas.drawRoundRect(rect, cornerRadius, cornerRadius, unselectedFillPaint)
                canvas.drawRoundRect(rect, cornerRadius, cornerRadius, unselectedStrokePaint)
            }
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (sourceBitmap == null) return super.onTouchEvent(event)
        if (blocks.isEmpty()) {
            if (event.action == MotionEvent.ACTION_UP) {
                onEmptyTap?.invoke()
            }
            return true
        }

        when (event.action) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                downX = event.x
                downY = event.y
                isDraggingSelection = false
                dragVisitedIds.clear()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                if (abs(event.x - downX) > dp(10f) || abs(event.y - downY) > dp(10f)) {
                    isDraggingSelection = true
                    val hitIdx = findHitBlockIndex(event.x, event.y)
                    if (hitIdx >= 0) {
                        val id = blocks[hitIdx].id
                        if (dragVisitedIds.add(id) && selectedIds.add(id)) {
                            performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                            invalidate()
                            notifySelectionChanged()
                        }
                    }
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                if (!isDraggingSelection) {
                    val hitIdx = findHitBlockIndex(event.x, event.y)
                    if (hitIdx >= 0) {
                        val tapped = blocks[hitIdx]
                        val now = SystemClock.uptimeMillis()
                        performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)

                        if (tapped.id == lastTapBlockId && (now - lastTapTimeMs) <= 320L) {
                            // Double-tap: select/toggle entire line
                            val lineIds = blocks.filter { it.lineGroupId == tapped.lineGroupId }.map { it.id }
                            val allLineSelected = lineIds.all { it in selectedIds }
                            if (allLineSelected) {
                                selectedIds.removeAll(lineIds.toSet())
                            } else {
                                selectedIds.addAll(lineIds)
                            }
                            lastTapBlockId = -1
                            lastTapTimeMs = 0L
                        } else {
                            // Single tap: toggle word/number capsule
                            if (!selectedIds.remove(tapped.id)) {
                                selectedIds.add(tapped.id)
                            }
                            lastTapBlockId = tapped.id
                            lastTapTimeMs = now
                        }
                        invalidate()
                        notifySelectionChanged()
                    }
                }
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun findHitBlockIndex(x: Float, y: Float): Int {
        for (i in mappedRects.indices) {
            if (mappedRects[i].contains(x, y)) return i
        }
        for (i in mappedRects.indices) {
            val r = mappedRects[i]
            if (x >= r.left - touchPad && x <= r.right + touchPad &&
                y >= r.top - touchPad && y <= r.bottom + touchPad
            ) {
                return i
            }
        }
        return -1
    }

    private fun notifySelectionChanged() {
        onSelectionChanged?.invoke(getSelectedBlocks())
    }

    private fun dp(value: Float): Float =
        value * resources.displayMetrics.density
}
