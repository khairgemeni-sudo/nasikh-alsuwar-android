package com.nasikh.offlineocr

import android.graphics.Bitmap

/**
 * Holds a single transient Bitmap in RAM only (never written to storage or gallery).
 */
object InMemoryImageStore {
    @Volatile
    private var pendingBitmap: Bitmap? = null

    fun put(bitmap: Bitmap) {
        pendingBitmap?.let { old ->
            if (old !== bitmap && !old.isRecycled) {
                old.recycle()
            }
        }
        pendingBitmap = bitmap
    }

    fun consume(): Bitmap? {
        val bmp = pendingBitmap
        pendingBitmap = null
        return bmp
    }

    fun clear() {
        pendingBitmap?.let { old ->
            if (!old.isRecycled) old.recycle()
        }
        pendingBitmap = null
    }
}
