package com.nasikh.offlineocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import com.googlecode.tesseract.android.TessBaseAPI
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

enum class OcrMode(val tessLang: String, val numbersOnly: Boolean = false) {
    BOTH("ara+eng"),
    ARABIC("ara"),
    ENGLISH("eng"),
    NUMBERS("eng", numbersOnly = true)
}

data class OcrResult(
    val text: String,
    val confidence: Int
)

class OfflineOcrEngine(private val context: Context) {

    private val dataPath: File = File(context.filesDir, "tesseract")
    private val tessDataDir: File = File(dataPath, "tessdata")
    private val modelFiles = listOf("ara.traineddata", "eng.traineddata")

    suspend fun ensureModelsReady() = withContext(Dispatchers.IO) {
        if (!tessDataDir.exists()) {
            tessDataDir.mkdirs()
        }
        for (fileName in modelFiles) {
            val outFile = File(tessDataDir, fileName)
            if (!outFile.exists() || outFile.length() == 0L) {
                context.assets.open("tessdata/$fileName").use { input ->
                    FileOutputStream(outFile).use { output ->
                        input.copyTo(output)
                    }
                }
            }
        }
    }

    suspend fun recognize(
        source: Bitmap,
        rotationDegrees: Float,
        enhance: Boolean,
        mode: OcrMode
    ): OcrResult = withContext(Dispatchers.Default) {
        ensureModelsReady()

        val processed = preprocessBitmap(source, rotationDegrees, enhance)
        val tess = TessBaseAPI()
        try {
            val initialized = tess.init(dataPath.absolutePath, mode.tessLang)
            if (!initialized) {
                throw IllegalStateException("تعذّرت تهيئة محرك القراءة المحلي")
            }

            if (mode.numbersOnly) {
                tess.setVariable(
                    TessBaseAPI.VAR_CHAR_WHITELIST,
                    "0123456789.,-+:/() "
                )
            } else {
                tess.setVariable("preserve_interword_spaces", "1")
            }

            tess.setImage(processed)
            val text = (tess.utF8Text ?: "").trim()
            val confidence = tess.meanConfidence()
            OcrResult(text = text, confidence = confidence)
        } finally {
            tess.recycle()
            if (processed !== source && !processed.isRecycled) {
                processed.recycle()
            }
        }
    }

    private fun preprocessBitmap(
        source: Bitmap,
        rotationDegrees: Float,
        enhance: Boolean
    ): Bitmap {
        val matrix = Matrix()
        val maxDim = maxOf(source.width, source.height)
        val scale = when {
            maxDim < 1000 -> minOf(2.0f, 1300f / maxDim)
            maxDim > 2200 -> 2200f / maxDim
            else -> 1.0f
        }
        if (scale != 1.0f) {
            matrix.postScale(scale, scale)
        }
        if (rotationDegrees != 0f) {
            matrix.postRotate(rotationDegrees)
        }

        val transformed = Bitmap.createBitmap(
            source, 0, 0, source.width, source.height, matrix, true
        )

        if (!enhance) {
            return transformed
        }

        val enhanced = Bitmap.createBitmap(
            transformed.width,
            transformed.height,
            Bitmap.Config.ARGB_8888
        )
        val canvas = Canvas(enhanced)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        // Grayscale + gentle contrast boost to keep Arabic dots crisp
        val grayMatrix = ColorMatrix().apply { setSaturation(0f) }
        val contrast = 1.32f
        val translate = (-0.5f * contrast + 0.5f) * 255f
        val contrastMatrix = ColorMatrix(
            floatArrayOf(
                contrast, 0f, 0f, 0f, translate,
                0f, contrast, 0f, 0f, translate,
                0f, 0f, contrast, 0f, translate,
                0f, 0f, 0f, 1f, 0f
            )
        )
        grayMatrix.postConcat(contrastMatrix)
        paint.colorFilter = ColorMatrixColorFilter(grayMatrix)
        canvas.drawBitmap(transformed, 0f, 0f, paint)

        if (transformed !== source && !transformed.isRecycled) {
            transformed.recycle()
        }
        return enhanced
    }

    companion object {
        private val NUMBER_REGEX = Regex("""(?:\+|−|-)?(?:[0-9٠-٩]+(?:[.,:/\-][0-9٠-٩]+)*)""")
        private const val ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
        private const val WESTERN_DIGITS = "0123456789"

        fun extractNumbers(text: String): List<String> {
            if (text.isBlank()) return emptyList()
            return NUMBER_REGEX.findAll(text)
                .map { it.value.trim() }
                .filter { it.isNotEmpty() }
                .distinct()
                .toList()
        }

        fun toggleDigits(text: String): Pair<String, Boolean> {
            val hasArabic = text.any { it in ARABIC_DIGITS }
            val converted = if (hasArabic) {
                text.map { ch ->
                    val idx = ARABIC_DIGITS.indexOf(ch)
                    if (idx >= 0) WESTERN_DIGITS[idx] else ch
                }.joinToString("")
            } else {
                text.map { ch ->
                    val idx = WESTERN_DIGITS.indexOf(ch)
                    if (idx >= 0) ARABIC_DIGITS[idx] else ch
                }.joinToString("")
            }
            return Pair(converted, hasArabic)
        }
    }
}
