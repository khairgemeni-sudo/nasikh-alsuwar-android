package com.nasikh.offlineocr

import android.graphics.Bitmap
import android.graphics.Rect
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlin.coroutines.resume

data class MlKitWord(
    val text: String,
    val box: Rect,
    val confidence: Float,
    val lineIndex: Int,
    val angle: Float
)

data class MlKitLineCandidate(
    val text: String,
    val box: Rect,
    val confidence: Float,
    val angle: Float
)

data class MlKitScanResult(
    val words: List<MlKitWord>,
    val allLines: List<MlKitLineCandidate>
)

/**
 * 100% Offline Bundled Google ML Kit Scene-Text Engine (Latin & Digits).
 * Finds text boxes on dark, gradient, colored, and rotated app UI screens
 * just like Google Lens, and also surfaces candidate line boxes so Tesseract
 * can rescue Arabic text inside colored buttons/cards.
 */
class MlKitOfflineRecognizer {

    private val recognizer: TextRecognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    suspend fun scan(bitmap: Bitmap): MlKitScanResult = suspendCancellableCoroutine { cont ->
        val inputImage = try {
            InputImage.fromBitmap(bitmap, 0)
        } catch (_: Exception) {
            if (cont.isActive) cont.resume(MlKitScanResult(emptyList(), emptyList()))
            return@suspendCancellableCoroutine
        }

        recognizer.process(inputImage)
            .addOnSuccessListener { visionText ->
                val words = mutableListOf<MlKitWord>()
                val allLines = mutableListOf<MlKitLineCandidate>()
                var lineIdx = 0

                for (block in visionText.textBlocks) {
                    for (line in block.lines) {
                        val lineBox = line.boundingBox ?: continue
                        val lineText = line.text.trim()
                        if (lineText.isEmpty() || lineBox.width() < 4 || lineBox.height() < 4) {
                            continue
                        }
                        val lineConf = (line.confidence as Float?) ?: 0.80f
                        val lineAngle = (line.angle as Float?) ?: 0f

                        allLines.add(
                            MlKitLineCandidate(
                                text = lineText,
                                box = Rect(lineBox),
                                confidence = lineConf,
                                angle = lineAngle
                            )
                        )

                        for (element in line.elements) {
                            val elBox = element.boundingBox ?: continue
                            val elText = element.text.trim()
                            if (elText.isEmpty() || elBox.width() < 4 || elBox.height() < 4) {
                                continue
                            }
                            val elConf = (element.confidence as Float?) ?: lineConf
                            words.add(
                                MlKitWord(
                                    text = elText,
                                    box = Rect(elBox),
                                    confidence = elConf,
                                    lineIndex = lineIdx,
                                    angle = lineAngle
                                )
                            )
                        }
                        lineIdx++
                    }
                }

                if (cont.isActive) {
                    cont.resume(MlKitScanResult(words = words, allLines = allLines))
                }
            }
            .addOnFailureListener {
                if (cont.isActive) {
                    cont.resume(MlKitScanResult(emptyList(), emptyList()))
                }
            }
    }

    fun close() {
        runCatching { recognizer.close() }
    }

    companion object {
        private val NUMERIC_OR_CODE_CHARS = Regex("""^[0-9٠-٩.,:+\-/()%$#€£¥@A-Za-z_]+$""")

        /**
         * Filters out low-confidence Latin hallucinations produced when the Latin ML Kit
         * model sees Arabic calligraphy, while keeping accurate English words, UI labels,
         * phone numbers, prices, emails, URLs, and short badges ("5", "4K", "99%").
         */
        fun isReliableLatinOrNumeric(
            text: String,
            confidence: Float,
            enBigramScore: Float
        ): Boolean {
            val trimmed = text.trim()
            if (trimmed.isEmpty()) return false
            val noSpace = trimmed.filter { !it.isWhitespace() }
            if (noSpace.isEmpty()) return false

            val digits = noSpace.count { it.isDigit() || it in '٠'..'٩' }
            val latin = noSpace.count { it in 'a'..'z' || it in 'A'..'Z' }
            val symbols = noSpace.length - digits - latin

            // Numeric / price / phone / date / code / badge (e.g., 4K, 99%, $12, 0501234567)
            if (digits > 0 && NUMERIC_OR_CODE_CHARS.matches(noSpace)) {
                val symbolRatio = symbols.toFloat() / noSpace.length
                if (symbolRatio <= 0.45f && confidence >= 0.45f) {
                    return true
                }
            }

            // Email / URL-like token
            if ((noSpace.contains("@") || noSpace.contains(".com", ignoreCase = true) ||
                    noSpace.contains("http", ignoreCase = true) || noSpace.contains("www.", ignoreCase = true)) &&
                latin >= 3 && confidence >= 0.50f
            ) {
                return true
            }

            // Clean English / Latin word (reject weird symbol spam & low-conf Arabic hallucinations)
            if (latin > 0) {
                val symbolRatio = symbols.toFloat() / noSpace.length
                if (symbolRatio > 0.30f) return false
                if (confidence >= 0.60f && (latin >= 2 || digits > 0 || noSpace == "I" || noSpace == "A")) {
                    return true
                }
                if (enBigramScore >= 0.45f && confidence >= 0.50f && latin >= 2) {
                    return true
                }
            }

            return false
        }
    }
}
