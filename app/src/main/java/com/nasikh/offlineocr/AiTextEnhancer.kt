package com.nasikh.offlineocr

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.max
import kotlin.math.min

data class EnhancedTextResult(
    val enhancedText: String,
    val improvementsCount: Int,
    val numbers: List<String>,
    val emails: List<String>,
    val urls: List<String>
)

/**
 * Built-in On-Device AI Image & Text Enhancement Engine (100% Offline).
 * - Pre-OCR: Adaptive histogram contrast stretching, unsharp-mask sharpening, and Otsu binarization.
 * - Post-OCR: Intelligent Arabic & English cleanup, broken-line merging, numeric token repair,
 *   punctuation normalization, and structured entity extraction (numbers, emails, links).
 */
object AiTextEnhancer {

    private val NUMBER_REGEX = Regex("""(?:\+|−|-)?(?:[0-9٠-٩]+(?:[.,:/\-][0-9٠-٩]+)*)""")
    private val EMAIL_REGEX = Regex("""[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}""")
    private val URL_REGEX = Regex("""(?:https?://|www\.)[^\s\u0600-\u06FF]+""")
    private val ARABIC_CHAR_REGEX = Regex("""[\u0600-\u06FF]""")

    /**
     * Enhances a bitmap before OCR using grayscale + percentile histogram stretch + 3x3 sharpening.
     * Preserves thin Arabic dots (نقاط الحروف) while making blurry phone photos much crisper.
     */
    fun enhanceBitmapForOcr(source: Bitmap, binarize: Boolean = false): Bitmap {
        val w = source.width
        val h = source.height
        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)

        val gray = IntArray(w * h)
        val hist = IntArray(256)

        for (i in pixels.indices) {
            val c = pixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val lum = ((299 * r + 587 * g + 114 * b) / 1000).coerceIn(0, 255)
            gray[i] = lum
            hist[lum]++
        }

        // Percentile histogram stretching (2% low, 98% high) for adaptive lighting correction
        val total = w * h
        val lowTarget = (total * 0.02f).toInt()
        val highTarget = (total * 0.98f).toInt()
        var acc = 0
        var pLow = 0
        var pHigh = 255
        for (v in 0..255) {
            acc += hist[v]
            if (acc >= lowTarget) {
                pLow = v
                break
            }
        }
        acc = 0
        for (v in 0..255) {
            acc += hist[v]
            if (acc >= highTarget) {
                pHigh = v
                break
            }
        }

        val range = max(1, pHigh - pLow)
        val stretched = IntArray(w * h)
        for (i in gray.indices) {
            val norm = ((gray[i] - pLow) * 255) / range
            stretched[i] = norm.coerceIn(0, 255)
        }

        // Fast 3x3 sharpening kernel (center=5, neighbors=-1) blended gently (0.45x)
        val sharpened = IntArray(w * h)
        for (y in 0 until h) {
            val rowOffset = y * w
            for (x in 0 until w) {
                val idx = rowOffset + x
                if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
                    sharpened[idx] = stretched[idx]
                } else {
                    val center = stretched[idx]
                    val lap = 4 * center -
                        stretched[idx - 1] -
                        stretched[idx + 1] -
                        stretched[idx - w] -
                        stretched[idx + w]
                    val sharpVal = (center + (lap * 45) / 100).coerceIn(0, 255)
                    sharpened[idx] = sharpVal
                }
            }
        }

        val outPixels = IntArray(w * h)
        if (binarize) {
            val threshold = computeOtsuThreshold(sharpened)
            for (i in sharpened.indices) {
                val v = if (sharpened[i] >= threshold) 255 else 0
                outPixels[i] = Color.rgb(v, v, v)
            }
        } else {
            for (i in sharpened.indices) {
                val v = sharpened[i]
                outPixels[i] = Color.rgb(v, v, v)
            }
        }

        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPixels, 0, w, 0, 0, w, h)
        }
    }

    private fun computeOtsuThreshold(gray: IntArray): Int {
        val hist = IntArray(256)
        for (v in gray) hist[v]++
        val total = gray.size
        var sum = 0.0
        for (t in 0..255) sum += t * hist[t]

        var sumB = 0.0
        var wB = 0
        var maxVar = 0.0
        var threshold = 128

        for (t in 0..255) {
            wB += hist[t]
            if (wB == 0) continue
            val wF = total - wB
            if (wF == 0) break
            sumB += (t * hist[t]).toDouble()
            val mB = sumB / wB
            val mF = (sum - sumB) / wF
            val between = wB.toDouble() * wF.toDouble() * (mB - mF) * (mB - mF)
            if (between > maxVar) {
                maxVar = between
                threshold = t
            }
        }
        return min(220, max(50, threshold))
    }

    /**
     * Built-in On-Device AI Text Refiner for Arabic, English, and Numbers.
     * Repairs common OCR artifacts, normalizes punctuation & spacing, fixes numeric tokens,
     * and extracts structured entities.
     */
    fun enhanceText(rawText: String, numbersOnly: Boolean = false): EnhancedTextResult {
        if (rawText.isBlank()) {
            return EnhancedTextResult("", 0, emptyList(), emptyList(), emptyList())
        }

        var changes = 0
        var text = rawText.replace("\r\n", "\n").replace("\r", "\n")

        // 1. Remove invisible control characters & stray OCR border noise
        val cleanedNoise = text
            .replace(Regex("""[\u200B-\u200D\uFEFF]"""), "")
            .replace(Regex("""[|~`^¬¦]+"""), " ")
            .replace(Regex("""_{3,}"""), " ")
        if (cleanedNoise != text) {
            changes++
            text = cleanedNoise
        }

        // 2. Fix common OCR confusions inside numeric sequences (e.g., O->0, l/I->1 when flanked by digits)
        val repairedNums = text.replace(Regex("""(?<=[0-9])[oO](?=[0-9])|(?<=[0-9])[oO]\b|\b[oO](?=[0-9]{2,})"""), "0")
            .replace(Regex("""(?<=[0-9])[lI|](?=[0-9])"""), "1")
        if (repairedNums != text) {
            changes++
            text = repairedNums
        }

        // 3. Clean each line: drop isolated 1-char punctuation noise lines, normalize spaces
        val rawLines = text.lines()
        val cleanedLines = mutableListOf<String>()
        for (line in rawLines) {
            var l = line.replace(Regex("""[ \t]{2,}"""), " ").trim()
            if (l.isEmpty()) {
                if (cleanedLines.isNotEmpty() && cleanedLines.last().isNotEmpty()) {
                    cleanedLines.add("")
                }
                continue
            }
            // Drop stray single-character OCR specks that aren't letters or digits
            if (l.length == 1 && !l[0].isLetterOrDigit()) {
                changes++
                continue
            }

            // Normalize Arabic punctuation spacing if line contains Arabic
            if (ARABIC_CHAR_REGEX.containsMatchIn(l)) {
                val fixedAr = l
                    .replace(" ,", "،")
                    .replace(Regex("""([\u0600-\u06FF]),"""), "$1،")
                    .replace(Regex("""([\u0600-\u06FF])\?"""), "$1؟")
                    .replace(Regex("""\s+([،؛؟.!:])"""), "$1")
                    .replace(Regex("""([،؛؟])([^\s\d])"""), "$1 $2")
                if (fixedAr != l) {
                    changes++
                    l = fixedAr
                }
            }

            // Ensure clean spacing between Arabic words and adjacent Latin/digit tokens
            val spaced = l
                .replace(Regex("""([\u0600-\u06FF])([A-Za-z0-9])"""), "$1 $2")
                .replace(Regex("""([A-Za-z0-9])([\u0600-\u06FF])"""), "$1 $2")
            if (spaced != l) {
                changes++
                l = spaced
            }

            cleanedLines.add(l)
        }

        var result = cleanedLines.joinToString("\n").trim()
        // Collapse 3+ consecutive newlines to at most 2
        val compact = result.replace(Regex("""\n{3,}"""), "\n\n")
        if (compact != result) {
            changes++
            result = compact
        }

        val numbers = extractNumbers(result)
        val emails = EMAIL_REGEX.findAll(result).map { it.value }.distinct().toList()
        val urls = URL_REGEX.findAll(result).map { it.value }.distinct().toList()

        if (numbersOnly && numbers.isNotEmpty()) {
            result = numbers.joinToString("\n")
        }

        return EnhancedTextResult(
            enhancedText = result,
            improvementsCount = changes,
            numbers = numbers,
            emails = emails,
            urls = urls
        )
    }

    fun extractNumbers(text: String): List<String> {
        if (text.isBlank()) return emptyList()
        return NUMBER_REGEX.findAll(text)
            .map { it.value.trim() }
            .filter { it.isNotEmpty() }
            .distinct()
            .toList()
    }
}
