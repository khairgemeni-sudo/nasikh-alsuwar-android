package com.nasikh.offlineocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

enum class VisionStrategy(val arabicLabel: String) {
    CLEAN_DOCUMENT("مستند واضح"),
    DARK_MODE_SCREENSHOT("شاشة داكنة (عكس ذكي)"),
    LOW_LIGHT_CAMERA("إضاءة منخفضة (تفتيح ذكي)"),
    BLURRY_SMALL_TEXT("نص دقيق/ضبابي (توضيح فائق)"),
    NOISY_PAPER_PHOTO("ورقة/ضوضاء (تنقية ذكية)"),
    MIXED_UI_SCREENSHOT("شاشة تطبيق (تحليل مزدوج)")
}

data class VisionPrediction(
    val strategy: VisionStrategy,
    val confidence: Float
)

data class NeuralTextReport(
    val validBlocks: List<OcrTextBlock>,
    val removedNoiseCount: Int,
    val enhancedText: String,
    val improvementsCount: Int
)

/**
 * On-Device Deep Neural Network Inference Engine (Nasikh-Offline-AI-v3).
 * Runs 2-hidden-layer VisionStrategyMLP (10->32->16->6), TextQualityMLP (10->24->12->2),
 * and expanded Arabic/English Bigram LM + OCR repair dictionary 100% offline.
 */
class OfflineNeuralAiModel(context: Context) {

    private class DenseLayer(
        val w: Array<FloatArray>,
        val b: FloatArray
    )

    private class DeepNeuralMlp(private val layers: List<DenseLayer>) {
        fun predict(input: FloatArray): Pair<Int, FloatArray> {
            var cur = input
            for (idx in layers.indices) {
                val layer = layers[idx]
                val out = FloatArray(layer.b.size)
                val isLast = (idx == layers.lastIndex)
                for (o in layer.b.indices) {
                    var sum = layer.b[o]
                    val row = layer.w[o]
                    for (i in cur.indices) {
                        sum += row[i] * cur[i]
                    }
                    out[o] = if (!isLast && sum < 0f) 0f else sum
                }
                cur = out
            }

            var maxLogit = Float.NEGATIVE_INFINITY
            for (v in cur) if (v > maxLogit) maxLogit = v
            val probs = FloatArray(cur.size)
            var expSum = 0f
            for (o in cur.indices) {
                val e = exp((cur[o] - maxLogit).toDouble()).toFloat()
                probs[o] = e
                expSum += e
            }
            var bestIdx = 0
            for (o in probs.indices) {
                probs[o] = probs[o] / max(1e-7f, expSum)
                if (probs[o] > probs[bestIdx]) bestIdx = o
            }
            return Pair(bestIdx, probs)
        }
    }

    private val visionMlp: DeepNeuralMlp
    private val textQualityMlp: DeepNeuralMlp
    private val arBigrams: Map<String, Float>
    private val enBigrams: Map<String, Float>
    private val arRepairs: Map<String, String>
    val modelName: String

    init {
        val rawJson = context.assets
            .open("ai_model/nasikh_offline_ai_v3.json")
            .bufferedReader(Charsets.UTF_8)
            .use { it.readText() }
        val root = JSONObject(rawJson)
        modelName = root.optString("model_name", "Nasikh-Offline-AI-v3")
        visionMlp = parseDeepMlp(root.getJSONObject("vision_mlp"))
        textQualityMlp = parseDeepMlp(root.getJSONObject("text_quality_mlp"))
        arBigrams = parseFloatMap(root.getJSONObject("ar_bigrams"))
        enBigrams = parseFloatMap(root.getJSONObject("en_bigrams"))
        arRepairs = parseStringMap(root.optJSONObject("ar_repairs"))
    }

    private fun parseDeepMlp(obj: JSONObject): DeepNeuralMlp {
        val layersArr = obj.getJSONArray("layers")
        val list = ArrayList<DenseLayer>(layersArr.length())
        for (i in 0 until layersArr.length()) {
            val lObj = layersArr.getJSONObject(i)
            list.add(
                DenseLayer(
                    w = parseMatrix(lObj.getJSONArray("w")),
                    b = parseVector(lObj.getJSONArray("b"))
                )
            )
        }
        return DeepNeuralMlp(list)
    }

    private fun parseMatrix(arr: JSONArray): Array<FloatArray> =
        Array(arr.length()) { r -> parseVector(arr.getJSONArray(r)) }

    private fun parseVector(arr: JSONArray): FloatArray =
        FloatArray(arr.length()) { i -> arr.getDouble(i).toFloat() }

    private fun parseFloatMap(obj: JSONObject): Map<String, Float> {
        val map = HashMap<String, Float>(obj.length())
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            map[k] = obj.getDouble(k).toFloat()
        }
        return map
    }

    private fun parseStringMap(obj: JSONObject?): Map<String, String> {
        if (obj == null) return emptyMap()
        val map = LinkedHashMap<String, String>(obj.length())
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            map[k] = obj.getString(k)
        }
        return map
    }

    fun predictVisionStrategy(bitmap: Bitmap): VisionPrediction {
        val sampleMax = 220
        val ratio = min(1f, sampleMax.toFloat() / max(bitmap.width, bitmap.height).toFloat())
        val sw = (bitmap.width * ratio).toInt().coerceAtLeast(16)
        val sh = (bitmap.height * ratio).toInt().coerceAtLeast(16)
        val small = Bitmap.createScaledBitmap(bitmap, sw, sh, true)

        val pixels = IntArray(sw * sh)
        small.getPixels(pixels, 0, sw, 0, 0, sw, sh)
        if (small !== bitmap && !small.isRecycled) small.recycle()

        val n = pixels.size
        val lum = FloatArray(n)
        val hist = IntArray(256)
        var sum = 0.0
        var darkCount = 0
        var brightCount = 0

        for (i in 0 until n) {
            val c = pixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val y = ((299 * r + 587 * g + 114 * b) / 1000).coerceIn(0, 255)
            hist[y]++
            val yf = y / 255f
            lum[i] = yf
            sum += yf
            if (yf < 0.35f) darkCount++
            if (yf > 0.72f) brightCount++
        }

        val meanLum = (sum / n).toFloat()
        var varSum = 0.0
        for (v in lum) {
            val d = v - meanLum
            varSum += d * d
        }
        val stdLum = sqrt(varSum / n).toFloat().coerceIn(0f, 1f)

        val p10 = percentile(hist, n, 0.10f)
        val p90 = percentile(hist, n, 0.90f)
        val contrastSpan = (p90 - p10).coerceIn(0f, 1f)

        var edgeSum = 0.0
        var noiseSum = 0.0
        var count = 0
        for (y in 1 until sh - 1) {
            val row = y * sw
            for (x in 1 until sw - 1) {
                val idx = row + x
                val gx = abs(lum[idx + 1] - lum[idx - 1])
                val gy = abs(lum[idx + sw] - lum[idx - sw])
                val grad = gx + gy
                if (grad > 0.18f) edgeSum += grad
                val avg4 = (lum[idx - 1] + lum[idx + 1] + lum[idx - sw] + lum[idx + sw]) * 0.25f
                noiseSum += abs(lum[idx] - avg4)
                count++
            }
        }

        val edgeSharpness = ((edgeSum / max(1, count)) * 4.5).toFloat().coerceIn(0f, 1f)
        val noiseLevel = ((noiseSum / max(1, count)) * 9.0).toFloat().coerceIn(0f, 1f)
        val sizeNorm = (max(bitmap.width, bitmap.height) / 1600f).coerceIn(0.05f, 1f)

        val features = floatArrayOf(
            meanLum,
            stdLum,
            darkCount.toFloat() / n,
            brightCount.toFloat() / n,
            p10,
            p90,
            contrastSpan,
            edgeSharpness,
            noiseLevel,
            sizeNorm
        )

        val (classIdx, probs) = visionMlp.predict(features)
        val strategies = VisionStrategy.values()
        val predicted = strategies.getOrElse(classIdx) { VisionStrategy.CLEAN_DOCUMENT }
        return VisionPrediction(predicted, probs[classIdx])
    }

    /**
     * Detects screenshots or photos that contain BOTH bright regions (cards/pages)
     * AND dark or richly saturated colored regions (buttons/headers/badges),
     * indicating that a dual-polarity (normal + inverted) OCR pass will rescue missing text.
     */
    fun detectMixedPolarity(bitmap: Bitmap): Boolean {
        val sampleMax = 160
        val ratio = min(1f, sampleMax.toFloat() / max(bitmap.width, bitmap.height).toFloat())
        val sw = (bitmap.width * ratio).toInt().coerceAtLeast(16)
        val sh = (bitmap.height * ratio).toInt().coerceAtLeast(16)
        val small = Bitmap.createScaledBitmap(bitmap, sw, sh, true)

        val pixels = IntArray(sw * sh)
        small.getPixels(pixels, 0, sw, 0, 0, sw, sh)
        if (small !== bitmap && !small.isRecycled) small.recycle()

        var brightCount = 0
        var darkOrSaturatedCount = 0
        for (c in pixels) {
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val lum = (299 * r + 587 * g + 114 * b) / 1000
            val maxC = max(r, max(g, b))
            val minC = min(r, min(g, b))
            val sat = maxC - minC

            if (lum > 190) {
                brightCount++
            } else if (lum < 120 || sat > 70) {
                darkOrSaturatedCount++
            }
        }

        val total = max(1, pixels.size).toFloat()
        return (brightCount / total >= 0.12f) && (darkOrSaturatedCount / total >= 0.08f)
    }

    /**
     * Enhances a bitmap according to the neural-predicted strategy.
     * Avoids Laplacian halo sharpening on crisp UI screenshots so anti-aliased fonts stay clean.
     */
    fun enhanceBitmapWithStrategy(source: Bitmap, strategy: VisionStrategy): Bitmap {
        val w = source.width
        val h = source.height
        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)

        val gray = IntArray(w * h)
        val hist = IntArray(256)
        val invert = (strategy == VisionStrategy.DARK_MODE_SCREENSHOT)
        val gamma = if (strategy == VisionStrategy.LOW_LIGHT_CAMERA) 0.68 else 1.0

        for (i in pixels.indices) {
            val c = pixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            var y = ((299 * r + 587 * g + 114 * b) / 1000).coerceIn(0, 255)
            if (invert) y = 255 - y
            if (gamma != 1.0) {
                y = ((y / 255.0).pow(gamma) * 255.0).toInt().coerceIn(0, 255)
            }
            gray[i] = y
            hist[y]++
        }

        val denoised = if (strategy == VisionStrategy.NOISY_PAPER_PHOTO) {
            medianDenoise3x3(gray, w, h)
        } else {
            gray
        }

        val total = w * h
        val pLow = (percentile(hist, total, 0.02f) * 255f).toInt()
        val pHigh = (percentile(hist, total, 0.98f) * 255f).toInt()
        val range = max(1, pHigh - pLow)

        val stretched = IntArray(w * h)
        for (i in denoised.indices) {
            stretched[i] = (((denoised[i] - pLow) * 255) / range).coerceIn(0, 255)
        }

        val sharpWeight = when (strategy) {
            VisionStrategy.CLEAN_DOCUMENT -> 0
            VisionStrategy.MIXED_UI_SCREENSHOT -> 0
            VisionStrategy.DARK_MODE_SCREENSHOT -> 20
            VisionStrategy.NOISY_PAPER_PHOTO -> 30
            VisionStrategy.LOW_LIGHT_CAMERA -> 45
            VisionStrategy.BLURRY_SMALL_TEXT -> 65
        }

        val finalGray = if (sharpWeight > 0) {
            val sharpened = IntArray(w * h)
            for (y in 0 until h) {
                val row = y * w
                for (x in 0 until w) {
                    val idx = row + x
                    if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
                        sharpened[idx] = stretched[idx]
                    } else {
                        val center = stretched[idx]
                        val lap = 4 * center -
                            stretched[idx - 1] -
                            stretched[idx + 1] -
                            stretched[idx - w] -
                            stretched[idx + w]
                        sharpened[idx] = (center + (lap * sharpWeight) / 100).coerceIn(0, 255)
                    }
                }
            }
            sharpened
        } else {
            stretched
        }

        val outPixels = IntArray(w * h)
        for (i in finalGray.indices) {
            val v = finalGray[i]
            outPixels[i] = Color.rgb(v, v, v)
        }

        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPixels, 0, w, 0, 0, w, h)
        }
    }

    /**
     * Produces an inverted-polarity grayscale bitmap with adaptive percentile stretching
     * so white/light text inside dark navy, blue, purple, teal, or green buttons/headers
     * becomes crisp black text on a light background for Tesseract.
     */
    fun createInvertedPolarityBitmap(source: Bitmap): Bitmap {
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
            val y = 255 - ((299 * r + 587 * g + 114 * b) / 1000).coerceIn(0, 255)
            gray[i] = y
            hist[y]++
        }

        val total = w * h
        val pLow = (percentile(hist, total, 0.02f) * 255f).toInt()
        val pHigh = (percentile(hist, total, 0.98f) * 255f).toInt()
        val range = max(1, pHigh - pLow)

        val outPixels = IntArray(w * h)
        for (i in gray.indices) {
            val v = (((gray[i] - pLow) * 255) / range).coerceIn(0, 255)
            outPixels[i] = Color.rgb(v, v, v)
        }

        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPixels, 0, w, 0, 0, w, h)
        }
    }

    /**
     * Scores OCR output readability for an orientation candidate (0°, 90°, 180°, 270°).
     * Rewards fluent Arabic/English bigrams, clean numeric tokens, high confidence,
     * and horizontal bounding boxes; penalizes symbol spam and vertical skinny artifacts.
     */
    fun scoreTextReadability(blocks: List<OcrTextBlock>): Float {
        if (blocks.isEmpty()) return 0f
        var score = 0f

        for (block in blocks) {
            val text = block.text.trim()
            if (text.isEmpty()) continue
            val noSpace = text.filter { !it.isWhitespace() }
            if (noSpace.isEmpty()) continue

            var alnum = 0
            var digits = 0
            var arabic = 0
            var latin = 0
            var symbols = 0
            for (ch in noSpace) {
                when {
                    ch in '\u0600'..'\u06FF' -> {
                        arabic++
                        alnum++
                    }
                    ch in 'a'..'z' || ch in 'A'..'Z' -> {
                        latin++
                        alnum++
                    }
                    ch.isDigit() || ch in '٠'..'٩' -> {
                        digits++
                        alnum++
                    }
                    else -> symbols++
                }
            }

            if (alnum == 0) continue
            val confFactor = (block.confidence / 100f).coerceIn(0.05f, 1f)
            val bigram = computeBigramScore(text)
            val symbolRatio = symbols.toFloat() / noSpace.length

            var langMultiplier = when {
                digits > 0 && symbolRatio <= 0.35f -> 1.15f
                bigram >= 0.50f -> 1.25f + (bigram - 0.50f) * 0.8f
                arabic >= 2 || latin >= 2 -> 0.85f + bigram * 0.4f
                else -> 0.55f
            }
            if (symbolRatio > 0.45f) {
                langMultiplier *= 0.35f
            }

            val boxW = max(1, block.box.width()).toFloat()
            val boxH = max(1, block.box.height()).toFloat()
            val aspectMultiplier = if (noSpace.length >= 2 && boxH > boxW * 1.6f) 0.45f else 1.0f

            // Cap per-block char weight so one hallucinated long run can't drown out real words
            val charWeight = min(noSpace.length, 16).toFloat()
            score += charWeight * confFactor * langMultiplier * aspectMultiplier
        }
        return score
    }

    fun filterAndRefineBlocks(
        blocks: List<OcrTextBlock>,
        mode: OcrMode
    ): NeuralTextReport {
        val valid = mutableListOf<OcrTextBlock>()
        var removedNoise = 0

        for (block in blocks) {
            val cleanedLine = repairLineWithLanguageModel(block.text)
            if (cleanedLine.isBlank()) {
                removedNoise++
                continue
            }

            // Always preserve Google ML Kit neural detections
            if (block.source == "mlkit") {
                valid.add(block.copy(text = cleanedLine))
                continue
            }

            // Always preserve valid digits, Arabic words, and English words so UI labels aren't dropped
            val arabicCount = cleanedLine.count { it in '\u0600'..'\u06FF' }
            val latinCount = cleanedLine.count { it in 'a'..'z' || it in 'A'..'Z' }
            val hasDigit = cleanedLine.any { it.isDigit() || it in '٠'..'٩' }
            val strongBypass =
                (hasDigit && block.confidence >= 30f) ||
                (arabicCount >= 2 && block.confidence >= 28f) ||
                (latinCount >= 2 && block.confidence >= 38f)

            if (strongBypass) {
                valid.add(block.copy(text = cleanedLine))
                continue
            }

            val features = extractTextFeatures(
                cleanedLine,
                block.confidence,
                block.box.width(),
                block.box.height()
            )
            val (cls, probs) = textQualityMlp.predict(features)

            val isValid = cls == 1 && probs[1] >= 0.45f
            if (isValid) {
                valid.add(block.copy(text = cleanedLine))
            } else {
                removedNoise++
            }
        }

        val combined = OfflineOcrEngine.reconstructReadingOrder(valid)
        val enhanced = AiTextEnhancer.enhanceText(combined, numbersOnly = mode.numbersOnly)

        return NeuralTextReport(
            validBlocks = valid,
            removedNoiseCount = removedNoise,
            enhancedText = enhanced.enhancedText,
            improvementsCount = enhanced.improvementsCount + removedNoise
        )
    }

    private fun extractTextFeatures(
        text: String,
        tessConf: Float,
        boxW: Int,
        boxH: Int
    ): FloatArray {
        val noSpace = text.filter { !it.isWhitespace() }
        val total = max(1, noSpace.length)
        var arabic = 0
        var latin = 0
        var digits = 0
        var symbols = 0

        for (ch in noSpace) {
            when {
                ch in '\u0600'..'\u06FF' -> arabic++
                ch in 'a'..'z' || ch in 'A'..'Z' -> latin++
                ch.isDigit() || ch in '٠'..'٩' -> digits++
                else -> symbols++
            }
        }

        val alnum = arabic + latin + digits
        val lenNorm = (noSpace.length / 40f).coerceIn(0f, 1f)
        val confNorm = (tessConf / 100f).coerceIn(0f, 1f)
        val bigramScore = computeBigramScore(text)
        val aspectNorm = ((boxW.toFloat() / max(1, boxH)) / 12f).coerceIn(0f, 1f)
        val wordsNorm = (text.trim().split(Regex("\\s+")).size / 10f).coerceIn(0f, 1f)

        return floatArrayOf(
            lenNorm,
            alnum.toFloat() / total,
            arabic.toFloat() / total,
            latin.toFloat() / total,
            digits.toFloat() / total,
            symbols.toFloat() / total,
            confNorm,
            bigramScore,
            aspectNorm,
            wordsNorm
        )
    }

    fun computeBigramScore(text: String): Float {
        var hits = 0
        var total = 0
        for (rawWord in text.split(Regex("\\s+"))) {
            val ar = rawWord.filter { it in '\u0600'..'\u06FF' }
            if (ar.length >= 2) {
                val p = "^$ar$"
                for (i in 0 until p.length - 1) {
                    total++
                    if (arBigrams.containsKey(p.substring(i, i + 2))) hits++
                }
            }
            val en = rawWord.lowercase().filter { it in 'a'..'z' }
            if (en.length >= 2) {
                val p = "^$en$"
                for (i in 0 until p.length - 1) {
                    total++
                    if (enBigrams.containsKey(p.substring(i, i + 2))) hits++
                }
            }
        }
        if (total == 0) {
            return if (text.any { it.isDigit() || it in '٠'..'٩' }) 0.65f else 0.12f
        }
        return (0.25f + 0.75f * (hits.toFloat() / total)).coerceIn(0f, 1f)
    }

    fun computeEnglishBigramScore(text: String): Float {
        var hits = 0
        var total = 0
        for (rawWord in text.split(Regex("\\s+"))) {
            val en = rawWord.lowercase().filter { it in 'a'..'z' }
            if (en.length >= 2) {
                val p = "^$en$"
                for (i in 0 until p.length - 1) {
                    total++
                    if (enBigrams.containsKey(p.substring(i, i + 2))) hits++
                }
            }
        }
        if (total == 0) return 0f
        return (hits.toFloat() / total).coerceIn(0f, 1f)
    }

    fun repairLineWithLanguageModel(line: String): String {
        var fixed = line.trim()
        for ((bad, good) in arRepairs) {
            if (fixed.contains(bad)) {
                fixed = fixed.replace(bad, good)
            }
        }
        fixed = fixed
            .replace(Regex("""(?<=[0-9])[oO](?=[0-9])"""), "0")
            .replace(Regex("""(?<=[0-9])[lI|](?=[0-9])"""), "1")
            .replace(Regex("""(?<=[0-9])[sS](?=[0-9]{2,})"""), "5")
            .replace(Regex("""(?<=[0-9])[bB](?=[0-9]{2,})"""), "8")
        return fixed
    }

    private fun medianDenoise3x3(src: IntArray, w: Int, h: Int): IntArray {
        val out = src.copyOf()
        val win = IntArray(9)
        for (y in 1 until h - 1) {
            val row = y * w
            for (x in 1 until w - 1) {
                var k = 0
                for (dy in -1..1) {
                    val r = (y + dy) * w
                    for (dx in -1..1) {
                        win[k++] = src[r + x + dx]
                    }
                }
                win.sort()
                out[row + x] = win[4]
            }
        }
        return out
    }

    private fun percentile(hist: IntArray, total: Int, p: Float): Float {
        val target = (total * p).toInt()
        var acc = 0
        for (v in 0..255) {
            acc += hist[v]
            if (acc >= target) return v / 255f
        }
        return 1f
    }
}
