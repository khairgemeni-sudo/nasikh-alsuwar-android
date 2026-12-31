package com.nasikh.offlineocr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import com.googlecode.tesseract.android.TessBaseAPI
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

enum class OcrMode(val tessLang: String, val numbersOnly: Boolean = false) {
    BOTH("ara+eng"),
    ARABIC("ara"),
    ENGLISH("eng"),
    NUMBERS("eng", numbersOnly = true)
}

data class OcrTextBlock(
    val id: Int,
    val text: String,
    val box: Rect,
    val confidence: Float,
    val lineGroupId: Int = 0,
    val source: String = "tess"
)

data class OcrResult(
    val text: String,
    val enhancedText: String,
    val confidence: Int,
    val imageWidth: Int,
    val imageHeight: Int,
    val blocks: List<OcrTextBlock>,
    val aiVisionLabel: String = "",
    val removedNoiseCount: Int = 0,
    val detectedRotationDegrees: Int = 0,
    val correctedBitmap: Bitmap? = null
)

/**
 * Google-Lens-Grade Hybrid Offline OCR Engine.
 * Combines:
 * 1. Automatic 4-angle orientation detection (0°, 180°, 90°, 270°) with early exit on upright images.
 * 2. Bundled offline Google ML Kit scene-text engine (Latin, digits, dark/gradient buttons, box hints).
 * 3. Tesseract LSTM with user_defined_dpi=300, PSM_SPARSE_TEXT (with PSM_AUTO fallback), word-level RIL_WORD boxes.
 * 4. Dual-polarity (normal + inverted) pass for mixed light/dark app UI screenshots and colored buttons.
 * 5. Scene-box Arabic rescue (PSM_SINGLE_LINE on ML Kit boxes that Tesseract missed).
 * 6. Spatial NMS fusion + vertical line clustering + BiDi reading-order reconstruction.
 */
class OfflineOcrEngine(private val context: Context) {

    private val dataPath: File = File(context.filesDir, "tesseract")
    private val tessDataDir: File = File(dataPath, "tessdata")
    private val modelFiles = listOf("ara.traineddata", "eng.traineddata")
    private val neuralAi: OfflineNeuralAiModel by lazy { OfflineNeuralAiModel(context) }
    private val mlKitRecognizer: MlKitOfflineRecognizer by lazy { MlKitOfflineRecognizer() }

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
        // Warm up the trained on-device neural network weights
        neuralAi.modelName
    }

    suspend fun recognize(
        source: Bitmap,
        rotationDegrees: Float = 0f,
        enhance: Boolean = true,
        mode: OcrMode = OcrMode.BOTH,
        autoDetectOrientation: Boolean = true,
        keepOriginalCoords: Boolean = false
    ): OcrResult = withContext(Dispatchers.Default) {
        ensureModelsReady()

        val origW = source.width
        val origH = source.height
        val manualDeg = normalizeRightAngle(rotationDegrees.toInt())

        // Base bitmap after any manual rotation
        val baseBitmap = if (manualDeg != 0) rotateBitmap(source, manualDeg) else source

        // Step 1: Smart 4-angle auto-orientation detection (only when user didn't pass manual rotation)
        val detectedRotation = if (autoDetectOrientation && manualDeg == 0) {
            detectBestOrientation(baseBitmap, mode)
        } else {
            0
        }

        val totalRotation = normalizeRightAngle(manualDeg + detectedRotation)
        val uprightBitmap = when {
            detectedRotation != 0 -> rotateBitmap(baseBitmap, detectedRotation)
            else -> baseBitmap
        }

        // Clean up intermediate baseBitmap if we created a new rotated one
        if (baseBitmap !== source && baseBitmap !== uprightBitmap && !baseBitmap.isRecycled) {
            baseBitmap.recycle()
        }

        val uprightW = uprightBitmap.width
        val uprightH = uprightBitmap.height

        // Scale for OCR: keep crisp screenshots up to 2600px, upscale small images (<1100px) up to 2.0x
        val maxDim = max(uprightW, uprightH)
        val ocrScale = when {
            maxDim < 1100 -> min(2.0f, 1400f / max(1, maxDim))
            maxDim > 2600 -> 2600f / maxDim
            else -> 1.0f
        }

        val scaledBitmap = if (ocrScale != 1.0f) {
            Bitmap.createScaledBitmap(
                uprightBitmap,
                (uprightW * ocrScale).toInt().coerceAtLeast(1),
                (uprightH * ocrScale).toInt().coerceAtLeast(1),
                true
            )
        } else {
            uprightBitmap
        }

        val scaleBackX = uprightW.toFloat() / scaledBitmap.width.toFloat()
        val scaleBackY = uprightH.toFloat() / scaledBitmap.height.toFloat()

        // Step 2: Neural Vision Strategy classification + preprocessing
        val visionPrediction = if (enhance) {
            neuralAi.predictVisionStrategy(scaledBitmap)
        } else {
            VisionPrediction(VisionStrategy.CLEAN_DOCUMENT, 1f)
        }
        val isMixedPolarity = enhance && (
            visionPrediction.strategy == VisionStrategy.MIXED_UI_SCREENSHOT ||
                visionPrediction.strategy == VisionStrategy.DARK_MODE_SCREENSHOT ||
                neuralAi.detectMixedPolarity(scaledBitmap)
            )
        val processedNormal = if (enhance) {
            neuralAi.enhanceBitmapWithStrategy(scaledBitmap, visionPrediction.strategy)
        } else {
            scaledBitmap
        }

        // Step 3: Bundled Google ML Kit Scene-Text Pass (for BOTH, ENGLISH, NUMBERS)
        var mlKitScan = MlKitScanResult(emptyList(), emptyList())
        val mlKitBlocks = mutableListOf<OcrTextBlock>()
        if (mode != OcrMode.ARABIC) {
            mlKitScan = mlKitRecognizer.scan(scaledBitmap)
            for (word in mlKitScan.words) {
                val enBigram = neuralAi.computeEnglishBigramScore(word.text)
                if (MlKitOfflineRecognizer.isReliableLatinOrNumeric(word.text, word.confidence, enBigram)) {
                    val mapped = mapRectToTarget(word.box, scaleBackX, scaleBackY, uprightW, uprightH)
                    if (mapped.width() > 3 && mapped.height() > 3) {
                        mlKitBlocks.add(
                            OcrTextBlock(
                                id = 0,
                                text = word.text,
                                box = mapped,
                                confidence = (word.confidence * 100f).coerceIn(1f, 99f),
                                lineGroupId = word.lineIndex + 10000,
                                source = "mlkit"
                            )
                        )
                    }
                }
            }
        }

        // Step 4: Tesseract Hybrid Passes (Normal Polarity + Dual-Polarity Inverted + Arabic Scene-Box Rescue)
        val tessBlocks = mutableListOf<OcrTextBlock>()
        var invertedBitmap: Bitmap? = null
        var tessMeanConf = 0

        val tess = TessBaseAPI()
        try {
            val initialized = tess.init(dataPath.absolutePath, mode.tessLang, TessBaseAPI.OEM_LSTM_ONLY)
            if (!initialized) {
                throw IllegalStateException("تعذّرت تهيئة محرك القراءة المحلي")
            }
            configureTesseract(tess, mode)

            // Pass 1: Normal Polarity with PSM_SPARSE_TEXT (finds scattered buttons, cards, badges, labels)
            tess.setImage(processedNormal)
            tess.pageSegMode = TessBaseAPI.PageSegMode.PSM_SPARSE_TEXT
            val sparseBlocks = extractWordBlocks(tess, scaleBackX, scaleBackY, uprightW, uprightH, lineOffset = 0, source = "tess_norm")
            tessBlocks.addAll(sparseBlocks)
            tessMeanConf = tess.meanConfidence()

            // Fallback: if PSM_SPARSE_TEXT finds < 3 words, try PSM_AUTO on the same loaded image
            if (sparseBlocks.size < 3) {
                tess.pageSegMode = TessBaseAPI.PageSegMode.PSM_AUTO
                val autoBlocks = extractWordBlocks(tess, scaleBackX, scaleBackY, uprightW, uprightH, lineOffset = 1000, source = "tess_auto")
                tessBlocks.addAll(autoBlocks)
                val autoConf = tess.meanConfidence()
                if (autoConf > tessMeanConf) tessMeanConf = autoConf
            }

            // Pass 2: Inverted Polarity for mixed light/dark screens and colored buttons
            if (isMixedPolarity) {
                invertedBitmap = neuralAi.createInvertedPolarityBitmap(scaledBitmap)
                tess.clear()
                configureTesseract(tess, mode)
                tess.setImage(invertedBitmap)
                tess.pageSegMode = TessBaseAPI.PageSegMode.PSM_SPARSE_TEXT
                val invBlocks = extractWordBlocks(tess, scaleBackX, scaleBackY, uprightW, uprightH, lineOffset = 2000, source = "tess_inv")
                tessBlocks.addAll(invBlocks)
            }

            // Pass 3: Scene-Box Arabic Rescue — inspect ML Kit candidate line boxes missed by Tesseract
            if (mode != OcrMode.ENGLISH && mode != OcrMode.NUMBERS && mlKitScan.allLines.isNotEmpty()) {
                val rescueTargetInv = invertedBitmap ?: if (enhance) {
                    neuralAi.createInvertedPolarityBitmap(scaledBitmap).also { invertedBitmap = it }
                } else {
                    null
                }
                val rescued = rescueArabicBoxes(
                    tess = tess,
                    mode = mode,
                    candidateLines = mlKitScan.allLines,
                    existingTessBlocks = tessBlocks,
                    reliableMlKitBlocks = mlKitBlocks,
                    normalBmp = processedNormal,
                    invertedBmp = rescueTargetInv,
                    scaleBackX = scaleBackX,
                    scaleBackY = scaleBackY,
                    targetW = uprightW,
                    targetH = uprightH
                )
                tessBlocks.addAll(rescued)
            }
        } finally {
            tess.recycle()
            if (processedNormal !== scaledBitmap && !processedNormal.isRecycled) {
                processedNormal.recycle()
            }
            invertedBitmap?.let { inv ->
                if (!inv.isRecycled) {
                    inv.recycle()
                }
            }
            if (scaledBitmap !== uprightBitmap && !scaledBitmap.isRecycled) {
                scaledBitmap.recycle()
            }
        }

        // Step 5: Spatial NMS Fusion (ML Kit English/Digits + Normal/Inverted/Rescued Tesseract Arabic)
        val fusedRaw = fuseBlocks(tessBlocks, mlKitBlocks)

        // Step 6: On-Device Neural Text Quality Filter & Language-Model Refiner (keeps short UI labels & digits!)
        val neuralReport = neuralAi.filterAndRefineBlocks(fusedRaw, mode)
        val filteredBlocks = if (neuralReport.validBlocks.isNotEmpty()) {
            neuralReport.validBlocks
        } else {
            fusedRaw
        }

        // Step 7: Optional inverse rotation back to original screenshot coordinates (for ScreenCaptureService)
        val finalBlocks = if (keepOriginalCoords && detectedRotation != 0) {
            filteredBlocks.map { block ->
                block.copy(box = inverseRotateRect(block.box, detectedRotation, origW, origH))
            }
        } else {
            filteredBlocks
        }

        // Cluster words into clean reading-order lines & assign sequential IDs
        val clusteredBlocks = assignIdsAndLineGroups(finalBlocks)
        val reconstructedRaw = reconstructReadingOrder(clusteredBlocks)
        val finalEnhanced = AiTextEnhancer.enhanceText(reconstructedRaw, numbersOnly = mode.numbersOnly).enhancedText

        val meanBlockConf = if (clusteredBlocks.isNotEmpty()) {
            clusteredBlocks.map { it.confidence }.average().toInt().coerceIn(0, 100)
        } else {
            tessMeanConf
        }

        // Return correctedBitmap only when MainActivity wants to display the straightened image
        val returnCorrectedBitmap = if (!keepOriginalCoords && detectedRotation != 0) {
            uprightBitmap
        } else {
            if (uprightBitmap !== source && !uprightBitmap.isRecycled) {
                uprightBitmap.recycle()
            }
            null
        }

        val outW = if (keepOriginalCoords) origW else uprightW
        val outH = if (keepOriginalCoords) origH else uprightH

        OcrResult(
            text = reconstructedRaw,
            enhancedText = finalEnhanced,
            confidence = meanBlockConf,
            imageWidth = outW,
            imageHeight = outH,
            blocks = clusteredBlocks,
            aiVisionLabel = if (isMixedPolarity && visionPrediction.strategy != VisionStrategy.MIXED_UI_SCREENSHOT) {
                "${visionPrediction.strategy.arabicLabel} + مزدوج"
            } else {
                visionPrediction.strategy.arabicLabel
            },
            removedNoiseCount = neuralReport.removedNoiseCount,
            detectedRotationDegrees = if (manualDeg == 0) detectedRotation else totalRotation,
            correctedBitmap = returnCorrectedBitmap
        )
    }

    /**
     * Probes 0° first (early exit when clearly upright), then 180°, 90°, 270°
     * on a fast 900px scaled bitmap using ML Kit + Tesseract PSM_SPARSE_TEXT.
     */
    private suspend fun detectBestOrientation(bitmap: Bitmap, mode: OcrMode): Int {
        val probeMax = 900
        val maxDim = max(bitmap.width, bitmap.height)
        val probeScale = min(1f, probeMax.toFloat() / max(1, maxDim))
        val pw = (bitmap.width * probeScale).toInt().coerceAtLeast(16)
        val ph = (bitmap.height * probeScale).toInt().coerceAtLeast(16)
        val probeBase = if (probeScale < 1f) {
            Bitmap.createScaledBitmap(bitmap, pw, ph, true)
        } else {
            bitmap
        }

        val tess = TessBaseAPI()
        try {
            val ok = tess.init(dataPath.absolutePath, mode.tessLang, TessBaseAPI.OEM_LSTM_ONLY)
            if (!ok) return 0
            configureTesseract(tess, mode)

            suspend fun scoreAngle(angle: Int): Triple<Float, Float, Float> {
                val rotated = if (angle == 0) probeBase else rotateBitmap(probeBase, angle)
                val blocks = mutableListOf<OcrTextBlock>()
                try {
                    if (mode != OcrMode.ARABIC) {
                        val ml = mlKitRecognizer.scan(rotated)
                        for (w in ml.words) {
                            val bg = neuralAi.computeEnglishBigramScore(w.text)
                            if (MlKitOfflineRecognizer.isReliableLatinOrNumeric(w.text, w.confidence, bg)) {
                                blocks.add(
                                    OcrTextBlock(0, w.text, w.box, (w.confidence * 100f).coerceIn(1f, 99f), source = "mlkit")
                                )
                            }
                        }
                    }

                    tess.clear()
                    configureTesseract(tess, mode)
                    tess.setImage(rotated)
                    tess.pageSegMode = TessBaseAPI.PageSegMode.PSM_SPARSE_TEXT
                    blocks.addAll(
                        extractWordBlocks(tess, 1f, 1f, rotated.width, rotated.height, 0, "probe")
                    )

                    val score = neuralAi.scoreTextReadability(blocks)
                    val avgConf = if (blocks.isNotEmpty()) blocks.map { it.confidence }.average().toFloat() else 0f
                    val horizRatio = if (blocks.isNotEmpty()) {
                        blocks.count { it.box.width() >= it.box.height() * 0.7f }.toFloat() / blocks.size
                    } else 0f
                    return Triple(score, avgConf, horizRatio)
                } finally {
                    if (rotated !== probeBase && !rotated.isRecycled) {
                        rotated.recycle()
                    }
                }
            }

            val (score0, avgConf0, horizRatio0) = scoreAngle(0)
            // Fast early exit when 0° is clearly upright (zero penalty on normal screenshots!)
            if (score0 >= 14f && avgConf0 >= 68f && horizRatio0 >= 0.65f) {
                return 0
            }

            var bestAngle = 0
            var bestScore = score0
            for (angle in intArrayOf(180, 90, 270)) {
                val (s, _, _) = scoreAngle(angle)
                if (s > bestScore) {
                    bestScore = s
                    bestAngle = angle
                }
            }

            return if (bestAngle != 0 && bestScore > score0 * 1.25f && bestScore >= 3.5f) {
                bestAngle
            } else {
                0
            }
        } catch (_: Exception) {
            return 0
        } finally {
            tess.recycle()
            if (probeBase !== bitmap && !probeBase.isRecycled) {
                probeBase.recycle()
            }
        }
    }

    private fun configureTesseract(tess: TessBaseAPI, mode: OcrMode) {
        tess.setVariable("user_defined_dpi", "300")
        tess.setVariable("preserve_interword_spaces", "1")
        if (mode.numbersOnly) {
            tess.setVariable(
                TessBaseAPI.VAR_CHAR_WHITELIST,
                "0123456789٠١٢٣٤٥٦٧٨٩.,-+:/()%$# "
            )
        }
    }

    private fun extractWordBlocks(
        tess: TessBaseAPI,
        scaleBackX: Float,
        scaleBackY: Float,
        targetW: Int,
        targetH: Int,
        lineOffset: Int,
        source: String
    ): List<OcrTextBlock> {
        val result = mutableListOf<OcrTextBlock>()
        // Calling getUTF8Text triggers recognition if not yet run
        val fullTextCheck = tess.utF8Text
        if (fullTextCheck.isNullOrBlank()) return result

        val iterator = tess.resultIterator ?: return result
        try {
            val wordLevel = TessBaseAPI.PageIteratorLevel.RIL_WORD
            val lineLevel = TessBaseAPI.PageIteratorLevel.RIL_TEXTLINE
            iterator.begin()
            var lineId = lineOffset
            do {
                if (iterator.isAtBeginningOf(lineLevel)) {
                    lineId++
                }
                val rawWord = iterator.getUTF8Text(wordLevel)?.trim().orEmpty()
                val rawRect = iterator.getBoundingRect(wordLevel)
                val conf = iterator.confidence(wordLevel)

                if (rawWord.isNotEmpty() && rawRect != null &&
                    rawRect.width() >= 4 && rawRect.height() >= 4
                ) {
                    val mapped = mapRectToTarget(rawRect, scaleBackX, scaleBackY, targetW, targetH)
                    if (mapped.width() > 3 && mapped.height() > 3) {
                        result.add(
                            OcrTextBlock(
                                id = 0,
                                text = rawWord,
                                box = mapped,
                                confidence = conf,
                                lineGroupId = lineId,
                                source = source
                            )
                        )
                    }
                }
            } while (iterator.next(wordLevel))
        } finally {
            iterator.delete()
        }
        return result
    }

    /**
     * Rescues Arabic words inside colored/gradient buttons & banners whose bounding boxes
     * ML Kit detected as text regions, even when global Tesseract missed them.
     */
    private fun rescueArabicBoxes(
        tess: TessBaseAPI,
        mode: OcrMode,
        candidateLines: List<MlKitLineCandidate>,
        existingTessBlocks: List<OcrTextBlock>,
        reliableMlKitBlocks: List<OcrTextBlock>,
        normalBmp: Bitmap,
        invertedBmp: Bitmap?,
        scaleBackX: Float,
        scaleBackY: Float,
        targetW: Int,
        targetH: Int
    ): List<OcrTextBlock> {
        val rescued = mutableListOf<OcrTextBlock>()
        val candidates = candidateLines
            .filter { line ->
                val mappedLine = mapRectToTarget(line.box, scaleBackX, scaleBackY, targetW, targetH)
                val overlapsHighTess = existingTessBlocks.any { tb ->
                    tb.confidence >= 55f && boxIoU(tb.box, mappedLine) >= 0.25f
                }
                val coveredByGoodMlKit = reliableMlKitBlocks.any { mb ->
                    val ratio = boxContainment(mb.box, mappedLine)
                    ratio >= 0.65f && mb.confidence >= 70f &&
                        mb.text.any { it in 'a'..'z' || it in 'A'..'Z' || it.isDigit() }
                }
                !overlapsHighTess && !coveredByGoodMlKit
            }
            .take(8)

        if (candidates.isEmpty()) return rescued

        val pad = 6
        var rescueLineId = 5000
        val imagesToTry = listOfNotNull(invertedBmp, normalBmp)

        for (line in candidates) {
            val left = (line.box.left - pad).coerceIn(0, normalBmp.width - 1)
            val top = (line.box.top - pad).coerceIn(0, normalBmp.height - 1)
            val right = (line.box.right + pad).coerceIn(left + 4, normalBmp.width)
            val bottom = (line.box.bottom + pad).coerceIn(top + 4, normalBmp.height)
            val rect = Rect(left, top, right, bottom)

            var bestWords: List<OcrTextBlock> = emptyList()
            var bestScore = 0f

            for (bmp in imagesToTry) {
                tess.clear()
                configureTesseract(tess, mode)
                tess.setImage(bmp)
                tess.pageSegMode = TessBaseAPI.PageSegMode.PSM_SINGLE_LINE
                tess.setRectangle(rect)
                val words = extractWordBlocks(tess, scaleBackX, scaleBackY, targetW, targetH, rescueLineId, "tess_rescue")
                val score = neuralAi.scoreTextReadability(words)
                val hasArabicOrDigits = words.any { w ->
                    w.text.any { it in '\u0600'..'\u06FF' || it.isDigit() || it in '٠'..'٩' }
                }
                if (hasArabicOrDigits && score > bestScore && score >= 1.2f) {
                    bestScore = score
                    bestWords = words
                }
            }

            if (bestWords.isNotEmpty()) {
                rescued.addAll(bestWords)
                rescueLineId++
            }
        }
        return rescued
    }

    /**
     * Spatial NMS Fusion:
     * - Arabic Tesseract blocks always beat overlapping ML Kit Latin hallucinations.
     * - High-confidence ML Kit English/Digits beat overlapping non-Arabic Tesseract blocks.
     * - Between Normal/Inverted/Auto/Rescue Tesseract blocks, highest confidence * language validity wins.
     */
    private fun fuseBlocks(
        tessBlocks: List<OcrTextBlock>,
        mlKitBlocks: List<OcrTextBlock>
    ): List<OcrTextBlock> {
        val all = tessBlocks + mlKitBlocks
        if (all.isEmpty()) return emptyList()

        fun priorityScore(b: OcrTextBlock): Float {
            val hasArabic = b.text.any { it in '\u0600'..'\u06FF' }
            val hasDigit = b.text.any { it.isDigit() || it in '٠'..'٩' }
            val bg = neuralAi.computeBigramScore(b.text)
            var base = b.confidence * (0.65f + 0.55f * bg)
            if (b.source == "mlkit") {
                base *= if (hasDigit || b.confidence >= 70f) 1.22f else 0.90f
            } else if (hasArabic) {
                base *= 1.30f
            }
            return base
        }

        val sorted = all.sortedByDescending { priorityScore(it) }
        val kept = mutableListOf<OcrTextBlock>()

        for (candidate in sorted) {
            val candHasArabic = candidate.text.any { it in '\u0600'..'\u06FF' }
            var suppressed = false

            for (idx in kept.indices) {
                val existing = kept[idx]
                val iou = boxIoU(candidate.box, existing.box)
                val cont = max(
                    boxContainment(candidate.box, existing.box),
                    boxContainment(existing.box, candidate.box)
                )
                if (iou >= 0.40f || cont >= 0.72f) {
                    val existHasArabic = existing.text.any { it in '\u0600'..'\u06FF' }
                    // Arabic Tesseract always beats ML Kit Latin hallucination
                    if (candHasArabic && existing.source == "mlkit") {
                        kept[idx] = candidate
                        suppressed = true
                        break
                    }
                    // High-conf ML Kit English/Digits beats overlapping non-Arabic Tesseract
                    if (candidate.source == "mlkit" && candidate.confidence >= 70f && !existHasArabic && existing.source != "mlkit") {
                        kept[idx] = candidate
                        suppressed = true
                        break
                    }
                    suppressed = true
                    break
                }
            }

            if (!suppressed) {
                kept.add(candidate)
            }
        }
        return kept
    }

    private fun mapRectToTarget(
        raw: Rect,
        scaleBackX: Float,
        scaleBackY: Float,
        targetW: Int,
        targetH: Int
    ): Rect {
        return Rect(
            (raw.left * scaleBackX).toInt().coerceIn(0, targetW),
            (raw.top * scaleBackY).toInt().coerceIn(0, targetH),
            (raw.right * scaleBackX).toInt().coerceIn(0, targetW),
            (raw.bottom * scaleBackY).toInt().coerceIn(0, targetH)
        )
    }

    private fun inverseRotateRect(rect: Rect, degCW: Int, origW: Int, origH: Int): Rect {
        val l = rect.left
        val t = rect.top
        val r = rect.right
        val b = rect.bottom
        return when (normalizeRightAngle(degCW)) {
            90 -> Rect(
                t.coerceIn(0, origW),
                (origH - r).coerceIn(0, origH),
                b.coerceIn(0, origW),
                (origH - l).coerceIn(0, origH)
            )
            180 -> Rect(
                (origW - r).coerceIn(0, origW),
                (origH - b).coerceIn(0, origH),
                (origW - l).coerceIn(0, origW),
                (origH - t).coerceIn(0, origH)
            )
            270 -> Rect(
                (origW - b).coerceIn(0, origW),
                l.coerceIn(0, origH),
                (origW - t).coerceIn(0, origW),
                r.coerceIn(0, origH)
            )
            else -> rect
        }
    }

    private fun rotateBitmap(source: Bitmap, degrees: Int): Bitmap {
        val deg = normalizeRightAngle(degrees)
        if (deg == 0) return source
        val matrix = Matrix().apply { postRotate(deg.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private fun normalizeRightAngle(deg: Int): Int {
        val m = ((deg % 360) + 360) % 360
        return when (m) {
            in 45..134 -> 90
            in 135..224 -> 180
            in 225..314 -> 270
            else -> 0
        }
    }

    private fun boxIoU(a: Rect, b: Rect): Float {
        val interL = max(a.left, b.left)
        val interT = max(a.top, b.top)
        val interR = min(a.right, b.right)
        val interB = min(a.bottom, b.bottom)
        if (interR <= interL || interB <= interT) return 0f
        val interArea = ((interR - interL) * (interB - interT)).toFloat()
        val areaA = max(1, a.width() * a.height()).toFloat()
        val areaB = max(1, b.width() * b.height()).toFloat()
        return interArea / max(1f, areaA + areaB - interArea)
    }

    private fun boxContainment(inner: Rect, outer: Rect): Float {
        val interL = max(inner.left, outer.left)
        val interT = max(inner.top, outer.top)
        val interR = min(inner.right, outer.right)
        val interB = min(inner.bottom, outer.bottom)
        if (interR <= interL || interB <= interT) return 0f
        val interArea = ((interR - interL) * (interB - interT)).toFloat()
        val areaInner = max(1, inner.width() * inner.height()).toFloat()
        return interArea / areaInner
    }

    private fun assignIdsAndLineGroups(blocks: List<OcrTextBlock>): List<OcrTextBlock> {
        if (blocks.isEmpty()) return emptyList()
        val lines = clusterIntoVisualLines(blocks)
        val out = mutableListOf<OcrTextBlock>()
        var idCounter = 0
        for ((lineIdx, lineWords) in lines.withIndex()) {
            val orderedWords = sortLineWordsBiDi(lineWords)
            for (w in orderedWords) {
                out.add(w.copy(id = idCounter++, lineGroupId = lineIdx))
            }
        }
        return out
    }

    companion object {
        private val NUMBER_REGEX = Regex("""(?:\+|−|-)?(?:[0-9٠-٩]+(?:[.,:/\-][0-9٠-٩]+)*)""")
        private const val ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
        private const val WESTERN_DIGITS = "0123456789"

        fun clusterIntoVisualLines(blocks: List<OcrTextBlock>): List<List<OcrTextBlock>> {
            if (blocks.isEmpty()) return emptyList()
            val sortedByY = blocks.sortedBy { it.box.centerY() }
            val lines = mutableListOf<MutableList<OcrTextBlock>>()

            for (block in sortedByY) {
                val cy = block.box.centerY()
                val h = max(1, block.box.height())
                var bestLine: MutableList<OcrTextBlock>? = null
                var bestDist = Int.MAX_VALUE

                for (line in lines) {
                    val lineCy = line.map { it.box.centerY() }.average().toInt()
                    val lineH = line.map { max(1, it.box.height()) }.average().toInt()
                    val threshold = (min(h, lineH) * 0.65f).toInt().coerceAtLeast(8)
                    val dist = abs(cy - lineCy)
                    if (dist <= threshold && dist < bestDist) {
                        bestDist = dist
                        bestLine = line
                    }
                }

                if (bestLine != null) {
                    bestLine.add(block)
                } else {
                    lines.add(mutableListOf(block))
                }
            }

            return lines.sortedBy { line -> line.map { it.box.centerY() }.average() }
        }

        private fun sortLineWordsBiDi(line: List<OcrTextBlock>): List<OcrTextBlock> {
            val totalAr = line.sumOf { b -> b.text.count { it in '\u0600'..'\u06FF' } }
            val totalLa = line.sumOf { b -> b.text.count { it in 'a'..'z' || it in 'A'..'Z' } }
            return if (totalAr >= totalLa && totalAr > 0) {
                // Right-to-left for Arabic lines
                line.sortedByDescending { it.box.right }
            } else {
                // Left-to-right for English / numeric lines
                line.sortedBy { it.box.left }
            }
        }

        /**
         * Reconstructs natural reading order (top-to-bottom lines, RTL for Arabic lines,
         * LTR for English/numeric lines) for any set of selected or detected word blocks.
         */
        fun reconstructReadingOrder(blocks: List<OcrTextBlock>): String {
            if (blocks.isEmpty()) return ""
            val lines = clusterIntoVisualLines(blocks)
            return lines.joinToString("\n") { line ->
                sortLineWordsBiDi(line).joinToString(" ") { it.text.trim() }
            }.trim()
        }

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
