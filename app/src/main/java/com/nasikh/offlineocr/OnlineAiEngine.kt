package com.nasikh.offlineocr

import android.content.Context
import android.graphics.Bitmap
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * Online AI Vision & Text Refinement Engine (used ONLY in the Online section).
 * Uses Google Gemini Vision API directly via HTTPS with zero extra library overhead.
 */
class OnlineAiEngine(private val context: Context) {

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun getApiKey(): String = prefs.getString(KEY_API, "").orEmpty().trim()

    fun saveApiKey(key: String) {
        prefs.edit().putString(KEY_API, key.trim()).apply()
    }

    fun hasApiKey(): Boolean = getApiKey().isNotEmpty()

    fun isNetworkAvailable(): Boolean {
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val network = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(network) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }

    /**
     * Sends the in-memory image to Gemini Vision AI to extract & enhance Arabic/English text & numbers.
     */
    suspend fun extractAndEnhanceFromBitmap(
        bitmap: Bitmap,
        mode: OcrMode
    ): String = withContext(Dispatchers.IO) {
        val apiKey = getApiKey()
        if (apiKey.isEmpty()) {
            throw IllegalStateException("يرجى إدخال مفتاح Gemini API أولاً في إعدادات قسم «على نت»")
        }
        if (!isNetworkAvailable()) {
            throw IllegalStateException("لا يوجد اتصال بالإنترنت حالياً — يمكنك استخدام قسم «بلا نت»")
        }

        val jpegBase64 = encodeBitmapToBase64(bitmap)
        val prompt = when (mode) {
            OcrMode.ARABIC ->
                "استخرج كامل النص العربي والأرقام من هذه الصورة بدقة فائقة حتى لو كانت الصورة مقلوبة أو مائلة أو تحتوي على أزرار وبطاقات ملونة أو داكنة. صحّح أي أخطاء إملائية ناتجة عن عدم وضوح الصورة، ونسّق الفقرات بشكل نظيف وجاهز للنسخ. أعد النص المستخرج فقط بدون أي مقدمات أو تعليقات."
            OcrMode.ENGLISH ->
                "Extract all English text and numbers from this image accurately, even if the image is rotated, upside-down, or contains dark/colored UI buttons and cards. Fix any unclear characters or formatting issues, and return ONLY the clean extracted text with no commentary."
            OcrMode.NUMBERS ->
                "استخرج جميع الأرقام (أرقام الهواتف، الأسعار، التواريخ، الأكواد، المعرفات، الشارات) من هذه الصورة بدقة حتى لو كانت الصورة مقلوبة أو مائلة أو على خلفيات ملونة أو داكنة، ضع كل رقم في سطر مستقل، وأعد الأرقام فقط بدون أي نص إضافي."
            OcrMode.BOTH ->
                "استخرج كامل الكلام العربي والإنجليزي والأرقام من هذه الصورة بدقة عالية حتى لو كانت الصورة مقلوبة أو مائلة أو تحتوي على أزرار/بطاقات ملونة أو داكنة (بما في ذلك الخط اليدوي والجداول والواجهات إن وُجدت)، وصحّح التنسيق والأخطاء الواضحة ليكون النص نظيفاً ومرتباً وجاهزاً للنسخ. أعد النص النهائي المحسّن فقط بدون أي مقدمات."
        }

        val parts = JSONArray().apply {
            put(JSONObject().put("text", prompt))
            put(
                JSONObject().put(
                    "inline_data",
                    JSONObject()
                        .put("mime_type", "image/jpeg")
                        .put("data", jpegBase64)
                )
            )
        }

        callGeminiWithFallback(apiKey, parts)
    }

    /**
     * Uses Gemini AI to proofread, repair OCR mistakes, and format already-extracted text.
     */
    suspend fun enhanceTextWithAi(
        rawText: String,
        mode: OcrMode
    ): String = withContext(Dispatchers.IO) {
        val apiKey = getApiKey()
        if (apiKey.isEmpty()) {
            throw IllegalStateException("يرجى إدخال مفتاح Gemini API أولاً في إعدادات قسم «على نت»")
        }
        if (!isNetworkAvailable()) {
            throw IllegalStateException("لا يوجد اتصال بالإنترنت حالياً")
        }

        val instruction = when (mode) {
            OcrMode.NUMBERS ->
                "نظّم وصحّح الأرقام التالية المستخرجة من صورة، واحذف الرموز الغريبة، وأعد الأرقام النظيفة فقط (كل رقم في سطر):"
            else ->
                "أنت خبير تدقيق وتحسين نصوص مستخرجة من الصور (OCR). صحّح الأخطاء الإملائية والكلمات المتقطعة وعلامات الترقيم في النص العربي والإنجليزي التالي مع الحفاظ التام على المعنى والأرقام الأصلية، ونسّقه بشكل جميل وجاهز للنسخ. أعد النص المحسّن فقط بدون أي شرح أو مقدمات:\n\n"
        }

        val parts = JSONArray().apply {
            put(JSONObject().put("text", instruction + rawText))
        }

        callGeminiWithFallback(apiKey, parts)
    }

    private fun callGeminiWithFallback(apiKey: String, parts: JSONArray): String {
        val models = listOf("gemini-2.5-flash", "gemini-2.0-flash")
        var lastError: Exception? = null
        for (model in models) {
            try {
                return callGeminiModel(model, apiKey, parts)
            } catch (e: Exception) {
                lastError = e
            }
        }
        throw lastError ?: IllegalStateException("تعذّر الاتصال بخدمة الذكاء الاصطناعي")
    }

    private fun callGeminiModel(model: String, apiKey: String, parts: JSONArray): String {
        val endpoint =
            "https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$apiKey"
        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 20_000
            readTimeout = 45_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json; charset=UTF-8")
        }

        val body = JSONObject().put(
            "contents",
            JSONArray().put(JSONObject().put("parts", parts))
        )

        try {
            conn.outputStream.use { os ->
                os.write(body.toString().toByteArray(Charsets.UTF_8))
            }

            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val responseText = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()

            if (code !in 200..299) {
                val errMsg = runCatching {
                    JSONObject(responseText).optJSONObject("error")?.optString("message")
                }.getOrNull()
                throw IllegalStateException(
                    when (code) {
                        400, 401, 403 -> "مفتاح Gemini API غير صالح أو منتهي الصلاحية"
                        429 -> "تم تجاوز حد الاستخدام المجاني مؤقتاً، حاول بعد لحظات"
                        else -> errMsg ?: "خطأ من الخادم ($code)"
                    }
                )
            }

            val json = JSONObject(responseText)
            val candidates = json.optJSONArray("candidates")
                ?: throw IllegalStateException("لم يُرجع الذكاء الاصطناعي نتيجة")
            val first = candidates.optJSONObject(0)
            val content = first?.optJSONObject("content")
            val resParts = content?.optJSONArray("parts")
            val sb = StringBuilder()
            if (resParts != null) {
                for (i in 0 until resParts.length()) {
                    val t = resParts.optJSONObject(i)?.optString("text").orEmpty()
                    if (t.isNotEmpty()) sb.append(t)
                }
            }
            return sb.toString().trim()
        } finally {
            conn.disconnect()
        }
    }

    private fun encodeBitmapToBase64(bitmap: Bitmap): String {
        val maxDim = 1600
        val w = bitmap.width
        val h = bitmap.height
        val scaled = if (maxOf(w, h) > maxDim) {
            val ratio = maxDim.toFloat() / maxOf(w, h).toFloat()
            Bitmap.createScaledBitmap(
                bitmap,
                (w * ratio).toInt().coerceAtLeast(1),
                (h * ratio).toInt().coerceAtLeast(1),
                true
            )
        } else {
            bitmap
        }

        val baos = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 86, baos)
        if (scaled !== bitmap && !scaled.isRecycled) {
            scaled.recycle()
        }
        return Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    }

    companion object {
        private const val PREFS_NAME = "nasikh_ai_prefs"
        private const val KEY_API = "gemini_api_key"
    }
}
