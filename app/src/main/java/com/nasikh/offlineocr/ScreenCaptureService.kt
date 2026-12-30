package com.nasikh.offlineocr

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.text.TextUtils
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlin.math.abs

/**
 * Floating offline Google-Lens-style screen scanner.
 * Scans the current screen in RAM (zero files saved), highlights every detected
 * Arabic/English/number text right on the screen, and lets the user tap or drag
 * to select and copy immediately.
 */
class ScreenCaptureService : Service() {

    private lateinit var windowManager: WindowManager
    private lateinit var ocrEngine: OfflineOcrEngine
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val mainHandler = Handler(Looper.getMainLooper())

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null

    private var screenWidth = 1080
    private var screenHeight = 1920
    private var screenDensity = 320
    private var ocrMode: OcrMode = OcrMode.BOTH

    private var floatingView: View? = null
    private var lensRootView: View? = null
    private var loadingOverlayView: View? = null
    private var currentScreenshot: Bitmap? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        ocrEngine = OfflineOcrEngine(applicationContext)
        updateDisplayMetrics()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
            ?: Activity.RESULT_CANCELED
        val resultData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_RESULT_DATA)
        }
        val modeName = intent?.getStringExtra(EXTRA_OCR_MODE)
        ocrMode = runCatching { OcrMode.valueOf(modeName ?: OcrMode.BOTH.name) }
            .getOrDefault(OcrMode.BOTH)

        if (resultCode != Activity.RESULT_OK || resultData == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        startForegroundNotification()
        setupMediaProjection(resultCode, resultData)
        showFloatingBubble()

        return START_NOT_STICKY
    }

    private fun updateDisplayMetrics() {
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        windowManager.defaultDisplay.getRealMetrics(metrics)
        screenWidth = metrics.widthPixels
        screenHeight = metrics.heightPixels
        screenDensity = metrics.densityDpi
    }

    private fun startForegroundNotification() {
        val channelId = "offline_ocr_screen_capture"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                channelId,
                "عدسة الشاشة بدون نت",
                NotificationManager.IMPORTANCE_LOW
            )
            val nm = getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(channel)
        }

        val stopIntent = Intent(this, ScreenCaptureService::class.java).apply {
            action = ACTION_STOP
        }
        val stopPendingIntent = PendingIntent.getService(
            this,
            1,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val notification: Notification = NotificationCompat.Builder(this, channelId)
            .setSmallIcon(R.drawable.ic_launcher_app)
            .setContentTitle("ناسخ الصور — عدسة الشاشة نشطة")
            .setContentText("اضغط الزر العائم لفحص الشاشة وتحديد أي نص باللمس بدون نت")
            .setOngoing(true)
            .addAction(0, "إيقاف العدسة العائمة", stopPendingIntent)
            .build()

        val serviceType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
        } else {
            0
        }
        ServiceCompat.startForeground(this, NOTIFICATION_ID, notification, serviceType)
    }

    private fun setupMediaProjection(resultCode: Int, data: Intent) {
        releaseProjection()
        val projectionManager =
            getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = projectionManager.getMediaProjection(resultCode, data) ?: run {
            stopSelf()
            return
        }

        projection.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                mainHandler.post { stopSelf() }
            }
        }, mainHandler)

        val reader = ImageReader.newInstance(
            screenWidth,
            screenHeight,
            PixelFormat.RGBA_8888,
            2
        )

        val display = projection.createVirtualDisplay(
            "NasikhLensScreenOcr",
            screenWidth,
            screenHeight,
            screenDensity,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            mainHandler
        )

        mediaProjection = projection
        imageReader = reader
        virtualDisplay = display
    }

    private fun overlayWindowType(): Int {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }
    }

    private fun showFloatingBubble() {
        removeFloatingBubble()

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#0F766E"))
                cornerRadius = dp(28).toFloat()
                setStroke(dp(2), Color.parseColor("#99F6E4"))
            }
            elevation = dp(8).toFloat()
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }

        val captureLabel = TextView(this).apply {
            text = "عدسة الشاشة"
            setTextColor(Color.WHITE)
            textSize = 14f
            setPadding(dp(6), dp(2), dp(6), dp(2))
        }

        val closeLabel = TextView(this).apply {
            text = "✕"
            setTextColor(Color.parseColor("#CCFBF1"))
            textSize = 15f
            setPadding(dp(10), dp(2), dp(4), dp(2))
            setOnClickListener { stopSelf() }
        }

        container.addView(captureLabel)
        container.addView(closeLabel)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(16)
            y = screenHeight / 3
        }

        var initialX = 0
        var initialY = 0
        var initialTouchX = 0f
        var initialTouchY = 0f
        var moved = false

        captureLabel.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = params.x
                    initialY = params.y
                    initialTouchX = event.rawX
                    initialTouchY = event.rawY
                    moved = false
                    true
                }

                MotionEvent.ACTION_MOVE -> {
                    val dx = (event.rawX - initialTouchX).toInt()
                    val dy = (event.rawY - initialTouchY).toInt()
                    if (abs(dx) > 10 || abs(dy) > 10) {
                        moved = true
                    }
                    params.x = initialX + dx
                    params.y = initialY + dy
                    windowManager.updateViewLayout(container, params)
                    true
                }

                MotionEvent.ACTION_UP -> {
                    if (!moved) {
                        triggerLensScan()
                    }
                    true
                }

                else -> false
            }
        }

        floatingView = container
        windowManager.addView(container, params)
    }

    private fun triggerLensScan() {
        floatingView?.visibility = View.GONE
        mainHandler.postDelayed({
            val bitmap = grabScreenBitmapInMemory()
            if (bitmap == null) {
                floatingView?.visibility = View.VISIBLE
                Toast.makeText(
                    this,
                    "تعذّر فحص الشاشة، حاول مرة أخرى",
                    Toast.LENGTH_SHORT
                ).show()
                return@postDelayed
            }
            scanScreenAndShowLens(bitmap)
        }, 160)
    }

    private fun grabScreenBitmapInMemory(): Bitmap? {
        val reader = imageReader ?: return null
        val image = reader.acquireLatestImage() ?: return null
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * screenWidth

            val fullBitmap = Bitmap.createBitmap(
                screenWidth + rowPadding / pixelStride,
                screenHeight,
                Bitmap.Config.ARGB_8888
            )
            fullBitmap.copyPixelsFromBuffer(buffer)

            val cropped = Bitmap.createBitmap(fullBitmap, 0, 0, screenWidth, screenHeight)
            if (cropped !== fullBitmap) {
                fullBitmap.recycle()
            }
            cropped
        } catch (_: Exception) {
            null
        } finally {
            image.close()
        }
    }

    private fun scanScreenAndShowLens(screenshot: Bitmap) {
        showLoadingOverlay()
        serviceScope.launch {
            try {
                val result = ocrEngine.recognize(
                    source = screenshot,
                    rotationDegrees = 0f,
                    enhance = true,
                    mode = ocrMode
                )
                removeLoadingOverlay()
                showLensOverlay(screenshot, result)
            } catch (_: Exception) {
                removeLoadingOverlay()
                if (!screenshot.isRecycled) screenshot.recycle()
                floatingView?.visibility = View.VISIBLE
                Toast.makeText(
                    this@ScreenCaptureService,
                    "تعذّر فحص النصوص على الشاشة",
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
    }

    private fun showLoadingOverlay() {
        removeLoadingOverlay()

        val box = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            background = GradientDrawable().apply {
                setColor(Color.WHITE)
                cornerRadius = dp(18).toFloat()
                setStroke(dp(2), Color.parseColor("#0F766E"))
            }
            elevation = dp(10).toFloat()
            setPadding(dp(20), dp(16), dp(20), dp(16))
        }

        val spinner = ProgressBar(this)
        val label = TextView(this).apply {
            text = "جاري فحص الشاشة وتحديد أماكن النصوص..."
            setTextColor(Color.parseColor("#13221F"))
            textSize = 15f
            setPadding(dp(12), 0, dp(12), 0)
        }
        box.addView(spinner)
        box.addView(label)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.CENTER
        }

        loadingOverlayView = box
        windowManager.addView(box, params)
    }

    private fun showLensOverlay(screenshot: Bitmap, ocrResult: OcrResult) {
        removeLensOverlay(recycleScreenshot = true)
        currentScreenshot = screenshot

        val root = FrameLayout(this).apply {
            layoutDirection = View.LAYOUT_DIRECTION_RTL
        }

        val lensView = LensOverlayView(this)
        lensView.setImageAndBlocks(
            bitmap = screenshot,
            detectedBlocks = ocrResult.blocks,
            imageWidth = ocrResult.imageWidth,
            imageHeight = ocrResult.imageHeight,
            fillView = true
        )
        root.addView(
            lensView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )

        // Top instruction pill
        val topBanner = TextView(this).apply {
            text = if (ocrResult.blocks.isNotEmpty()) {
                "تمييز ${ocrResult.blocks.size} نص (${ocrResult.aiVisionLabel}) — اضغط لتحديد النص"
            } else {
                "لم يتم العثور على نصوص واضحة على الشاشة"
            }
            setTextColor(Color.WHITE)
            textSize = 13.5f
            gravity = Gravity.CENTER
            background = GradientDrawable().apply {
                setColor(Color.argb(220, 15, 35, 30))
                cornerRadius = dp(20).toFloat()
            }
            setPadding(dp(16), dp(9), dp(16), dp(9))
        }
        val topParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.CENTER_HORIZONTAL
        ).apply {
            topMargin = dp(40)
            marginStart = dp(14)
            marginEnd = dp(14)
        }
        root.addView(topBanner, topParams)

        // Bottom Google-Lens-style action panel
        val bottomPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = GradientDrawable().apply {
                setColor(Color.argb(242, 255, 255, 255))
                cornerRadius = dp(20).toFloat()
                setStroke(dp(1), Color.parseColor("#C2D0CB"))
            }
            elevation = dp(12).toFloat()
            setPadding(dp(14), dp(12), dp(14), dp(12))
        }

        val previewText = TextView(this).apply {
            text = "اضغط على أي نص مظلّل على الشاشة لتحديده ونسخه"
            setTextColor(Color.parseColor("#526661"))
            textSize = 14f
            maxLines = 3
            ellipsize = TextUtils.TruncateAt.END
            textDirection = View.TEXT_DIRECTION_ANY_RTL
            setPadding(dp(4), 0, dp(4), dp(10))
        }
        bottomPanel.addView(previewText)

        val buttonsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }

        lateinit var btnSelectAll: Button
        val btnCopySelected = makeOverlayButton("نسخ المحسّن ✨", "#0F766E").apply {
            isEnabled = false
            alpha = 0.45f
            setOnClickListener {
                val selected = lensView.getSelectedText()
                if (selected.isNotBlank()) {
                    val polished = AiTextEnhancer.enhanceText(selected, ocrMode.numbersOnly).enhancedText
                    copyText(polished, "تم نسخ النص المحدد المحسّن ✨")
                    removeLensOverlay(recycleScreenshot = true)
                    floatingView?.visibility = View.VISIBLE
                }
            }
        }

        btnSelectAll = makeOverlayButton("تحديد الكل", "#115E59").apply {
            isEnabled = ocrResult.blocks.isNotEmpty()
            alpha = if (ocrResult.blocks.isNotEmpty()) 1f else 0.45f
            setOnClickListener {
                if (lensView.isAllSelected()) {
                    lensView.clearSelection()
                } else {
                    lensView.selectAll()
                }
            }
        }

        val btnCopyNumbers = makeOverlayButton("الأرقام", "#0D9488").apply {
            val allNums = OfflineOcrEngine.extractNumbers(ocrResult.text)
            isEnabled = allNums.isNotEmpty()
            alpha = if (allNums.isNotEmpty()) 1f else 0.45f
            setOnClickListener {
                val sourceTxt = lensView.getSelectedText().ifBlank { ocrResult.text }
                val nums = OfflineOcrEngine.extractNumbers(sourceTxt)
                if (nums.isNotEmpty()) {
                    copyText(nums.joinToString("\n"), "تم نسخ ${nums.size} رقم")
                    removeLensOverlay(recycleScreenshot = true)
                    floatingView?.visibility = View.VISIBLE
                } else {
                    Toast.makeText(
                        this@ScreenCaptureService,
                        "لا توجد أرقام في النص المحدد",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
        }

        val btnClose = makeOverlayButton("إغلاق", "#526661").apply {
            setOnClickListener {
                removeLensOverlay(recycleScreenshot = true)
                floatingView?.visibility = View.VISIBLE
            }
        }

        buttonsRow.addView(btnCopySelected)
        buttonsRow.addView(btnSelectAll)
        buttonsRow.addView(btnCopyNumbers)
        buttonsRow.addView(btnClose)
        bottomPanel.addView(buttonsRow)

        lensView.onSelectionChanged = { selectedBlocks ->
            val hasSel = selectedBlocks.isNotEmpty()
            btnCopySelected.isEnabled = hasSel
            btnCopySelected.alpha = if (hasSel) 1f else 0.45f
            btnSelectAll.text = if (lensView.isAllSelected()) "إلغاء التحديد" else "تحديد الكل"

            if (hasSel) {
                val combined = selectedBlocks.joinToString(" • ") { it.text }
                previewText.text = combined
                previewText.setTextColor(Color.parseColor("#13221F"))
            } else {
                previewText.text = "اضغط على أي نص مظلّل على الشاشة لتحديده ونسخه"
                previewText.setTextColor(Color.parseColor("#526661"))
            }
        }

        val bottomParams = FrameLayout.LayoutParams(
            (screenWidth * 0.94f).toInt(),
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply {
            bottomMargin = dp(28)
        }
        root.addView(bottomPanel, bottomParams)

        val overlayParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT
        )

        lensRootView = root
        windowManager.addView(root, overlayParams)
    }

    private fun makeOverlayButton(label: String, hexColor: String): Button {
        return Button(this).apply {
            text = label
            setTextColor(Color.WHITE)
            textSize = 12.5f
            isAllCaps = false
            background = GradientDrawable().apply {
                setColor(Color.parseColor(hexColor))
                cornerRadius = dp(10).toFloat()
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dp(40)
            ).apply {
                marginStart = dp(3)
                marginEnd = dp(3)
            }
            layoutParams = lp
            setPadding(dp(10), dp(4), dp(10), dp(4))
        }
    }

    private fun copyText(text: String, msg: String) {
        val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText("LensOcrText", text))
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    private fun removeFloatingBubble() {
        floatingView?.let { runCatching { windowManager.removeView(it) } }
        floatingView = null
    }

    private fun removeLoadingOverlay() {
        loadingOverlayView?.let { runCatching { windowManager.removeView(it) } }
        loadingOverlayView = null
    }

    private fun removeLensOverlay(recycleScreenshot: Boolean = false) {
        lensRootView?.let { runCatching { windowManager.removeView(it) } }
        lensRootView = null
        if (recycleScreenshot) {
            currentScreenshot?.let { if (!it.isRecycled) it.recycle() }
            currentScreenshot = null
        }
    }

    private fun releaseProjection() {
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.close()
        imageReader = null
        mediaProjection?.stop()
        mediaProjection = null
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        super.onDestroy()
        serviceScope.cancel()
        removeFloatingBubble()
        removeLoadingOverlay()
        removeLensOverlay(recycleScreenshot = true)
        releaseProjection()
    }

    companion object {
        const val ACTION_STOP = "com.nasikh.offlineocr.ACTION_STOP_SCREEN_CAPTURE"
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_RESULT_DATA = "extra_result_data"
        const val EXTRA_OCR_MODE = "extra_ocr_mode"
        private const val NOTIFICATION_ID = 4041
    }
}
