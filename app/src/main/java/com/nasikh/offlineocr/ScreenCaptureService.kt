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
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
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
    private var selectionRootView: View? = null
    private var resultOverlayView: View? = null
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
                "التقاط النص من الشاشة",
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
            .setContentTitle("ناسخ الصور — التقاط الشاشة نشط")
            .setContentText("اضغط الزر العائم لتحديد ونسخ أي نص على الشاشة بدون نت")
            .setOngoing(true)
            .addAction(0, "إيقاف الزر العائم", stopPendingIntent)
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
            "NasikhScreenOcr",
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
            val bg = GradientDrawable().apply {
                setColor(Color.parseColor("#0F766E"))
                cornerRadius = dp(28).toFloat()
                setStroke(dp(2), Color.parseColor("#99F6E4"))
            }
            background = bg
            elevation = dp(8).toFloat()
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }

        val captureLabel = TextView(this).apply {
            text = "نسخ الشاشة"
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
                        triggerScreenCapture()
                    }
                    true
                }

                else -> false
            }
        }

        floatingView = container
        windowManager.addView(container, params)
    }

    private fun triggerScreenCapture() {
        floatingView?.visibility = View.GONE
        mainHandler.postDelayed({
            val bitmap = grabScreenBitmapInMemory()
            if (bitmap == null) {
                floatingView?.visibility = View.VISIBLE
                Toast.makeText(
                    this,
                    "تعذّر التقاط الشاشة، حاول مرة أخرى",
                    Toast.LENGTH_SHORT
                ).show()
                return@postDelayed
            }
            showSelectionOverlay(bitmap)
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

    private fun showSelectionOverlay(screenshot: Bitmap) {
        removeSelectionOverlay()
        currentScreenshot = screenshot

        val root = FrameLayout(this).apply {
            layoutDirection = View.LAYOUT_DIRECTION_RTL
        }

        lateinit var btnCopySelected: Button
        val selectionView = SelectionOverlayView(this, screenshot) { hasSelection ->
            btnCopySelected.isEnabled = hasSelection
            btnCopySelected.alpha = if (hasSelection) 1.0f else 0.5f
        }
        root.addView(
            selectionView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )

        // Top hint banner
        val hintText = TextView(this).apply {
            text = "اسحب بإصبعك لتحديد النص أو الصورة، أو اختر نسخ كامل الشاشة"
            setTextColor(Color.WHITE)
            textSize = 14f
            gravity = Gravity.CENTER
            background = GradientDrawable().apply {
                setColor(Color.argb(210, 15, 35, 30))
                cornerRadius = dp(20).toFloat()
            }
            setPadding(dp(16), dp(10), dp(16), dp(10))
        }
        val hintParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.CENTER_HORIZONTAL
        ).apply {
            topMargin = dp(42)
            marginStart = dp(16)
            marginEnd = dp(16)
        }
        root.addView(hintText, hintParams)

        // Bottom controls bar
        val bottomBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            background = GradientDrawable().apply {
                setColor(Color.argb(225, 19, 34, 31))
                cornerRadius = dp(20).toFloat()
            }
            setPadding(dp(10), dp(10), dp(10), dp(10))
        }

        btnCopySelected = makeOverlayButton("نسخ المحدد", "#0F766E").apply {
            isEnabled = false
            alpha = 0.5f
            setOnClickListener {
                val cropped = selectionView.getSelectedBitmap()
                if (cropped != null) {
                    removeSelectionOverlay(recycleScreenshot = true)
                    runOcrAndShowResult(cropped)
                }
            }
        }

        val btnCopyFull = makeOverlayButton("نسخ كامل الشاشة", "#115E59").apply {
            setOnClickListener {
                val fullCopy = screenshot.copy(Bitmap.Config.ARGB_8888, false)
                removeSelectionOverlay(recycleScreenshot = true)
                runOcrAndShowResult(fullCopy)
            }
        }

        val btnCancel = makeOverlayButton("إلغاء", "#7F1D1D").apply {
            setOnClickListener {
                removeSelectionOverlay(recycleScreenshot = true)
                floatingView?.visibility = View.VISIBLE
            }
        }

        bottomBar.addView(btnCopySelected)
        bottomBar.addView(btnCopyFull)
        bottomBar.addView(btnCancel)

        val bottomParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply {
            bottomMargin = dp(36)
        }
        root.addView(bottomBar, bottomParams)

        val overlayParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT
        )

        selectionRootView = root
        windowManager.addView(root, overlayParams)
    }

    private fun runOcrAndShowResult(targetBitmap: Bitmap) {
        showLoadingOverlay()
        serviceScope.launch {
            try {
                val result = ocrEngine.recognize(
                    source = targetBitmap,
                    rotationDegrees = 0f,
                    enhance = true,
                    mode = ocrMode
                )
                showResultOverlay(result.text, result.confidence)
            } catch (e: Exception) {
                removeResultOverlay()
                floatingView?.visibility = View.VISIBLE
                Toast.makeText(
                    this@ScreenCaptureService,
                    "تعذّر استخراج النص من الشاشة",
                    Toast.LENGTH_SHORT
                ).show()
            } finally {
                if (!targetBitmap.isRecycled) {
                    targetBitmap.recycle()
                }
            }
        }
    }

    private fun showLoadingOverlay() {
        removeResultOverlay()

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
            text = "جاري قراءة النص من الشاشة بدون نت..."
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

        resultOverlayView = box
        windowManager.addView(box, params)
    }

    private fun showResultOverlay(extractedText: String, confidence: Int) {
        removeResultOverlay()

        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            background = GradientDrawable().apply {
                setColor(Color.WHITE)
                cornerRadius = dp(18).toFloat()
                setStroke(dp(2), Color.parseColor("#0F766E"))
            }
            elevation = dp(12).toFloat()
            setPadding(dp(16), dp(16), dp(16), dp(16))
        }

        val title = TextView(this).apply {
            text = if (extractedText.isNotBlank()) {
                "النص المستخرج من الشاشة (الدقة $confidence%)"
            } else {
                "لم يتم العثور على نص واضح"
            }
            setTextColor(Color.parseColor("#0F766E"))
            textSize = 16f
            setPadding(0, 0, 0, dp(8))
        }
        card.addView(title)

        val editText = EditText(this).apply {
            setText(extractedText)
            setTextColor(Color.parseColor("#13221F"))
            textSize = 15f
            minLines = 4
            maxLines = 9
            gravity = Gravity.TOP or Gravity.START
            textDirection = View.TEXT_DIRECTION_ANY_RTL
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#F3F6F5"))
                cornerRadius = dp(10).toFloat()
                setStroke(dp(1), Color.parseColor("#C2D0CB"))
            }
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }

        val scroll = ScrollView(this).apply {
            addView(editText)
        }
        card.addView(
            scroll,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(210)
            )
        )

        // Detected numbers row
        val numbers = OfflineOcrEngine.extractNumbers(extractedText)
        if (numbers.isNotEmpty()) {
            val numRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, dp(10), 0, dp(4))
            }
            for (num in numbers) {
                val chipBtn = makeOverlayButton(num, "#0F766E").apply {
                    textSize = 13f
                    setOnClickListener {
                        copyText(num, "تم نسخ الرقم: $num")
                    }
                }
                numRow.addView(chipBtn)
            }
            val hScroll = HorizontalScrollView(this).apply {
                isHorizontalScrollBarEnabled = false
                addView(numRow)
            }
            card.addView(hScroll)
        }

        // Action buttons
        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(0, dp(12), 0, 0)
        }

        val btnCopyAll = makeOverlayButton("نسخ الكل", "#0F766E").apply {
            setOnClickListener {
                val txt = editText.text?.toString().orEmpty()
                if (txt.isNotBlank()) {
                    copyText(txt, "تم نسخ النص بالكامل")
                }
                removeResultOverlay()
                floatingView?.visibility = View.VISIBLE
            }
        }

        val btnCopyNums = makeOverlayButton("نسخ الأرقام", "#115E59").apply {
            isEnabled = numbers.isNotEmpty()
            alpha = if (numbers.isNotEmpty()) 1f else 0.45f
            setOnClickListener {
                val nums = OfflineOcrEngine.extractNumbers(editText.text?.toString().orEmpty())
                if (nums.isNotEmpty()) {
                    copyText(nums.joinToString("\n"), "تم نسخ ${nums.size} رقم")
                }
                removeResultOverlay()
                floatingView?.visibility = View.VISIBLE
            }
        }

        val btnClose = makeOverlayButton("إغلاق", "#526661").apply {
            setOnClickListener {
                removeResultOverlay()
                floatingView?.visibility = View.VISIBLE
            }
        }

        actions.addView(btnCopyAll)
        actions.addView(btnCopyNums)
        actions.addView(btnClose)
        card.addView(actions)

        val params = WindowManager.LayoutParams(
            (screenWidth * 0.92f).toInt(),
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_DIM_BEHIND,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.CENTER
            dimAmount = 0.5f
        }

        resultOverlayView = card
        windowManager.addView(card, params)
    }

    private fun makeOverlayButton(label: String, hexColor: String): Button {
        return Button(this).apply {
            text = label
            setTextColor(Color.WHITE)
            textSize = 13f
            isAllCaps = false
            background = GradientDrawable().apply {
                setColor(Color.parseColor(hexColor))
                cornerRadius = dp(10).toFloat()
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dp(40)
            ).apply {
                marginStart = dp(4)
                marginEnd = dp(4)
            }
            layoutParams = lp
            setPadding(dp(12), dp(4), dp(12), dp(4))
        }
    }

    private fun copyText(text: String, msg: String) {
        val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText("ScreenOcrText", text))
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    private fun removeFloatingBubble() {
        floatingView?.let {
            runCatching { windowManager.removeView(it) }
        }
        floatingView = null
    }

    private fun removeSelectionOverlay(recycleScreenshot: Boolean = false) {
        selectionRootView?.let {
            runCatching { windowManager.removeView(it) }
        }
        selectionRootView = null
        if (recycleScreenshot) {
            currentScreenshot?.let { if (!it.isRecycled) it.recycle() }
            currentScreenshot = null
        }
    }

    private fun removeResultOverlay() {
        resultOverlayView?.let {
            runCatching { windowManager.removeView(it) }
        }
        resultOverlayView = null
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
        removeSelectionOverlay(recycleScreenshot = true)
        removeResultOverlay()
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
