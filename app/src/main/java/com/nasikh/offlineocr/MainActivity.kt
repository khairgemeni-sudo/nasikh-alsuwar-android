package com.nasikh.offlineocr

import android.Manifest
import android.app.Dialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.Window
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.lifecycleScope
import com.google.android.material.chip.Chip
import com.nasikh.offlineocr.databinding.ActivityMainBinding
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var ocrEngine: OfflineOcrEngine
    private lateinit var onlineAiEngine: OnlineAiEngine

    private var selectedBitmap: Bitmap? = null
    private var lastOcrResult: OcrResult? = null
    private var rawExtractedText: String = ""
    private var enhancedExtractedText: String = ""
    private var showingEnhancedView: Boolean = true
    private var isUpdatingTextProgrammatically: Boolean = false

    private var isOnlineSection: Boolean = false
    private var currentMode: OcrMode = OcrMode.BOTH
    private var isProcessing: Boolean = false
    private var lastAiStatusSummary: String? = null

    private val pickImageLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            uri?.let { loadBitmapFromUri(it) }
        }

    private val directCameraLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == RESULT_OK) {
                val bmp = InMemoryImageStore.consume()
                if (bmp != null) {
                    setSelectedBitmap(bmp, autoScan = true)
                }
            }
        }

    private val requestCameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                launchDirectCamera()
            } else {
                showToast("يرجى السماح بصلاحية الكاميرا للالتقاط المباشر")
            }
        }

    private val overlayPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
            if (Settings.canDrawOverlays(this)) {
                requestScreenCaptureConsent()
            } else {
                showToast("يرجى تفعيل صلاحية الظهور فوق التطبيقات لاستخدام عدسة الشاشة")
            }
        }

    private val notificationPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) {
            checkOverlayAndStartScreenCapture()
        }

    private val mediaProjectionLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == RESULT_OK && result.data != null) {
                val serviceIntent = Intent(this, ScreenCaptureService::class.java).apply {
                    putExtra(ScreenCaptureService.EXTRA_RESULT_CODE, result.resultCode)
                    putExtra(ScreenCaptureService.EXTRA_RESULT_DATA, result.data)
                    putExtra(ScreenCaptureService.EXTRA_OCR_MODE, currentMode.name)
                }
                ContextCompat.startForegroundService(this, serviceIntent)
                showToast("تم تفعيل عدسة الشاشة — افتح أي صورة أو تطبيق واضغط «عدسة الشاشة»")
                moveTaskToBack(true)
            } else {
                showToast("تم إلغاء إذن التقاط الشاشة")
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        ocrEngine = OfflineOcrEngine(applicationContext)
        onlineAiEngine = OnlineAiEngine(applicationContext)

        lifecycleScope.launch {
            runCatching { ocrEngine.ensureModelsReady() }
        }

        setupInteractiveAnimations()
        setupListeners()
        applySectionUI()
    }

    private fun setupInteractiveAnimations() {
        // Staggered smooth entrance for Liquid Glass cards and floating dock
        MotionEffects.animateEntrance(binding.heroCard, delayMs = 40L, translateYDp = 22f)
        MotionEffects.animateEntrance(binding.inputGlassCard, delayMs = 130L, translateYDp = 28f)
        MotionEffects.animateEntrance(binding.outputGlassCard, delayMs = 220L, translateYDp = 32f)
        MotionEffects.animateEntrance(binding.bottomDock, delayMs = 280L, translateYDp = 40f)

        // Tactile spring press physics on all interactive controls
        listOf(
            binding.btnScreenCapture,
            binding.btnGallery,
            binding.btnCamera,
            binding.btnExtract,
            binding.btnCopyAll,
            binding.btnAiPolish,
            binding.btnCopyNumbers,
            binding.btnConvertDigits,
            binding.btnShare,
            binding.btnApiKeySettings,
            binding.dockOffline,
            binding.dockLens,
            binding.dockCameraOrb,
            binding.dockOnline,
            binding.dockGallery
        ).forEach { view ->
            MotionEffects.applyLiquidSpring(view)
        }
    }

    private fun setupListeners() {
        // Two-section switcher: Offline vs Online AI
        binding.sectionToggleGroup.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            isOnlineSection = (checkedId == R.id.btnSectionOnline)
            lastAiStatusSummary = null
            applySectionUI()
            MotionEffects.pulsePop(binding.headerModeBadge)
        }

        // Floating Bottom Navigation Dock
        binding.dockOffline.setOnClickListener {
            binding.sectionToggleGroup.check(R.id.btnSectionOffline)
            binding.mainScrollView.smoothScrollTo(0, 0)
        }
        binding.dockOnline.setOnClickListener {
            binding.sectionToggleGroup.check(R.id.btnSectionOnline)
            binding.mainScrollView.smoothScrollTo(0, 0)
        }
        binding.dockLens.setOnClickListener {
            startScreenCaptureFlow()
        }
        binding.dockCameraOrb.setOnClickListener {
            requestCameraAndLaunch()
        }
        binding.dockGallery.setOnClickListener {
            pickImageLauncher.launch("image/*")
        }

        binding.btnApiKeySettings.setOnClickListener {
            showApiKeyDialog()
        }

        binding.modeChipGroup.setOnCheckedStateChangeListener { _, checkedIds ->
            currentMode = when (checkedIds.firstOrNull()) {
                R.id.chipArabic -> OcrMode.ARABIC
                R.id.chipEnglish -> OcrMode.ENGLISH
                R.id.chipNumbers -> OcrMode.NUMBERS
                else -> OcrMode.BOTH
            }
        }

        binding.resultViewChipGroup.setOnCheckedStateChangeListener { _, checkedIds ->
            showingEnhancedView = (checkedIds.firstOrNull() != R.id.chipViewRaw)
            setEditorText(if (showingEnhancedView) enhancedExtractedText else rawExtractedText)
        }

        binding.btnScreenCapture.setOnClickListener {
            startScreenCaptureFlow()
        }

        binding.imageFrame.setOnClickListener {
            if (selectedBitmap == null) {
                pickImageLauncher.launch("image/*")
            }
        }

        binding.lensImageView.onEmptyTap = {
            if (selectedBitmap != null && !isProcessing) {
                runExtraction()
            }
        }

        binding.lensImageView.onSelectionChanged = { selectedBlocks ->
            if (selectedBlocks.isNotEmpty()) {
                val selectedRaw = OfflineOcrEngine.reconstructReadingOrder(selectedBlocks)
                val selectedEnhanced = AiTextEnhancer.enhanceText(
                    selectedRaw,
                    numbersOnly = currentMode.numbersOnly
                ).enhancedText
                setEditorText(if (showingEnhancedView) selectedEnhanced else selectedRaw)
                binding.btnCopyAll.text = "نسخ المحدد المحسّن (${selectedBlocks.size})"
                binding.btnLensSelectAll.text =
                    if (binding.lensImageView.isAllSelected()) "إلغاء التحديد" else "تحديد الكل"
            } else {
                setEditorText(if (showingEnhancedView) enhancedExtractedText else rawExtractedText)
                binding.btnCopyAll.text = getString(R.string.btn_copy_enhanced)
                binding.btnLensSelectAll.text = "تحديد الكل"
            }
        }

        binding.btnLensSelectAll.setOnClickListener {
            if (binding.lensImageView.isAllSelected()) {
                binding.lensImageView.clearSelection()
            } else {
                binding.lensImageView.selectAll()
            }
        }

        binding.btnLensExpand.setOnClickListener {
            openFullscreenLensDialog()
        }

        binding.btnGallery.setOnClickListener {
            pickImageLauncher.launch("image/*")
        }

        binding.btnCamera.setOnClickListener {
            requestCameraAndLaunch()
        }

        binding.btnRotateLeft.setOnClickListener {
            rotateCurrentBitmap(-90f)
        }

        binding.btnRotateRight.setOnClickListener {
            rotateCurrentBitmap(90f)
        }

        binding.btnExtract.setOnClickListener {
            runExtraction()
        }

        binding.resultEditText.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) {
                if (!isUpdatingTextProgrammatically) {
                    val current = s?.toString().orEmpty()
                    if (showingEnhancedView) {
                        enhancedExtractedText = current
                    } else {
                        rawExtractedText = current
                    }
                }
                refreshOutputControls(lastOcrResult?.confidence)
            }
        })

        binding.btnCopyAll.setOnClickListener {
            val text = binding.resultEditText.text?.toString().orEmpty()
            if (text.isNotBlank()) {
                val toCopy = if (showingEnhancedView) {
                    text
                } else {
                    AiTextEnhancer.enhanceText(text, currentMode.numbersOnly).enhancedText
                }
                copyToClipboard(toCopy, "تم نسخ النص المحسّن بنجاح ✨")
                MotionEffects.pulsePop(binding.btnCopyAll)
            }
        }

        binding.btnAiPolish.setOnClickListener {
            runExtraAiPolish()
        }

        binding.btnCopyNumbers.setOnClickListener {
            val numbers = AiTextEnhancer.extractNumbers(
                binding.resultEditText.text?.toString().orEmpty()
            )
            if (numbers.isNotEmpty()) {
                copyToClipboard(numbers.joinToString("\n"), "تم نسخ ${numbers.size} رقم")
            }
        }

        binding.btnConvertDigits.setOnClickListener {
            val current = binding.resultEditText.text?.toString().orEmpty()
            if (current.isBlank()) return@setOnClickListener
            val (converted, wasArabic) = OfflineOcrEngine.toggleDigits(current)
            setEditorText(converted)
            if (showingEnhancedView) enhancedExtractedText = converted else rawExtractedText = converted
            showToast(
                if (wasArabic) "تم تحويل الأرقام إلى إنجليزية (0-9)"
                else "تم تحويل الأرقام إلى عربية (٠-٩)"
            )
        }

        binding.btnShare.setOnClickListener {
            val text = binding.resultEditText.text?.toString().orEmpty().trim()
            if (text.isNotEmpty()) {
                val intent = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_TEXT, text)
                }
                startActivity(Intent.createChooser(intent, "مشاركة النص المحسّن"))
            }
        }

        binding.btnClear.setOnClickListener {
            binding.lensImageView.clearSelection()
            rawExtractedText = ""
            enhancedExtractedText = ""
            lastAiStatusSummary = null
            setEditorText("")
            binding.statsText.visibility = View.GONE
            applySectionUI()
            refreshOutputControls(null)
        }
    }

    private fun requestCameraAndLaunch() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            launchDirectCamera()
        } else {
            requestCameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun applySectionUI() {
        val activeColor = ContextCompat.getColor(this, R.color.primary)
        val mutedColor = ContextCompat.getColor(this, R.color.text_secondary)

        if (isOnlineSection) {
            binding.headerModeBadge.text = getString(R.string.badge_online)
            binding.sectionBannerTitle.text = "قسم على نت — ذكاء اصطناعي سحابي ✨"
            binding.sectionBannerDesc.text = lastAiStatusSummary ?: if (onlineAiEngine.hasApiKey()) {
                "جاهز! يستخرج النصوص والخط اليدوي والجداول ويصحّحها بدقة فائقة عبر الذكاء الاصطناعي."
            } else {
                "أضف مفتاح Gemini API المجاني لتفعيل القراءة والتدقيق الفائق بالذكاء الاصطناعي."
            }
            binding.btnApiKeySettings.visibility = View.VISIBLE
            binding.btnExtract.text = "استخراج وتحسين بالذكاء الاصطناعي ✨"
            binding.btnAiPolish.text = "تدقيق AI أونلاين ✨"
            binding.dockOnline.setTextColor(activeColor)
            binding.dockOffline.setTextColor(mutedColor)
        } else {
            binding.headerModeBadge.text = getString(R.string.badge_offline)
            binding.sectionBannerTitle.text = "النموذج الهجين المحلي (Nasikh-AI v3)"
            binding.sectionBannerDesc.text = lastAiStatusSummary
                ?: "يعمل 100% بدون نت • يقرأ الصور المقلوبة وأزرار التطبيقات والأرقام تلقائياً"
            binding.btnApiKeySettings.visibility = View.GONE
            binding.btnExtract.text = getString(R.string.btn_extract)
            binding.btnAiPolish.text = getString(R.string.btn_ai_polish)
            binding.dockOffline.setTextColor(activeColor)
            binding.dockOnline.setTextColor(mutedColor)
        }
    }

    private fun showApiKeyDialog() {
        val input = EditText(this).apply {
            hint = "الصق مفتاح Gemini API هنا (AIza...)"
            setText(onlineAiEngine.getApiKey())
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
            setPadding(dp(16), dp(14), dp(16), dp(14))
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_RTL
            setPadding(dp(20), dp(12), dp(20), dp(4))
            addView(TextView(this@MainActivity).apply {
                text = "يُحفظ المفتاح على جهازك فقط. يمكنك الحصول على مفتاح مجاني من aistudio.google.com لتشغيل قسم «على نت»."
                textSize = 13f
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_secondary))
                setPadding(0, 0, 0, dp(10))
            })
            addView(input)
        }

        AlertDialog.Builder(this)
            .setTitle("إعداد مفتاح الذكاء الاصطناعي (Gemini)")
            .setView(container)
            .setPositiveButton("حفظ المفتاح") { _, _ ->
                val key = input.text?.toString().orEmpty().trim()
                onlineAiEngine.saveApiKey(key)
                applySectionUI()
                showToast(
                    if (key.isNotEmpty()) "تم حفظ المفتاح — قسم «على نت» جاهز"
                    else "تم مسح المفتاح"
                )
            }
            .setNegativeButton("إلغاء", null)
            .show()
    }

    private fun setEditorText(text: String) {
        isUpdatingTextProgrammatically = true
        binding.resultEditText.setText(text)
        isUpdatingTextProgrammatically = false
        refreshOutputControls(lastOcrResult?.confidence)
    }

    private fun runExtraAiPolish() {
        val currentText = binding.resultEditText.text?.toString().orEmpty().trim()
        if (currentText.isEmpty() || isProcessing) return

        if (isOnlineSection) {
            if (!onlineAiEngine.hasApiKey()) {
                showApiKeyDialog()
                return
            }
            isProcessing = true
            binding.progressBar.visibility = View.VISIBLE
            binding.btnAiPolish.isEnabled = false
            lifecycleScope.launch {
                try {
                    val polished = onlineAiEngine.enhanceTextWithAi(currentText, currentMode)
                    if (polished.isNotBlank()) {
                        enhancedExtractedText = polished
                        showingEnhancedView = true
                        binding.chipViewEnhanced.isChecked = true
                        setEditorText(polished)
                        MotionEffects.pulsePop(binding.outputGlassCard)
                        showToast("تم تحسين وتدقيق النص بالذكاء الاصطناعي ✨")
                    }
                } catch (e: Exception) {
                    showToast(e.localizedMessage ?: "تعذّر التحسين عبر الإنترنت")
                } finally {
                    isProcessing = false
                    binding.progressBar.visibility = View.GONE
                    binding.btnAiPolish.isEnabled = true
                }
            }
        } else {
            val res = AiTextEnhancer.enhanceText(currentText, currentMode.numbersOnly)
            enhancedExtractedText = res.enhancedText
            showingEnhancedView = true
            binding.chipViewEnhanced.isChecked = true
            setEditorText(res.enhancedText)
            MotionEffects.pulsePop(binding.outputGlassCard)
            showToast("تم تنظيف وتحسين النص محلياً ✨")
        }
    }

    private fun openFullscreenLensDialog() {
        val bmp = selectedBitmap ?: return
        val ocr = lastOcrResult ?: return
        if (ocr.blocks.isEmpty()) return

        val dialog = Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        dialog.window?.setBackgroundDrawable(ColorDrawable(Color.BLACK))

        val root = FrameLayout(this).apply {
            layoutDirection = View.LAYOUT_DIRECTION_RTL
        }

        val fullLens = LensOverlayView(this)
        fullLens.setImageAndBlocks(
            bitmap = bmp,
            detectedBlocks = ocr.blocks,
            imageWidth = ocr.imageWidth,
            imageHeight = ocr.imageHeight,
            fillView = false
        )
        root.addView(
            fullLens,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        )

        val topHint = TextView(this).apply {
            text = "اضغط أو اسحب على أي نص مظلّل لتحديده ونسخه محسّناً"
            setTextColor(Color.WHITE)
            textSize = 14f
            background = GradientDrawable().apply {
                setColor(Color.argb(215, 15, 23, 42))
                cornerRadius = dp(18).toFloat()
            }
            setPadding(dp(14), dp(8), dp(14), dp(8))
        }
        root.addView(
            topHint,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.CENTER_HORIZONTAL
            ).apply { topMargin = dp(24) }
        )

        val bottomBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            background = GradientDrawable().apply {
                setColor(Color.argb(235, 15, 23, 42))
                cornerRadius = dp(22).toFloat()
            }
            setPadding(dp(10), dp(10), dp(10), dp(10))
        }

        lateinit var btnSelAll: Button
        val btnCopy = makeDialogButton("نسخ المحدد المحسّن", "#2563EB").apply {
            isEnabled = false
            alpha = 0.45f
            setOnClickListener {
                val rawSel = fullLens.getSelectedText()
                if (rawSel.isNotBlank()) {
                    val polished = AiTextEnhancer.enhanceText(rawSel, currentMode.numbersOnly).enhancedText
                    copyToClipboard(polished, "تم نسخ النص المحدد المحسّن ✨")
                    enhancedExtractedText = polished
                    setEditorText(polished)
                    dialog.dismiss()
                }
            }
        }

        btnSelAll = makeDialogButton("تحديد الكل", "#0EA5E9").apply {
            setOnClickListener {
                if (fullLens.isAllSelected()) fullLens.clearSelection() else fullLens.selectAll()
            }
        }

        val btnClose = makeDialogButton("إغلاق", "#475569").apply {
            setOnClickListener { dialog.dismiss() }
        }

        fullLens.onSelectionChanged = { selected ->
            val hasSel = selected.isNotEmpty()
            btnCopy.isEnabled = hasSel
            btnCopy.alpha = if (hasSel) 1f else 0.45f
            btnSelAll.text = if (fullLens.isAllSelected()) "إلغاء التحديد" else "تحديد الكل"
        }

        bottomBar.addView(btnCopy)
        bottomBar.addView(btnSelAll)
        bottomBar.addView(btnClose)

        root.addView(
            bottomBar,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            ).apply { bottomMargin = dp(24) }
        )

        dialog.setContentView(root)
        dialog.show()
    }

    private fun makeDialogButton(label: String, hexColor: String): Button {
        return Button(this).apply {
            text = label
            setTextColor(Color.WHITE)
            textSize = 13f
            isAllCaps = false
            background = GradientDrawable().apply {
                setColor(Color.parseColor(hexColor))
                cornerRadius = dp(12).toFloat()
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                dp(42)
            ).apply {
                marginStart = dp(4)
                marginEnd = dp(4)
            }
            setPadding(dp(12), dp(4), dp(12), dp(4))
        }
    }

    private fun rotateCurrentBitmap(deltaDegrees: Float) {
        val current = selectedBitmap ?: return
        if (isProcessing) return
        val matrix = Matrix().apply { postRotate(deltaDegrees) }
        val rotated = Bitmap.createBitmap(
            current, 0, 0, current.width, current.height, matrix, true
        )
        setSelectedBitmap(rotated, autoScan = false)
    }

    private fun startScreenCaptureFlow() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            return
        }
        checkOverlayAndStartScreenCapture()
    }

    private fun checkOverlayAndStartScreenCapture() {
        if (!Settings.canDrawOverlays(this)) {
            showToast("اسمح للتطبيق بالظهور فوق التطبيقات الأخرى لتفعيل عدسة الشاشة")
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")
            )
            overlayPermissionLauncher.launch(intent)
            return
        }
        requestScreenCaptureConsent()
    }

    private fun requestScreenCaptureConsent() {
        val projectionManager =
            getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        mediaProjectionLauncher.launch(projectionManager.createScreenCaptureIntent())
    }

    private fun launchDirectCamera() {
        directCameraLauncher.launch(Intent(this, DirectCameraActivity::class.java))
    }

    private fun loadBitmapFromUri(uri: Uri) {
        try {
            val bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val source = ImageDecoder.createSource(contentResolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = true
                }
            } else {
                val decoded = contentResolver.openInputStream(uri)?.use { stream ->
                    BitmapFactory.decodeStream(stream)
                }
                if (decoded != null) applyUriExifOrientation(uri, decoded) else null
            }

            if (bitmap == null) {
                showToast("تعذّرت قراءة الصورة")
                return
            }

            setSelectedBitmap(bitmap, autoScan = true)
        } catch (_: Exception) {
            showToast("حدث خطأ أثناء فتح الصورة")
        }
    }

    private fun applyUriExifOrientation(uri: Uri, bitmap: Bitmap): Bitmap {
        val orientation = runCatching {
            contentResolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            }
        }.getOrNull() ?: ExifInterface.ORIENTATION_NORMAL

        val matrix = Matrix()
        var needsTransform = true
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            else -> needsTransform = false
        }
        if (!needsTransform) return bitmap
        val transformed = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (transformed !== bitmap && !bitmap.isRecycled) {
            bitmap.recycle()
        }
        return transformed
    }

    private fun setSelectedBitmap(bitmap: Bitmap, autoScan: Boolean) {
        val old = selectedBitmap
        selectedBitmap = bitmap
        lastOcrResult = null

        binding.lensImageView.setImageOnly(bitmap)
        binding.lensImageView.visibility = View.VISIBLE
        binding.imagePlaceholder.visibility = View.GONE
        binding.imageToolsLayout.visibility = View.VISIBLE
        binding.lensControlsBar.visibility = View.GONE
        binding.btnExtract.isEnabled = true

        if (old != null && old !== bitmap && !old.isRecycled) {
            old.recycle()
        }

        if (autoScan) {
            runExtraction()
        }
    }

    private fun runExtraction() {
        val bitmap = selectedBitmap ?: return
        if (isProcessing) return

        if (isOnlineSection && !onlineAiEngine.hasApiKey()) {
            showApiKeyDialog()
            return
        }

        isProcessing = true
        binding.btnExtract.isEnabled = false
        binding.btnExtract.text = if (isOnlineSection) {
            "جاري الاستخراج والتحسين بالذكاء الاصطناعي..."
        } else {
            "جاري الفحص الذكي وكشف الاتجاه وتحديد النصوص..."
        }
        binding.progressBar.visibility = View.VISIBLE
        binding.scanLaserView.startScanning()

        lifecycleScope.launch {
            try {
                val localResult = ocrEngine.recognize(
                    source = bitmap,
                    rotationDegrees = 0f,
                    enhance = binding.switchEnhance.isChecked,
                    mode = currentMode,
                    autoDetectOrientation = true,
                    keepOriginalCoords = false
                )

                val displayBitmap = if (localResult.detectedRotationDegrees != 0 &&
                    localResult.correctedBitmap != null
                ) {
                    val corrected = localResult.correctedBitmap
                    val old = selectedBitmap
                    selectedBitmap = corrected
                    // Bind the new upright bitmap BEFORE recycling the old bitmap
                    binding.lensImageView.setImageAndBlocks(
                        bitmap = corrected,
                        detectedBlocks = localResult.blocks,
                        imageWidth = localResult.imageWidth,
                        imageHeight = localResult.imageHeight,
                        fillView = false
                    )
                    if (old != null && old !== corrected && !old.isRecycled) {
                        old.recycle()
                    }
                    showToast("تم تعديل اتجاه الصورة تلقائياً (${localResult.detectedRotationDegrees}°) ✨")
                    corrected
                } else {
                    binding.lensImageView.setImageAndBlocks(
                        bitmap = bitmap,
                        detectedBlocks = localResult.blocks,
                        imageWidth = localResult.imageWidth,
                        imageHeight = localResult.imageHeight,
                        fillView = false
                    )
                    bitmap
                }

                lastOcrResult = localResult

                if (localResult.blocks.isNotEmpty()) {
                    binding.lensControlsBar.visibility = View.VISIBLE
                    val rotPart = if (localResult.detectedRotationDegrees != 0) {
                        " • تدوير ${localResult.detectedRotationDegrees}°"
                    } else ""
                    binding.lensHintText.text =
                        "تمييز ${localResult.blocks.size} كلمة/رقم$rotPart • المس أو اضغط مرتين للسطر"
                } else {
                    binding.lensControlsBar.visibility = View.GONE
                }

                rawExtractedText = localResult.text

                if (isOnlineSection) {
                    val aiText = onlineAiEngine.extractAndEnhanceFromBitmap(displayBitmap, currentMode)
                    enhancedExtractedText = aiText.ifBlank { localResult.enhancedText }
                    showingEnhancedView = true
                    binding.chipViewEnhanced.isChecked = true
                    setEditorText(enhancedExtractedText)
                    lastAiStatusSummary = if (localResult.detectedRotationDegrees != 0) {
                        "ذكاء اصطناعي سحابي ✨ • تم تعديل اتجاه الصورة (${localResult.detectedRotationDegrees}°)"
                    } else {
                        "ذكاء اصطناعي سحابي ✨ • تم تمييز ${localResult.blocks.size} كلمة/رقم"
                    }
                    MotionEffects.pulsePop(binding.outputGlassCard)
                    showToast("تم استخراج النص وتحسينه بالذكاء الاصطناعي ✨")
                } else {
                    enhancedExtractedText = localResult.enhancedText
                    showingEnhancedView = true
                    binding.chipViewEnhanced.isChecked = true
                    setEditorText(enhancedExtractedText)

                    val rotInfo = if (localResult.detectedRotationDegrees != 0) {
                        " • تدوير ${localResult.detectedRotationDegrees}°"
                    } else ""
                    val noiseInfo = if (localResult.removedNoiseCount > 0) {
                        " • تصفية ${localResult.removedNoiseCount}"
                    } else ""
                    lastAiStatusSummary =
                        "النموذج المحلي v3: ${localResult.aiVisionLabel}$rotInfo • ${localResult.blocks.size} كلمة/رقم$noiseInfo"

                    if (enhancedExtractedText.isNotBlank()) {
                        MotionEffects.pulsePop(binding.outputGlassCard)
                        showToast("تم تمييز ${localResult.blocks.size} كلمة/رقم (${localResult.aiVisionLabel}) ✨")
                    } else {
                        showToast("لم يتم العثور على نص واضح في الصورة")
                    }
                }
            } catch (e: Exception) {
                showToast(e.localizedMessage ?: "تعذّر استخراج النص")
            } finally {
                isProcessing = false
                binding.btnExtract.isEnabled = selectedBitmap != null
                applySectionUI()
                binding.progressBar.visibility = View.GONE
                binding.scanLaserView.stopScanning()
            }
        }
    }

    private fun refreshOutputControls(confidence: Int?) {
        val text = binding.resultEditText.text?.toString().orEmpty()
        val trimmed = text.trim()
        val hasText = trimmed.isNotEmpty()
        val analyzed = AiTextEnhancer.enhanceText(text)
        val numbers = analyzed.numbers
        val allEntities = (numbers + analyzed.emails + analyzed.urls).distinct()

        binding.btnCopyAll.isEnabled = hasText
        binding.btnAiPolish.isEnabled = hasText && !isProcessing
        binding.btnShare.isEnabled = hasText
        binding.btnClear.isEnabled = hasText
        binding.btnCopyNumbers.isEnabled = numbers.isNotEmpty()
        binding.btnConvertDigits.isEnabled = numbers.isNotEmpty()

        if (hasText) {
            val words = trimmed.split(Regex("\\s+")).filter { it.isNotEmpty() }.size
            val confPart = if (!isOnlineSection && confidence != null) " • الدقة $confidence%" else " • محسّن ✨"
            binding.statsText.text = "$words كلمة • ${numbers.size} رقم$confPart"
            binding.statsText.visibility = View.VISIBLE
        } else {
            binding.statsText.visibility = View.GONE
        }

        binding.numbersChipGroup.removeAllViews()
        if (allEntities.isNotEmpty()) {
            binding.numbersSection.visibility = View.VISIBLE
            for (entity in allEntities) {
                val chip = Chip(this).apply {
                    this.text = entity
                    isClickable = true
                    layoutDirection = View.LAYOUT_DIRECTION_LTR
                    setOnClickListener {
                        copyToClipboard(entity, "تم النسخ: $entity")
                    }
                }
                binding.numbersChipGroup.addView(chip)
            }
        } else {
            binding.numbersSection.visibility = View.GONE
        }
    }

    private fun copyToClipboard(text: String, toastMessage: String) {
        val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText("EnhancedExtractedText", text))
        showToast(toastMessage)
    }

    private fun showToast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        super.onDestroy()
        selectedBitmap?.recycle()
        selectedBitmap = null
        InMemoryImageStore.clear()
    }
}
