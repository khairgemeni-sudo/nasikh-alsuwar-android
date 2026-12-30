package com.nasikh.offlineocr

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.chip.Chip
import com.nasikh.offlineocr.databinding.ActivityMainBinding
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var ocrEngine: OfflineOcrEngine

    private var selectedBitmap: Bitmap? = null
    private var rotationDegrees: Float = 0f
    private var currentMode: OcrMode = OcrMode.BOTH
    private var isProcessing: Boolean = false

    private val pickImageLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            uri?.let { loadBitmapFromUri(it) }
        }

    private val directCameraLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == RESULT_OK) {
                val bmp = InMemoryImageStore.consume()
                if (bmp != null) {
                    setSelectedBitmap(bmp)
                    // Auto-extract immediately so the user gets text without saving any photo
                    runExtraction()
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
                showToast("يرجى تفعيل صلاحية الظهور فوق التطبيقات لاستخدام الزر العائم")
            }
        }

    private val notificationPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) {
            // Continue regardless of notification toggle; MediaProjection consent is next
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
                showToast("تم تفعيل الزر العائم — انتقل لأي شاشة أو صورة واضغط «نسخ الشاشة»")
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

        // Pre-copy bundled Arabic & English models on startup in background
        lifecycleScope.launch {
            runCatching { ocrEngine.ensureModelsReady() }
        }

        setupListeners()
    }

    private fun setupListeners() {
        binding.modeChipGroup.setOnCheckedStateChangeListener { _, checkedIds ->
            currentMode = when (checkedIds.firstOrNull()) {
                R.id.chipArabic -> OcrMode.ARABIC
                R.id.chipEnglish -> OcrMode.ENGLISH
                R.id.chipNumbers -> OcrMode.NUMBERS
                else -> OcrMode.BOTH
            }
        }

        binding.btnScreenCapture.setOnClickListener {
            startScreenCaptureFlow()
        }

        binding.imageFrame.setOnClickListener {
            if (selectedBitmap == null) {
                pickImageLauncher.launch("image/*")
            }
        }

        binding.btnGallery.setOnClickListener {
            pickImageLauncher.launch("image/*")
        }

        binding.btnCamera.setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
            ) {
                launchDirectCamera()
            } else {
                requestCameraPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
        }

        binding.btnRotateLeft.setOnClickListener {
            rotationDegrees = (rotationDegrees - 90f + 360f) % 360f
            binding.previewImage.rotation = rotationDegrees
        }

        binding.btnRotateRight.setOnClickListener {
            rotationDegrees = (rotationDegrees + 90f) % 360f
            binding.previewImage.rotation = rotationDegrees
        }

        binding.btnExtract.setOnClickListener {
            runExtraction()
        }

        binding.resultEditText.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) {
                refreshOutputControls(null)
            }
        })

        binding.btnCopyAll.setOnClickListener {
            val text = binding.resultEditText.text?.toString().orEmpty()
            if (text.isNotBlank()) {
                copyToClipboard(text, "تم نسخ النص بالكامل")
            }
        }

        binding.btnCopyNumbers.setOnClickListener {
            val numbers = OfflineOcrEngine.extractNumbers(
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
            binding.resultEditText.setText(converted)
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
                startActivity(Intent.createChooser(intent, "مشاركة النص المستخرج"))
            }
        }

        binding.btnClear.setOnClickListener {
            binding.resultEditText.setText("")
            binding.statsText.visibility = View.GONE
            refreshOutputControls(null)
        }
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
            showToast("اسمح للتطبيق بالظهور فوق التطبيقات الأخرى لتفعيل الزر العائم")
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
                contentResolver.openInputStream(uri)?.use { stream ->
                    BitmapFactory.decodeStream(stream)
                }
            }

            if (bitmap == null) {
                showToast("تعذّرت قراءة الصورة")
                return
            }

            setSelectedBitmap(bitmap)
        } catch (_: Exception) {
            showToast("حدث خطأ أثناء فتح الصورة")
        }
    }

    private fun setSelectedBitmap(bitmap: Bitmap) {
        selectedBitmap?.let { old ->
            if (old !== bitmap && !old.isRecycled) old.recycle()
        }
        selectedBitmap = bitmap
        rotationDegrees = 0f

        binding.previewImage.setImageBitmap(bitmap)
        binding.previewImage.rotation = 0f
        binding.previewImage.visibility = View.VISIBLE
        binding.imagePlaceholder.visibility = View.GONE
        binding.imageToolsLayout.visibility = View.VISIBLE
        binding.btnExtract.isEnabled = true
    }

    private fun runExtraction() {
        val bitmap = selectedBitmap ?: return
        if (isProcessing) return

        isProcessing = true
        binding.btnExtract.isEnabled = false
        binding.btnExtract.text = getString(R.string.btn_extracting)
        binding.progressBar.visibility = View.VISIBLE

        lifecycleScope.launch {
            try {
                val result = ocrEngine.recognize(
                    source = bitmap,
                    rotationDegrees = rotationDegrees,
                    enhance = binding.switchEnhance.isChecked,
                    mode = currentMode
                )

                binding.resultEditText.setText(result.text)
                refreshOutputControls(result.confidence)

                if (result.text.isNotBlank()) {
                    showToast("تم استخراج النص بنجاح")
                } else {
                    showToast("لم يتم العثور على نص واضح في الصورة")
                }
            } catch (e: Exception) {
                showToast("تعذّر استخراج النص: ${e.localizedMessage ?: "خطأ غير متوقع"}")
            } finally {
                isProcessing = false
                binding.btnExtract.isEnabled = selectedBitmap != null
                binding.btnExtract.text = getString(R.string.btn_extract)
                binding.progressBar.visibility = View.GONE
            }
        }
    }

    private fun refreshOutputControls(confidence: Int?) {
        val text = binding.resultEditText.text?.toString().orEmpty()
        val trimmed = text.trim()
        val hasText = trimmed.isNotEmpty()
        val numbers = OfflineOcrEngine.extractNumbers(text)

        binding.btnCopyAll.isEnabled = hasText
        binding.btnShare.isEnabled = hasText
        binding.btnClear.isEnabled = hasText
        binding.btnCopyNumbers.isEnabled = numbers.isNotEmpty()
        binding.btnConvertDigits.isEnabled = numbers.isNotEmpty()

        if (hasText && confidence != null) {
            val words = trimmed.split(Regex("\\s+")).filter { it.isNotEmpty() }.size
            binding.statsText.text = "$words كلمة • ${numbers.size} رقم • الدقة $confidence%"
            binding.statsText.visibility = View.VISIBLE
        } else if (!hasText) {
            binding.statsText.visibility = View.GONE
        }

        binding.numbersChipGroup.removeAllViews()
        if (numbers.isNotEmpty()) {
            binding.numbersSection.visibility = View.VISIBLE
            for (num in numbers) {
                val chip = Chip(this).apply {
                    this.text = num
                    isClickable = true
                    layoutDirection = View.LAYOUT_DIRECTION_LTR
                    setOnClickListener {
                        copyToClipboard(num, "تم نسخ الرقم: $num")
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
        clipboard.setPrimaryClip(ClipData.newPlainText("ExtractedText", text))
        showToast(toastMessage)
    }

    private fun showToast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    override fun onDestroy() {
        super.onDestroy()
        selectedBitmap?.recycle()
        selectedBitmap = null
        InMemoryImageStore.clear()
    }
}
