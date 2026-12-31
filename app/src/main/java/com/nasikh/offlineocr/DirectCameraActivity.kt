package com.nasikh.offlineocr

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.ImageReader
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import android.view.Surface
import android.view.TextureView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import com.nasikh.offlineocr.databinding.ActivityDirectCameraBinding
import java.io.ByteArrayInputStream

/**
 * Direct Camera2 capture that decodes the captured frame directly into RAM
 * via ImageReader without ever saving a file to storage or gallery.
 */
class DirectCameraActivity : AppCompatActivity() {

    private lateinit var binding: ActivityDirectCameraBinding
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var previewRequestBuilder: CaptureRequest.Builder? = null
    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null

    private var sensorOrientation: Int = 90
    private var flashEnabled: Boolean = false
    private var isCapturing: Boolean = false

    private val surfaceTextureListener = object : TextureView.SurfaceTextureListener {
        override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
            openBackCamera()
        }

        override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {}
        override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean = true
        override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {}
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityDirectCameraBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.btnCloseCamera.setOnClickListener {
            setResult(RESULT_CANCELED)
            finish()
        }

        binding.btnToggleFlash.setOnClickListener {
            flashEnabled = !flashEnabled
            binding.btnToggleFlash.text = if (flashEnabled) "فلاش: مفتوح" else "فلاش: مغلق"
            updatePreviewFlash()
        }

        binding.btnCaptureNow.setOnClickListener {
            captureInMemory()
        }
    }

    override fun onResume() {
        super.onResume()
        startBackgroundThread()
        if (binding.cameraTextureView.isAvailable) {
            openBackCamera()
        } else {
            binding.cameraTextureView.surfaceTextureListener = surfaceTextureListener
        }
    }

    override fun onPause() {
        closeCamera()
        stopBackgroundThread()
        super.onPause()
    }

    private fun startBackgroundThread() {
        backgroundThread = HandlerThread("DirectCameraThread").also { it.start() }
        backgroundHandler = Handler(backgroundThread!!.looper)
    }

    private fun stopBackgroundThread() {
        backgroundThread?.quitSafely()
        try {
            backgroundThread?.join()
        } catch (_: InterruptedException) {
        }
        backgroundThread = null
        backgroundHandler = null
    }

    private fun openBackCamera() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            Toast.makeText(this, "صلاحية الكاميرا غير مفعّلة", Toast.LENGTH_SHORT).show()
            finish()
            return
        }

        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        try {
            val cameraId = manager.cameraIdList.firstOrNull { id ->
                val chars = manager.getCameraCharacteristics(id)
                chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
            } ?: manager.cameraIdList.firstOrNull()

            if (cameraId == null) {
                Toast.makeText(this, "لا توجد كاميرا متاحة على الجهاز", Toast.LENGTH_SHORT).show()
                finish()
                return
            }

            val chars = manager.getCameraCharacteristics(cameraId)
            sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90

            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val jpegSizes = map?.getOutputSizes(ImageFormat.JPEG)?.toList().orEmpty()
            val captureSize = chooseBestOcrSize(jpegSizes)

            imageReader = ImageReader.newInstance(
                captureSize.width,
                captureSize.height,
                ImageFormat.JPEG,
                2
            ).apply {
                setOnImageAvailableListener({ reader ->
                    val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                    try {
                        val buffer = image.planes[0].buffer
                        val bytes = ByteArray(buffer.remaining())
                        buffer.get(bytes)
                        val rawBitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                        if (rawBitmap != null) {
                            val upright = applyCameraOrientation(rawBitmap, bytes, sensorOrientation)
                            InMemoryImageStore.put(upright)
                            runOnUiThread {
                                setResult(RESULT_OK)
                                finish()
                            }
                        } else {
                            runOnUiThread {
                                isCapturing = false
                                binding.btnCaptureNow.isEnabled = true
                                Toast.makeText(
                                    this@DirectCameraActivity,
                                    "تعذّر التقاط الصورة، حاول مرة أخرى",
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        }
                    } finally {
                        image.close()
                    }
                }, backgroundHandler)
            }

            manager.openCamera(cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    createPreviewSession()
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    cameraDevice = null
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close()
                    cameraDevice = null
                    runOnUiThread {
                        Toast.makeText(
                            this@DirectCameraActivity,
                            "حدث خطأ في تشغيل الكاميرا",
                            Toast.LENGTH_SHORT
                        ).show()
                        finish()
                    }
                }
            }, backgroundHandler)
        } catch (e: Exception) {
            Toast.makeText(this, "تعذّر فتح الكاميرا", Toast.LENGTH_SHORT).show()
            finish()
        }
    }

    private fun chooseBestOcrSize(sizes: List<Size>): Size {
        if (sizes.isEmpty()) return Size(1600, 1200)
        // Prefer a crisp 1600-2200px image for fast, accurate OCR without excessive memory
        return sizes
            .filter { maxOf(it.width, it.height) in 1200..2400 }
            .maxByOrNull { it.width * it.height }
            ?: sizes.maxByOrNull { it.width * it.height }
            ?: Size(1600, 1200)
    }

    private fun createPreviewSession() {
        val camera = cameraDevice ?: return
        val readerSurface = imageReader?.surface ?: return
        val texture = binding.cameraTextureView.surfaceTexture ?: return
        texture.setDefaultBufferSize(1280, 720)
        val previewSurface = Surface(texture)

        try {
            val builder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(previewSurface)
                set(
                    CaptureRequest.CONTROL_AF_MODE,
                    CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                )
                set(
                    CaptureRequest.FLASH_MODE,
                    if (flashEnabled) CaptureRequest.FLASH_MODE_TORCH else CaptureRequest.FLASH_MODE_OFF
                )
            }
            previewRequestBuilder = builder

            @Suppress("DEPRECATION")
            camera.createCaptureSession(
                listOf(previewSurface, readerSurface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        if (cameraDevice == null) return
                        captureSession = session
                        try {
                            session.setRepeatingRequest(builder.build(), null, backgroundHandler)
                        } catch (_: Exception) {
                        }
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        runOnUiThread {
                            Toast.makeText(
                                this@DirectCameraActivity,
                                "تعذّر تجهيز معاينة الكاميرا",
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    }
                },
                backgroundHandler
            )
        } catch (_: Exception) {
        }
    }

    private fun updatePreviewFlash() {
        val session = captureSession ?: return
        val builder = previewRequestBuilder ?: return
        try {
            builder.set(
                CaptureRequest.FLASH_MODE,
                if (flashEnabled) CaptureRequest.FLASH_MODE_TORCH else CaptureRequest.FLASH_MODE_OFF
            )
            session.setRepeatingRequest(builder.build(), null, backgroundHandler)
        } catch (_: Exception) {
        }
    }

    private fun captureInMemory() {
        val camera = cameraDevice ?: return
        val session = captureSession ?: return
        val readerSurface = imageReader?.surface ?: return
        if (isCapturing) return

        isCapturing = true
        binding.btnCaptureNow.isEnabled = false

        try {
            val captureBuilder =
                camera.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(readerSurface)
                    set(
                        CaptureRequest.CONTROL_AF_MODE,
                        CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                    )
                    set(
                        CaptureRequest.JPEG_ORIENTATION,
                        sensorOrientation
                    )
                    set(
                        CaptureRequest.FLASH_MODE,
                        if (flashEnabled) CaptureRequest.FLASH_MODE_TORCH else CaptureRequest.FLASH_MODE_OFF
                    )
                }
            session.capture(captureBuilder.build(), null, backgroundHandler)
        } catch (e: Exception) {
            isCapturing = false
            binding.btnCaptureNow.isEnabled = true
            Toast.makeText(this, "تعذّر الالتقاط، حاول مرة أخرى", Toast.LENGTH_SHORT).show()
        }
    }

    private fun applyCameraOrientation(bitmap: Bitmap, jpegBytes: ByteArray, fallbackDegrees: Int): Bitmap {
        val exifOrientation = runCatching {
            ExifInterface(ByteArrayInputStream(jpegBytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_UNDEFINED
            )
        }.getOrDefault(ExifInterface.ORIENTATION_UNDEFINED)

        val matrix = Matrix()
        var needsTransform = false
        when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> {
                matrix.postRotate(90f)
                needsTransform = true
            }
            ExifInterface.ORIENTATION_ROTATE_180 -> {
                matrix.postRotate(180f)
                needsTransform = true
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> {
                matrix.postRotate(270f)
                needsTransform = true
            }
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> {
                matrix.postScale(-1f, 1f)
                needsTransform = true
            }
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
                matrix.postScale(1f, -1f)
                needsTransform = true
            }
            ExifInterface.ORIENTATION_NORMAL -> {
                // Already oriented properly according to JPEG EXIF
            }
            else -> {
                // Only apply sensorOrientation fallback if raw bitmap is still landscape
                if (fallbackDegrees != 0 && bitmap.width > bitmap.height) {
                    matrix.postRotate(fallbackDegrees.toFloat())
                    needsTransform = true
                }
            }
        }

        if (!needsTransform) return bitmap
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap && !bitmap.isRecycled) {
            bitmap.recycle()
        }
        return rotated
    }

    private fun closeCamera() {
        captureSession?.close()
        captureSession = null
        cameraDevice?.close()
        cameraDevice = null
        imageReader?.close()
        imageReader = null
    }
}
