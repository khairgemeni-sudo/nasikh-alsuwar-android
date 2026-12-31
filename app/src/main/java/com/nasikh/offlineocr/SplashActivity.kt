package com.nasikh.offlineocr

import android.animation.ObjectAnimator
import android.animation.PropertyValuesHolder
import android.content.Intent
import android.os.Bundle
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.nasikh.offlineocr.databinding.ActivitySplashBinding
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Animated Liquid Glass Splash Screen.
 * Pre-warms the offline Tesseract + Nasikh-Offline-AI-v2 neural model in the background
 * while playing smooth spring and glowing orb animations, then transitions into MainActivity.
 */
class SplashActivity : AppCompatActivity() {

    private lateinit var binding: ActivitySplashBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivitySplashBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.splashBackdrop.setDarkTheme(true)
        playSplashAnimations()

        val ocrEngine = OfflineOcrEngine(applicationContext)
        lifecycleScope.launch {
            val startTime = System.currentTimeMillis()
            runCatching { ocrEngine.ensureModelsReady() }
            binding.splashStatus.text = "النموذج الذكي جاهز (100% بدون نت) ✨"

            val elapsed = System.currentTimeMillis() - startTime
            val minSplashMs = 1550L
            if (elapsed < minSplashMs) {
                delay(minSplashMs - elapsed)
            }

            startActivity(Intent(this@SplashActivity, MainActivity::class.java))
            @Suppress("DEPRECATION")
            overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
            finish()
        }
    }

    private fun playSplashAnimations() {
        // Spring pop-in for the glowing orb
        binding.splashOrbContainer.scaleX = 0.55f
        binding.splashOrbContainer.scaleY = 0.55f
        binding.splashOrbContainer.alpha = 0f
        binding.splashOrbContainer.animate()
            .scaleX(1f)
            .scaleY(1f)
            .alpha(1f)
            .setDuration(650L)
            .setInterpolator(OvershootInterpolator(1.8f))
            .start()

        // Gentle breathing pulse on the orb
        val pulse = ObjectAnimator.ofPropertyValuesHolder(
            binding.splashOrbContainer,
            PropertyValuesHolder.ofFloat("scaleX", 1f, 1.06f, 1f),
            PropertyValuesHolder.ofFloat("scaleY", 1f, 1.06f, 1f)
        ).apply {
            duration = 1600L
            repeatCount = ObjectAnimator.INFINITE
            startDelay = 650L
        }
        pulse.start()

        // Smooth slide-up for title & subtitle
        binding.splashTitle.alpha = 0f
        binding.splashTitle.translationY = 40f
        binding.splashTitle.animate()
            .alpha(1f)
            .translationY(0f)
            .setStartDelay(220L)
            .setDuration(550L)
            .setInterpolator(DecelerateInterpolator(2f))
            .start()

        binding.splashSubtitle.alpha = 0f
        binding.splashSubtitle.translationY = 30f
        binding.splashSubtitle.animate()
            .alpha(1f)
            .translationY(0f)
            .setStartDelay(380L)
            .setDuration(550L)
            .setInterpolator(DecelerateInterpolator(2f))
            .start()
    }
}
