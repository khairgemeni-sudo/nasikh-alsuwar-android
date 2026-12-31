plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.nasikh.offlineocr"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.nasikh.offlineocr"
        minSdk = 24
        targetSdk = 34
        versionCode = 7
        versionName = "4.0"
    }

    signingConfigs {
        create("release") {
            val ksFile = file("/home/antigravity/nasikh-release.keystore")
            if (ksFile.exists()) {
                storeFile = ksFile
                storePassword = System.getenv("NASIKH_KS_PASS") ?: "nasikh2026"
                keyAlias = "nasikh"
                keyPassword = System.getenv("NASIKH_KS_PASS") ?: "nasikh2026"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            val ksFile = file("/home/antigravity/nasikh-release.keystore")
            if (ksFile.exists()) {
                signingConfig = signingConfigs.getByName("release")
            }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    androidResources {
        noCompress += listOf("traineddata", "tflite")
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.activity:activity-ktx:1.9.2")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("com.github.adaptech-cz.Tesseract4Android:tesseract4android:4.7.0")
    implementation("com.google.mlkit:text-recognition:16.0.1")
}
