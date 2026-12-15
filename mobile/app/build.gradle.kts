plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.example.leafdisease"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.leafdisease"
        minSdk = 24                 // Android 7.0+, covers ~98% of phones
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    // IMPORTANT: the .tflite is memory-mapped with AssetFileDescriptor, which
    // only works if the asset is NOT compressed inside the APK.
    androidResources {
        noCompress += "tflite"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.0")
    implementation("com.google.android.material:material:1.12.0")

    // TensorFlow Lite runtime (on-device inference, no internet needed).
    // If Gradle cannot resolve 2.16.1, change it to 2.14.0.
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
}