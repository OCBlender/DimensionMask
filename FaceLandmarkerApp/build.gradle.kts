import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    alias(libs.plugins.compose.compiler)
}

android {
    namespace = "com.pico.spatial.ml.sample.facelandmarker"
    compileSdk = 35

    defaultConfig {
        applicationId = "local.ldk.headlab"
        minSdk = 31
        targetSdk = 35
        versionCode = 24
        versionName = "V1.0.0"
        ndk { abiFilters.add("arm64-v8a") }
    }

    buildTypes {
        getByName("release") {
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }

    androidResources {
        ignoreAssetsPattern = "!.svn:!.git:!*.scc:.*:!CVS:!thumbs.db:!picasa.ini:!*~:helmet"
        noCompress.add(".bundle")
        noCompress.add(".glb")
        noCompress.add(".gltf")
        noCompress.add(".json")
        noCompress.add(".tflite")
        noCompress.add(".wav")
        noCompress.add(".usdz")
    }

    buildFeatures { compose = true }
    lint { disable.add("ComposeModifierMissing") }
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_1_8) }
}

dependencies {
    testImplementation(libs.junit)
    testImplementation("org.json:json:20240303")
    testImplementation(project(":perception"))
    implementation(platform(libs.spatial.bom))
    implementation(libs.spatial.ml.securemr)
    implementation(libs.spatial.ui.foundation)
    implementation(libs.spatial.ui.platform)
    implementation(libs.spatial.ui.design)
    implementation(libs.coroutines.android)
    implementation(project(":face-landmarker"))
    implementation(libs.spatial.core)
    implementation(libs.spatial.ml.readback)
    implementation(libs.activity.compose)
    implementation(libs.lifecycle.runtime.compose)
}
