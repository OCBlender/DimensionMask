// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.ml.sample.perception.StageRegistration

/** Paired image mapping, intrinsics and head correction. Values apply only to the named ROM. */
enum class FaceCalibrationProfile(val label: String) {
    SERVICE("系统默认"),
    SWAN_STEREO("Swan 测试 ROM 参数"),
    /**
     * Swan retail ROM 20261121, measured 2026-12-18 (HeadLab 0.3.12) against the compositor: a
     * head-locked marker grid in the composited view gives the eye projection (0.24 px rms), and
     * feature matches between that view and both rectified VST images give the camera model the
     * passthrough is displayed with (0.25-0.29 deg rms, four fits agree within 0.15 %):
     *  - the service image is anamorphic: fx 2303 / fy 1777 px (the service reports 2066 / 2089);
     *  - passthrough is shown as if each camera sat at its eye (no parallax term), so the camera
     *    origin is moved onto the eye while the optical rotation is kept.
     * With the service intrinsics the same check misses by 4.0 deg rms.
     */
    SWAN_RETAIL("本机实测标定");

    val imageTransform: FloatArray
        get() =
            when (this) {
                SWAN_STEREO -> floatArrayOf(.7673501372337341f, 0f, 377.70703125f, 0f, 1f, 0f, 0f, 0f, 1f)
                SWAN_RETAIL -> floatArrayOf(RetailCalibration.X_SCALE, 0f, RetailCalibration.X_OFFSET, 0f, 1f, 0f, 0f, 0f, 1f)
                SERVICE -> identity
            }

    val sourceIntrinsics: FloatArray
        get() =
            when (this) {
                SWAN_STEREO -> SwanCalibration.sourceIntrinsics
                SWAN_RETAIL -> RetailCalibration.sourceIntrinsics
                SERVICE -> FloatArray(9)
            }

    /**
     * Two-camera geometry as the displays present it (0.3.15), or null when it has not been measured
     * for this profile: source focal length along x, and the distance between the two eye views.
     */
    val stereo: StereoDepth.Geometry?
        get() = if (this == SWAN_RETAIL) StereoDepth.Geometry(RetailCalibration.FX.toDouble(), RetailCalibration.EYE_BASELINE) else null

    /** The model treats zero as service calibration and nonzero as supplied calibration. */
    val modelMode: Float
        get() = if (this == SERVICE) 0f else 5f

    fun serviceToStage(head: FloatArray, optical: FloatArray, service: FloatArray): FloatArray =
        StageRegistration.serviceToStage(head, hmdFromCamera(optical), service)

    /** Camera -> HMD transform this profile registers with. */
    fun hmdFromCamera(optical: FloatArray): FloatArray =
        when (this) {
            SWAN_STEREO -> StageRegistration.multiply(SwanCalibration.headCorrection, optical)
            SWAN_RETAIL ->
                optical.copyOf().also {
                    it[3] += RetailCalibration.EYE_SHIFT_X
                    it[7] = 0f
                    it[11] = 0f
                }
            SERVICE -> optical
        }

    companion object {
        const val SWAN_ROM =
            "Pico/swan/swan:16/BQ2A.260122.002-BP2A.250705.008/20261014024400:userdebug/test-keys"
        val identity: FloatArray
            get() = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)

        /** The test ROM keeps PICO's own pair; every other Swan build uses the retail measurement. */
        fun forRom(fingerprint: String, device: String = ""): FaceCalibrationProfile =
            when {
                fingerprint == SWAN_ROM -> SWAN_STEREO
                device == "swan" -> SWAN_RETAIL
                else -> SERVICE
            }
    }
}

/** See [FaceCalibrationProfile.SWAN_RETAIL]; tools and raw data in HeadLab-0312/tools. */
private object RetailCalibration {
    const val FX = 2303.0f
    const val FY = 1777.0f
    const val CX = 1608.9f
    const val CY = 1228.0f
    /** Working image = source squeezed in x about the image centre until pixels are square. */
    const val X_SCALE = FY / FX
    const val X_OFFSET = 1623.5f * (1f - X_SCALE)
    /** Camera x in the HMD frame is -26.9 / +36.9 mm, the measured eyes are at -31.6 / +31.6 mm: each camera is 5 mm right of its eye. */
    const val EYE_SHIFT_X = -.005f
    /** Distance between the two measured eye views (-31.6 / +31.6 mm). The cameras are 63.7 mm apart. */
    const val EYE_BASELINE = .0632
    val sourceIntrinsics: FloatArray
        get() = floatArrayOf(FX, 0f, CX, 0f, FY, CY, 0f, 0f, 1f)
}

/** Accepted camera/registration pair measured on Swan; never apply to another ROM implicitly. */
private object SwanCalibration {
    val sourceIntrinsics: FloatArray
        get() =
            floatArrayOf(
                2358.870351068085f,
                0f,
                1561.261136055872f,
                0f,
                1815.389847770632f,
                1222.179704991295f,
                0f,
                0f,
                1f,
            )

    val headCorrection: FloatArray
        get() =
            floatArrayOf(
                0.9997588246273411f,
                -0.0011340528732299644f,
                0.02193186047371193f,
                -0.004310512859900328f,
                0.0012597332461165298f,
                0.9999828613348418f,
                -0.005717526452179058f,
                -0.04409491847453374f,
                -0.021925000613598113f,
                0.00574377581939419f,
                0.999743118699714f,
                0.04219700998229438f,
                0f,
                0f,
                0f,
                1f,
            )
}
