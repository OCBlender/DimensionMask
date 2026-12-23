package com.pico.spatial.ml.sample.facelandmarker

import org.junit.Assert.assertEquals
import org.junit.Test

class CalibrationProfileTest {
    @Test fun profileIsChosenByRomThenDevice() {
        assertEquals(FaceCalibrationProfile.SWAN_STEREO, FaceCalibrationProfile.forRom(FaceCalibrationProfile.SWAN_ROM, "swan"))
        assertEquals(FaceCalibrationProfile.SWAN_RETAIL, FaceCalibrationProfile.forRom("Pico/swan/swan:16/x/20261121214031:user/release-keys", "swan"))
        assertEquals(FaceCalibrationProfile.SERVICE, FaceCalibrationProfile.forRom("other", "phoenix"))
        assertEquals(FaceCalibrationProfile.SERVICE, FaceCalibrationProfile.forRom("other"))
    }

    @Test fun retailWorkingImageHasSquarePixelsAndKeepsTheImageCentre() {
        val p = FaceCalibrationProfile.SWAN_RETAIL
        val t = p.imageTransform; val k = p.sourceIntrinsics
        // Working focal lengths: x is squeezed by t[0], y untouched.
        assertEquals(k[4], k[0] * t[0], 1e-2f)
        // The centre column of the 3248 px service image stays where it is.
        assertEquals(1623.5f, t[0] * 1623.5f + t[2], 1e-2f)
        assertEquals(5f, p.modelMode, 0f)
        assertEquals(0f, FaceCalibrationProfile.SERVICE.modelMode, 0f)
    }

    @Test fun retailRegistersFromTheEyeAndKeepsTheOpticalRotation() {
        // Left camera -> head as reported by the service (row-major), with a small rotation.
        val optical = floatArrayOf(
            .9999f, .001f, .01f, -.02686f,
            -.001f, 1f, 0f, .04312f,
            -.01f, 0f, .9999f, -.04861f,
            0f, 0f, 0f, 1f,
        )
        val h = FaceCalibrationProfile.SWAN_RETAIL.hmdFromCamera(optical)
        for (r in 0..2) for (c in 0..2) assertEquals(optical[r * 4 + c], h[r * 4 + c], 0f)
        assertEquals(-.03186f, h[3], 1e-6f)
        assertEquals(0f, h[7], 0f); assertEquals(0f, h[11], 0f)
        assertEquals(-.02686f, optical[3], 0f)                   // the input is not modified
        assertEquals(optical.toList(), FaceCalibrationProfile.SERVICE.hmdFromCamera(optical).toList())
    }
}
