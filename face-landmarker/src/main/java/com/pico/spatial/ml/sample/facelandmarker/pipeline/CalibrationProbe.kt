package com.pico.spatial.ml.sample.facelandmarker

import android.content.Context
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession.Companion.ASSIGNMENT
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession.Companion.VST
import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeout

/**
 * Debug-only (0.3.12): one stereo VST exposure plus its calibration, read back for the projection
 * check against a head-locked marker grid (see FaceMeshController.armCalibTest). Never part of
 * the tracking graph.
 */
class CalibrationProbe(private val context: Context) {
    class Shot(
        val width: Int,
        val height: Int,
        val left: ByteArray,
        val right: ByteArray,
        val intrinsics: FloatArray,
        val leftToHead: FloatArray,
        val rightToHead: FloatArray?,
    )

    suspend fun capture(width: Int, height: Int, warmups: Int = 4): Shot {
        val session = SpatialMLGraphSession(width, height, FaceModelContract.ASSETS)
        try {
            val left = session.globalImage()
            val right = session.globalImage()
            val k = session.global(3, 3)
            val leftToHead = session.global(4, 4)
            val rightToHead = session.global(4, 4)
            val done = session.global(1, 1)
            suspend fun run(stereoPose: Boolean) {
                val pipeline = session.pipeline(context).apply {
                    val stamp = timestamp()
                    // SDK result order: right image, left image, timestamp, camera matrix.
                    op(VST, emptyList(), listOf(right, left, stamp, k))
                    namedOp(
                        CAMERA_TO_HEAD,
                        mapOf("timestamp" to stamp),
                        if (stereoPose) mapOf("left" to leftToHead, "right" to rightToHead) else mapOf("left" to leftToHead),
                    )
                    op(ASSIGNMENT, listOf(floats(1, 1, floatArrayOf(1f))), listOf(done))
                }
                repeat(warmups) {
                    session.reset(done, floatArrayOf(0f))
                    pipeline.submit()
                    withTimeout(8_000) { while (session.read(done, 1)[0] != 1f) delay(4) }
                    delay(120)
                }
            }
            val stereo = runCatching { run(true) }.isSuccess
            if (!stereo) run(false)
            return Shot(
                width, height,
                session.readBytes(left, width * height * 3),
                session.readBytes(right, width * height * 3),
                session.read(k, 9),
                session.read(leftToHead, 16),
                if (stereo) session.read(rightToHead, 16) else null,
            )
        } finally {
            session.close()
        }
    }

    private companion object {
        const val CAMERA_TO_HEAD = 22
    }
}
