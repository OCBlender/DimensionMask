package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.ml.sample.perception.CaptureTimeAligner
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptureTimeAlignerTest {
    private val identity = FloatArray(16) { if (it % 5 == 0) 1f else 0f }

    /** Wearer head: yaw/pitch oscillation plus a sideways sway, HMD -> stage, row-major. */
    private fun hmd(t: Double, amplitudeDeg: Double = 18.0, swayM: Double = .04 * amplitudeDeg / 18): FloatArray {
        val yaw = Math.toRadians(amplitudeDeg) * sin(2 * Math.PI * .8 * t)
        val pitch = Math.toRadians(amplitudeDeg * .4) * sin(2 * Math.PI * .55 * t + 1)
        val cy = cos(yaw); val sy = sin(yaw); val cp = cos(pitch); val sp = sin(pitch)
        val r = doubleArrayOf(cy, sy * sp, sy * cp, 0.0, cp, -sp, -sy, cy * sp, cy * cp)
        val x = swayM * sin(2 * Math.PI * .6 * t)
        return floatArrayOf(
            r[0].toFloat(), r[1].toFloat(), r[2].toFloat(), x.toFloat(),
            r[3].toFloat(), r[4].toFloat(), r[5].toFloat(), 1.6f,
            r[6].toFloat(), r[7].toFloat(), r[8].toFloat(), 0f,
            0f, 0f, 0f, 1f,
        )
    }

    /**
     * A still colleague 1.1 m away while the wearer moves. The history stamps each true pose `lag`
     * seconds late; the camera (= HMD here) reports depth multiplied by `depthError` (focal-length
     * error), so the correction to find is 1/depthError.
     */
    private fun run(lag: Double, seconds: Double, amplitudeDeg: Double = 18.0, noiseMm: Double = 2.0,
                    personDrift: Double = 0.0, depthError: Double = 1.0,
                    aligner: CaptureTimeAligner = CaptureTimeAligner()): Pair<CaptureTimeAligner, List<CaptureTimeAligner.Estimate>> {
        val history = { s: Double -> hmd(s - lag, amplitudeDeg) }
        val rnd = Random(7)
        val out = ArrayList<CaptureTimeAligner.Estimate>()
        var t = 10.0
        var nextEstimate = t + .5
        while (t < 10.0 + seconds) {
            val face = floatArrayOf((.05 + personDrift * (t - 10)).toFloat(), 1.55f, -1.1f)
            val camera = CaptureTimeAligner.toLocal(hmd(t, amplitudeDeg), face)
            camera[2] *= depthError
            for (i in 0..2) camera[i] += rnd.nextDouble(-1.0, 1.0) * noiseMm / 1000
            aligner.add(t, camera, identity)
            if (t >= nextEstimate) { aligner.estimate(history)?.let(out::add); nextEstimate += .5 }
            t += 1 / 30.0
        }
        return aligner to out
    }

    @Test fun findsLateStampedHistory() {
        val (a, est) = run(lag = .032, seconds = 12.0)
        assertTrue(a.acceptedCount >= 4)
        assertEquals(.032, a.offset, .003)
        assertEquals(1.0, a.depthScale, .03)
        assertTrue(est.any { it.accepted && it.residualAtStartMm > 3 * it.residualMm })
    }

    @Test fun findsPredictedHistory() {
        val (a, _) = run(lag = -.045, seconds = 12.0)
        assertEquals(-.045, a.offset, .003)
    }

    @Test fun findsDepthScaleWhenTheFaceSweepsAcrossTheView() {
        // Depth over-estimated by 22 % (the wearer had set the head to 122 %).
        val (a, est) = run(lag = 0.0, seconds = 14.0, depthError = 1.22)
        assertTrue(a.acceptedDepthCount >= 4)
        assertEquals(1 / 1.22, a.depthScale, .03)
        assertTrue(est.any { it.depthAccepted && it.sweepDegrees > 20 })
    }

    @Test fun findsOffsetAndDepthTogether() {
        val (a, _) = run(lag = .03, seconds = 16.0, depthError = 1 / .85)
        assertEquals(.03, a.offset, .004)
        assertEquals(.85, a.depthScale, .03)
    }

    @Test fun slowlyWalkingPersonDoesNotBiasTheOffset() {
        val (a, _) = run(lag = .02, seconds = 12.0, personDrift = .15)
        assertEquals(.02, a.offset, .004)
    }

    @Test fun stillWearerGivesNoEstimate() {
        val (a, est) = run(lag = .03, seconds = 8.0, amplitudeDeg = .5, depthError = 1.2)
        assertEquals(0.0, a.offset, 0.0)
        assertEquals(1.0, a.depthScale, 0.0)
        assertTrue(est.none { it.accepted || it.depthAccepted })
    }

    @Test fun manualScaleIsKeptAndPersistedValuesLoad() {
        val a = CaptureTimeAligner(initialOffset = .01, initialDepthScale = .9)
        assertEquals(.01, a.offset, 0.0); assertEquals(.9, a.depthScale, 0.0)
        assertNull(a.estimate { hmd(it) })
        a.depthAuto = false; a.setManualDepthScale(.87)
        val (b, _) = run(lag = .04, seconds = 12.0, depthError = 1.25, aligner = a)
        assertEquals(.04, b.offset, .006)   // a wrong manual scale (.87 vs true .80) biases the offset slightly
        assertEquals(.87, b.depthScale, 1e-9)
        assertEquals(0.0, CaptureTimeAligner(initialOffset = .5).offset, 0.0)
        assertEquals(1.0, CaptureTimeAligner(initialDepthScale = 3.0).depthScale, 0.0)
        b.reset(); assertEquals(0.0, b.offset, 0.0); assertEquals(1.0, b.depthScale, 0.0); assertFalse(b.acceptedCount > 0)
    }
}
