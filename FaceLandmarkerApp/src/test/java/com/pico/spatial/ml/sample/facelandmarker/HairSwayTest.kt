package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.*
import org.junit.Test

class HairSwayTest {
    private fun pose(x: Double = 0.0, yaw: Double = 0.0, roll: Double = 0.0): FloatArray {
        // roll about +Z (head tilts towards its right shoulder for positive roll seen from the front), then yaw about +Y
        val qr = doubleArrayOf(0.0, 0.0, sin(roll / 2), cos(roll / 2))
        val qy = doubleArrayOf(0.0, sin(yaw / 2), 0.0, cos(yaw / 2))
        val q = doubleArrayOf(
            qy[3] * qr[0] + qy[0] * qr[3] + qy[1] * qr[2] - qy[2] * qr[1],
            qy[3] * qr[1] - qy[0] * qr[2] + qy[1] * qr[3] + qy[2] * qr[0],
            qy[3] * qr[2] + qy[0] * qr[1] - qy[1] * qr[0] + qy[2] * qr[3],
            qy[3] * qr[3] - qy[0] * qr[0] - qy[1] * qr[1] - qy[2] * qr[2],
        )
        return PosePredictor.matrix(doubleArrayOf(x, 1.5, -1.0), q, 1.0)
    }
    private val L = 0; private val R = 1; private val F = 2; private val B = 3; private val TL = 4; private val TR = 5
    private fun run(sway: HairSway, from: Double, to: Double, path: (Double) -> FloatArray, each: (Double) -> Unit = {}) {
        var t = from
        while (t < to) { sway.step(path(t), t); each(t); t += 1.0 / 90 }
    }

    @Test fun stillHeadKeepsHairAtRest() {
        val s = HairSway(); run(s, 0.0, 2.0, { pose() })
        assertTrue(s.weights.all { it == 0f })
    }
    @Test fun hairTrailsWhenTheHeadStartsMovingThenSettles() {
        val s = HairSway(); var peakR = 0f; var peakL = 0f
        // Head accelerates towards +x (its left) for 0.3 s, then moves on steadily.
        run(s, 0.0, 3.0, { t -> pose(x = if (t < 1.0) 0.0 else if (t < 1.3) 1.5 * (t - 1.0) * (t - 1.0) else .135 + .9 * (t - 1.3)) }) {
            peakR = maxOf(peakR, s.weights[R]); peakL = maxOf(peakL, s.weights[L])
        }
        assertTrue("tips lag towards -x first: $peakR", peakR > .2f)
        assertTrue("and stay bounded: $peakR", peakR <= 1f)
        assertTrue("settles while moving steadily: ${s.weights.toList()}", s.weights[R] < .3f)
        val t = HairSway(); run(t, 0.0, 1.0, { pose() }); run(t, 1.0, 6.0, { pose(x = .135) })
        assertTrue(t.weights.all { it < .02f })
    }
    @Test fun tiltedHeadLetsHairHangTowardsTheFloor() {
        val s = HairSway(); run(s, 0.0, 4.0, { t -> pose(roll = if (t < 1.0) 0.0 else minOf(t - 1.0, 1.0) * .35) })
        // Rolled +20 deg about +Z: the head's -Y points towards +x and down, true down is at head -x.
        assertTrue("${s.weights.toList()}", s.weights[R] > .3f && s.weights[L] == 0f)
        val o = HairSway(); run(o, 0.0, 4.0, { t -> pose(roll = if (t < 1.0) 0.0 else -minOf(t - 1.0, 1.0) * .35) })
        assertTrue(o.weights[L] > .3f && o.weights[R] == 0f)
    }
    @Test fun quickTurnTwistsHairAgainstTheTurnAndDecays() {
        val s = HairSway(); var peakTR = 0f; var peakTL = 0f
        run(s, 0.0, 4.0, { t -> pose(yaw = if (t < 1.0) 0.0 else if (t < 1.25) (t - 1.0) * 4.0 else 1.0) }) {
            if (it < 1.25) peakTR = maxOf(peakTR, s.weights[TR]) else peakTL = maxOf(peakTL, s.weights[TL])
        }
        assertTrue("lags a +yaw turn: $peakTR", peakTR > .3f)
        assertTrue("swings through when the head stops: $peakTL", peakTL > .1f)
        assertTrue(s.weights[TL] < .03f && s.weights[TR] < .03f)
    }
    @Test fun teleportAndPauseDoNotWhip() {
        val s = HairSway(); run(s, 0.0, 1.0, { pose() })
        s.step(pose(x = .8), 1.0 + 1.0 / 90)                    // re-placement
        assertTrue(s.weights.all { it == 0f })
        s.step(pose(x = 1.6, yaw = 2.0), 3.0)                   // after a pause
        assertTrue(s.weights.all { it == 0f })
        s.step(FloatArray(16) { Float.NaN }, 3.1)               // rejected, state kept
        assertTrue(s.weights.all { it.isFinite() })
    }
    @Test fun weightsStayInRangeUnderViolentMotion() {
        val s = HairSway()
        run(s, 0.0, 5.0, { t -> pose(x = .3 * sin(9.0 * t), yaw = 1.2 * sin(11.0 * t), roll = .6 * sin(7.0 * t)) }) {
            assertTrue(s.weights.all { it in 0f..1f })
            assertTrue(s.weights[F] <= HairSway.FORWARD_MAX.toFloat())
        }
    }
}
