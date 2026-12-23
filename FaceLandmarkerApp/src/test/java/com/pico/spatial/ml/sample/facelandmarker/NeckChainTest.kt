package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NeckChainTest {
    /** Row-major face -> Stage: yaw about +Y, then pitch about the head's own X, uniform scale. */
    private fun pose(yaw: Double, pitch: Double = 0.0, scale: Double = 1.0, at: DoubleArray = doubleArrayOf(.2, 1.5, -1.0)): FloatArray {
        val cy = cos(yaw); val sy = sin(yaw); val cp = cos(pitch); val sp = sin(pitch)
        val r = doubleArrayOf(cy, sy * sp, sy * cp, 0.0, cp, -sp, -sy, cy * sp, cy * cp)
        return FloatArray(16) {
            val row = it / 4; val col = it % 4
            when {
                row == 3 -> if (col == 3) 1f else 0f
                col == 3 -> at[row].toFloat()
                else -> (r[row * 3 + col] * scale).toFloat()
            }
        }
    }

    @Test fun headingIsTheYawOfTheFaceAxis() {
        assertEquals(.6, NeckChain.headYaw(pose(.6)), 1e-6)
        assertEquals(-1.1, NeckChain.headYaw(pose(-1.1, pitch = .3)), 1e-6)
    }

    @Test fun uprightHeadGivesAStraightVerticalNeck() {
        val p = pose(.4)
        val chain = NeckChain.solve(p, .4)
        assertEquals(NeckChain.SEGMENTS, chain.size)
        for (i in 1 until chain.size) {
            assertEquals(chain[0].position[0], chain[i].position[0], 1e-6)
            assertEquals(chain[0].position[2], chain[i].position[2], 1e-6)
            assertEquals(-NeckChain.SEGMENT_LENGTH, chain[i].position[1] - chain[i - 1].position[1], 1e-6)
        }
        // Top joint is the canonical offset carried by the pose.
        val t = NeckChain.TOP
        assertEquals(.2 + cos(.4) * t[0] + sin(.4) * t[2], chain[0].position[0], 1e-6)
        assertEquals(1.5 + t[1], chain[0].position[1], 1e-6)
    }

    @Test fun segmentsFollowTheHeadWithFallingWeight() {
        // Head nodding 30 degrees over shoulders that stay upright.
        val chain = NeckChain.solve(pose(0.0, pitch = .5236), 0.0)
        val tilt = chain.map { s ->
            val down = NeckChain.rotate(s.quaternion, doubleArrayOf(0.0, -1.0, 0.0))
            Math.toDegrees(kotlin.math.acos(-down[1]))
        }
        NeckChain.WEIGHTS.forEachIndexed { i, w -> assertEquals(30.0 * w, tilt[i], .05) }
        assertTrue(tilt.zipWithNext().all { (a, b) -> a > b })
    }

    @Test fun scaleStretchesTheChainOnly() {
        val a = NeckChain.solve(pose(0.0, scale = 1.0), 0.0)
        val b = NeckChain.solve(pose(0.0, scale = 1.2), 0.0)
        assertEquals(1.2 * (a[4].position[1] - a[0].position[1]), b[4].position[1] - b[0].position[1], 1e-6)
        for (i in a.indices) for (k in 0..3) assertEquals(a[i].quaternion[k], b[i].quaternion[k], 1e-6)
    }

    @Test fun shouldersTurnSlowlyAndAreDraggedPastTheTwistLimit() {
        assertEquals(1.0, NeckChain.followYaw(null, 1.0, .011), 0.0)
        val step = NeckChain.followYaw(0.0, .5, .011)
        assertTrue(step > 0 && step < .02)
        var yaw = 0.0
        repeat(400) { yaw = NeckChain.followYaw(yaw, .5, .011) }
        assertEquals(.5, yaw, .02)
        // A 120 degree head turn leaves the shoulders exactly MAX_TWIST behind.
        val far = NeckChain.followYaw(0.0, 120 * PI / 180, .011)
        assertEquals(120 * PI / 180 - NeckChain.MAX_TWIST, far, 1e-9)
        // Across the +-pi seam it takes the short way round.
        val seam = NeckChain.followYaw(3.1, -3.1, .011)
        assertTrue(seam > 3.1 || seam < -3.1)
    }

    @Test fun tubesFaceOutwardsAndOverlapTheirNeighbours() {
        for (i in 0 until NeckChain.SEGMENTS) {
            val (v, idx) = NeckChain.tube(i)
            assertEquals(0, idx.size % 3)
            assertTrue(idx.all { it in 0 until v.size / 3 })
            for (t in idx.indices step 3) {
                fun p(k: Int) = DoubleArray(3) { v[idx[t + k] * 3 + it].toDouble() }
                val a = p(0); val b = p(1); val c = p(2)
                val e1 = DoubleArray(3) { b[it] - a[it] }; val e2 = DoubleArray(3) { c[it] - a[it] }
                val n = doubleArrayOf(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
                val centre = DoubleArray(3) { (a[it] + b[it] + c[it]) / 3 }
                assertTrue("segment $i triangle ${t / 3}", n[0] * centre[0] + n[2] * centre[2] > 0)
            }
            val ys = (0 until v.size / 3).map { v[it * 3 + 1] }
            assertTrue(ys.max() > 0f && abs(ys.min()) > NeckChain.SEGMENT_LENGTH)
        }
    }
}
