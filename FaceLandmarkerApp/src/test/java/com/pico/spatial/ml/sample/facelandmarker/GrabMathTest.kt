package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GrabMathTest {
    private val eps = 1e-9

    private fun axisAngle(x: Double, y: Double, z: Double, a: Double) =
        doubleArrayOf(x * sin(a / 2), y * sin(a / 2), z * sin(a / 2), cos(a / 2))

    private fun sameRotation(expected: DoubleArray, actual: DoubleArray) {
        val sign = if (expected[3] * actual[3] + expected[0] * actual[0] + expected[1] * actual[1] + expected[2] * actual[2] < 0) -1.0 else 1.0
        assertArrayEquals(expected, DoubleArray(4) { actual[it] * sign }, 1e-7)
    }

    @Test fun quaternionMatrixRoundTrip() {
        val q = GrabMath.normalize(doubleArrayOf(.2, -.4, .1, .8))
        sameRotation(q, GrabMath.matToQuat(GrabMath.quatToMat(q)))
    }

    @Test fun identityMapKeepsRotation() {
        val q = axisAngle(0.0, 1.0, 0.0, .5)
        sameRotation(q, GrabMath.viewToLocal(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), q))
    }

    @Test fun pixelScaleIsIgnored() {
        val q = axisAngle(1.0, 0.0, 0.0, .3)
        val s = 0.0004
        sameRotation(q, GrabMath.viewToLocal(doubleArrayOf(s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s), q))
    }

    @Test fun yDownViewFlipsPitchAndRollButNotYaw() {
        val flip = doubleArrayOf(.001, 0.0, 0.0, 0.0, -.001, 0.0, 0.0, 0.0, .001)
        sameRotation(axisAngle(0.0, 1.0, 0.0, .4), GrabMath.viewToLocal(flip, axisAngle(0.0, 1.0, 0.0, .4)))
        sameRotation(axisAngle(1.0, 0.0, 0.0, -.4), GrabMath.viewToLocal(flip, axisAngle(1.0, 0.0, 0.0, .4)))
        sameRotation(axisAngle(0.0, 0.0, 1.0, -.4), GrabMath.viewToLocal(flip, axisAngle(0.0, 0.0, 1.0, .4)))
    }

    @Test fun turnKeepsPivotFixed() {
        val pos = doubleArrayOf(.3, 1.2, -.5)
        val rot = axisAngle(0.0, 1.0, 0.0, PI / 5)
        val scale = 1.1
        val pivot = GrabMath.HEAD_PIVOT
        fun world(p: DoubleArray, r: DoubleArray): DoubleArray {
            val o = GrabMath.rotate(r, DoubleArray(3) { pivot[it] * scale })
            return DoubleArray(3) { p[it] + o[it] }
        }
        for (parent in listOf(true, false)) {
            val out = GrabMath.turnAbout(pos, rot, scale, pivot, axisAngle(.6, .8, 0.0, .7), parent)
            assertArrayEquals(world(pos, rot), world(out.copyOfRange(0, 3), out.copyOfRange(3, 7)), eps)
        }
    }

    @Test fun sideTurnMatchesPreviewPlacement() {
        // Local turn by SIDE_YAW about the eye == PreviewPlacement's side pose from the same HMD.
        val hmd = floatArrayOf(1f, 0f, 0f, .1f, 0f, 1f, 0f, 1.6f, 0f, 0f, 1f, .2f, 0f, 0f, 0f, 1f)
        val front = PreviewPlacement.pose(hmd, false)
        val side = PreviewPlacement.pose(hmd, true)
        val r = doubleArrayOf(front[0].toDouble(), front[1].toDouble(), front[2].toDouble(),
            front[4].toDouble(), front[5].toDouble(), front[6].toDouble(),
            front[8].toDouble(), front[9].toDouble(), front[10].toDouble())
        val out = GrabMath.turnAbout(doubleArrayOf(front[3].toDouble(), front[7].toDouble(), front[11].toDouble()),
            GrabMath.matToQuat(r), 1.0,
            doubleArrayOf(PreviewPlacement.EYE_X, PreviewPlacement.EYE_Y, PreviewPlacement.EYE_Z),
            GrabMath.yaw(PreviewPlacement.SIDE_YAW), parentFrame = false)
        assertArrayEquals(doubleArrayOf(side[3].toDouble(), side[7].toDouble(), side[11].toDouble()), out.copyOfRange(0, 3), 1e-5)
        val m = GrabMath.quatToMat(out.copyOfRange(3, 7))
        val expected = doubleArrayOf(side[0].toDouble(), side[1].toDouble(), side[2].toDouble(),
            side[4].toDouble(), side[5].toDouble(), side[6].toDouble(),
            side[8].toDouble(), side[9].toDouble(), side[10].toDouble())
        assertArrayEquals(expected, m, 1e-5)
    }

    @Test fun angleOfYaw() {
        assertEquals(15.0, GrabMath.angleDeg(GrabMath.yaw(Math.toRadians(15.0))), 1e-9)
    }

    private fun axisDeg(ax: Double, ay: Double, az: Double, deg: Double): DoubleArray {
        val n = Math.sqrt(ax * ax + ay * ay + az * az); val h = Math.toRadians(deg) / 2
        return doubleArrayOf(ax / n * Math.sin(h), ay / n * Math.sin(h), az / n * Math.sin(h), Math.cos(h))
    }

    @Test fun twistKeepsOnlyRotationAboutHeadVertical() {
        val upright = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
        // Pure yaw passes through; a tilt-only gesture contributes nothing.
        assertEquals(Math.toRadians(30.0), GrabMath.twistAbout(GrabMath.yaw(Math.toRadians(30.0)), upright), 1e-9)
        assertEquals(0.0, GrabMath.twistAbout(axisDeg(1.0, 0.0, 0.0, 25.0), upright), 1e-9)
        // Noisy two-hand turn: 20 deg about a slightly tilted axis keeps nearly all of its yaw.
        assertEquals(20.0, Math.toDegrees(GrabMath.twistAbout(axisDeg(.1, 1.0, -.08, 20.0), upright)), .3)
        assertEquals(-40.0, Math.toDegrees(GrabMath.twistAbout(GrabMath.yaw(Math.toRadians(-40.0)), upright)), 1e-9)
    }

    @Test fun twistFollowsATiltedHead() {
        // Head pitched 30 deg about X: its own vertical is tilted, so a parent-frame turn about
        // that tilted axis is a full twist, while a turn about world +Y is only cos(30) of it.
        val pitched = axisDeg(1.0, 0.0, 0.0, 30.0)
        val headUp = GrabMath.rotate(pitched, doubleArrayOf(0.0, 1.0, 0.0))
        val aboutHeadUp = axisDeg(headUp[0], headUp[1], headUp[2], 10.0)
        assertEquals(10.0, Math.toDegrees(GrabMath.twistAbout(aboutHeadUp, pitched)), 1e-6)
        // Applying the twist as a local yaw reproduces the parent-frame turn and keeps the pivot fixed.
        val pos = doubleArrayOf(.1, 1.5, -.6); val pivot = GrabMath.HEAD_PIVOT
        val a = GrabMath.turnAbout(pos, pitched, 1.2, pivot, aboutHeadUp, parentFrame = true)
        val b = GrabMath.turnAbout(pos, pitched, 1.2, pivot, GrabMath.yaw(GrabMath.twistAbout(aboutHeadUp, pitched)), parentFrame = false)
        assertArrayEquals(a, b, 1e-9)
        assertTrue(Math.toDegrees(GrabMath.twistAbout(GrabMath.yaw(Math.toRadians(10.0)), pitched)) in 8.0..9.0)
    }
}
