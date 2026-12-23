package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.*
import org.junit.Test

class PreviewPlacementTest {
    private val eye = doubleArrayOf(0.0, 0.023031408, 0.039702308)
    private val eps = 1e-5

    private fun rx(a: Double) = doubleArrayOf(1.0, 0.0, 0.0, 0.0, cos(a), -sin(a), 0.0, sin(a), cos(a))
    private fun ry(a: Double) = doubleArrayOf(cos(a), 0.0, sin(a), 0.0, 1.0, 0.0, -sin(a), 0.0, cos(a))
    private fun rz(a: Double) = doubleArrayOf(cos(a), -sin(a), 0.0, sin(a), cos(a), 0.0, 0.0, 0.0, 1.0)
    private fun mul(a: DoubleArray, b: DoubleArray) = DoubleArray(9) { i ->
        val r = i / 3; val c = i % 3
        (0 until 3).sumOf { a[r * 3 + it] * b[it * 3 + c] }
    }

    /** Row-major, column-vector headset pose: T(p) · Ry(yaw) · Rx(pitch) · Rz(roll). */
    private fun hmd(x: Double, y: Double, z: Double, yaw: Double, pitch: Double = 0.0, roll: Double = 0.0): FloatArray {
        val r = mul(mul(ry(yaw), rx(pitch)), rz(roll))
        return floatArrayOf(
            r[0].toFloat(), r[1].toFloat(), r[2].toFloat(), x.toFloat(),
            r[3].toFloat(), r[4].toFloat(), r[5].toFloat(), y.toFloat(),
            r[6].toFloat(), r[7].toFloat(), r[8].toFloat(), z.toFloat(),
            0f, 0f, 0f, 1f,
        )
    }

    private fun apply(m: FloatArray, x: Double, y: Double, z: Double) = DoubleArray(3) { r ->
        m[4 * r] * x + m[4 * r + 1] * y + m[4 * r + 2] * z + m[4 * r + 3]
    }
    private fun rotation(m: FloatArray) = DoubleArray(9) { m[(it / 3) * 4 + it % 3].toDouble() }

    private fun assertEyeOnTarget(h: FloatArray, out: FloatArray) {
        val target = apply(h, 0.0, 0.0, -0.40)
        val placed = apply(out, eye[0], eye[1], eye[2])
        for (i in 0 until 3) assertEquals("eye axis $i", target[i], placed[i], eps)
    }

    private fun assertRigidUpright(out: FloatArray) {
        assertEquals(16, out.size)
        assertTrue(out.all { it.isFinite() })
        assertArrayEquals(floatArrayOf(0f, 0f, 0f, 1f), out.copyOfRange(12, 16), 0f)
        assertEquals(0f, out[1], 0f); assertEquals(1f, out[5], 0f); assertEquals(0f, out[9], 0f)
        val r = rotation(out)
        val x = doubleArrayOf(r[0], r[3], r[6]); val z = doubleArrayOf(r[2], r[5], r[8])
        assertEquals(1.0, x[0] * x[0] + x[1] * x[1] + x[2] * x[2], eps)
        assertEquals(1.0, z[0] * z[0] + z[1] * z[1] + z[2] * z[2], eps)
        assertEquals(0.0, x[0] * z[0] + x[1] * z[1] + x[2] * z[2], eps)
        // det = x · (y × z) with y = +Y → right-handed, no mirror.
        assertEquals(1.0, x[0] * z[2] - x[2] * z[0], eps)
    }

    /** Model +Z points horizontally from the eye midpoint back toward the wearer. */
    private fun assertFacesWearer(h: FloatArray, out: FloatArray) {
        val target = apply(h, 0.0, 0.0, -0.40)
        val dx = h[3] - target[0]; val dz = h[11] - target[2]
        val n = sqrt(dx * dx + dz * dz)
        assertEquals(1.0, (out[2] * dx + out[10] * dz) / n, eps)
    }

    @Test fun standingAndSeatedHeights() {
        val standing = hmd(0.25, 1.63, -0.40, 0.0)
        val out = PreviewPlacement.pose(standing, false)
        val expected = floatArrayOf(
            1f, 0f, 0f, 0.25f,
            0f, 1f, 0f, (1.63 - 0.023031408).toFloat(),
            0f, 0f, 1f, (-0.80 - 0.039702308).toFloat(),
            0f, 0f, 0f, 1f,
        )
        assertArrayEquals(expected, out, 1e-6f)
        assertEyeOnTarget(standing, out)
        val seated = hmd(-0.6, 1.18, 0.9, 2.5)
        val s = PreviewPlacement.pose(seated, false)
        assertRigidUpright(s); assertEyeOnTarget(seated, s); assertFacesWearer(seated, s)
        assertEquals(1.18, apply(s, eye[0], eye[1], eye[2])[1], eps)
    }

    @Test fun translatedAndPitched() {
        for (pitch in listOf(-1.2, -0.5, -0.1, 0.35, 1.3)) {
            val h = hmd(-1.7, 1.48, 2.3, 0.9, pitch)
            val out = PreviewPlacement.pose(h, false)
            assertRigidUpright(out); assertEyeOnTarget(h, out); assertFacesWearer(h, out)
        }
        // Straight down / up: heading comes from the headset's up axis, still yaw 0.9.
        for (pitch in listOf(-PI / 2, PI / 2)) {
            val h = hmd(3.1, 1.55, -0.2, 0.9, pitch)
            val out = PreviewPlacement.pose(h, false)
            assertRigidUpright(out); assertEyeOnTarget(h, out)
            assertEquals(sin(0.9), out[2].toDouble(), 1e-4)
            assertEquals(cos(0.9), out[10].toDouble(), 1e-4)
        }
    }

    @Test fun rollDoesNotTiltOrDrift() {
        val level = PreviewPlacement.pose(hmd(0.4, 1.7, -1.1, -0.6), false)
        for (roll in listOf(0.6, -0.9, 1.4)) {
            val h = hmd(0.4, 1.7, -1.1, -0.6, roll = roll)
            val out = PreviewPlacement.pose(h, false)
            assertArrayEquals(level, out, 1e-5f)
            assertEyeOnTarget(h, out)
        }
        val tilted = hmd(0.4, 1.7, -1.1, -0.6, pitch = -0.4, roll = 0.5)
        val out = PreviewPlacement.pose(tilted, true)
        assertRigidUpright(out); assertEyeOnTarget(tilted, out)
    }

    @Test fun repeatedClicksAreStableAndInputUntouched() {
        val h = hmd(1.2, 1.66, 0.3, 1.1, -0.3, 0.2)
        val copy = h.copyOf()
        val first = PreviewPlacement.pose(h, false)
        assertNotSame(h, first)
        repeat(5) { assertArrayEquals(first, PreviewPlacement.pose(h, false), 0f) }
        val side = PreviewPlacement.pose(h, true)
        repeat(5) {
            assertArrayEquals(side, PreviewPlacement.pose(h, true), 0f)
            assertArrayEquals(first, PreviewPlacement.pose(h, false), 0f)
        }
        assertArrayEquals(copy, h, 0f)
    }

    @Test fun sideViewKeepsEyeCentre() {
        for (yaw in listOf(0.0, 1.9, -2.8)) {
            val h = hmd(-0.3, 1.52, 0.75, yaw, pitch = -0.2)
            val front = PreviewPlacement.pose(h, false)
            val side = PreviewPlacement.pose(h, true)
            assertRigidUpright(side); assertEyeOnTarget(h, side)
            val expected = mul(rotation(front), ry(0.72))
            val actual = rotation(side)
            for (i in 0 until 9) assertEquals("rotation $i", expected[i], actual[i], eps)
            // Root moves to compensate the rotated eye offset (~2.8 cm), eye stays put.
            val dx = side[3] - front[3]; val dy = side[7] - front[7]; val dz = side[11] - front[11]
            assertEquals(0.0, dy.toDouble(), 1e-6)
            assertTrue(sqrt((dx * dx + dz * dz).toDouble()) > 0.02)
        }
    }

    @Test fun invalidInputIsRejected() {
        val good = hmd(0.0, 1.6, 0.0, 0.3)
        val bad = mutableListOf<FloatArray>(
            FloatArray(15), FloatArray(17), FloatArray(16),
            good.copyOf().also { it[5] = Float.NaN },
            good.copyOf().also { it[7] = Float.POSITIVE_INFINITY },
            good.copyOf().also { it[11] = Float.NEGATIVE_INFINITY },
            good.copyOf().also { it[12] = 0.2f },
            good.copyOf().also { it[15] = 2f },
            good.copyOf().also { for (r in 0 until 3) for (c in 0 until 3) it[r * 4 + c] *= 1.1f },
            good.copyOf().also { for (r in 0 until 3) it[r * 4] = -it[r * 4] },
            good.copyOf().also { it[1] += 0.3f },
        )
        for (m in bad) {
            val copy = m.copyOf()
            for (side in listOf(false, true)) {
                assertThrows(IllegalArgumentException::class.java) { PreviewPlacement.pose(m, side) }
            }
            assertArrayEquals(copy, m, 0f)
        }
    }
}
