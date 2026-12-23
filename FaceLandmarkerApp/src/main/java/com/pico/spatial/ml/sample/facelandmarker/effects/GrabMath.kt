package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs
import kotlin.math.cbrt
import kotlin.math.sqrt

/**
 * Pure math for the preview hand grab. Quaternions are (x, y, z, w); matrices are 3x3 row-major.
 *
 * A gesture rotation arrives in the SpatialView's global view space, while the head lives in the
 * content's local spatial space. The two frames differ by a linear map A (pixels -> metres, and
 * possibly a Y flip), measured from the SDK's own position converter. A rotation delta R in view
 * space is the rotation B·R·B⁻¹ in local space, where B is A with its uniform scale removed. This
 * is correct even when A contains a mirror, which a quaternion product cannot express.
 */
object GrabMath {
    /** Model-space pivot for hand rotation: the centre of the cranium (between the ears). */
    val HEAD_PIVOT = doubleArrayOf(0.0, 0.035, -0.035)

    fun quatToMat(q: DoubleArray): DoubleArray {
        val n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        val x = q[0] / n; val y = q[1] / n; val z = q[2] / n; val w = q[3] / n
        return doubleArrayOf(
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        )
    }

    fun matToQuat(m: DoubleArray): DoubleArray {
        val t = m[0] + m[4] + m[8]
        val q = when {
            t > 0 -> { val s = sqrt(t + 1) * 2; doubleArrayOf((m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s, s / 4) }
            m[0] > m[4] && m[0] > m[8] -> {
                val s = sqrt(1 + m[0] - m[4] - m[8]) * 2
                doubleArrayOf(s / 4, (m[1] + m[3]) / s, (m[2] + m[6]) / s, (m[7] - m[5]) / s)
            }
            m[4] > m[8] -> {
                val s = sqrt(1 + m[4] - m[0] - m[8]) * 2
                doubleArrayOf((m[1] + m[3]) / s, s / 4, (m[5] + m[7]) / s, (m[2] - m[6]) / s)
            }
            else -> {
                val s = sqrt(1 + m[8] - m[0] - m[4]) * 2
                doubleArrayOf((m[2] + m[6]) / s, (m[5] + m[7]) / s, s / 4, (m[3] - m[1]) / s)
            }
        }
        return normalize(if (q[3] < 0) DoubleArray(4) { -q[it] } else q)
    }

    fun normalize(q: DoubleArray): DoubleArray {
        val n = sqrt(q.sumOf { it * it })
        return DoubleArray(q.size) { q[it] / n }
    }

    fun mul(a: DoubleArray, b: DoubleArray) = DoubleArray(9) { i ->
        val r = i / 3; val c = i % 3
        a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
    }

    fun det(m: DoubleArray) =
        m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])

    fun inverse(m: DoubleArray): DoubleArray {
        val d = det(m)
        require(abs(d) > 1e-12) { "singular view->local map" }
        return doubleArrayOf(
            (m[4] * m[8] - m[5] * m[7]) / d, (m[2] * m[7] - m[1] * m[8]) / d, (m[1] * m[5] - m[2] * m[4]) / d,
            (m[5] * m[6] - m[3] * m[8]) / d, (m[0] * m[8] - m[2] * m[6]) / d, (m[2] * m[3] - m[0] * m[5]) / d,
            (m[3] * m[7] - m[4] * m[6]) / d, (m[1] * m[6] - m[0] * m[7]) / d, (m[0] * m[4] - m[1] * m[3]) / d,
        )
    }

    /** View-space rotation delta -> local-space rotation delta, given the view->local linear map. */
    fun viewToLocal(viewToLocal: DoubleArray, q: DoubleArray): DoubleArray {
        val s = cbrt(abs(det(viewToLocal)))
        val b = DoubleArray(9) { viewToLocal[it] / s }
        return matToQuat(mul(mul(b, quatToMat(q)), inverse(b)))
    }

    fun rotate(q: DoubleArray, v: DoubleArray): DoubleArray {
        val m = quatToMat(q)
        return DoubleArray(3) { r -> m[r * 3] * v[0] + m[r * 3 + 1] * v[1] + m[r * 3 + 2] * v[2] }
    }

    fun qmul(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    )

    /**
     * Turns a pose (position, rotation, uniform scale) so that the model-space [pivot] stays put.
     * [parentFrame] = true applies [delta] in the parent frame (hand rotation, world yaw);
     * false applies it in the model's own frame (the side-view preset, about model +Y).
     * Returns position (3) followed by rotation (4).
     */
    fun turnAbout(position: DoubleArray, rotation: DoubleArray, scale: Double, pivot: DoubleArray,
                  delta: DoubleArray, parentFrame: Boolean): DoubleArray {
        val p = DoubleArray(3) { pivot[it] * scale }
        val off = rotate(rotation, p)
        val world = DoubleArray(3) { position[it] + off[it] }
        val turned = normalize(if (parentFrame) qmul(delta, rotation) else qmul(rotation, delta))
        val back = rotate(turned, p)
        return doubleArrayOf(world[0] - back[0], world[1] - back[1], world[2] - back[2],
            turned[0], turned[1], turned[2], turned[3])
    }

    /**
     * Twist part of a parent-frame rotation [delta] about the model's own [axis] (model space,
     * default +Y = the head's vertical), for a model currently at [rotation]. Swing-twist
     * decomposition: the twist keeps only the component of delta's rotation axis along the
     * model axis, so tilt/roll noise from two-hand gestures is discarded. Returns radians in
     * (-pi, pi]; applying [yaw] of it in the model frame equals the twist in the parent frame.
     */
    fun twistAbout(delta: DoubleArray, rotation: DoubleArray, axis: DoubleArray = doubleArrayOf(0.0, 1.0, 0.0)): Double {
        val d = normalize(delta)
        val u = rotate(rotation, axis)
        val n = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
        if (n < 1e-9) return 0.0
        val p = (d[0] * u[0] + d[1] * u[1] + d[2] * u[2]) / n
        var a = 2 * kotlin.math.atan2(p, d[3])
        if (a > Math.PI) a -= 2 * Math.PI
        if (a <= -Math.PI) a += 2 * Math.PI
        return a
    }

    fun yaw(radians: Double) = doubleArrayOf(0.0, kotlin.math.sin(radians / 2), 0.0, kotlin.math.cos(radians / 2))

    fun angleDeg(q: DoubleArray) = Math.toDegrees(2 * kotlin.math.acos(abs(normalize(q)[3]).coerceAtMost(1.0)))
}
