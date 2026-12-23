package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Head-model preview placement in front of the wearer.
 *
 * Convention: right-handed Stage space, metres, 4x4 row-major matrices acting on column vectors
 * (translation in elements 3, 7, 11; bottom row 0 0 0 1). The headset looks along its local -Z.
 *
 * The returned root transform is rigid and upright (yaw only, +Y stays world up); model +Z points
 * horizontally back at the wearer. The measured PMX eye midpoint [EYE_X]/[EYE_Y]/[EYE_Z] lands
 * exactly on hmd·(0, 0, -[DISTANCE], 1), for both the front and the side view. Pure function: the
 * input is never modified and repeated calls with the same pose return the same result.
 */
object PreviewPlacement {
    /** Eye midpoint measured on the original PMX model, model space, metres. */
    const val EYE_X = 0.0
    const val EYE_Y = 0.023031408
    const val EYE_Z = 0.039702308
    /** Distance of the eye midpoint in front of the wearer along the headset's -Z, metres. */
    const val DISTANCE = 0.40
    /** Local rotation about model +Y for the side view, radians. */
    const val SIDE_YAW = 0.72
    private const val TOLERANCE = 1e-3
    private const val TINY = 1e-6

    fun pose(hmd: FloatArray, side: Boolean): FloatArray {
        require(hmd.size == 16) { "头显矩阵需要 16 个元素，实际 ${hmd.size}" }
        val m = DoubleArray(16) { hmd[it].toDouble() }
        require(m.all { it.isFinite() }) { "头显矩阵含非有限值" }
        require(abs(m[12]) <= TOLERANCE && abs(m[13]) <= TOLERANCE && abs(m[14]) <= TOLERANCE &&
            abs(m[15] - 1.0) <= TOLERANCE) { "头显矩阵末行应为 0 0 0 1" }
        fun column(c: Int) = doubleArrayOf(m[c], m[4 + c], m[8 + c])
        fun dot(a: DoubleArray, b: DoubleArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        val ax = column(0); val ay = column(1); val az = column(2)
        require(abs(dot(ax, ax) - 1) <= TOLERANCE && abs(dot(ay, ay) - 1) <= TOLERANCE &&
            abs(dot(az, az) - 1) <= TOLERANCE && abs(dot(ax, ay)) <= TOLERANCE &&
            abs(dot(ay, az)) <= TOLERANCE && abs(dot(az, ax)) <= TOLERANCE) { "头显旋转不是正交单位阵" }
        val det = ax[0] * (ay[1] * az[2] - ay[2] * az[1]) -
            ax[1] * (ay[0] * az[2] - ay[2] * az[0]) +
            ax[2] * (ay[0] * az[1] - ay[1] * az[0])
        require(det > 0) { "头显旋转含镜像" }

        // Target: hmd · (0, 0, -DISTANCE, 1).
        val tx = m[3] - DISTANCE * az[0]
        val ty = m[7] - DISTANCE * az[1]
        val tz = m[11] - DISTANCE * az[2]

        // Heading: horizontal part of the view direction. Near straight up/down the headset's up
        // axis takes over smoothly (weight fy³), so the heading never flips or collapses.
        val fx = -az[0]; val fy = -az[1]; val fz = -az[2]
        val k = fy * fy * fy
        var hx = fx - ay[0] * k
        var hz = fz - ay[2] * k
        var length = sqrt(hx * hx + hz * hz)
        if (length < TINY) {
            // Only reachable for upside-down poses; any orthonormal frame has one usable axis.
            val flat = sqrt(fx * fx + fz * fz)
            if (flat > TOLERANCE) { hx = fx; hz = fz } else {
                val s = if (fy < 0) 1.0 else -1.0
                hx = ay[0] * s; hz = ay[2] * s
            }
            length = sqrt(hx * hx + hz * hz)
        }
        require(length > TINY) { "无法从头显姿态求出水平朝向" }
        hx /= length; hz /= length

        // Front frame: +Z toward the wearer, +Y world up, +X = Y × Z.
        val zx = -hx; val zz = -hz
        var xx = zz; var xz = -zx
        var rzx = zx; var rzz = zz
        if (side) {
            val c = cos(SIDE_YAW); val s = sin(SIDE_YAW)
            // R · Ry(SIDE_YAW): X' = cX - sZ, Z' = sX + cZ (both horizontal).
            val nxx = c * xx - s * zx; val nxz = c * xz - s * zz
            val nzx = s * xx + c * zx; val nzz = s * xz + c * zz
            xx = nxx; xz = nxz; rzx = nzx; rzz = nzz
        }
        // Root translation so that R · EYE + t = target.
        val px = tx - (xx * EYE_X + rzx * EYE_Z)
        val py = ty - EYE_Y
        val pz = tz - (xz * EYE_X + rzz * EYE_Z)
        return floatArrayOf(
            xx.toFloat(), 0f, rzx.toFloat(), px.toFloat(),
            0f, 1f, 0f, py.toFloat(),
            xz.toFloat(), 0f, rzz.toFloat(), pz.toFloat(),
            0f, 0f, 0f, 1f,
        )
    }
}
