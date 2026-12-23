package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.acos
import kotlin.math.sqrt

/** How fast the wearer's own head moved around an exposure, from two headset poses (row-major). */
object ViewerMotion {
    /** Half of the interval the rate is measured over, seconds. */
    const val SPAN = .02

    /**
     * Equivalent angular rate in rad/s at which a point [distance] metres away sweeps across the
     * view: head rotation plus head translation seen from that distance. 0 when a pose is missing.
     */
    fun rate(before: FloatArray?, after: FloatArray?, seconds: Double, distance: Double): Double {
        if (before == null || after == null || before.size < 12 || after.size < 12 || !(seconds > 1e-4)) return 0.0
        var trace = 0.0
        for (r in 0..2) for (c in 0..2) trace += before[r * 4 + c].toDouble() * after[r * 4 + c]
        val angle = acos(((trace - 1) / 2).coerceIn(-1.0, 1.0))
        val dx = (after[3] - before[3]).toDouble(); val dy = (after[7] - before[7]).toDouble(); val dz = (after[11] - before[11]).toDouble()
        val shift = sqrt(dx * dx + dy * dy + dz * dz)
        val value = (angle + shift / distance.coerceAtLeast(.2)) / seconds
        return if (value.isFinite()) value else 0.0
    }

    /** Unit vector from the camera to the face in Stage, or null when they coincide. */
    fun ray(cameraToStage: FloatArray, face: FloatArray): DoubleArray? {
        val d = DoubleArray(3) { (face[it * 4 + 3] - cameraToStage[it * 4 + 3]).toDouble() }
        val n = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        return if (n > 1e-3 && n.isFinite()) DoubleArray(3) { d[it] / n } else null
    }
}
