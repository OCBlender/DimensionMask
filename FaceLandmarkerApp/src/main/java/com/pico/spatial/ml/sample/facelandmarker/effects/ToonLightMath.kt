package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Pure maths for the real-time toon light (no SDK types, unit-tested).
 * All vectors point towards the light. Head/object space: +X her left, +Y up, +Z forward.
 */
object ToonLightMath {
    /** The 0.3.7 baked keys (FaceProbe zzz035/shading.py L_BODY / L_HAIR), head space. */
    val BODY = unit(doubleArrayOf(.33, .34, .88))
    val HAIR = unit(doubleArrayOf(.34, .12, .93))

    fun unit(v: DoubleArray): DoubleArray {
        val n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        require(n > 1e-9 && n.isFinite()) { "zero light" }
        return doubleArrayOf(v[0] / n, v[1] / n, v[2] / n)
    }

    fun conj(q: DoubleArray) = doubleArrayOf(-q[0], -q[1], -q[2], q[3])

    /** World-frame vector expressed in the frame whose world rotation is [frame] (x, y, z, w). */
    fun toLocal(frame: DoubleArray, world: DoubleArray) = unit(GrabMath.rotate(conj(GrabMath.normalize(frame)), world))

    /** Local vector of the frame [frame] expressed in world. */
    fun toWorld(frame: DoubleArray, local: DoubleArray) = unit(GrabMath.rotate(GrabMath.normalize(frame), local))

    /** Face SDF light parameter: |yaw of the key about the head Y axis| / pi (0 = straight on, 1 = behind). */
    fun sdfW(l: DoubleArray) = abs(atan2(l[0], l[2])) / PI

    /** Which half of the face lightmap to use: 1 = light on her left (+X, not mirrored), 0 = mirrored. */
    fun sdfSide(l: DoubleArray) = if (l[0] >= 0) 1.0 else 0.0

    fun angleDeg(a: DoubleArray, b: DoubleArray): Double {
        val ua = unit(a); val ub = unit(b)
        return Math.toDegrees(acos((ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2]).coerceIn(-1.0, 1.0)))
    }
}
