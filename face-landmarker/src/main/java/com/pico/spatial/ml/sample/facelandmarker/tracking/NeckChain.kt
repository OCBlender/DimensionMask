package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Neck occluder kinematics (0.3.12), after the Effect House / 像塑 Neck Tracker: a short joint chain
 * hangs below the tracked head, and each segment follows the head rotation with a falling weight
 * (1 at the skull, towards 0 at the shoulders), so the neck bends smoothly instead of swinging as
 * one rigid stick. Like that tracker it needs no body tracking: the shoulder end stays upright and
 * its heading follows the head slowly.
 *
 * Frames: the face pose is a row-major face -> Stage similarity (canonical face axes: +Y up, +Z out
 * of the nose, metres before the pose scale); Stage is right-handed with +Y up. Quaternions are
 * (x, y, z, w). Pure functions, no Android types.
 */
object NeckChain {
    /** Head influence per segment, skull -> shoulders. */
    val WEIGHTS = doubleArrayOf(1.0, .8, .6, .4, .2)
    val SEGMENTS get() = WEIGHTS.size
    /** Top joint in the canonical face frame: under the jaw hinge, on the neck axis. */
    val TOP = doubleArrayOf(0.0, -.060, -.055)
    const val SEGMENT_LENGTH = .024
    /** Ellipse half-axes at each joint (SEGMENTS + 1 values): neck, then the flare into the shoulders. */
    val HALF_WIDTH = doubleArrayOf(.056, .056, .057, .060, .066, .078)
    val HALF_DEPTH = doubleArrayOf(.056, .055, .055, .056, .060, .066)
    /** How far the neck may be turned away from the shoulders before they are dragged along. */
    const val MAX_TWIST = 50.0 * PI / 180.0
    /** Time constant of the shoulders turning after the head, seconds. */
    const val TORSO_SECONDS = 1.0

    class Segment(val position: DoubleArray, val quaternion: DoubleArray)

    /** Heading of the face (its +Z axis projected on the floor), radians about Stage +Y. */
    fun headYaw(pose: FloatArray): Double = atan2(pose[2].toDouble(), pose[10].toDouble())

    /** Shoulders follow the head heading slowly and never fall more than [MAX_TWIST] behind. */
    fun followYaw(previous: Double?, head: Double, seconds: Double): Double {
        if (previous == null || !previous.isFinite() || !(seconds >= 0.0) || seconds > 1.0) return head
        val gap = wrap(head - previous)
        var next = previous + gap * (1 - exp(-seconds / TORSO_SECONDS))
        val left = wrap(head - next)
        if (abs(left) > MAX_TWIST) next = head - (if (left > 0) MAX_TWIST else -MAX_TWIST)
        return wrap(next)
    }

    /**
     * Segment transforms in Stage. Each segment's origin is its upper joint and it extends along
     * its local -Y by [SEGMENT_LENGTH] times the pose scale.
     */
    fun solve(pose: FloatArray, torsoYaw: Double): List<Segment> {
        require(pose.size == 16)
        val scale = sqrt((0..2).sumOf { pose[it * 4].toDouble() * pose[it * 4] })
        require(scale > 1e-6 && scale.isFinite())
        val head = quaternion(DoubleArray(9) { pose[it / 3 * 4 + it % 3] / scale })
        val torso = doubleArrayOf(0.0, sin(torsoYaw / 2), 0.0, cos(torsoYaw / 2))
        var joint = DoubleArray(3) { r ->
            pose[r * 4] * TOP[0] + pose[r * 4 + 1] * TOP[1] + pose[r * 4 + 2] * TOP[2] + pose[r * 4 + 3]
        }
        return List(SEGMENTS) { i ->
            val q = slerp(torso, head, WEIGHTS[i])
            val down = rotate(q, doubleArrayOf(0.0, -1.0, 0.0))
            val origin = joint
            joint = DoubleArray(3) { origin[it] + down[it] * SEGMENT_LENGTH * scale }
            Segment(origin, q)
        }
    }

    fun wrap(a: Double): Double {
        var x = a % (2 * PI)
        if (x > PI) x -= 2 * PI
        if (x < -PI) x += 2 * PI
        return x
    }

    fun rotate(q: DoubleArray, v: DoubleArray): DoubleArray {
        val (x, y, z, w) = q
        val tx = 2 * (y * v[2] - z * v[1]); val ty = 2 * (z * v[0] - x * v[2]); val tz = 2 * (x * v[1] - y * v[0])
        return doubleArrayOf(
            v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx),
        )
    }

    fun slerp(a: DoubleArray, b: DoubleArray, t: Double): DoubleArray {
        var dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        val sign = if (dot < 0) -1.0 else 1.0
        dot = abs(dot).coerceAtMost(1.0)
        val theta = acos(dot)
        val (ka, kb) = if (theta < 1e-5) (1 - t) to t else sin((1 - t) * theta) / sin(theta) to sin(t * theta) / sin(theta)
        val q = DoubleArray(4) { ka * a[it] + sign * kb * b[it] }
        val n = sqrt(q.sumOf { it * it })
        return DoubleArray(4) { q[it] / n }
    }

    /** Row-major 3x3 rotation -> quaternion (x, y, z, w). */
    fun quaternion(r: DoubleArray): DoubleArray {
        val q = DoubleArray(4)
        val trace = r[0] + r[4] + r[8]
        if (trace > 0) {
            val t = 2 * sqrt(1 + trace)
            q[0] = (r[7] - r[5]) / t; q[1] = (r[2] - r[6]) / t; q[2] = (r[3] - r[1]) / t; q[3] = t / 4
        } else {
            val i = (0..2).maxBy { r[it * 3 + it] }
            val j = (i + 1) % 3; val k = (j + 1) % 3
            val t = 2 * sqrt(1 + r[i * 3 + i] - r[j * 3 + j] - r[k * 3 + k])
            q[i] = t / 4; q[j] = (r[i * 3 + j] + r[j * 3 + i]) / t; q[k] = (r[i * 3 + k] + r[k * 3 + i]) / t
            q[3] = (r[k * 3 + j] - r[j * 3 + k]) / t
        }
        val n = sqrt(q.sumOf { it * it })
        return DoubleArray(4) { q[it] / n }
    }

    /**
     * Triangle mesh of segment [index] in its own frame (metres): an elliptical tube from the upper
     * to the lower joint, lengthened by [OVERLAP] of a segment at both ends so bent neighbours
     * never open a gap. Returns positions (x, y, z per vertex) and triangle indices.
     */
    fun tube(index: Int, sides: Int = 20): Pair<FloatArray, IntArray> {
        require(index in 0 until SEGMENTS && sides >= 6)
        val rings = listOf(
            Triple(OVERLAP * SEGMENT_LENGTH, HALF_WIDTH[index], HALF_DEPTH[index]),
            Triple(0.0, HALF_WIDTH[index], HALF_DEPTH[index]),
            Triple(-SEGMENT_LENGTH, HALF_WIDTH[index + 1], HALF_DEPTH[index + 1]),
            Triple(-(1 + OVERLAP) * SEGMENT_LENGTH, HALF_WIDTH[index + 1], HALF_DEPTH[index + 1]),
        )
        val vertices = FloatArray(rings.size * sides * 3)
        rings.forEachIndexed { r, (y, a, b) ->
            for (s in 0 until sides) {
                val angle = 2 * PI * s / sides
                val o = (r * sides + s) * 3
                vertices[o] = (a * cos(angle)).toFloat(); vertices[o + 1] = y.toFloat(); vertices[o + 2] = (b * sin(angle)).toFloat()
            }
        }
        val indices = IntArray((rings.size - 1) * sides * 6)
        var n = 0
        for (r in 0 until rings.size - 1) for (s in 0 until sides) {
            val a = r * sides + s; val b = r * sides + (s + 1) % sides
            val c = a + sides; val d = b + sides
            // Outward-facing (counter-clockwise seen from outside the tube).
            indices[n++] = a; indices[n++] = b; indices[n++] = c
            indices[n++] = b; indices[n++] = d; indices[n++] = c
        }
        return vertices to indices
    }

    const val OVERLAP = .45
}
