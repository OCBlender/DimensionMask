package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Hair secondary motion (0.3.13). The head GLBs carry six morph targets baked from the PMX hair
 * bone chains (tools/bake_sway.py): strands bent sideways, fore/aft and twisted about the head's
 * vertical axis, with stiff roots and free tips. This class turns head motion into their weights.
 *
 * Sway: one damped point mass hangs [LENGTH] below a pivot at the nape. It is pulled towards where
 * a strand would hang at rest, which is mostly the head's own "down" and partly true gravity, so
 * the hair trails behind accelerations, swings back, and hangs towards the floor when the head
 * tilts. Twist: a damped torsional spring driven by the head's yaw acceleration.
 *
 * Input pose: row-major face -> Stage similarity (Stage +Y up). Pure Kotlin, no Android types.
 */
class HairSway {
    /** Weights in [TARGETS] order, each 0..1. */
    val weights = FloatArray(TARGETS.size)
    private val tip = DoubleArray(3)
    private val tipVelocity = DoubleArray(3)
    private val lastTarget = DoubleArray(3)
    private var twist = 0.0
    private var twistRate = 0.0
    private var yawRate = 0.0
    private var lastQ: DoubleArray? = null
    private var lastSeconds = Double.NaN

    fun reset() {
        lastSeconds = Double.NaN; lastQ = null
        twist = 0.0; twistRate = 0.0; yawRate = 0.0
        tipVelocity.fill(0.0); weights.fill(0f)
    }

    fun step(pose: FloatArray, seconds: Double) {
        require(pose.size == 16)
        val scale = sqrt((0..2).sumOf { pose[it * 4].toDouble() * pose[it * 4] })
        if (!(scale > 1e-6) || !seconds.isFinite() || !pose.all(Float::isFinite)) return
        fun axis(c: Int) = DoubleArray(3) { pose[it * 4 + c] / scale }
        val x = axis(0); val y = axis(1); val z = axis(2)
        val pivot = DoubleArray(3) { r -> pose[r * 4] * PIVOT[0] + pose[r * 4 + 1] * PIVOT[1] + pose[r * 4 + 2] * PIVOT[2] + pose[r * 4 + 3] }
        val length = LENGTH * scale
        val rest = DoubleArray(3) { pivot[it] - y[it] * length }
        // Where the strand wants to hang: between the head's own down and true down.
        val down = DoubleArray(3) { -y[it] * (1 - GRAVITY_SHARE) + (if (it == 1) -GRAVITY_SHARE else 0.0) }
        val dn = sqrt(down.sumOf { it * it }).coerceAtLeast(1e-6)
        val target = DoubleArray(3) { pivot[it] + down[it] / dn * length }
        val q = NeckChain.quaternion(doubleArrayOf(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]))
        val dt = seconds - lastSeconds
        val previous = lastQ
        if (previous == null || !(dt > 0.0) || dt > MAX_STEP_SECONDS) {
            // First frame, a pause or a re-placement: start at rest instead of whipping.
            for (i in 0..2) { tip[i] = target[i]; tipVelocity[i] = 0.0; lastTarget[i] = target[i] }
            twist = 0.0; twistRate = 0.0; yawRate = 0.0
        } else {
            val steps = if (dt > .02) 2 else 1
            val h = dt / steps
            val targetVelocity = DoubleArray(3) { (target[it] - lastTarget[it]) / dt }
            // A teleport (new placement, re-detection) is not motion.
            val jump = sqrt(targetVelocity.sumOf { it * it }) > MAX_SPEED
            if (jump) for (i in 0..2) { tip[i] = target[i]; tipVelocity[i] = 0.0 }
            else repeat(steps) { s ->
                for (i in 0..2) {
                    val goal = lastTarget[i] + (target[i] - lastTarget[i]) * (s + 1) / steps
                    val a = -OMEGA * OMEGA * (tip[i] - goal) - 2 * DAMPING * OMEGA * (tipVelocity[i] - targetVelocity[i]) - AIR_DRAG * tipVelocity[i]
                    tipVelocity[i] += a * h
                    tip[i] += tipVelocity[i] * h
                }
            }
            // Keep the mass within what the morphs can show, so it cannot wind up.
            val limit = UNIT * scale * OVERSHOOT
            val off = DoubleArray(3) { tip[it] - target[it] }
            val n = sqrt(off.sumOf { it * it })
            if (n > limit) for (i in 0..2) { tip[i] = target[i] + off[i] / n * limit; tipVelocity[i] = targetVelocity[i] }
            for (i in 0..2) lastTarget[i] = target[i]

            // Yaw about the head's own vertical axis since the last frame.
            val d = multiply(conjugate(previous), q)
            val sign = if (d[3] < 0) -1.0 else 1.0
            val measured = 2 * atan2(sign * d[1], abs(d[3])) / dt
            val smoothed = yawRate + (measured.coerceIn(-MAX_YAW_RATE, MAX_YAW_RATE) - yawRate) * (1 - exp(-2 * Math.PI * YAW_CUTOFF_HZ * dt))
            if (jump) { twist = 0.0; twistRate = 0.0 }
            else {
                twistRate -= smoothed - yawRate            // the hair keeps its heading: equal and opposite
                repeat(steps) {
                    twistRate += (-TWIST_OMEGA * TWIST_OMEGA * twist - 2 * TWIST_DAMPING * TWIST_OMEGA * twistRate) * h
                    twist += twistRate * h
                }
                val cap = TWIST_UNIT * OVERSHOOT
                if (abs(twist) > cap) { twist = if (twist > 0) cap else -cap; twistRate = 0.0 }
            }
            yawRate = smoothed
        }
        lastQ = q; lastSeconds = seconds
        // Offset from the head-frame rest pose, in head axes and model metres.
        val lateral = (0..2).sumOf { (tip[it] - rest[it]) * x[it] } / scale
        val fore = (0..2).sumOf { (tip[it] - rest[it]) * z[it] } / scale
        fun w(v: Double, max: Double = 1.0) = deadband(v).coerceIn(0.0, max).toFloat()
        weights[0] = w(lateral / UNIT); weights[1] = w(-lateral / UNIT)
        weights[2] = w(fore / UNIT, FORWARD_MAX); weights[3] = w(-fore / UNIT)
        weights[4] = w(twist / TWIST_UNIT); weights[5] = w(-twist / TWIST_UNIT)
    }

    companion object {
        val TARGETS = listOf("HairSwayL", "HairSwayR", "HairSwayF", "HairSwayB", "HairTwistL", "HairTwistR")
        /** Nape pivot in the canonical face frame, metres. */
        val PIVOT = doubleArrayOf(0.0, .0, -.07)
        const val LENGTH = .15
        /** Tip travel of a [LENGTH] strand at morph weight 1 (bake: 0.5 rad along the chain, ~70 mm). */
        const val UNIT = .07
        /** Chain twist at morph weight 1, radians (bake: TWIST_MAX). */
        const val TWIST_UNIT = .40
        /** 1.4 Hz pendulum, fairly damped: hair, not a bell. */
        const val OMEGA = 2 * Math.PI * 1.4
        const val DAMPING = .32
        const val AIR_DRAG = 1.2
        const val TWIST_OMEGA = 2 * Math.PI * 1.5
        const val TWIST_DAMPING = .38
        const val GRAVITY_SHARE = .75
        const val YAW_CUTOFF_HZ = 6.0
        const val MAX_YAW_RATE = 8.0
        const val MAX_STEP_SECONDS = .12
        const val MAX_SPEED = 4.0
        const val OVERSHOOT = 1.15
        /** Forward swing is limited: the face and the wearer's shoulders are there. */
        const val FORWARD_MAX = .6
        private const val DEADBAND = .015

        private fun deadband(v: Double) = if (v <= DEADBAND) 0.0 else (v - DEADBAND) / (1 - DEADBAND)
        private fun conjugate(q: DoubleArray) = doubleArrayOf(-q[0], -q[1], -q[2], q[3])
        private fun multiply(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
            a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
        )
    }
}
