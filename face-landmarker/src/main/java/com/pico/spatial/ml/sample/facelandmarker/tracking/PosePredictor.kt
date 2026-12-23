package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Display-time motion prediction for the tracked head (0.3.13).
 *
 * A face measurement is 70-95 ms old when it is drawn (exposure -> inference -> readback) and a new
 * one arrives only every ~30 ms, while the display refreshes at 90 Hz. Drawing the last measurement
 * as it is makes the character trail a moving person by speed x age (3 cm at 0.3 m/s) and move in
 * 30 ms steps. This class keeps a filtered linear and angular velocity of the measured pose and
 * extrapolates it to the display instant on every display frame.
 *
 * Still faces are left alone: the lead is scaled by a speed gate, so measurement noise is not
 * amplified into jitter. Motion along the viewing ray (depth, the noisiest axis of a monocular face
 * fit, and the least visible one) is predicted only weakly.
 *
 * Poses are row-major face -> Stage similarities; quaternions are (x, y, z, w). Pure Kotlin.
 */
class PosePredictor(private val cutoffHz: Double = VELOCITY_CUTOFF_HZ) {
    private val p = DoubleArray(3)
    private var q = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
    private var scale = 1.0
    private val v = DoubleArray(3)
    private val w = DoubleArray(3)
    private var time = Double.NaN
    private var samples = 0
    private var trust = 1.0

    /** Last applied lead in seconds and gated speeds (diagnostics). */
    var lastLead = 0.0
        private set
    var lastSpeed = 0.0
        private set
    var lastTurn = 0.0
        private set

    fun reset() {
        time = Double.NaN; samples = 0
        v.fill(0.0); w.fill(0.0)
        lastLead = 0.0; lastSpeed = 0.0; lastTurn = 0.0
    }

    /**
     * A new (already stabilised) measurement taken at [captureSeconds]. [trust] is the weight the
     * stabiliser gave it (low while the wearer's own head turns fast): the lead is scaled by it, so
     * nothing is extrapolated from measurements that are not believed.
     */
    fun offer(pose: FloatArray, captureSeconds: Double, trust: Double = 1.0) {
        require(pose.size == 16)
        if (!captureSeconds.isFinite() || !pose.all(Float::isFinite)) return
        val s = sqrt((0..2).sumOf { pose[it * 4].toDouble() * pose[it * 4] })
        if (!(s > 1e-6)) return
        val nq = NeckChain.quaternion(DoubleArray(9) { pose[it / 3 * 4 + it % 3] / s })
        val np = doubleArrayOf(pose[3].toDouble(), pose[7].toDouble(), pose[11].toDouble())
        val dt = captureSeconds - time
        if (!time.isFinite() || dt > MAX_GAP_SECONDS || dt < -MAX_GAP_SECONDS) {
            v.fill(0.0); w.fill(0.0); samples = 0
        } else if (dt <= 1e-4) {
            return                       // same exposure published twice (early pose, then full result)
        } else {
            val a = 1 - exp(-2 * Math.PI * cutoffHz * dt)
            // A jump is a re-detection, not motion: never turn it into a velocity.
            val step = sqrt((0..2).sumOf { (np[it] - p[it]) * (np[it] - p[it]) })
            val d = multiply(nq, conjugate(q))
            val sign = if (d[3] < 0) -1.0 else 1.0
            val vec = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            val angle = 2 * kotlin.math.atan2(vec, abs(d[3]))
            if (step > MAX_STEP_M || angle > MAX_STEP_RAD) {
                v.fill(0.0); w.fill(0.0); samples = 0
            } else {
                for (i in 0..2) {
                    v[i] += a * ((np[i] - p[i]) / dt - v[i])
                    val rate = if (vec > 1e-9) sign * d[i] / vec * angle / dt else 0.0
                    w[i] += a * (rate - w[i])
                }
                samples++
            }
        }
        for (i in 0..2) p[i] = np[i]
        q = nq; scale = s; time = captureSeconds
        this.trust = if (trust.isFinite()) trust.coerceIn(0.0, 1.0) else 1.0
    }

    /**
     * Pose to draw for the instant [targetSeconds] (same clock as the capture times). [gain] scales
     * the lead (0 = no prediction, 1 = full). [viewer] is the HMD position in Stage, used to damp
     * prediction along the viewing ray; null predicts all axes alike. Null before the first sample.
     */
    fun predict(targetSeconds: Double, gain: Double, viewer: DoubleArray? = null): FloatArray? {
        if (!time.isFinite()) return null
        val age = targetSeconds - time
        var lead = if (age.isFinite() && samples >= MIN_SAMPLES) (age + FILTER_LAG_SECONDS).coerceIn(0.0, MAX_LEAD_SECONDS) * gain.coerceIn(0.0, 2.0) * trust else 0.0
        // Past the hold time the track is being lost: do not keep flying along the last velocity.
        if (age > STALE_SECONDS) lead *= ((STALE_END_SECONDS - age) / (STALE_END_SECONDS - STALE_SECONDS)).coerceIn(0.0, 1.0)
        // Across the view and along the viewing ray are gated separately: depth is the noisiest axis
        // of a monocular face fit, and its noise must not open the gate for the visible axes.
        val across = v.copyOf()
        val ray = DoubleArray(3)
        var along = 0.0
        if (viewer != null && viewer.size == 3) {
            val n = sqrt((0..2).sumOf { (p[it] - viewer[it]) * (p[it] - viewer[it]) })
            if (n > 1e-3) {
                for (i in 0..2) ray[i] = (p[i] - viewer[i]) / n
                along = (0..2).sumOf { v[it] * ray[it] }
                for (i in 0..2) across[i] -= along * ray[i]
            }
        }
        val speed = sqrt(across.sumOf { it * it })
        val turn = sqrt(w.sumOf { it * it })
        val moveGate = smooth((speed - SPEED_START) / (SPEED_FULL - SPEED_START))
        val depthGate = DEPTH_SHARE * smooth((abs(along) - DEPTH_START) / (DEPTH_FULL - DEPTH_START))
        val turnGate = TURN_SHARE * smooth((turn - TURN_START) / (TURN_FULL - TURN_START))
        lastLead = lead; lastSpeed = speed * moveGate; lastTurn = turn * turnGate
        val out = DoubleArray(3) { p[it] + (across[it] * moveGate + ray[it] * along * depthGate) * lead }
        val angle = (turn * lead * turnGate).coerceAtMost(MAX_TURN_RAD)
        val rq = if (angle > 1e-6) {
            val h = angle / 2
            val k = sin(h) / turn
            multiply(doubleArrayOf(w[0] * k, w[1] * k, w[2] * k, cos(h)), q)
        } else q
        return matrix(out, rq, scale)
    }

    companion object {
        /**
         * Low-pass of the velocities of the stabilised pose. 0.3.14: 2 Hz (was 3.5) and a turn gate
         * that opens only for clear head turns. In the 0.3.13 wearing test the turn rate read
         * 150-410 deg/s while the tracked person stood still and the wearer looked around: blurred
         * frames, not motion. Extrapolating that over 130 ms was the visible shaking.
         */
        const val VELOCITY_CUTOFF_HZ = 2.0
        /** Never extrapolate further than this, whatever the frame age. */
        const val MAX_LEAD_SECONDS = .14
        /** Lag of the upstream stabiliser while moving, added to the lead. */
        const val FILTER_LAG_SECONDS = .012
        /** Below START nothing is predicted, above FULL the whole lead is applied (m/s, rad/s). */
        const val SPEED_START = .015
        const val SPEED_FULL = .06
        const val TURN_START = .5
        const val TURN_FULL = 1.2
        /** Share of a turn's lead that is applied: a late turn is far less visible than a twitch. */
        const val TURN_SHARE = .8
        /** Share of the velocity along the viewing ray that is predicted, once it is clearly motion. */
        const val DEPTH_SHARE = .3
        const val DEPTH_START = .10
        const val DEPTH_FULL = .30
        const val MAX_TURN_RAD = .5
        const val MAX_GAP_SECONDS = .25
        const val MAX_STEP_M = .08
        const val MAX_STEP_RAD = .44
        const val MIN_SAMPLES = 2
        const val STALE_SECONDS = .12
        const val STALE_END_SECONDS = .3

        private fun smooth(x: Double): Double { val t = x.coerceIn(0.0, 1.0); return t * t * (3 - 2 * t) }
        private fun conjugate(q: DoubleArray) = doubleArrayOf(-q[0], -q[1], -q[2], q[3])
        private fun multiply(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
            a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
        )

        /** Row-major similarity from position, unit quaternion and uniform scale. */
        fun matrix(p: DoubleArray, q: DoubleArray, s: Double): FloatArray {
            val n = sqrt(q.sumOf { it * it })
            val x = q[0] / n; val y = q[1] / n; val z = q[2] / n; val w = q[3] / n
            val r = doubleArrayOf(
                1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
            )
            return FloatArray(16) { i ->
                val row = i / 4; val col = i % 4
                when {
                    row == 3 -> if (col == 3) 1f else 0f
                    col == 3 -> p[row].toFloat()
                    else -> (r[row * 3 + col] * s).toFloat()
                }
            }
        }

        /** Unsigned angle between two unit quaternions, radians. */
        fun angle(a: DoubleArray, b: DoubleArray) =
            2 * acos(abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).coerceIn(0.0, 1.0))
    }
}
