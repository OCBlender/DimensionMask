package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.*
import org.junit.Test

/**
 * Stabiliser and predictor together, at the measured timing: 30 Hz measurements that are on average
 * 85 ms old when a 90 Hz display frame shows them.
 *
 * 0.3.15 noise model, from the recorded 0.3.14 wearing session (HeadLab-0315/tools/noise.py):
 * 0.4 mm across, 2.5 mm along the viewing ray and 0.45 deg per measurement at rest, about twice
 * that at 60 deg/s of image motion, a slow wander on top, and a 6 ms headset-pose timing error that
 * swings the measurement about the wearer while the wearer's head turns. `noise = 3` is roughly the
 * model 0.3.14 was tuned on (1.2 mm / 8 mm / 0.8 deg), which the session showed to be pessimistic.
 */
class PosePredictorTest {
    private fun pose(x: Double, y: Double, z: Double, yaw: Double = 0.0, scale: Double = 1.0) =
        PosePredictor.matrix(doubleArrayOf(x, y, z), doubleArrayOf(0.0, sin(yaw / 2), 0.0, cos(yaw / 2)), scale)
    private val viewer = doubleArrayOf(0.0, 1.5, 0.0)
    private val age = .085
    private class Score(val worstMm: Double, val rmsMm: Double, val worstDeg: Double, val rmsDeg: Double, val jitterMm: Double, val jitterDeg: Double)

    /** [path] gives x, y, z, yaw of the tracked head at a time; [wearer] the wearer's own head rate, rad/s. */
    private fun play(
        gain: Double, noise: Double = 1.0, seconds: Double = 8.0, seed: Long = 11, response: Double = 1.0,
        wearer: (Double) -> Double = { 0.0 }, path: (Double) -> DoubleArray,
    ): Score {
        val random = java.util.Random(seed)
        val stabilizer = FacePoseMeshStabilizer().also { it.response = response }; val predictor = PosePredictor()
        var capture = 0.0; var display = 0.0
        var worst = 0.0; var sum = 0.0; var n = 0; var worstYaw = 0.0; var sumYaw = 0.0; var jitter = 0.0; var jitterYaw = 0.0
        var previous: FloatArray? = null; var previousTruth: DoubleArray? = null
        val wander = DoubleArray(3)
        while (display < seconds) {
            while (capture + age - 1.0 / 60 <= display) {
                val g = path(capture); val ahead = path(capture + 1.0 / 90); val turn = wearer(capture)
                val d = doubleArrayOf(g[0] - viewer[0], g[1] - viewer[1], g[2] - viewer[2])
                val distance = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                val ray = DoubleArray(3) { d[it] / distance }
                // Speed of the face in the image, deg/s: the wearer's turn plus the person's own movement.
                val image = Math.toDegrees(abs(turn) + abs(ahead[0] - g[0]) * 90 / distance)
                wander[0] = wander[0] * .94 + random.nextGaussian() * .00015 * noise
                wander[1] = wander[1] * .94 + random.nextGaussian() * .0007 * noise
                wander[2] = wander[2] * .94 + random.nextGaussian() * Math.toRadians(.1) * noise
                val timing = turn * .006
                val depth = random.nextGaussian() * (.0025 + .00002 * image) * noise + wander[1]
                val across = (.0004 + .000008 * image) * noise
                val measured = pose(
                    g[0] + random.nextGaussian() * across + wander[0] + timing * distance + ray[0] * depth,
                    g[1] + random.nextGaussian() * across + ray[1] * depth,
                    g[2] + ray[2] * depth,
                    g[3] + random.nextGaussian() * Math.toRadians(.45 + .005 * image) * noise + wander[2] + timing,
                )
                val filtered = stabilizer.update(FloatArray(0), measured, capture, 1f, "test", ray, abs(turn)).pose
                predictor.offer(filtered, capture, stabilizer.lastTrust)
                capture += 1.0 / 30
            }
            val shown = predictor.predict(display, gain, viewer)
            val truth = path(display)
            if (shown != null && display > 1.5) {
                val e = sqrt((shown[3] - truth[0]).pow(2) + (shown[7] - truth[1]).pow(2))
                val turn = abs(NeckChain.wrap(NeckChain.headYaw(shown) - truth[3]))
                worst = max(worst, e); sum += e * e; n++
                worstYaw = max(worstYaw, turn); sumYaw += turn * turn
                val p = previous; val t = previousTruth
                if (p != null && t != null) {
                    jitter += (((shown[3] - p[3]) - (truth[0] - t[0])) * 90).pow(2)
                    jitterYaw += ((NeckChain.wrap(NeckChain.headYaw(shown) - NeckChain.headYaw(p)) - (truth[3] - t[3])) * 90).pow(2)
                }
            }
            previous = shown; previousTruth = truth
            display += 1.0 / 90
        }
        // Jitter: rms speed of the error on screen, mm/s and deg/s. This is what reads as shaking.
        return Score(worst * 1000, sqrt(sum / n) * 1000, Math.toDegrees(worstYaw), Math.toDegrees(sqrt(sumYaw / n)), sqrt(jitter / n) * 1000, Math.toDegrees(sqrt(jitterYaw / n)))
    }
    private fun mean(runs: List<Score>, pick: (Score) -> Double) = runs.sumOf(pick) / runs.size
    private fun seeds(block: (Long) -> Score) = listOf(1L, 2L, 3L).map(block)
    private val still = { _: Double -> doubleArrayOf(0.0, 1.5, -.85, 0.0) }
    /** The wearer looks around the person: +-15 deg at 0.7 Hz, peak 66 deg/s. */
    private val circling = { t: Double -> Math.toRadians(15.0) * 2 * Math.PI * .7 * cos(2 * Math.PI * .7 * t) }

    @Test fun stillFaceDoesNotShake() {
        val runs = seeds { play(1.0, seed = it, path = still) }
        println("still mm ${mean(runs) { it.rmsMm }}/${mean(runs) { it.worstMm }} deg ${mean(runs) { it.rmsDeg }}/${mean(runs) { it.worstDeg }} shake ${mean(runs) { it.jitterMm }}/${mean(runs) { it.jitterDeg }}")
        assertTrue(mean(runs) { it.rmsMm } < .8 && mean(runs) { it.worstMm } < 2.0)
        assertTrue(mean(runs) { it.rmsDeg } < .5 && mean(runs) { it.worstDeg } < 1.2)
        assertTrue("shake ${mean(runs) { it.jitterMm }} mm/s ${mean(runs) { it.jitterDeg }} deg/s", mean(runs) { it.jitterMm } < 6 && mean(runs) { it.jitterDeg } < 6)
    }
    @Test fun stillPersonStaysPutWhileTheWearerLooksAround() {
        val runs = seeds { play(1.0, seed = it, wearer = circling, path = still) }
        println("circle mm ${mean(runs) { it.rmsMm }}/${mean(runs) { it.worstMm }} deg ${mean(runs) { it.rmsDeg }}/${mean(runs) { it.worstDeg }} shake ${mean(runs) { it.jitterMm }}/${mean(runs) { it.jitterDeg }}")
        // What is left is mostly the 6 ms pose-timing swing itself (5.9 mm at the 66 deg/s peak).
        assertTrue("mm ${mean(runs) { it.rmsMm }} / ${mean(runs) { it.worstMm }}", mean(runs) { it.rmsMm } < 3.0 && mean(runs) { it.worstMm } < 6.0)
        assertTrue("deg ${mean(runs) { it.rmsDeg }} / ${mean(runs) { it.worstDeg }}", mean(runs) { it.rmsDeg } < .8 && mean(runs) { it.worstDeg } < 1.8)
        assertTrue("shake ${mean(runs) { it.jitterMm }} ${mean(runs) { it.jitterDeg }}", mean(runs) { it.jitterMm } < 25 && mean(runs) { it.jitterDeg } < 8)
    }
    @Test fun threeTimesTheMeasuredNoiseIsStillUsable() {
        val runs = seeds { play(1.0, noise = 3.0, seed = it, wearer = circling, path = still) }
        println("circle x3 mm ${mean(runs) { it.rmsMm }}/${mean(runs) { it.worstMm }} deg ${mean(runs) { it.rmsDeg }}/${mean(runs) { it.worstDeg }} shake ${mean(runs) { it.jitterMm }}/${mean(runs) { it.jitterDeg }}")
        // The 0.3.13 filter gave 8.9 mm and 7.5 deg rms on about this much noise.
        assertTrue(mean(runs) { it.rmsMm } < 5 && mean(runs) { it.rmsDeg } < 3)
    }
    @Test fun walkingPersonIsFollowedInsteadOfTrailed() {
        val path = { t: Double -> doubleArrayOf(-.6 + .3 * min(max(t - 2, 0.0), 4.0), 1.5, -.85, 0.0) }       // 0.3 m/s across the view
        val raw = seeds { play(0.0, seed = it, path = path) }; val predicted = seeds { play(1.0, seed = it, path = path) }
        println("walk raw ${mean(raw) { it.rmsMm }} predicted ${mean(predicted) { it.rmsMm }}/${mean(predicted) { it.worstMm }}")
        assertTrue("unpredicted trails by speed x age: ${mean(raw) { it.rmsMm }}", mean(raw) { it.rmsMm } > 14)
        assertTrue("predicted rms ${mean(predicted) { it.rmsMm }}", mean(predicted) { it.rmsMm } < 11)
    }
    @Test fun swayingPersonIsFollowed() {
        val path = { t: Double -> doubleArrayOf(.10 * sin(2 * Math.PI * .5 * t), 1.5, -.85, 0.0) }   // +-10 cm at 0.5 Hz
        val raw = seeds { play(0.0, seed = it, path = path) }; val predicted = seeds { play(1.0, seed = it, path = path) }
        println("sway raw ${mean(raw) { it.rmsMm }} predicted ${mean(predicted) { it.rmsMm }}/${mean(predicted) { it.worstMm }}")
        assertTrue("raw ${mean(raw) { it.rmsMm }}", mean(raw) { it.rmsMm } > 16)
        assertTrue("predicted ${mean(predicted) { it.rmsMm }}", mean(predicted) { it.rmsMm } < 12)
    }
    @Test fun quickSideStepIsCaughtAndSettles() {
        val path = { t: Double -> doubleArrayOf(.12 * min(max((t - 4) / .35, 0.0), 1.0), 1.5, -.85, 0.0) }  // 12 cm in 0.35 s
        val runs = seeds { play(1.0, seed = it, path = path) }
        println("step ${mean(runs) { it.rmsMm }}/${mean(runs) { it.worstMm }}")
        assertTrue("worst ${mean(runs) { it.worstMm }}", mean(runs) { it.worstMm } < 45)
        assertTrue("rms ${mean(runs) { it.rmsMm }}", mean(runs) { it.rmsMm } < 6)
    }
    @Test fun headTurnsAreFollowed() {
        val shake = { t: Double -> doubleArrayOf(0.0, 1.5, -.85, Math.toRadians(30.0) * sin(2 * Math.PI * .7 * t)) }  // +-30 deg at 0.7 Hz
        val nod = { t: Double -> doubleArrayOf(0.0, 1.5, -.85, Math.toRadians(12.0) * sin(2 * Math.PI * .35 * t)) }  // +-12 deg at 0.35 Hz
        val fast = seeds { play(1.0, seed = it, path = shake) }; val slow = seeds { play(1.0, seed = it, path = nod) }
        println("turn ${mean(fast) { it.rmsDeg }}/${mean(fast) { it.worstDeg }} nod ${mean(slow) { it.rmsDeg }}/${mean(slow) { it.worstDeg }}")
        assertTrue("shake ${mean(fast) { it.rmsDeg }}", mean(fast) { it.rmsDeg } < 7.0)
        assertTrue("nod ${mean(slow) { it.rmsDeg }}", mean(slow) { it.rmsDeg } < 3.5)
    }
    @Test fun bothMovingIsNoWorseThanUnpredicted() {
        val path = { t: Double -> doubleArrayOf(.10 * sin(2 * Math.PI * .5 * t), 1.5, -.85, 0.0) }
        val raw = seeds { play(0.0, seed = it, wearer = circling, path = path) }; val predicted = seeds { play(1.0, seed = it, wearer = circling, path = path) }
        println("both raw ${mean(raw) { it.rmsMm }} predicted ${mean(predicted) { it.rmsMm }}")
        assertTrue(mean(predicted) { it.rmsMm } <= mean(raw) { it.rmsMm } + .5)
        // 0.3.14 held the head back here (trust 14 % at the 66 deg/s peak): 15.9 mm on this input.
        assertTrue("both ${mean(predicted) { it.rmsMm }}", mean(predicted) { it.rmsMm } < 14.5)
    }
    @Test fun smoothnessSettingTradesSteadinessForSpeed() {
        val sway = { t: Double -> doubleArrayOf(.10 * sin(2 * Math.PI * .5 * t), 1.5, -.85, 0.0) }
        val rows = listOf(.6, 1.0, 1.8).map { k ->
            val rest = seeds { play(1.0, seed = it, response = k, path = still) }
            val look = seeds { play(1.0, seed = it, response = k, wearer = circling, path = still) }
            val both = seeds { play(1.0, seed = it, response = k, wearer = circling, path = sway) }
            println("response $k still ${mean(rest) { it.rmsMm }} shake ${mean(rest) { it.jitterMm }}/${mean(rest) { it.jitterDeg }} circle ${mean(look) { it.rmsMm }}/${mean(look) { it.rmsDeg }} shake ${mean(look) { it.jitterMm }}/${mean(look) { it.jitterDeg }} both ${mean(both) { it.rmsMm }}")
            Triple(mean(rest) { it.jitterMm }, mean(look) { it.jitterMm }, mean(both) { it.rmsMm })
        }
        assertTrue(rows[0].first < rows[1].first && rows[1].first < rows[2].first)       // steadier at rest
        assertTrue(rows[0].second < rows[2].second)                                      // and while the wearer looks around
        assertTrue(rows[2].third < rows[0].third)                                        // quicker when both move
    }
    @Test fun trustFallsWithTheWearersHeadRate() {
        val s = FacePoseMeshStabilizer()
        s.update(FloatArray(0), pose(0.0, 1.5, -1.0), 0.0, 1f, "t")
        s.update(FloatArray(0), pose(0.0, 1.5, -1.0), 1 / 30.0, 1f, "t")
        assertEquals(1.0, s.lastTrust, 1e-9)
        s.update(FloatArray(0), pose(0.0, 1.5, -1.0), 2 / 30.0, 1f, "t", doubleArrayOf(0.0, 0.0, -1.0), FacePoseMeshStabilizer.VIEWER_RATE_HALF)
        assertEquals(.5, s.lastTrust, 1e-9)
        s.update(FloatArray(0), pose(0.0, 1.5, -1.0), 3 / 30.0, 1f, "t", null, Double.NaN)
        assertEquals(1.0, s.lastTrust, 1e-9)
        // An untrusted measurement moves the head far less than a trusted one.
        fun moved(rate: Double): Float {
            val f = FacePoseMeshStabilizer()
            f.update(FloatArray(0), pose(0.0, 1.5, -1.0), 0.0, 1f, "t")
            return f.update(FloatArray(0), pose(.01, 1.5, -1.0), 1 / 30.0, 1f, "t", doubleArrayOf(0.0, 0.0, -1.0), rate).pose[3]
        }
        assertTrue("${moved(0.0)} ${moved(3.0)}", moved(3.0) < moved(0.0) * .3)
        // 0.3.15: never below the floor, however fast the wearer turns.
        val fast = FacePoseMeshStabilizer()
        fast.update(FloatArray(0), pose(0.0, 1.5, -1.0), 0.0, 1f, "t")
        fast.update(FloatArray(0), pose(0.0, 1.5, -1.0), 1 / 30.0, 1f, "t", doubleArrayOf(0.0, 0.0, -1.0), 6.0)
        assertEquals(FacePoseMeshStabilizer.TRUST_FLOOR, fast.lastTrust, 1e-9)
        // No lead from an untrusted measurement.
        val p = PosePredictor()
        for (i in 0..20) p.offer(pose(.3 * i / 30.0, 1.5, -1.0), i / 30.0, if (i == 20) 0.0 else 1.0)
        assertEquals((.3 * 20 / 30.0).toFloat(), p.predict(20 / 30.0 + .08, 1.0, viewer)!![3], 1e-5f)
    }
    @Test fun viewerMotionRate() {
        fun head(yaw: Double, x: Double) = PosePredictor.matrix(doubleArrayOf(x, 1.5, 0.0), doubleArrayOf(0.0, sin(yaw / 2), 0.0, cos(yaw / 2)), 1.0)
        assertEquals(1.0, ViewerMotion.rate(head(0.0, 0.0), head(.04, 0.0), .04, 1.0), 1e-3)       // 1 rad/s turn
        assertEquals(.5, ViewerMotion.rate(head(0.0, 0.0), head(0.0, .02), .04, 1.0), 1e-3)        // 0.5 m/s at 1 m
        assertEquals(0.0, ViewerMotion.rate(null, head(0.0, 0.0), .04, 1.0), 0.0)
        assertEquals(0.0, ViewerMotion.rate(head(0.0, 0.0), head(0.0, 0.0), .04, 1.0), 1e-3)
        val ray = ViewerMotion.ray(head(0.0, 0.0), pose(0.0, 1.5, -2.0))!!
        assertEquals(-1.0, ray[2], 1e-6)
        assertNull(ViewerMotion.ray(head(0.0, 0.0), head(0.0, 0.0)))
    }
    @Test fun approachIsPredictedOnceItIsClearlyMotion() {
        val p = PosePredictor()
        for (i in 0..20) p.offer(pose(0.0, 1.5, -2.0 + .6 * i / 30.0), i / 30.0)       // walking up at 0.6 m/s
        val base = -2.0 + .6 * 20 / 30.0
        val lead = p.predict(20 / 30.0 + .08, 1.0, viewer)!![11] - base
        assertTrue("lead $lead", lead > .008 && lead < .03)
        val q = PosePredictor()
        for (i in 0..20) q.offer(pose(0.0, 1.5, -1.0 + .06 * i / 30.0), i / 30.0)       // 6 cm/s: depth noise level
        assertEquals(-1.0 + .06 * 20 / 30.0, q.predict(20 / 30.0 + .08, 1.0, viewer)!![11].toDouble(), 1e-4)
    }
    @Test fun depthMotionIsPredictedOnlyWeakly() {
        val p = PosePredictor()
        for (i in 0..20) p.offer(pose(0.0, 1.5, -1.0 - .3 * i / 30.0), i / 30.0)      // receding at 0.3 m/s
        val t = 20 / 30.0 + .08
        val free = p.predict(t, 1.0)!!
        val damped = p.predict(t, 1.0, viewer)!!
        val base = -1.0 - .3 * 20 / 30.0
        assertTrue(base - free[11] > .02)
        assertTrue(base - damped[11] < (base - free[11]) * .45)
    }
    @Test fun jumpAndStaleTrackDoNotFlyAway() {
        val p = PosePredictor()
        for (i in 0..10) p.offer(pose(.3 * i / 30.0, 1.5, -1.0), i / 30.0)
        p.offer(pose(.6, 1.5, -1.0), 11 / 30.0)                                   // re-detection 50 cm away
        assertEquals(.6f, p.predict(11 / 30.0 + .08, 1.0)!![3], .001f)
        val q = PosePredictor()
        for (i in 0..10) q.offer(pose(.3 * i / 30.0, 1.5, -1.0), i / 30.0)
        // Track lost: 0.3 s after the last measurement the head rests on it again.
        assertEquals(.1f, q.predict(10 / 30.0 + .32, 1.0)!![3], .001f)
        assertNull(PosePredictor().predict(1.0, 1.0))
        // Gain 0 is exactly the measurement.
        assertEquals(.1f, q.predict(10 / 30.0 + .08, 0.0)!![3], 1e-6f)
    }
    @Test fun scaleAndOrthonormalityArePreserved() {
        val p = PosePredictor()
        for (i in 0..20) p.offer(pose(.2 * i / 30.0, 1.5, -1.0, yaw = 1.5 * i / 30.0, scale = 1.12), i / 30.0)
        val m = p.predict(20 / 30.0 + .09, 1.0)!!
        val decomposed = FacePoseTransform.decompose(m)
        assertEquals(1.12f, decomposed.scale, .001f)
        assertTrue(NeckChain.headYaw(m) > 1.5 * 20 / 30.0 + .05)
    }
}
