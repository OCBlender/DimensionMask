package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.*
import org.junit.Test

/** Two-camera distance (0.3.15): disparity from two landmark sets, the ratio filter, and how the factor is applied. */
class StereoDepthTest {
    private val geometry = StereoDepth.Geometry(2303.0, .0632)
    private val random = java.util.Random(5)

    /** Landmarks of a face [depth] m away seen through [affine]; the right camera sees every point [disparity] px further left. */
    private fun landmarks(affine: FloatArray, centre: DoubleArray, half: Double, disparity: (Int) -> Double, noise: Double = 0.0): FloatArray {
        val points = java.util.Random(9)
        return FloatArray(478 * 3) { i ->
            val n = i / 3
            // Same pseudo-random source point for index n on every call.
            val px = centre[0] + half * (((n * 37) % 101) / 50.0 - 1)
            val py = centre[1] + half * (((n * 53) % 97) / 48.0 - 1)
            val x = px - disparity(n)
            when (i % 3) {
                0 -> (affine[0] * x + affine[1] * py + affine[2] + random.nextGaussian() * noise).toFloat()
                1 -> (affine[3] * x + affine[4] * py + affine[5] + random.nextGaussian() * noise).toFloat()
                else -> points.nextFloat()
            }
        }
    }
    private fun crop(cx: Double, cy: Double, side: Double, squeeze: Double = 1.0, roll: Double = 0.0): FloatArray {
        val k = 256 / side; val c = cos(roll); val s = sin(roll)
        // source -> working (x squeezed) -> rotated crop centred on (cx, cy)
        val a = k * c * squeeze; val b = -k * s; val d = k * s * squeeze; val e = k * c
        return floatArrayOf(a.toFloat(), b.toFloat(), (128 - a * cx - b * cy).toFloat(), d.toFloat(), e.toFloat(), (128 - d * cx - e * cy).toFloat())
    }

    @Test fun disparityIsRecoveredWhereverTheRightCropWasPlaced() {
        val affine = crop(1700.0, 1100.0, 900.0, squeeze = 1777.0 / 2303, roll = .12)
        val left = landmarks(affine, doubleArrayOf(1700.0, 1100.0), 280.0, { 0.0 })
        for (placed in listOf(242.0, 200.0, 290.0)) {
            val right = landmarks(StereoDepth.rightAffine(affine, placed), doubleArrayOf(1700.0, 1100.0), 280.0, { 242.0 })
            val m = StereoDepth.measure(left, right, affine, placed, geometry)!!
            assertEquals(242.0, m.disparity, .01)
            assertEquals(0.0, m.vertical, .01)
            assertTrue(m.valid)
            assertEquals(2303 * .0632 / 242, m.depth, 1e-4)
        }
        assertEquals(242.6, StereoDepth.disparity(geometry, .6), .1)
    }
    @Test fun faceReliefAndLandmarkNoiseDoNotMoveTheMedian() {
        val affine = crop(1500.0, 1200.0, 800.0)
        val left = landmarks(affine, doubleArrayOf(1500.0, 1200.0), 250.0, { 0.0 }, noise = .4)
        // Disparity varies over the face (nose nearer than the ears): +-8 % around 240 px.
        val right = landmarks(StereoDepth.rightAffine(affine, 230.0), doubleArrayOf(1500.0, 1200.0), 250.0, { 240.0 * (1 + .08 * (((it * 29) % 21) / 10.0 - 1)) }, noise = .4)
        val m = StereoDepth.measure(left, right, affine, 230.0, geometry)!!
        assertEquals(240.0, m.disparity, 2.0)
        assertTrue("spread ${m.spread}", m.valid && m.spread > 5 && m.spread < 28)
    }
    @Test fun normalisedLandmarksAreAccepted() {
        val affine = crop(1500.0, 1200.0, 800.0)
        val left = landmarks(affine, doubleArrayOf(1500.0, 1200.0), 250.0, { 0.0 })
        val right = landmarks(StereoDepth.rightAffine(affine, 150.0), doubleArrayOf(1500.0, 1200.0), 250.0, { 150.0 })
        fun unit(v: FloatArray) = FloatArray(v.size) { if (it % 3 == 2) v[it] else v[it] / 256f }
        assertEquals(150.0, StereoDepth.measure(unit(left), unit(right), affine, 150.0, geometry)!!.disparity, .05)
    }
    @Test fun disagreeingImagesAreRejected() {
        val affine = crop(1500.0, 1200.0, 800.0)
        val left = landmarks(affine, doubleArrayOf(1500.0, 1200.0), 250.0, { 0.0 })
        // The right crop shows something else: landmarks unrelated to the left ones.
        val other = FloatArray(478 * 3) { (random.nextDouble() * 256).toFloat() }
        assertFalse(StereoDepth.measure(left, other, affine, 240.0, geometry)!!.valid)
        // Rows do not agree (not the same face, or not a rectified pair).
        val shifted = landmarks(StereoDepth.rightAffine(affine, 240.0), doubleArrayOf(1500.0, 1230.0), 250.0, { 240.0 })
        assertFalse(StereoDepth.measure(left, shifted, affine, 240.0, geometry)!!.consistent)
        // Too far to measure, and the right crop placed far from where the face was.
        val far = landmarks(StereoDepth.rightAffine(affine, 12.0), doubleArrayOf(1500.0, 1200.0), 250.0, { 12.0 })
        assertFalse(StereoDepth.measure(left, far, affine, 12.0, geometry)!!.valid)
        val misplaced = landmarks(StereoDepth.rightAffine(affine, 100.0), doubleArrayOf(1500.0, 1200.0), 250.0, { 240.0 })
        StereoDepth.measure(left, misplaced, affine, 100.0, geometry)!!.let { assertTrue(it.consistent); assertFalse(it.valid); assertEquals(240.0, it.disparity, .05) }
        assertNull(StereoDepth.measure(FloatArray(10), left, affine, 1.0, geometry))
        assertNull(StereoDepth.measure(left, left, FloatArray(6), 1.0, geometry))
        assertFalse(StereoDepth.usable(floatArrayOf(Float.NaN, 0f, 0f, 0f, 1f, 0f)))
    }
    @Test fun ratioSettlesAtOnceThenFollowsGentlyAndIgnoresOutliers() {
        val r = DepthRatio()
        assertEquals(1.0, r.shown, 0.0)
        assertTrue(r.offer(.558, .60)); r.advance(1 / 30.0)
        assertEquals(.93, r.shown, 1e-9)                       // first measurement of a new face: applied at once
        assertTrue(r.offer(.560, .60)); assertTrue(r.offer(.556, .60)); r.advance(1 / 30.0)
        assertTrue(r.settled)
        assertFalse(r.offer(2.0, .60)); assertFalse(r.offer(Double.NaN, .60))   // impossible ratios never enter
        assertTrue(r.offer(.70, .60))                          // one wrong but plausible value: the median holds
        assertEquals(.93, r.value, .004)
        // A real change (the person turned to profile and single-camera distance drifted 5 %).
        repeat(6) { r.offer(.59, .60); repeat(10) { r.advance(1 / 30.0) } }
        assertEquals(.983, r.value, .01)
        assertEquals(r.value, r.shown, .01)
        // ... and it glides: one frame after a step in value the applied factor has moved only a little.
        val g = DepthRatio(); repeat(4) { g.offer(.60, .60) }; g.advance(1 / 30.0)
        repeat(3) { g.offer(.66, .60) }
        val before = g.shown; g.advance(1 / 30.0)
        assertTrue("${g.shown - before} of ${g.value - before}", g.shown - before < (g.value - before) * .12 && g.shown > before)
        // Lost track: the value is kept, the next measurement replaces it at once.
        g.relax(); g.advance(1 / 30.0); val kept = g.shown
        assertEquals(g.value, kept, 1e-9)
        g.offer(.57, .60); g.advance(1 / 30.0)
        assertEquals(.95, g.shown, 1e-9)
        g.reset(); assertEquals(1.0, g.shown, 0.0)
    }
    @Test fun distanceFactorKeepsTheFaceOnItsViewingRay() {
        // A face 10 degrees off the camera axis, 0.6 m away; the camera sits at (0.1, 1.6, 0.2).
        val eye = floatArrayOf(.1f, 1.6f, .2f)
        val p = floatArrayOf(.1f + (.6 * sin(Math.toRadians(10.0))).toFloat(), 1.55f, .2f - (.6 * cos(Math.toRadians(10.0))).toFloat())
        val pose = floatArrayOf(1f, 0f, 0f, p[0], 0f, 1f, 0f, p[1], 0f, 0f, 1f, p[2], 0f, 0f, 0f, 1f)
        val vertices = floatArrayOf(p[0] + .05f, p[1], p[2], p[0], p[1] - .06f, p[2] + .02f)
        val frame = FaceFrame(1, true, 0.0, 0.0, true, 1f, false, FloatArray(16), pose, vertices, FaceOutputs.POSE_MESH)
        val scaled = frame.scaledAbout(eye, .91f)
        fun direction(x: Float, y: Float, z: Float): DoubleArray {
            val d = doubleArrayOf((x - eye[0]).toDouble(), (y - eye[1]).toDouble(), (z - eye[2]).toDouble())
            val n = Math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); return doubleArrayOf(d[0] / n, d[1] / n, d[2] / n, n)
        }
        val before = direction(p[0], p[1], p[2]); val after = direction(scaled.pose[3], scaled.pose[7], scaled.pose[11])
        for (i in 0..2) assertEquals(before[i], after[i], 1e-5)
        assertEquals(.91 * before[3], after[3], 1e-5)
        for (v in 0..1) {
            val a = direction(vertices[v * 3], vertices[v * 3 + 1], vertices[v * 3 + 2]); val b = direction(scaled.vertices[v * 3], scaled.vertices[v * 3 + 1], scaled.vertices[v * 3 + 2])
            for (i in 0..2) assertEquals(a[i], b[i], 1e-5)
        }
        assertEquals(.91f, FacePoseTransform.decompose(scaled.pose).scale, 1e-5f)
        // What 0.3.14 did (camera z only): the same face slid 9 mm sideways, 0.9 degrees in the view.
        val old = floatArrayOf(p[0], p[1], p[2] - (.91f - 1f) * (p[2] - eye[2]))
        val slid = direction(old[0], old[1], old[2])
        assertTrue(abs(Math.toDegrees(Math.atan2(slid[0], -slid[2]) - Math.atan2(before[0], -before[2]))) > .8)
        assertSame(frame, frame.scaledAbout(eye, 1f))
    }
    @Test fun onlyTheMeasuredProfileHasStereoGeometry() {
        assertNull(FaceCalibrationProfile.SERVICE.stereo)
        assertNull(FaceCalibrationProfile.SWAN_STEREO.stereo)
        val g = FaceCalibrationProfile.SWAN_RETAIL.stereo!!
        assertEquals(2303.0, g.focal, .01); assertEquals(.0632, g.baseline, 1e-6)
    }
}
