// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.perception

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Self-calibration of face registration from a still person while the wearer moves (0.3.9/0.3.10).
 *
 * Two parameters are estimated:
 * - **offset** (seconds): HMD samples are stamped when the tracking callback arrives, so the pose
 *   that was true at exposure time t sits at t + offset in the history. A wrong offset makes a still
 *   face swing with the wearer's own head motion.
 * - **depthScale**: the face depth comes from the face's apparent size and the camera focal length.
 *   If the focal length (or the face size model) is off, every camera-frame point has its depth (z)
 *   scaled while its lateral position is right; the face then drifts toward/away from the image
 *   centre as it moves across the view ("偏离画面中心就偏移"). The correction is p' = (x, y, c*z).
 *
 * Each registered frame keeps the face anchor in camera coordinates plus the camera -> HMD
 * transform. Re-projecting a window with candidate (offset, c), the right pair keeps the face most
 * still in the Stage after removing a slow linear drift (the person may move a little). Offset needs
 * head motion; c additionally needs the face to sweep across the image. Applied values are medians
 * of accepted estimates.
 *
 * Matrices are 4x4 row-major; camera frame is OpenGL style (x right, y up, -z forward).
 */
class CaptureTimeAligner(
    initialOffset: Double = 0.0,
    initialDepthScale: Double = 1.0,
    private val windowSeconds: Double = 1.6,
    private val searchSeconds: Double = .08,
    private val stepSeconds: Double = .004,
) {
    private class Sample(val time: Double, val camera: DoubleArray, val hmdFromCamera: FloatArray)

    /** Result of one estimation pass, for logs and the panel. */
    data class Estimate(
        val offset: Double,
        val depthScale: Double,
        val contrast: Double,
        val depthContrast: Double,
        val residualMm: Double,
        val residualAtStartMm: Double,
        val hmdDegrees: Double,
        val hmdCentimetres: Double,
        val sweepDegrees: Double,
        val frames: Int,
        val accepted: Boolean,
        val depthAccepted: Boolean,
    )

    private val samples = ArrayDeque<Sample>()
    private val accepted = ArrayDeque<Double>()
    private val acceptedDepth = ArrayDeque<Double>()

    /** Offset (seconds) to add to the exposure time before looking up the HMD pose. */
    var offset = initialOffset.takeIf { it.isFinite() && abs(it) <= searchSeconds } ?: 0.0
        private set
    /** Camera-frame depth multiplier applied to registered faces. */
    var depthScale = initialDepthScale.takeIf { it.isFinite() && it in MIN_SCALE..MAX_SCALE } ?: 1.0
        private set
    /** When false the depth scale is fixed (manual) and only the offset is estimated. */
    var depthAuto = true
    val acceptedCount get() = accepted.size
    val acceptedDepthCount get() = acceptedDepth.size

    fun clearSamples() = samples.clear()

    fun reset() { samples.clear(); accepted.clear(); acceptedDepth.clear(); offset = 0.0; depthScale = 1.0 }
    /** Loads previously accepted values (after [reset]); out-of-range values fall back to neutral. */
    fun restore(savedOffset: Double, savedDepthScale: Double) {
        offset = savedOffset.takeIf { it.isFinite() && abs(it) <= searchSeconds } ?: 0.0
        depthScale = savedDepthScale.takeIf { it.isFinite() && it in MIN_SCALE..MAX_SCALE } ?: 1.0
    }

    fun setManualDepthScale(value: Double) {
        depthScale = value.coerceIn(MIN_SCALE, MAX_SCALE)
        acceptedDepth.clear()
    }

    /** Records one registered frame: exposure time, face anchor in camera frame, camera -> HMD transform. */
    fun add(time: Double, cameraPoint: DoubleArray, hmdFromCamera: FloatArray) {
        if (!time.isFinite() || hmdFromCamera.size != 16 || cameraPoint.size < 3) return
        if (cameraPoint.any { !it.isFinite() } || !(cameraPoint[2] < -.05)) return
        if (samples.isNotEmpty() && time <= samples.last().time) return
        samples.addLast(Sample(time, cameraPoint.copyOf(3), hmdFromCamera.copyOf()))
        while (samples.isNotEmpty() && samples.first().time < time - windowSeconds) samples.removeFirst()
    }

    /**
     * Searches offset (and depth scale when [depthAuto]) over the current window. [poseAt] is the HMD
     * history lookup (HMD -> Stage). Returns null when the window is too short.
     */
    fun estimate(poseAt: (Double) -> FloatArray?): Estimate? {
        val window = samples.toList()
        if (window.size < MIN_FRAMES || window.last().time - window.first().time < windowSeconds * .6) return null
        val used = window.map { poseAt(it.time + offset) }
        if (used.any { it == null }) return null
        var maxDeg = 0.0
        var maxCm = 0.0
        for (i in window.indices) for (j in i + 1 until window.size step 3) {
            maxDeg = maxOf(maxDeg, angleBetween(used[i]!!, used[j]!!))
            maxCm = maxOf(maxCm, distance(used[i]!!, used[j]!!) * 100)
        }
        // Angular sweep of the face across the image (horizontal and vertical) during the window.
        val ax = window.map { Math.toDegrees(atan2(it.camera[0], -it.camera[2])) }
        val ay = window.map { Math.toDegrees(atan2(it.camera[1], -it.camera[2])) }
        val sweep = maxOf(ax.max() - ax.min(), ay.max() - ay.min())

        val start = cost(window, offset, depthScale, poseAt)
        // Coordinate descent: offset with the current scale, scale at that offset, offset again.
        var scale = depthScale
        var off = searchOffset(window, scale, poseAt) ?: return null
        var depthContrast = 1.0
        if (depthAuto) {
            val s = searchScale(window, off.first, poseAt) ?: return null
            scale = s.first; depthContrast = s.second
            off = searchOffset(window, scale, poseAt) ?: return null
        }
        val (refined, contrast, interior) = off
        val best = cost(window, refined, scale, poseAt)
        val moved = maxDeg >= MIN_DEGREES || maxCm >= MIN_CENTIMETRES
        val ok = moved && interior && contrast >= MIN_CONTRAST && sqrt(best) * 1000 <= MAX_RESIDUAL_MM
        val depthOk = depthAuto && ok && sweep >= MIN_SWEEP_DEGREES && depthContrast >= MIN_CONTRAST &&
            scale > MIN_SCALE + SCALE_STEP && scale < MAX_SCALE - SCALE_STEP
        if (ok) {
            push(accepted, refined)
            if (accepted.size >= MIN_ACCEPTED) median(accepted, MAX_SPREAD)?.let { offset = it }
        }
        if (depthOk) {
            push(acceptedDepth, scale)
            if (acceptedDepth.size >= MIN_ACCEPTED) median(acceptedDepth, MAX_SCALE_SPREAD)?.let { depthScale = it }
        }
        // Do not reuse the same motion twice: the next estimate needs a fresh window.
        if (ok) samples.clear()
        return Estimate(refined, scale, contrast, depthContrast, sqrt(best) * 1000, sqrt(start) * 1000,
            maxDeg, maxCm, sweep, window.size, ok, depthOk)
    }

    private fun push(list: ArrayDeque<Double>, value: Double) {
        list.addLast(value)
        while (list.size > KEEP) list.removeFirst()
    }

    private fun median(list: ArrayDeque<Double>, spread: Double): Double? {
        val sorted = list.sorted()
        val m = sorted[sorted.size / 2]
        val mad = sorted.map { abs(it - m) }.sorted()[sorted.size / 2]
        return if (mad <= spread) m else null
    }

    /** Returns (refined offset, contrast, interior) or null when too few candidates are valid. */
    private fun searchOffset(window: List<Sample>, scale: Double, poseAt: (Double) -> FloatArray?): Triple<Double, Double, Boolean>? {
        val steps = (searchSeconds / stepSeconds).toInt()
        val costs = DoubleArray(2 * steps + 1) { k -> cost(window, (k - steps) * stepSeconds, scale, poseAt) }
        val valid = costs.indices.filter { costs[it].isFinite() }
        if (valid.size < costs.size * 3 / 4) return null
        val best = valid.minBy { costs[it] }
        val worst = valid.maxOf { costs[it] }
        var refined = (best - steps) * stepSeconds
        refined += stepSeconds * parabola(costs, best)
        return Triple(refined, worst / maxOf(costs[best], 1e-12), best in 2..costs.size - 3)
    }

    /** Returns (refined scale, contrast) for a fixed offset. */
    private fun searchScale(window: List<Sample>, offset: Double, poseAt: (Double) -> FloatArray?): Pair<Double, Double>? {
        val n = ((MAX_SCALE - MIN_SCALE) / SCALE_STEP).toInt()
        val costs = DoubleArray(n + 1) { k -> cost(window, offset, MIN_SCALE + k * SCALE_STEP, poseAt) }
        val valid = costs.indices.filter { costs[it].isFinite() }
        if (valid.size < costs.size * 3 / 4) return null
        val best = valid.minBy { costs[it] }
        val worst = valid.maxOf { costs[it] }
        val scale = MIN_SCALE + (best + parabola(costs, best)) * SCALE_STEP
        return scale to worst / maxOf(costs[best], 1e-12)
    }

    private fun parabola(costs: DoubleArray, best: Int): Double {
        if (best <= 0 || best >= costs.lastIndex) return 0.0
        val a = costs[best - 1]; val b = costs[best]; val c = costs[best + 1]
        if (!a.isFinite() || !c.isFinite()) return 0.0
        val den = a - 2 * b + c
        return if (den > 1e-15) ((a - c) / (2 * den)).coerceIn(-.5, .5) else 0.0
    }

    /** Mean squared residual (m^2) of the Stage face path after removing a linear trend per axis. */
    private fun cost(window: List<Sample>, delta: Double, scale: Double, poseAt: (Double) -> FloatArray?): Double {
        val n = window.size
        val p = Array(n) { DoubleArray(3) }
        val h = DoubleArray(3)
        for (i in 0 until n) {
            val hmd = poseAt(window[i].time + delta) ?: return Double.NaN
            val s = window[i]
            val c = s.camera
            val m = s.hmdFromCamera
            for (r in 0..2) h[r] = m[r * 4 + 3] + m[r * 4] * c[0] + m[r * 4 + 1] * c[1] + m[r * 4 + 2] * c[2] * scale
            for (r in 0..2) p[i][r] = hmd[r * 4 + 3] + hmd[r * 4] * h[0] + hmd[r * 4 + 1] * h[1] + hmd[r * 4 + 2] * h[2]
        }
        val t0 = window.first().time
        val ts = DoubleArray(n) { window[it].time - t0 }
        val mt = ts.average()
        val vt = ts.sumOf { (it - mt) * (it - mt) }
        var sum = 0.0
        for (axis in 0..2) {
            val mean = (0 until n).sumOf { p[it][axis] } / n
            val slope = if (vt > 1e-12) (0 until n).sumOf { (ts[it] - mt) * (p[it][axis] - mean) } / vt else 0.0
            for (i in 0 until n) {
                val e = p[i][axis] - (mean + slope * (ts[i] - mt))
                sum += e * e
            }
        }
        return sum / n
    }

    companion object {
        const val MIN_FRAMES = 20
        const val MIN_DEGREES = 6.0
        const val MIN_CENTIMETRES = 5.0
        const val MIN_SWEEP_DEGREES = 10.0
        const val MIN_CONTRAST = 1.6
        const val MAX_RESIDUAL_MM = 25.0
        const val KEEP = 9
        const val MIN_ACCEPTED = 4
        const val MAX_SPREAD = .015
        const val MIN_SCALE = .60
        const val MAX_SCALE = 1.40
        const val SCALE_STEP = .02
        const val MAX_SCALE_SPREAD = .05

        /** Inverse rigid transform applied to a point: stage -> local coordinates. */
        fun toLocal(m: FloatArray, p: FloatArray): DoubleArray {
            val d = DoubleArray(3) { p[it] - m[it * 4 + 3].toDouble() }
            return DoubleArray(3) { c -> m[c].toDouble() * d[0] + m[4 + c].toDouble() * d[1] + m[8 + c].toDouble() * d[2] }
        }

        fun angleBetween(a: FloatArray, b: FloatArray): Double {
            var trace = 0.0
            for (r in 0..2) for (c in 0..2) trace += a[r * 4 + c].toDouble() * b[r * 4 + c]
            return Math.toDegrees(acos(((trace - 1) / 2).coerceIn(-1.0, 1.0)))
        }

        fun distance(a: FloatArray, b: FloatArray): Double {
            val x = (a[3] - b[3]).toDouble(); val y = (a[7] - b[7]).toDouble(); val z = (a[11] - b[11]).toDouble()
            return sqrt(x * x + y * y + z * z)
        }
    }
}
