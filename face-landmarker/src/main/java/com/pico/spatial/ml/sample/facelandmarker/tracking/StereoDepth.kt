package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs

/**
 * Distance of the tracked face from both passthrough cameras (0.3.15).
 *
 * One camera gives the direction of a face exactly but its distance only from the apparent size, so
 * a face that is smaller, larger or turned away is placed too far or too near. With one eye that
 * cannot be seen; with two the head floats in front of or behind the person. The two VST images are
 * row-aligned, so the same face landmarks found in both give the distance directly from their
 * horizontal offset (disparity), with no assumption about the size of the face.
 *
 * The landmark model runs on the same crop of both images; the right crop is moved by the disparity
 * that is expected, so the face sits at the same place in both crops and the model's own errors
 * cancel. Affines are 2x3 row-major source-pixel -> crop-pixel maps (u = a x + b y + c). Pure Kotlin.
 */
object StereoDepth {
    const val POINTS = 468
    /** Camera pair as the displays present it: focal length in source pixels along x, eye distance in metres. */
    class Geometry(val focal: Double, val baseline: Double)

    class Measurement(
        /** Distance along the optical axis, metres, of the median landmark. */
        val depth: Double,
        /** Median horizontal and vertical offset between the two images, source pixels. */
        val disparity: Double,
        val vertical: Double,
        /** Scatter of the horizontal offsets over the landmarks, source pixels (robust sigma). */
        val spread: Double,
        /** Both images show the same face: rows agree and the landmarks agree on one offset. */
        val consistent: Boolean,
        /** [consistent], and the right crop was placed close enough for the result to be trusted. */
        val valid: Boolean,
    )

    /** Disparity in source pixels of a point [depth] metres away. */
    fun disparity(geometry: Geometry, depth: Double) = geometry.focal * geometry.baseline / depth

    /** Side of the 256-pixel crop in source pixels. */
    fun cropSide(affine: FloatArray) = 256.0 / kotlin.math.sqrt(abs(affine[0] * affine[4] - affine[1] * affine[3]).toDouble())

    fun usable(affine: FloatArray): Boolean {
        if (affine.size != 6 || !affine.all(Float::isFinite)) return false
        val det = affine[0] * affine[4] - affine[1] * affine[3]
        // 256-pixel crop of a face 80..2600 source pixels wide.
        return abs(det) in 1e-4f..10f
    }

    /** The crop of the right image that shows what [affine] shows of the left, for a point [shift] pixels of disparity away. */
    fun rightAffine(affine: FloatArray, shift: Double): FloatArray =
        affine.copyOf().also {
            it[2] = (affine[2] + affine[0] * shift).toFloat()
            it[5] = (affine[5] + affine[3] * shift).toFloat()
        }

    /**
     * [left] and [right] are the landmark model's outputs (x, y, z per point, crop pixels) for the two
     * crops. Returns null when the inputs cannot be used at all; [Measurement.valid] is false when
     * the two images do not agree (a face found in one only, an occluded view, a wrong crop).
     */
    fun measure(left: FloatArray, right: FloatArray, affine: FloatArray, shift: Double, geometry: Geometry, inputSize: Double = 256.0): Measurement? {
        if (left.size < POINTS * 3 || right.size < POINTS * 3 || !usable(affine)) return null
        if (!left.all(Float::isFinite) || !right.all(Float::isFinite) || !shift.isFinite()) return null
        // Some exports give landmarks as a fraction of the crop instead of pixels.
        var peak = 0f
        for (i in 0 until POINTS) { peak = maxOf(peak, abs(left[i * 3]), abs(left[i * 3 + 1])) }
        val unit = if (peak <= 4f) inputSize else 1.0
        val det = (affine[0] * affine[4] - affine[1] * affine[3]).toDouble()
        val dx = DoubleArray(POINTS)
        val dy = DoubleArray(POINTS)
        for (i in 0 until POINTS) {
            val du = (left[i * 3] - right[i * 3]) * unit
            val dv = (left[i * 3 + 1] - right[i * 3 + 1]) * unit
            // Inverse of the 2x2 part: crop offset -> source offset.
            dx[i] = (affine[4] * du - affine[1] * dv) / det + shift
            dy[i] = (-affine[3] * du + affine[0] * dv) / det
        }
        val x = median(dx)
        val y = median(dy)
        val spread = median(DoubleArray(POINTS) { abs(dx[it] - x) }) / .6745
        val size = 256.0 / kotlin.math.sqrt(abs(det))                       // crop side in source pixels
        val consistent = x > MIN_DISPARITY && abs(y) < MAX_VERTICAL * size && spread < MAX_SPREAD * size
        val valid = consistent && abs(x - shift) < MAX_CROP_ERROR * size
        return Measurement(geometry.focal * geometry.baseline / x.coerceAtLeast(1e-3), x, y, spread, consistent, valid)
    }

    private fun median(values: DoubleArray): Double {
        val s = values.sortedArray()
        return (s[(s.size - 1) / 2] + s[s.size / 2]) / 2
    }

    /** Below this disparity (source pixels) the face is further than about 7 m: not measured. */
    const val MIN_DISPARITY = 20.0
    /** Limits as a share of the crop side: rows must agree, landmarks must agree, the crop must have been close. */
    const val MAX_VERTICAL = .008
    const val MAX_SPREAD = .035
    const val MAX_CROP_ERROR = .12
}

/**
 * Ratio between the two-camera distance and the single-camera one, per tracked person. Single-camera
 * distance stays the fast signal (every frame, smooth); this slow ratio removes its bias.
 */
class DepthRatio {
    private val recent = ArrayDeque<Double>()
    var value = 1.0
        private set
    /**
     * [value] as it is applied: followed at once while a new face settles (the head is still fading
     * in), eased afterwards so a correction glides instead of stepping.
     */
    var shown = 1.0
        private set
    /** Number of accepted measurements since the last reset. */
    var samples = 0
        private set
    var rejected = 0
        private set
    val settled get() = samples >= SETTLE

    fun reset() { recent.clear(); value = 1.0; shown = 1.0; samples = 0; rejected = 0 }

    /** Call once per tracked frame with the time since the previous one. */
    fun advance(seconds: Double) {
        if (!seconds.isFinite() || seconds <= 0) return
        shown = if (samples <= SETTLE) value else shown + (value - shown) * (1 - kotlin.math.exp(-seconds / EASE_SECONDS))
    }

    /** The face was lost or replaced: keep the value, let the next measurements replace it at once. */
    fun relax() { recent.clear(); samples = 0 }

    /** Returns true when the measurement was used. */
    fun offer(stereoDepth: Double, monoDepth: Double): Boolean {
        val ratio = stereoDepth / monoDepth
        if (!ratio.isFinite() || ratio !in MIN..MAX) { rejected++; return false }
        recent.addLast(ratio)
        while (recent.size > WINDOW) recent.removeFirst()
        val sorted = recent.sorted()
        val middle = (sorted[(sorted.size - 1) / 2] + sorted[sorted.size / 2]) / 2
        // The first measurements set the value at once; afterwards it follows the median gently.
        value = if (samples < SETTLE) middle else value + FOLLOW * (middle - value)
        samples++
        return true
    }

    companion object {
        /** Faces are not 25 % smaller or larger than the model's: a ratio outside is a wrong measurement. */
        const val MIN = .78
        const val MAX = 1.28
        const val WINDOW = 5
        const val SETTLE = 3
        const val FOLLOW = .4
        const val EASE_SECONDS = .35
    }
}
