// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.ml.sample.perception.StageRegistration

/**
 * Geometry for the person-segmentation occluder (0.3.9).
 *
 * A square crop below the tracked face is resampled to 256x256, segmented, and pooled to a 64x64
 * person mask. Mask cells below the chin become a camera-facing depth-only sheet a few centimetres
 * behind the face, so the real neck, shoulders and torso hide the parts of the character's long
 * hair that hang behind them. All pixel values are working-image pixels (the space of the face ROI
 * and the published intrinsics); the camera frame is OpenGL style (x right, y up, -z forward).
 */
object BodyCrop {
    const val GRID = 64
    const val INPUT = 256
    /** Crop side and downward shift, in units of the landmark ROI side. */
    const val SIZE = 3.2
    const val DROP = 1.0

    class Crop(val x0: Double, val y0: Double, val size: Double)

    fun crop(roi: FloatArray): Crop? {
        if (roi.size < 3 || !roi.all(Float::isFinite) || roi[2] <= 1f) return null
        val side = roi[2].toDouble()
        val s = SIZE * side
        return Crop(roi[0] - s / 2, roi[1] + DROP * side - s / 2, s)
    }

    /**
     * Source-pixel -> crop-pixel affine (2x3, row-major) for the preprocessing model, which maps
     * u = a*x + b*y + c, v = d*x + e*y + f. [imageTransform] (3x3) maps source to working pixels.
     */
    fun affine(c: Crop, imageTransform: FloatArray): FloatArray {
        val k = INPUT / c.size
        val a = doubleArrayOf(k, 0.0, -c.x0 * k, 0.0, k, -c.y0 * k)
        val t = imageTransform
        return FloatArray(6) { i ->
            val r = i / 3
            val col = i % 3
            (a[r * 3] * t[col] + a[r * 3 + 1] * t[3 + col] + a[r * 3 + 2] * t[6 + col]).toFloat()
        }
    }

    /** Working-pixel position of grid corner (column j, row i), 0..GRID inclusive. */
    fun cornerX(c: Crop, j: Int) = c.x0 + j * c.size / GRID
    fun cornerY(c: Crop, i: Int) = c.y0 + i * c.size / GRID

    /** Camera-frame corners ((GRID+1)^2 x 3, metres) on the fronto-parallel plane at [depth]. */
    fun corners(c: Crop, intrinsics: FloatArray, depth: Double): FloatArray {
        val fx = intrinsics[0].toDouble(); val fy = intrinsics[1].toDouble()
        val px = intrinsics[2].toDouble(); val py = intrinsics[3].toDouble()
        val n = GRID + 1
        val out = FloatArray(n * n * 3)
        for (i in 0 until n) for (j in 0 until n) {
            val o = (i * n + j) * 3
            out[o] = ((cornerX(c, j) - px) / fx * depth).toFloat()
            out[o + 1] = ((py - cornerY(c, i)) / fy * depth).toFloat()
            out[o + 2] = (-depth).toFloat()
        }
        return out
    }

    /**
     * Fills [indices] (GRID*GRID*6) with two triangles per person cell whose centre lies below
     * [chinY]; every other slot is the degenerate triangle (0,0,0), so the index count never
     * changes and the GPU mesh can be updated in place. Triangles face the camera (+z).
     */
    fun cells(mask: FloatArray, c: Crop, chinY: Double, threshold: Float, indices: IntArray): Int {
        require(mask.size == GRID * GRID && indices.size == GRID * GRID * 6)
        val n = GRID + 1
        var count = 0
        indices.fill(0)
        for (i in 0 until GRID) {
            val centreY = c.y0 + (i + .5) * c.size / GRID
            if (centreY <= chinY) continue
            for (j in 0 until GRID) {
                if (!(mask[i * GRID + j] > threshold)) continue
                val a = i * n + j; val b = a + 1; val d = a + n; val e = d + 1
                val o = (i * GRID + j) * 6
                // Image rows grow downwards (camera -y), so (a, d, b) is counter-clockwise seen from the camera.
                indices[o] = a; indices[o + 1] = d; indices[o + 2] = b
                indices[o + 3] = b; indices[o + 4] = d; indices[o + 5] = e
                count++
            }
        }
        return count
    }

    // ---- Smooth silhouette (0.3.12): marching squares over the cell-centre samples ----
    /** Mask cells are averaged POOL x POOL first: mesh upload cost grows steeply with vertex count. */
    const val POOL = 2
    const val CONTOUR_GRID = GRID / POOL
    private const val N = CONTOUR_GRID
    private const val CORNERS = N * N
    private const val H_EDGES = N * (N - 1)
    private const val CONTOUR_VERTICES = CORNERS + H_EDGES + (N - 1) * N
    /** Up to four fan triangles per square. */
    private const val CONTOUR_INDICES = (N - 1) * (N - 1) * 12

    class Contour(val vertices: FloatArray, val indices: IntArray, val triangles: Int)

    /**
     * Person silhouette below [chinY] as a camera-frame sheet at [depth], with the outline placed
     * where the mask crosses [threshold] between neighbouring samples instead of on cell borders,
     * so shoulders are cut along a smooth line (the Effect House "Radius" control is this
     * threshold: lower grows the silhouette, higher shrinks it). Only the vertices and triangles
     * in use are returned: on device, mesh upload time grows with vertices x indices (measured
     * 5 s for 12160 x 47628, 0.3 s for 3008 x 11532), so padding to a fixed topology is not affordable.
     */
    fun contour(
        mask: FloatArray, c: Crop, chinY: Double, threshold: Float, intrinsics: FloatArray, depth: Double,
        up: FloatArray? = null,
    ): Contour {
        require(mask.size == GRID * GRID && intrinsics.size >= 4)
        val fx = intrinsics[0].toDouble(); val fy = intrinsics[1].toDouble()
        val px = intrinsics[2].toDouble(); val py = intrinsics[3].toDouble()
        val plane = up?.let { uprightPlane(it, (c.x0 + c.size / 2 - px) / fx, (py - chinY) / fy, depth) }
        val cell = c.size / N
        val value = FloatArray(CORNERS)
        for (i in 0 until N) {
            if (c.y0 + (i + .5) * cell <= chinY) continue
            for (j in 0 until N) {
                var sum = 0f
                for (a in 0 until POOL) for (b in 0 until POOL) {
                    val m = mask[(i * POOL + a) * GRID + j * POOL + b]
                    if (m.isFinite()) sum += m
                }
                value[i * N + j] = sum / (POOL * POOL)
            }
        }
        val vertices = FloatArray(CONTOUR_VERTICES * 3)
        fun put(index: Int, x: Double, y: Double) {
            val o = index * 3
            val rx = (x - px) / fx; val ry = (py - y) / fy
            // Distance along the camera axis at which this pixel's ray meets the sheet.
            val d = if (plane == null) depth
                else (plane[3] / (plane[0] * rx + plane[1] * ry - plane[2])).let { if (it.isFinite()) it.coerceIn(depth * .6, depth * 1.6) else depth }
            vertices[o] = (rx * d).toFloat()
            vertices[o + 1] = (ry * d).toFloat()
            vertices[o + 2] = (-d).toFloat()
        }
        fun cross(a: Float, b: Float): Double =
            if ((a > threshold) == (b > threshold)) .5 else ((threshold - a) / (b - a)).toDouble().coerceIn(.05, .95)
        for (i in 0 until N) for (j in 0 until N) {
            val x = c.x0 + (j + .5) * cell; val y = c.y0 + (i + .5) * cell
            put(i * N + j, x, y)
            if (j < N - 1) put(CORNERS + i * (N - 1) + j, x + cross(value[i * N + j], value[i * N + j + 1]) * cell, y)
            if (i < N - 1) put(CORNERS + H_EDGES + i * N + j, x, y + cross(value[i * N + j], value[(i + 1) * N + j]) * cell)
        }
        val indices = IntArray(CONTOUR_INDICES)
        val polygon = IntArray(8)
        var triangles = 0
        for (i in 0 until N - 1) for (j in 0 until N - 1) {
            // Counter-clockwise seen from the camera: top-left, bottom-left, bottom-right, top-right.
            val corner = intArrayOf(i * N + j, (i + 1) * N + j, (i + 1) * N + j + 1, i * N + j + 1)
            val edge = intArrayOf(
                CORNERS + H_EDGES + i * N + j,          // left: TL-BL
                CORNERS + (i + 1) * (N - 1) + j,        // bottom: BL-BR
                CORNERS + H_EDGES + i * N + j + 1,      // right: BR-TR
                CORNERS + i * (N - 1) + j,              // top: TR-TL
            )
            var count = 0
            for (k in 0..3) {
                val inside = value[corner[k]] > threshold
                if (inside) polygon[count++] = corner[k]
                if (inside != (value[corner[(k + 1) % 4]] > threshold)) polygon[count++] = edge[k]
            }
            for (t in 0 until count - 2) {
                val o = triangles * 3
                indices[o] = polygon[0]; indices[o + 1] = polygon[t + 1]; indices[o + 2] = polygon[t + 2]
                triangles++
            }
        }
        // Compact: renumber the vertices in use, in first-use order.
        val slot = IntArray(CONTOUR_VERTICES) { -1 }
        var used = 0
        val packed = IntArray(triangles * 3) { k ->
            val v = indices[k]
            if (slot[v] < 0) slot[v] = used++
            slot[v]
        }
        val points = FloatArray(used * 3)
        for (v in 0 until CONTOUR_VERTICES) {
            val to = slot[v]
            if (to >= 0) System.arraycopy(vertices, v * 3, points, to * 3, 3)
        }
        return Contour(points, packed, triangles)
    }

    /**
     * A torso stands upright whatever the camera pitch, so the sheet is the vertical plane (it
     * contains the world [up] direction, given in the camera frame) that faces the camera's
     * heading and passes through the point under the chin (ray [rx], [ry]) at [depth]. Returns
     * (nx, ny, nz, n.p0), or null when the camera looks so steeply up or down that this plane
     * would be seen edge-on; the caller then keeps the camera-facing sheet.
     */
    fun uprightPlane(up: FloatArray, rx: Double, ry: Double, depth: Double): DoubleArray? {
        if (up.size < 3) return null
        val length = kotlin.math.sqrt((up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).toDouble())
        if (!(length > 1e-6) || !length.isFinite()) return null
        val ux = up[0] / length; val uy = up[1] / length; val uz = up[2] / length
        // Camera forward (0, 0, -1) with its vertical part removed.
        val along = -uz
        var nx = -along * ux; var ny = -along * uy; var nz = -1.0 - along * uz
        val n = kotlin.math.sqrt(nx * nx + ny * ny + nz * nz)
        if (n < MIN_HORIZON) return null
        nx /= n; ny /= n; nz /= n
        return doubleArrayOf(nx, ny, nz, (nx * rx + ny * ry - nz) * depth)
    }
    /** cos(60 degrees): beyond this pitch the upright plane is not used. */
    const val MIN_HORIZON = .5

    /** Face measurements in the camera frame, from service-frame vertices. */
    class FaceInCamera(val chinY: Double, val medianDepth: Double, val centreX: Double, val centreY: Double)

    /**
     * Projects service-frame face vertices into the working image through [cameraToService] (the
     * capture camera pose). Returns the lowest landmark row (chin), the median landmark depth, and
     * the mean projected position, which should land near the ROI centre when the frames agree.
     */
    fun faceInCamera(vertices: FloatArray, cameraToService: FloatArray, intrinsics: FloatArray): FaceInCamera? {
        if (vertices.size < 9 || intrinsics.size < 4) return null
        val toCamera = runCatching { StageRegistration.inverseRigid(cameraToService) }.getOrNull() ?: return null
        val cam = StageRegistration.transformVertices(toCamera, vertices)
        val fx = intrinsics[0].toDouble(); val fy = intrinsics[1].toDouble()
        val px = intrinsics[2].toDouble(); val py = intrinsics[3].toDouble()
        val count = cam.size / 3
        val depths = DoubleArray(count)
        var chin = Double.NEGATIVE_INFINITY
        var sx = 0.0; var sy = 0.0
        for (v in 0 until count) {
            val d = -cam[v * 3 + 2].toDouble()
            if (!(d > .05)) return null
            depths[v] = d
            val x = px + fx * cam[v * 3] / d
            val y = py - fy * cam[v * 3 + 1] / d
            chin = maxOf(chin, y); sx += x; sy += y
        }
        depths.sort()
        return FaceInCamera(chin, depths[count / 2], sx / count, sy / count)
    }
}
