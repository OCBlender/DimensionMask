package com.pico.spatial.ml.sample.facelandmarker

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BodyCropTest {
    private val identity = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    private val intr = floatArrayOf(2150f, 2150f, 1624f, 1232f)

    @Test fun cropSitsBelowTheFaceAndMapsTo256() {
        val c = checkNotNull(BodyCrop.crop(floatArrayOf(1600f, 1000f, 400f, 0f)))
        assertEquals(1280.0, c.size, 1e-9)
        assertEquals(1600.0, c.x0 + c.size / 2, 1e-9)
        assertEquals(1400.0, c.y0 + c.size / 2, 1e-9)        // one ROI side below the face centre
        val a = BodyCrop.affine(c, identity)
        fun map(x: Double, y: Double) = doubleArrayOf(a[0] * x + a[1] * y + a[2], a[3] * x + a[4] * y + a[5])
        val tl = map(c.x0, c.y0); val br = map(c.x0 + c.size, c.y0 + c.size)
        assertEquals(0.0, tl[0], 1e-3); assertEquals(0.0, tl[1], 1e-3)
        assertEquals(256.0, br[0], 1e-3); assertEquals(256.0, br[1], 1e-3)
        assertNull(BodyCrop.crop(floatArrayOf(1600f, 1000f, 0f, 0f)))
        assertNull(BodyCrop.crop(floatArrayOf(Float.NaN, 1000f, 400f, 0f)))
    }

    @Test fun affineComposesTheImageTransform() {
        // Working = 0.5 * source + 100 in x; the crop affine must take source pixels.
        val t = floatArrayOf(.5f, 0f, 100f, 0f, 1f, 0f, 0f, 0f, 1f)
        val c = BodyCrop.Crop(300.0, 200.0, 512.0)
        val a = BodyCrop.affine(c, t)
        val sx = 1000.0; val sy = 456.0
        val wx = .5 * sx + 100
        assertEquals((wx - 300) / 2, a[0] * sx + a[1] * sy + a[2], 1e-3)
        assertEquals((sy - 200) / 2, a[3] * sx + a[4] * sy + a[5], 1e-3)
    }

    @Test fun cornersReprojectOntoTheirPixels() {
        val c = BodyCrop.Crop(1000.0, 900.0, 1280.0)
        val pts = BodyCrop.corners(c, intr, 1.1)
        val n = BodyCrop.GRID + 1
        for ((i, j) in listOf(0 to 0, 10 to 40, 64 to 64)) {
            val o = (i * n + j) * 3
            val d = -pts[o + 2]
            assertEquals(1.1f, d, 1e-6f)
            assertEquals(BodyCrop.cornerX(c, j), intr[2] + intr[0] * pts[o] / d.toDouble(), 1e-2)
            assertEquals(BodyCrop.cornerY(c, i), intr[3] - intr[1] * pts[o + 1] / d.toDouble(), 1e-2)
        }
    }

    @Test fun onlyPersonCellsBelowTheChinOccludeAndFaceTheCamera() {
        val c = BodyCrop.Crop(0.0, 0.0, 640.0)                  // 10 px per cell
        val mask = FloatArray(64 * 64) { if (it % 64 in 20..43) .9f else .1f }
        val idx = IntArray(64 * 64 * 6)
        val cells = BodyCrop.cells(mask, c, chinY = 300.0, threshold = .5f, indices = idx)
        assertEquals(34 * 24, cells)                             // rows 30..63 (centres 305..635), 24 columns
        assertEquals(0, idx[(10 * 64 + 30) * 6 + 1])             // above the chin: degenerate
        assertEquals(0, idx[(40 * 64 + 5) * 6 + 1])              // background: degenerate
        // Winding: counter-clockwise seen from the camera (+z normal) for a cell on the plane.
        val pts = BodyCrop.corners(c, intr, 1.0)
        val o = (40 * 64 + 30) * 6
        val p = IntArray(3) { idx[o + it] }
        fun v(k: Int) = DoubleArray(3) { pts[p[k] * 3 + it].toDouble() }
        val a = v(0); val b = v(1); val d = v(2)
        val e1 = DoubleArray(3) { b[it] - a[it] }; val e2 = DoubleArray(3) { d[it] - a[it] }
        assertTrue(e1[0] * e2[1] - e1[1] * e2[0] > 0)
    }

    @Test fun contourCutsTheOutlineWhereTheMaskCrossesTheThreshold() {
        val c = BodyCrop.Crop(0.0, 0.0, 640.0)                  // 20 px per pooled sample, centres at 10, 30, ...
        // Person probability steps from .2 to .8 between pooled columns 10 and 11: the .5 crossing is midway.
        val mask = FloatArray(64 * 64) { if (it % 64 <= 21) .2f else .8f }
        val sheet = BodyCrop.contour(mask, c, chinY = 300.0, threshold = .5f, intrinsics = intr, depth = 1.0)
        assertTrue(sheet.triangles > 0)
        assertEquals(sheet.triangles * 3, sheet.indices.size)
        // Compact: every vertex is referenced.
        assertEquals((0 until sheet.vertices.size / 3).toSet(), sheet.indices.toSet())
        fun x(v: Int) = intr[2] + intr[0] * sheet.vertices[v * 3] / -sheet.vertices[v * 3 + 2].toDouble()
        fun y(v: Int) = intr[3] - intr[1] * sheet.vertices[v * 3 + 1] / -sheet.vertices[v * 3 + 2].toDouble()
        var minX = Double.MAX_VALUE; var minY = Double.MAX_VALUE
        for (t in sheet.indices.indices step 3) {
            val p = IntArray(3) { sheet.indices[t + it] }
            // Every drawn triangle faces the camera.
            val e1x = x(p[1]) - x(p[0]); val e1y = y(p[1]) - y(p[0]); val e2x = x(p[2]) - x(p[0]); val e2y = y(p[2]) - y(p[0])
            assertTrue(e1x * e2y - e1y * e2x < 0)                // image y points down: CCW in camera = negative here
            p.forEach { minX = minOf(minX, x(it)); minY = minOf(minY, y(it)) }
        }
        assertEquals(220.0, minX, .05)                           // halfway between centres 210 and 230
        assertEquals(302.5, minY, .05)                           // rows above the chin count as 0: 290 + 20 * .5 / .8
    }

    @Test fun contourOfAnEmptyOrFullMask() {
        val c = BodyCrop.Crop(0.0, 0.0, 640.0)
        val n = BodyCrop.CONTOUR_GRID - 1
        val empty = BodyCrop.contour(FloatArray(64 * 64) { .1f }, c, 0.0, .5f, intr, 1.0)
        assertEquals(0, empty.triangles); assertEquals(0, empty.vertices.size)
        val full = BodyCrop.contour(FloatArray(64 * 64) { .9f }, c, -10.0, .5f, intr, 1.0)
        assertEquals(n * n * 2, full.triangles)
        assertEquals((n + 1) * (n + 1) * 3, full.vertices.size)
        assertEquals(0, BodyCrop.contour(FloatArray(64 * 64) { Float.NaN }, c, -10.0, .5f, intr, 1.0).triangles)
    }

    @Test fun uprightSheetStaysVerticalWhenTheCameraPitches() {
        // Level camera: the upright plane is the camera-facing plane at the given depth.
        val level = checkNotNull(BodyCrop.uprightPlane(floatArrayOf(0f, 1f, 0f), 0.0, -.1, 1.0))
        assertEquals(0.0, level[0], 1e-9); assertEquals(0.0, level[1], 1e-9); assertEquals(-1.0, level[2], 1e-9)
        assertEquals(1.0, level[3], 1e-9)
        // Camera pitched 30 degrees down: world up leans towards the viewer (+z) in the camera frame.
        val pitch = Math.toRadians(30.0)
        val up = floatArrayOf(0f, Math.cos(pitch).toFloat(), Math.sin(pitch).toFloat())
        val c = BodyCrop.Crop(1624.0 - 320, 1232.0 - 320, 640.0)
        val sheet = BodyCrop.contour(FloatArray(64 * 64) { .9f }, c, 1232.0, .5f, intr, 1.0, up)
        // Every vertex lies on one plane that contains the up direction and the anchor under the chin.
        val plane = checkNotNull(BodyCrop.uprightPlane(up, 0.0, 0.0, 1.0))
        assertEquals(0.0, plane[0] * up[0] + plane[1] * up[1] + plane[2] * up[2], 1e-6)
        var nearest = Double.MAX_VALUE; var farthest = 0.0
        for (v in 0 until sheet.vertices.size / 3) {
            val x = sheet.vertices[v * 3].toDouble(); val y = sheet.vertices[v * 3 + 1].toDouble(); val z = sheet.vertices[v * 3 + 2].toDouble()
            assertEquals(plane[3], plane[0] * x + plane[1] * y + plane[2] * z, 1e-4)
            nearest = minOf(nearest, -z); farthest = maxOf(farthest, -z)
        }
        // Looking down, lower rows (the torso) are farther along the camera axis than the chin.
        assertEquals(1.0, nearest, .01); assertTrue(farthest > 1.05)
        // Looking almost straight down there is no usable upright plane.
        assertNull(BodyCrop.uprightPlane(floatArrayOf(0f, .3f, .954f), 0.0, 0.0, 1.0))
    }

    @Test fun faceInCameraUsesTheCaptureCameraPose() {
        // Camera -> service: translate by (0, 1.6, 0). Service-frame face 1 m ahead of the camera.
        val camToService = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 1.6f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
        val verts = floatArrayOf(0f, 1.6f, -1f, .05f, 1.6f, -1.02f, 0f, 1.5f, -1.01f)
        val f = checkNotNull(BodyCrop.faceInCamera(verts, camToService, intr))
        assertEquals(1.01, f.medianDepth, 1e-6)
        assertEquals(1232.0 + 2150 * .1 / 1.01, f.chinY, 1e-2)
        assertNull(BodyCrop.faceInCamera(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 0f, 0f, 1f), identity4(), intr))
    }

    private fun identity4() = FloatArray(16) { if (it % 5 == 0) 1f else 0f }
}
