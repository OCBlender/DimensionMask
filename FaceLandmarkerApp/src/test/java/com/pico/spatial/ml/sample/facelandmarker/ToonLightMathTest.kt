package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class ToonLightMathTest {
    private fun yaw(a: Double) = doubleArrayOf(0.0, sin(a / 2), 0.0, cos(a / 2))

    @Test fun bakedKeyMatchesBakeSdfParameter() {
        // FaceProbe FACE_W = .11 for the 0.3.7 key; light on her left => unmirrored lightmap.
        assertEquals(.11, ToonLightMath.sdfW(ToonLightMath.BODY), .01)
        assertEquals(1.0, ToonLightMath.sdfSide(ToonLightMath.BODY), 0.0)
    }

    @Test fun viewLockedKeyReproducesBakeWhenFacingViewer() {
        // Head facing the viewer has the same rotation as the camera (both +Z towards the viewer).
        val cam = yaw(.7)
        val world = ToonLightMath.toWorld(cam, ToonLightMath.BODY)
        assertArrayEquals(ToonLightMath.BODY, ToonLightMath.toLocal(cam, world), 1e-9)
    }

    @Test fun worldKeyMovesToTheOtherCheekWhenHeadTurns() {
        val world = ToonLightMath.toWorld(yaw(0.0), ToonLightMath.BODY)
        // She turns 90 deg about +Y (face +Z swings to world +X): the world-fixed key, which was
        // on her left, is now on her right side and further round (local = (-z, y, x)).
        val local = ToonLightMath.toLocal(yaw(PI / 2), world)
        val b = ToonLightMath.BODY
        assertArrayEquals(doubleArrayOf(-b[2], b[1], b[0]), local, 1e-9)
        assertEquals(0.0, ToonLightMath.sdfSide(local), 0.0)
        assertEquals(.386, ToonLightMath.sdfW(local), .005)
    }

    @Test fun pitchDoesNotChangeHorizontalSdfAngle() {
        val l = ToonLightMath.unit(doubleArrayOf(0.0, .9, .4))
        assertEquals(0.0, ToonLightMath.sdfW(l), 1e-12)
    }

    @Test(expected = IllegalArgumentException::class) fun zeroLightRejected() {
        ToonLightMath.unit(doubleArrayOf(0.0, 0.0, 0.0))
    }
}
