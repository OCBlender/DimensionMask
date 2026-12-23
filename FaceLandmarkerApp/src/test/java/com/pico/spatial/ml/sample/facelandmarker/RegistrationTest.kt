package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.ml.sample.perception.StageRegistration
import org.junit.Assert.*
import org.junit.Test
import kotlin.math.*

class RegistrationTest {
    private fun transform(x: Float, z: Float, yaw: Float, scale: Float = 1f): FloatArray {
        val c = cos(yaw) * scale; val s = sin(yaw) * scale
        return floatArrayOf(c,0f,s,x, 0f,scale,0f,.03f, -s,0f,c,z, 0f,0f,0f,1f)
    }
    @Test fun movingViewerRigCancelsCaptureTransform() {
        val camera = transform(-.032f, -.04f, .01f)
        for (distance in listOf(1f, 2f, 3f)) for (yaw in listOf(-.7f, 0f, .7f)) {
            val head = transform(.18f, .05f, yaw)
            val target = transform(.05f, -distance, -.2f)
            val measured = StageRegistration.multiply(StageRegistration.inverseRigid(head), target)
            val stage = StageRegistration.serviceToStage(head, camera, camera)
            assertArrayEquals(target, StageRegistration.multiply(stage, measured), 1e-5f)
        }
    }
    @Test fun registeredFaceScaleOnlyAppliedOnce() {
        val p = FloatArray(478*3) { ((it % 31) - 15) * .003f }
        for (distance in listOf(1f, 2f, 3f)) for (yaw in listOf(-1.3f, 0f, 1.3f)) {
            val pose = transform(.14f, -distance, yaw, 1.12f)
            val stage = StageRegistration.transformVertices(pose, p)
            assertArrayEquals(p, FaceLocalGeometry.localVertices(stage, pose), 1e-5f)
        }
    }
    private fun frame(id: Float, seq: Int, now: Double, early: Boolean = false): FaceFrame {
        val m = transform(.01f, -1f, .2f)
        return FaceFrame(seq, true, now, now+.01, true, id, false, m, m,
            if (early) FloatArray(0) else FloatArray(478*3), if (early) FaceOutputs.POSE else FaceOutputs.ALL,
            if (early) FloatArray(0) else FloatArray(52) { .45f })
    }
    @Test fun lateExpressionJoinsSamePoseWithoutExtendingHold() {
        val state = FaceTrackingState()
        val pose = state.offer(frame(1f, 1, 1.0, true), 1.015)!!
        assertNull(pose.expressionFrame)
        val full = state.offer(frame(1f, 1, 1.0).copy(readbackSeconds=1.06), 1.07)!!
        assertEquals(pose.generation,full.generation); assertEquals(52,full.expressions.size)
        assertNull(state.current(1.38))
    }
    @Test fun lossAndNewPersonDropPriorExpression() {
        val state = FaceTrackingState()
        val a = state.offer(frame(1f, 1, 1.0), 1.02)!!
        assertNull(state.current(1.5))
        val b = state.offer(frame(2f, 2, 1.51, true), 1.53)!!
        assertTrue(b.generation > a.generation && b.expressions.isEmpty())
        assertNull(state.offer(frame(2f, 1, 1.49), 1.54))
    }
}
