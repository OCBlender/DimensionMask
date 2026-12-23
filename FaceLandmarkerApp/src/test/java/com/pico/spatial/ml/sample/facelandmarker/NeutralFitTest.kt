package com.pico.spatial.ml.sample.facelandmarker

import org.junit.Assert.*
import org.junit.Test

class NeutralFitTest {
    private fun vertices() = FloatArray(478 * 3).also { p ->
        p[127*3] = -.07743f; p[356*3] = .07743f
        for (i in listOf(33,263,133,362)) p[i*3+1] = .026f
        p[5] = .0748f
    }
    @Test fun neutralMedianRejectsIsolatedDepthSpike() {
        val f = NeutralFit()
        repeat(14) { assertNull(f.add(1,it,vertices().also { p -> if (it%4==0) p[5]=.105f })) }
        assertEquals(listOf(100,0,-2,0), f.add(1,14,vertices())); assertEquals(0,f.count)
    }
    @Test fun duplicateNaNAndNewIdentity() {
        val f=NeutralFit();repeat(10) { f.add(1,it,vertices()) }
        f.add(1,9,vertices()); f.add(1,10,vertices().also { it[5]=Float.NaN }); assertEquals(10,f.count)
        f.add(2,11,vertices());assertEquals(1,f.count)
        f.add(1,12,vertices());assertEquals(1,f.count)
    }
    @Test fun distortedOrPartialFaceIsNotCalibrated() {
        val f=NeutralFit(); f.add(1,1,FloatArray(0)); f.add(1,2,vertices().also { it[33*3+2]=.12f })
        f.add(1,3,vertices().also { it[127*3] = -.23f }); assertEquals(0,f.count)
    }
}
