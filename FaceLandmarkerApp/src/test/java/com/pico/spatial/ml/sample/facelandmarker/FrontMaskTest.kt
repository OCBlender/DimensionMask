package com.pico.spatial.ml.sample.facelandmarker

import org.junit.Assert.*
import org.junit.Test

class FrontMaskTest {
    private fun grid() = FloatArray(160*128) { 1f }
    private val face = FloatArray(478*3).also { p ->
        for (i in 0..477) {
            p[3*i]=if (i%2==0) -.08f else .08f
            p[3*i+1]=if (i<2) .095f else -.095f
            p[3*i+2]=-1f
        }
    }
    private val tris=listOf(0,2,1,1,2,3)
    private fun sample(d:FloatArray, gap:Int=30) = FrontMask.build(d,face,tris,gap)
    private fun patch(z:Float) = grid().also { d ->
        for (y in 61..65) for (x in 78..80) d[y*160+x]=z
    }
    @Test fun emptyBehindAndCloudAreIgnored() {
        assertNull(sample(grid())); assertNull(sample(patch(1.2f)))
        assertNull(sample(patch(Float.NaN)));assertNull(sample(patch(0f)))
    }
    @Test fun handInFrontSurvives() {
        val mask=checkNotNull(sample(patch(.92f)))
        assertEquals(15,mask.cells);assertEquals(90,mask.indices.size)
        assertTrue(mask.indices.all { it>=0 && it<mask.points.size/3 })
        assertTrue(mask.points.all { it.isFinite() })
        assertEquals(-.908f,mask.points[2],.00001f)
    }
    @Test fun contactThresholdIsEffective() {
        assertNull(sample(patch(.978f),30));assertNotNull(sample(patch(.978f),16))
        assertNull(sample(patch(.963f),50))
    }
    @Test fun backgroundAndIsolatedSpeckleAreRejected() {
        val map=grid();map[64*160+80]=.65f;map[61*160+82]=.615f;map[64*160+2]=.85f;map[64*160+3]=.86f
        assertNull(sample(map))
    }
    @Test fun missingAlignmentDoesNotEraseFace() {
        assertNull(sample(FloatArray(160*128){.76f}));assertNull(sample(FloatArray(3)))
        assertNull(FrontMask.build(grid(),FloatArray(0),tris,30))
    }
    @Test fun splitDepthDoesNotBridgeFingers() {
        val d=patch(.89f); for (y in 61..65) d[y*160+79]=1f
        val result=checkNotNull(sample(d));assertEquals(10,result.cells)
        assertTrue(result.indices.chunked(3).all { tri -> tri.map {it/4}.distinct().size==1 })
    }
    @Test fun fastHeadMotionSuppressesUnsynchronizedDepth() {
        val m=FloatArray(16) { if(it%5==0) 1f else 0f }
        assertTrue(FrontMask.stable(m,m.copyOf()))
        assertFalse(FrontMask.stable(m,m.copyOf().also{it[3]=.035f}))
        assertFalse(FrontMask.stable(m,m.copyOf().also{it[2]=.09f}))
    }
    @Test fun officialGeometryForegroundPatch() {
        val src=java.io.File("../face-landmarker/pipeline/SpatialML/face-landmarker/data/face_geometry.json").readText()
        fun numbers(name:String)=src.substringAfter("\"$name\"").substringAfter('[').substringBefore(']').split(',')
        val xyz=numbers("canonical").map { it.trim().toFloat() }
        val tris=numbers("triangles").map { it.trim().toInt() }
        val head=FloatArray(478*3) { i ->
            val p=i/3; val c=i%3
            (if(p<468) xyz[p*4+c]*.01f else 0f) - (if (c==2) 1f else 0f)
        }
        assertNull(FrontMask.build(FloatArray(160*128){1.5f},head,tris,30))
        val depth=FloatArray(160*128){.97f}
        assertNull(FrontMask.build(depth,head,tris,30))
        for (y in 61..66) for (x in 78..80) depth[y*160+x]=.85f
        val s=checkNotNull(FrontMask.build(depth,head,tris,30))
        val coords=(0 until s.cells).map { i ->
            val d=-s.points[i*12+2]
            val x=kotlin.math.round(80 + s.points[i*12]*57.1f/d).toInt()
            val y=kotlin.math.round(64 - s.points[i*12+1]*64/d).toInt()
            x to y
        }
        assertTrue("count=${s.cells} cells=$coords",s.cells in 6..18 && coords.all {it.first in 78..80 && it.second in 61..66})
    }
    @Test fun offsetFromDepthBaselineIsSubtracted() {
        val d=FloatArray(160*128){.981f}
        for (y in 61..65) for (x in 78..80) d[y*160+x]=.945f
        assertEquals(15,checkNotNull(sample(d,30)).cells)
    }
    @Test fun majorityContactRetainsBackgroundReference() {
        val d=grid();for (y in 58..69) for(x in 75..80) d[y*160+x]=.966f
        assertNotNull(sample(d,30))
    }
    @Test fun compensationDoesNotPickFlatSurface() {
        val d=FloatArray(160*128){.983f};assertNull(sample(d,16))
    }
}
