package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.*

/** Mask only objects in front of a measured face, not the headset wearer hand skeleton.
 * FOV and units follow the SDK reference. The ROM may differ; reject invalid inputs. */
object FrontMask {
    const val W = 160
    const val H = 128
    private val fx = (W * .5 / tan(Math.toRadians(54.5))).toFloat()
    private const val fy = 64f
    fun stable(a:FloatArray,b:FloatArray):Boolean {
        if (a.size!=16 || b.size!=16) return false
        var d2=0f;var r2=0f
        for (r in 0..2) for (c in 0..3) {
            val k=r*4+c;val d=a[k]-b[k]
            if (c==3) d2+=d*d else r2+=d*d
        }
        return d2<.025f*.025f && r2<.0055f
    }
    data class Surface(val points: FloatArray, val indices: List<Int>, val cells: Int)
    private fun u(x: Float, depth: Float) = W * .5f + x * fx / depth
    private fun v(y: Float, depth: Float) = H * .5f - y * fy / depth
    /** xyz is the 478-point surface in the current headset frame, right-handed, Z forward negative. */
    fun build(depth: FloatArray, xyz: FloatArray, triangles: List<Int>, gapMm: Int): Surface? {
        if (depth.size != W*H || xyz.size != 478*3 || triangles.size%3 != 0) return null
        val z = -xyz[5]
        if (z !in .32f..3.5f || !xyz.all(Float::isFinite)) return null
        val xs = FloatArray(478); val ys = FloatArray(478); val ds = FloatArray(478)
        for (i in 0 until 478) {
            val d = -xyz[i*3+2]; ds[i] = d
            if (d !in .15f..4.2f && i < 468) return null
            if (d > .15f) { xs[i] = u(xyz[i*3], d); ys[i] = v(xyz[i*3+1], d) }
        }
        val expected = FloatArray(W*H) { Float.POSITIVE_INFINITY }
        var x0 = W; var x1 = -1; var y0 = H; var y1 = -1
        for (t in triangles.indices step 3) {
            val a=triangles[t]; val b=triangles[t+1]; val c=triangles[t+2]
            if (a !in 0..467 || b !in 0..467 || c !in 0..467) continue
            val dx1=xs[b]-xs[a]; val dy1=ys[b]-ys[a]; val dx2=xs[c]-xs[a]; val dy2=ys[c]-ys[a]
            val det=dx1*dy2-dy1*dx2
            if (abs(det)<1e-6f) continue
            val left=floor(minOf(xs[a],xs[b],xs[c])).toInt().coerceAtLeast(1)
            val right=floor(maxOf(xs[a],xs[b],xs[c])).toInt().coerceAtMost(W-2)
            val top=floor(minOf(ys[a],ys[b],ys[c])).toInt().coerceAtLeast(1)
            val bottom=floor(maxOf(ys[a],ys[b],ys[c])).toInt().coerceAtMost(H-2)
            for (r in top..bottom) for (col in left..right) {
                val rx=col+.5f-xs[a]; val ry=r+.5f-ys[a]
                val s=(rx*dy2-ry*dx2)/det; val h=(ry*dx1-rx*dy1)/det
                if (s<-.0001f || h<-.0001f || s+h>1.0001f) continue
                val i=r*W+col
                expected[i]=min(expected[i],1f/((1-s-h)/ds[a]+s/ds[b]+h/ds[c]))
                x0=min(x0,col);x1=max(x1,col);y0=min(y0,r);y1=max(y1,r)
            }
        }
        if (x1-x0 < 2 || y1-y0 < 2 || x1-x0>70 || y1-y0>80) return null
        val errors=ArrayList<Float>();var area=0
        for (y in y0..y1) for (x in x0..x1) {
            val i=y*W+x; if (!expected[i].isFinite()) continue
            area++
            val delta=expected[i]-depth[i]
            if (depth[i] in .14f..4.5f && abs(delta)<.09f) errors.add(delta)
        }
        if (area < 10 || errors.size < max(4,area/5)) return null
        errors.sort()
        val bias=errors[errors.size/3].coerceIn(-.025f,.025f)
        val threshold=gapMm.coerceIn(10,90)*.001f + max(0f,z-1f)*.009f
        val mask=BooleanArray(W*H); var hit=0
        for (y in y0..y1) for (x in x0..x1) {
            val i=y*W+x;val d=depth[i]
            if (d !in .14f..3.8f || !expected[i].isFinite()) continue
            val lead=expected[i]-d-bias
            if (lead in threshold.. .48f) { mask[i]=true;hit++ }
        }
        if (hit<2 || hit>area*.72f) return null
        val points=FloatArray(hit*12); val indices=ArrayList<Int>(hit*6);var cells=0
        val offsets=intArrayOf(-1,1,-W,W)
        // A connected patch needs depth contrast against a real neighbour. This prevents
        // diffuse sensor smoothing at the curved chin from punching holes into both cheeks.
        val kept=BooleanArray(W*H); val queue=IntArray(hit)
        for (y in y0..y1) for (x in x0..x1) {
            val seed=y*W+x; if (!mask[seed]) continue
            var at=0;var n=1;var hasEdge=false;mask[seed]=false;queue[0]=seed
            while (at<n) {
                val i=queue[at++]
                for (off in offsets) {
                    val j=i+off;val dz=depth[j]-depth[i]
                    if (expected[j].isFinite() && depth[j] in .14f..4.5f && dz>threshold*.45f) hasEdge=true
                    if (mask[j] && abs(dz)<.055f) { queue[n++]=j;mask[j]=false }
                }
            }
            if (hasEdge && n>=2) for (q in 0 until n) kept[queue[q]]=true
        }
        for (y in y0..y1) for (x in x0..x1) {
            val i=y*W+x; if (!kept[i]) continue
            // A small front bias lets thin surfaces clear the stylized nose. No triangles bridge gaps.
            val d=max(.12f,depth[i]-.012f)
            val index=cells*4
            for (corner in 0..3) {
                val start=(index+corner)*3
                points[start]=(x+(corner and 1)-W*.5f)*d/fx
                points[start+1]=(H*.5f-y-(corner shr 1))*d/fy
                points[start+2]=-d
            }
            indices.add(index);indices.add(index+2);indices.add(index+1)
            indices.add(index+1);indices.add(index+2);indices.add(index+3)
            cells++
        }
        return if (cells<2) null else Surface(points.copyOf(cells*12),indices,cells)
    }
}
