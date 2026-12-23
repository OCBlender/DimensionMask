package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.abs
import kotlin.math.roundToInt

/** One-shot robust fit in face-local metres. All samples are discarded on identity changes. */
class NeutralFit {
    private val samples = ArrayList<FloatArray>()
    private var generation = -1L
    private var sequence = -1
    val count get() = samples.size
    fun clear() { samples.clear(); generation = -1L; sequence = -1 }
    fun add(id: Long, seq: Int, xyz: FloatArray): List<Int>? {
        if (id < generation) return null
        if (id != generation) { clear(); generation = id }
        if (seq <= sequence || xyz.size != 478 * 3) return null
        sequence = seq
        fun p(i: Int, axis: Int) = xyz[3*i+axis]
        val width = abs(p(356,0) - p(127,0))
        val x = (p(127,0) + p(356,0)) * .5f
        val y = (p(33,1) + p(263,1) + p(133,1) + p(362,1)) * .25f
        val z = p(1,2)
        if (width !in .125f.. .190f || x !in -.02f.. .02f || y !in .005f.. .05f || z !in .04f.. .11f) return null
        if (abs(p(33,2)-p(263,2)) !in 0f.. .018f) return null
        samples.add(floatArrayOf(width,x,y,z))
        if (count < 15) return null
        fun median(i: Int) = samples.map { it[i] }.sorted()[7]
        val scale = (median(0)/.15486f).coerceIn(.95f, 1.13f)
        val dx = median(1).coerceIn(-.012f, .012f)
        // Keep a small chin margin: a stylized jaw is shorter than a realistic one.
        val dy = (median(2) - .0228f * scale - .005f).coerceIn(-.012f, .006f)
        val dz = (median(3) + .005f - .0796f * scale).coerceIn(-.016f, .016f)
        val answer = listOf((scale*100).roundToInt(), (dx*1000).roundToInt(), (dy*1000).roundToInt(), (dz*1000).roundToInt())
        clear(); return answer
    }
}
