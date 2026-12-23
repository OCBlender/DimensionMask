package com.pico.spatial.ml.sample.facelandmarker

import java.io.File
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Test

/**
 * Replays a recorded wearing session (files/headlab-track.csv, numbers only) through the real
 * stabiliser and predictor at 90 Hz and compares what would have been shown with an acausal
 * reference (the measurements smoothed over +-40 ms). Skipped when no recording is on this
 * machine: the recording is derived from a real person's motion and is never committed.
 * Path: -Dheadlab.track=..., else the 0.3.14 session the 0.3.15 constants were chosen from.
 */
class RecordedSessionTest {
    private class Exposure(val t: Double, val readback: Double, val head: FloatArray, val pose: FloatArray, val rate: Double) {
        val p = doubleArrayOf(pose[3].toDouble(), pose[7].toDouble(), pose[11].toDouble())
        var q = FacePoseTransform.decompose(pose).quaternion.map { it.toDouble() }.toDoubleArray()
        var rp = p; var rq = q; var segment = 0; var speed = 0.0; var turn = 0.0
    }
    private fun matrix(v: List<Double>) = FloatArray(16) { if (it < 12) v[it].toFloat() else if (it == 15) 1f else 0f }
    private fun angle(a: DoubleArray, b: DoubleArray) = 2 * acos(min(1.0, abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])))
    private fun distance(a: DoubleArray, b: DoubleArray) = sqrt((0..2).sumOf { (a[it] - b[it]).pow(2) })

    @Test fun recordedSessionIsFollowedAsTuned() {
        val file = File(System.getProperty("headlab.track") ?: "usertest/t1/headlab-track.csv")
        Assume.assumeTrue("no recorded session at $file", file.isFile)
        val all = file.readLines().filter { it.isNotBlank() && !it.startsWith("#") }.map { line -> line.split(',').map { it.toDouble() } }
            .filter { it.size >= 48 && it.all(Double::isFinite) }
        val list = ArrayList<Exposure>()
        for (v in all) {
            if (list.isNotEmpty() && v[0] - list.last().t <= 1e-4) continue          // one row per exposure: the first to arrive
            if (list.isNotEmpty() && v[0] > list.first().t + 320) break             // the worn part of that session
            list.add(Exposure(v[0], v[1], matrix(v.subList(4, 16)), matrix(v.subList(16, 28)), v[47]))
        }
        Assume.assumeTrue(list.size > 2000)
        for (i in 1 until list.size) {
            val e = list[i]; val b = list[i - 1]
            e.segment = b.segment + if (e.t - b.t > .12) 1 else 0
            if ((0..3).sumOf { e.q[it] * b.q[it] } < 0) e.q = DoubleArray(4) { -e.q[it] }
        }
        // Acausal reference: Gaussian over exposures of the same gap-free run, sigma 40 ms.
        for (i in list.indices) {
            val e = list[i]; val p = DoubleArray(3); val q = DoubleArray(4); var sum = 0.0
            var j = i; while (j > 0 && list[j - 1].segment == e.segment && e.t - list[j - 1].t < .2) j--
            while (j < list.size && list[j].segment == e.segment && list[j].t - e.t < .2) {
                val o = list[j]
                if (distance(o.p, e.p) <= .08) {
                    val w = exp(-.5 * ((o.t - e.t) / .04).pow(2)); sum += w
                    for (k in 0..2) p[k] += w * o.p[k]
                    for (k in 0..3) q[k] += w * o.q[k]
                }
                j++
            }
            val n = sqrt(q.sumOf { it * it })
            e.rp = DoubleArray(3) { p[it] / sum }; e.rq = DoubleArray(4) { q[it] / n }
        }
        for (i in 1 until list.size) {
            val dt = (list[i].t - list[i - 1].t).coerceAtLeast(1e-3)
            list[i].speed = distance(list[i].rp, list[i - 1].rp) / dt
            list[i].turn = Math.toDegrees(angle(list[i].rq, list[i - 1].rq)) / dt
        }
        val names = listOf("both still", "wearer 8-30, person still", "person slow, wearer <30", "person fast, wearer <30", "person moving, wearer >30")
        val mm = DoubleArray(names.size); val deg = DoubleArray(names.size); val depth = DoubleArray(names.size); val count = IntArray(names.size)
        var stabilizer = FacePoseMeshStabilizer(); var predictor = PosePredictor()
        var k = 0; var j = 0; var display = list.first().readback
        while (display < list.last().readback) {
            while (k < list.size && list[k].readback <= display) {
                val e = list[k]
                if (k > 0 && e.segment != list[k - 1].segment) { stabilizer = FacePoseMeshStabilizer(); predictor = PosePredictor() }
                val eye = doubleArrayOf(e.head[3].toDouble(), e.head[7].toDouble(), e.head[11].toDouble())
                val d = distance(e.p, eye)
                val ray = DoubleArray(3) { (e.p[it] - eye[it]) / d }
                val filtered = stabilizer.update(FloatArray(0), e.pose, e.t, 1f, "replay", ray, e.rate).pose
                predictor.offer(filtered, e.t, stabilizer.lastTrust)
                k++
            }
            while (j + 1 < list.size && list[j + 1].t <= display) j++
            val a = list[j]; val b = list.getOrNull(j + 1)
            if (k > 0 && b != null && b.segment == a.segment && display - list[k - 1].t < .2) {
                val u = (display - a.t) / (b.t - a.t)
                if (u in 0.0..1.0) {
                    val eye = DoubleArray(3) { a.head[it * 4 + 3] + u * (b.head[it * 4 + 3] - a.head[it * 4 + 3]) }
                    val shown = predictor.predict(display, 1.0, eye)
                    if (shown != null) {
                        val reference = DoubleArray(3) { a.rp[it] + u * (b.rp[it] - a.rp[it]) }
                        val rq = DoubleArray(4) { a.rq[it] + u * (b.rq[it] - a.rq[it]) }.let { v -> val n = sqrt(v.sumOf { it * it }); DoubleArray(4) { v[it] / n } }
                        val d = distance(reference, eye)
                        val error = DoubleArray(3) { shown[it * 4 + 3] - reference[it] }
                        val along = (0..2).sumOf { error[it] * (reference[it] - eye[it]) / d }
                        val across = sqrt((0..2).sumOf { (error[it] - along * (reference[it] - eye[it]) / d).pow(2) })
                        val turn = Math.toDegrees(angle(FacePoseTransform.decompose(shown).quaternion.map { it.toDouble() }.toDoubleArray(), rq))
                        val wearer = Math.toDegrees(a.rate)
                        val still = a.speed < .02 && a.turn < 8
                        val slow = !still && a.speed < .10 && a.turn < 40
                        val c = when {
                            still && wearer < 8 -> 0
                            still && wearer < 30 -> 1
                            still -> -1
                            wearer >= 30 -> 4
                            slow -> 2
                            else -> 3
                        }
                        if (c >= 0) { mm[c] += (across * 1000).pow(2); deg[c] += turn * turn; depth[c] += (along * 1000).pow(2); count[c]++ }
                    }
                }
            }
            display += 1.0 / 90
        }
        val rmsMm = DoubleArray(names.size) { sqrt(mm[it] / count[it].coerceAtLeast(1)) }
        val rmsDeg = DoubleArray(names.size) { sqrt(deg[it] / count[it].coerceAtLeast(1)) }
        val rmsDepth = DoubleArray(names.size) { sqrt(depth[it] / count[it].coerceAtLeast(1)) }
        for (i in names.indices) println("replay %-28s %5.0f s  %5.1f mm rms  %4.1f deg rms  distance %5.1f mm rms".format(names[i], count[i] / 90.0, rmsMm[i], rmsDeg[i], rmsDepth[i]))
        // 0.3.14 constants on this session (Python port, HeadLab-0315/tools/replay.py):
        // 2.3/1.1, 5.2/2.0, 5.5/3.2, 11.3/5.8, 16.2/10.8. Bounds = the 0.3.15 result plus a margin.
        val limitMm = doubleArrayOf(2.3, 3.2, 4.3, 12.0, 11.5); val limitDeg = doubleArrayOf(1.2, 1.5, 2.4, 5.5, 7.0)
        for (i in names.indices) if (count[i] > 900)
            assertTrue("${names[i]}: ${rmsMm[i]} mm ${rmsDeg[i]} deg", rmsMm[i] < limitMm[i] && rmsDeg[i] < limitDeg[i])
        // 0.3.16, along the viewing ray (distance). 0.3.15 on this session: 8.0, 8.7, 11.4, 29.3, 26.1 mm;
        // with the quicker distance filter 4.0, 4.4, 7.7, 25.8, 23.8. Bounds = the 0.3.16 result plus a margin.
        val limitDepth = doubleArrayOf(5.0, 5.5, 9.0, 28.0, 25.5)
        if (file.path.replace('\\', '/').endsWith("HeadLab-0314/usertest/t1/headlab-track.csv"))
            for (i in names.indices) if (count[i] > 900) assertTrue("${names[i]}: distance ${rmsDepth[i]} mm", rmsDepth[i] < limitDepth[i])
    }
}
