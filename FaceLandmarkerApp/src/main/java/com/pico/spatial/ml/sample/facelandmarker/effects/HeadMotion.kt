package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.exp
import kotlin.math.pow

/**
 * No Android dependencies: the same implementation is exercised by the JVM tests.
 *
 * Table lines: `target  rate  terms  label`; a term is `source:gain[:offset]` (adds
 * clamp(v - offset) * gain) or `!source:gain[:offset]` (multiplies by 1 - that).
 * Lines `@source  lo  hi  gamma` normalise a raw MediaPipe score before the terms:
 * v = clamp((raw - lo) / (peak - lo))^gamma, where peak follows this wearer's own maximum
 * (never above hi, never below the middle of lo..hi) so a person whose eyeWide / jawOpen never
 * reaches the population maximum still drives the full character morph (0.3.9).
 * Lines `~source  restMin  restMax  full` (0.3.13) remove this person's own resting level:
 * v = clamp((raw - rest) / (full - rest)), where rest follows the score while the eye is open
 * (see [Rest]). MediaPipe eyeBlink rests anywhere between 0.05 and 0.4 depending on eye shape,
 * glasses and distance, so a fixed gain left some people's character with half-closed eyes.
 */
class HeadMotion(names: List<String>, table: String) {
    private val labels = names.withIndex().associate { it.value to it.index }
    private data class Term(val source: Int, val gain: Float, val gate: Boolean, val offset: Float)
    private data class Rule(val key: String, val rate: Float, val terms: List<Term>)
    private class Range(val lo: Float, val hi: Float, val gamma: Float) {
        val floor = lo + (hi - lo) * .5f
        var peak = (floor + hi) / 2
    }
    /** Adaptive resting level of a score that is not zero at rest (eyeBlink). */
    private class Rest(val min: Float, val max: Float, val full: Float) {
        val start = min + (max - min) * .4f
        var level = start
        private var learned = 0f
        fun update(v: Float, dt: Float) {
            // Only open-eye samples teach the level: a blink or a held wink is far above it.
            if (v > max + REST_MARGIN && v > level + REST_BAND) return
            val target = v.coerceIn(min, max)
            // The first seconds of a wearer settle quickly; afterwards a held half-closed eye
            // (a smile) must not be "corrected" open within the expression's own duration.
            val seconds = if (learned < REST_LEARN_SECONDS) REST_FIRST_SECONDS else if (target < level) REST_FALL_SECONDS else REST_RISE_SECONDS
            learned += dt
            level += (target - level) * (1f - exp(-dt / seconds))
        }
        fun apply(v: Float) = ((v - level) / (full - level).coerceAtLeast(REST_MIN_SPAN)).coerceIn(0f, 1f)
    }
    private val lines = table.lineSequence().filter { it.isNotBlank() && !it.startsWith("#") }.toList()
    private val ranges = arrayOfNulls<Range>(names.size).also { r ->
        lines.filter { it.startsWith("@") }.forEach { line ->
            val f = line.removePrefix("@").split('\t')
            val lo = f[1].toFloat(); val hi = f[2].toFloat(); val gamma = f[3].toFloat()
            require(lo in 0f..1f && hi in 0f..1f && hi - lo >= .05f && gamma in .2f..3f) { line }
            r[labels.getValue(f[0])] = Range(lo, hi, gamma)
        }
    }
    private val rests = arrayOfNulls<Rest>(names.size).also { r ->
        lines.filter { it.startsWith("~") }.forEach { line ->
            val f = line.removePrefix("~").split('\t')
            val min = f[1].toFloat(); val max = f[2].toFloat(); val full = f[3].toFloat()
            require(min in 0f..1f && max in min..1f && full in 0f..1f && full - max >= .1f) { line }
            val index = labels.getValue(f[0])
            require(ranges[index] == null) { line }
            r[index] = Rest(min, max, full)
        }
    }
    private val rules = lines.filter { !it.startsWith("@") && !it.startsWith("~") }.map { line ->
        val fields = line.split('\t')
        val terms = fields[2].split(" ").map { token ->
            val parts = token.split(':')
            val name = parts[0]
            Term(
                labels.getValue(name.removePrefix("!")),
                parts[1].toFloat().also { require(it.isFinite()) },
                name.startsWith("!"),
                (parts.getOrNull(2)?.toFloat() ?: 0f).also { require(it in 0f..1f) },
            )
        }
        Rule(fields[0], fields[1].toFloat().also { require(it in 1f..150f) }, terms)
    }
    /** Last normalised input (for diagnostics). */
    val normalized = FloatArray(names.size)
    private var lastCapture = Double.NaN
    val targets = rules.map { it.key }
    val weights = FloatArray(rules.size)
    private val goal = FloatArray(rules.size)
    private var id = -1L
    private var stamp = Double.NEGATIVE_INFINITY
    private var readback = Double.NEGATIVE_INFINITY
    private var last = 0L
    init {
        require(names.size == 52 && labels.size == names.size)
        require(targets.isNotEmpty() && targets.distinct().size == targets.size)
    }
    fun reset() {
        goal.fill(0f); weights.fill(0f); id = -1L; last = 0L
        stamp = Double.NEGATIVE_INFINITY; readback = stamp
        normalized.fill(0f); lastCapture = Double.NaN
    }

    /** Resting level currently removed from [source] (NaN when the table has no `~` line for it). */
    fun restLevel(source: String) = labels[source]?.let { rests[it]?.level } ?: Float.NaN

    /** Per-wearer calibration survives a track reset only within one session object. */
    private fun normalize(values: FloatArray, capture: Double) {
        val dt = if (lastCapture.isFinite()) (capture - lastCapture).coerceIn(0.0, .5).toFloat() else 0f
        lastCapture = capture
        for (i in values.indices) {
            val raw = values[i]
            val v = if (raw.isFinite()) raw.coerceIn(0f, 1f) else 0f
            val rest = rests[i]
            if (rest != null) { rest.update(v, dt); normalized[i] = rest.apply(v); continue }
            val r = ranges[i]
            if (r == null) { normalized[i] = v; continue }
            val floor = r.floor
            // Peak: jumps up to this wearer's maximum, relaxes down towards the floor over ~60 s,
            // so somebody whose widest eyes / mouth stay below the population range still
            // reaches the full morph.
            r.peak = maxOf(minOf(v, r.hi), r.peak - (r.peak - floor) * (dt / 60f).coerceAtMost(1f)).coerceIn(floor, r.hi)
            val x = ((v - r.lo) / (r.peak - r.lo)).coerceIn(0f, 1f)
            normalized[i] = if (x <= 0f) 0f else x.pow(r.gamma)
        }
        collect(values, capture)
    }
    fun offer(generation: Long, capture: Double, measured: Double, values: FloatArray) {
        if (generation < id) return
        if (generation != id) { reset(); id = generation }
        if (!capture.isFinite() || !measured.isFinite() || capture <= stamp || measured < readback || values.size != labels.size) return
        stamp = capture; readback = measured
        normalize(values, capture)
        rules.forEachIndexed { index, rule ->
            var sum = 0f; var gate = 1f
            rule.terms.forEach { term ->
                val x = (normalized[term.source] - term.offset).coerceAtLeast(0f) * term.gain
                if (term.gate) gate *= (1f - x).coerceIn(0f, 1f) else sum += x
            }
            goal[index] = sum.coerceIn(0f, 1f) * gate
        }
    }
    fun step(nanos: Long, now: Double) {
        val dt = if (last == 0L) 1.0 / 90 else ((nanos - last) * 1e-9).coerceIn(0.0, .055)
        last = nanos
        val stale = !now.isFinite() || now - readback !in 0.0..0.16
        if (stale) goal.fill(0f)
        rules.forEachIndexed { i, r ->
            val rate = if (stale) 15f else r.rate
            val value = weights[i] + (goal[i] - weights[i]) * (1 - exp(-rate * dt)).toFloat()
            weights[i] = if (value < .0005f) 0f else value
        }
    }

    // ---- Raw-score statistics (0.3.13): numbers only, for tuning the table from a wearing test ----
    private val watched = WATCHED.mapNotNull { labels[it] }
    private val samples = Array(watched.size) { FloatArray(STATS_SAMPLES) }
    private var sampleCount = 0
    private var windowStart = Double.NaN
    private var report: String? = null

    private fun collect(values: FloatArray, capture: Double) {
        if (!windowStart.isFinite() || capture < windowStart) { windowStart = capture; sampleCount = 0 }
        if (sampleCount < STATS_SAMPLES) {
            watched.forEachIndexed { k, i -> samples[k][sampleCount] = values[i].takeIf(Float::isFinite)?.coerceIn(0f, 1f) ?: 0f }
            sampleCount++
        }
        if (capture - windowStart < STATS_SECONDS || sampleCount < 8) return
        report = buildString {
            append("expr_raw n=").append(sampleCount)
            watched.forEachIndexed { k, i ->
                val sorted = samples[k].copyOf(sampleCount).also { it.sort() }
                fun q(p: Float) = sorted[((sampleCount - 1) * p).toInt()]
                append(' ').append(WATCHED_SHORT[WATCHED.indexOf(labels.entries.first { it.value == i }.key)])
                append('=').append(fmt(q(.05f))).append('/').append(fmt(q(.5f))).append('/').append(fmt(q(.95f)))
                rests[i]?.let { append("~").append(fmt(it.level)) }
                ranges[i]?.let { append("^").append(fmt(it.peak)) }
            }
        }
        windowStart = capture; sampleCount = 0
    }

    /** One line every [STATS_SECONDS] of tracking: p5/p50/p95 of the raw scores, `~rest`, `^peak`. */
    fun pollStats(): String? = report.also { report = null }

    companion object {
        const val REST_FALL_SECONDS = 1.2f
        const val REST_RISE_SECONDS = 4f
        const val REST_FIRST_SECONDS = .5f
        const val REST_LEARN_SECONDS = 2f
        const val REST_MARGIN = .08f
        const val REST_BAND = .18f
        const val REST_MIN_SPAN = .22f
        const val STATS_SECONDS = 5.0
        private const val STATS_SAMPLES = 256
        private val WATCHED = listOf(
            "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeWideLeft",
            "eyeLookOutLeft", "eyeLookInLeft", "eyeLookOutRight", "eyeLookInRight",
            "eyeLookUpLeft", "eyeLookDownLeft", "jawOpen", "mouthSmileLeft",
        )
        private val WATCHED_SHORT = listOf("blinkL", "blinkR", "squintL", "wideL", "outL", "inL", "outR", "inR", "upL", "downL", "jaw", "smileL")
        private fun fmt(v: Float) = String.format(java.util.Locale.US, "%.2f", v)
    }
}
