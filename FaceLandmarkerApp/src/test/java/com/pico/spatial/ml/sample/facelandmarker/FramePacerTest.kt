package com.pico.spatial.ml.sample.facelandmarker

import org.junit.Assert.*
import org.junit.Test

/** Camera-paced requests (0.3.16), against a model of the camera measured on the headset. */
class FramePacerTest {
    private val period = 1.0 / 30

    private class Outcome(val age: List<Double>, val wasted: Int, val passes: Int)

    /**
     * A camera whose image k (exposed at k*period, with [exposureJitter]) can be fetched [availability] s later,
     * and a loop that takes [pass] s per request. Returns how old each new image was when tracking started on it.
     */
    private fun run(
        pacer: FramePacer?,
        seconds: Double,
        pass: (Int) -> Double,
        availability: (Int) -> Double = { .0185 + .0025 * kotlin.math.sin(it * 1.7) },
        exposureJitter: (Int) -> Double = { 0.0 },
        wake: (Int) -> Double = { .0004 },
    ): Outcome {
        var now = .2
        var last = Double.NaN
        val ages = ArrayList<Double>()
        var wasted = 0
        var n = 0
        while (now < seconds) {
            val wait = pacer?.waitBefore(now) ?: 0.0
            assertTrue("never waits longer than one camera period", wait in 0.0..period)
            if (wait > 0) now += wait + wake(n)
            val submitted = now
            // newest image whose availability time has passed
            var k = Math.floor(submitted / period).toInt() + 1
            while (k * period + exposureJitter(k) + availability(k) > submitted) k--
            val capture = k * period + exposureJitter(k)
            val fresh = last.isNaN() || capture > last
            if (fresh) { ages.add(submitted - capture); last = capture } else wasted++
            pacer?.report(submitted, capture, fresh)
            now += pass(n)
            n++
        }
        return Outcome(ages, wasted, n)
    }

    private fun List<Double>.mean() = sum() / size
    private fun List<Double>.settled() = drop(size / 3)

    @Test
    fun onTheDeskEveryImageIsFetchedSoonerAndNoPassIsWasted() {
        // 20 ms per pass, as measured on the unworn headset: 0.3.15 wasted every third pass.
        val before = run(null, 30.0, { .020 + .002 * kotlin.math.sin(it * .9) })
        val after = run(FramePacer(), 30.0, { .020 + .002 * kotlin.math.sin(it * .9) })
        assertTrue("0.3.15 model reproduces the measured 27 ms: ${before.age.mean()}", before.age.mean() in .024..0.032)
        assertTrue("0.3.15 wastes passes: ${before.wasted}", before.wasted > before.passes / 5)
        assertTrue("paced ${after.age.settled().mean()} vs ${before.age.mean()}", after.age.settled().mean() < before.age.mean() - .004)
        assertTrue("paced age is steady: max ${after.age.settled().max()}", after.age.settled().sorted().let { it[it.size * 95 / 100] } < .026)
        assertTrue("almost no wasted pass: ${after.wasted} of ${after.passes}", after.wasted < after.passes / 40)
    }

    @Test
    fun whenWornWithSlowerPassesTheGainIsLarger() {
        // 28 ms per pass (rendering competes for the CPU): 0.3.15 images are 18-47 ms old.
        val slow = { i: Int -> .028 + .003 * kotlin.math.sin(i * .7) }
        val before = run(null, 30.0, slow)
        val after = run(FramePacer(), 30.0, slow)
        assertTrue("${after.age.settled().mean()} vs ${before.age.mean()} images ${after.age.size} vs ${before.age.size}", after.age.settled().mean() < before.age.mean() - .008)
        assertTrue("images ${after.age.size} vs ${before.age.size}", after.age.size >= before.age.size - 3)
    }

    @Test
    fun passesLongerThanTheCameraPeriodBehaveAsBefore() {
        val long = { i: Int -> .040 + .004 * kotlin.math.sin(i * .7) }
        val before = run(null, 20.0, long)
        val pacer = FramePacer()
        val after = run(pacer, 20.0, long)
        assertEquals(before.age.size.toDouble(), after.age.size.toDouble(), before.age.size * .03)
        assertTrue("${after.age.mean()} vs ${before.age.mean()}", after.age.mean() < before.age.mean() + .002)
    }

    @Test
    fun findsTheAvailabilityDelayFromEitherSide() {
        for (delay in listOf(.014, .0185, .023)) {
            val pacer = FramePacer()
            val result = run(pacer, 60.0, { .020 }, availability = { delay + .001 * kotlin.math.sin(it * 2.3) })
            assertEquals("delay $delay", delay + .0015, pacer.offset, .0025)
            assertTrue("delay $delay too early ${pacer.tooEarly} of ${pacer.onTime}", pacer.tooEarly < pacer.onTime / 30)
            assertTrue(result.age.settled().mean() < delay + .005)
        }
    }

    @Test
    fun anIrregularCameraSwitchesPacingOffInsteadOfMakingThingsWorse() {
        // Exposures jump by one 90 Hz step back and forth, as seen in one hand-held recording.
        val jitter = { k: Int -> if ((k * 7919) % 5 < 2) 1.0 / 90 else 0.0 }
        val pass = { i: Int -> .020 + .002 * kotlin.math.sin(i * .9) }
        val before = run(null, 120.0, pass, exposureJitter = jitter)
        val pacer = FramePacer()
        val after = run(pacer, 120.0, pass, exposureJitter = jitter)
        val note = "pauses ${pacer.pauses} early ${pacer.tooEarly} on time ${pacer.onTime} unpaced ${pacer.unpaced} age ${after.age.mean()} vs ${before.age.mean()}"
        assertTrue(note, pacer.pauses >= 2)
        assertTrue(note, pacer.unpaced > pacer.onTime)
        assertTrue(note, after.age.mean() < before.age.mean() + .0008)
        assertTrue("no image lost: ${after.age.size} vs ${before.age.size}", after.age.size > before.age.size * .97)
    }

    @Test
    fun lateWakeUpsAreAbsorbed() {
        val pacer = FramePacer()
        val result = run(pacer, 40.0, { .020 }, wake = { .0005 + .0015 * ((it * 31) % 7) / 7.0 })
        assertTrue("too early ${pacer.tooEarly} of ${pacer.onTime}", pacer.tooEarly < pacer.onTime / 30)
        assertTrue(result.age.settled().mean() < .025)
    }

    @Test
    fun switchedOffItNeverWaits() {
        val pacer = FramePacer().apply { enabled = false }
        pacer.report(1.0, .98, true)
        assertEquals(0.0, pacer.waitBefore(1.02), 0.0)
        pacer.enabled = true
        assertTrue(pacer.waitBefore(1.02) > 0)
        pacer.reset()
        assertEquals(0.0, pacer.waitBefore(1.02), 0.0)
    }
}
