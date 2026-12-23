package com.pico.spatial.ml.sample.facelandmarker

import java.io.File
import org.junit.Assert.*
import org.junit.Test

class HeadMotionTest {
    private val mapping = File("src/main/assets/headlab/mapping.tsv").readText()
    private val labels = File("../face-landmarker/pipeline/SpatialML/face-landmarker/data/face_geometry.json").readText()
        .substringAfter("\"blendshapeNames\"").substringAfter('[').substringBefore(']').split(',').map { it.trim().trim('"') }
    private val motion = HeadMotion(labels, mapping)
    private fun vector(vararg keys: String) = FloatArray(52) { if (labels[it] in keys) 1f else 0f }
    private fun value(k: String) = motion.weights[motion.targets.indexOf(k)]
    private fun settle() { repeat(12) { motion.step(1_000_000_000L + it * 11_111_111L, 1.0 + it / 90.0) } }
    @Test fun mappedNamesAreUnique() { assertEquals(31, motion.targets.distinct().size) }
    @Test fun asymmetricBlink() {
        motion.offer(1, 1.0, 1.0, vector("eyeBlinkLeft")); settle()
        assertTrue(value("M39") > .99f); assertEquals(0f, value("M34"), 0f)
    }
    @Test fun speechAndSmile() {
        motion.offer(1, 1.0, 1.0, vector("jawOpen", "mouthSmileRight")); settle()
        // Full jaw: "あ" eased back, "□" + "口下" take over for the wide-open mouth (0.3.9).
        assertTrue(value("M31") in .55f..0.65f && value("M32") > .95f && value("M30") > .5f)
        assertTrue(value("M18") > .9f && value("M24") == 0f)
    }
    private fun raw(vararg pairs: Pair<String, Float>) = FloatArray(52) { i -> pairs.firstOrNull { it.first == labels[i] }?.second ?: 0f }
    @Test fun ordinarySpeechVisiblyOpensMouth() {
        // MediaPipe jawOpen while talking is ~0.1-0.2; 0.3.8 gave "あ" ~0.13-0.25.
        motion.offer(1, 1.0, 1.0, raw("jawOpen" to .15f)); settle()
        assertTrue(value("M31") > .35f && value("M32") == 0f)
    }
    @Test fun smallWearerReachesFullEyeWideAfterAdapting() {
        // This wearer's widest eyes give eyeWide 0.2 (population hi 0.35).
        var t = 1.0
        for (i in 0 until 900) { motion.offer(1, t, t, raw()); t += .1 }      // 90 s neutral
        motion.offer(1, t, t, raw("eyeWideLeft" to .2f, "eyeWideRight" to .2f))
        repeat(12) { motion.step(2_000_000_000L + it * 11_111_111L, t + it / 90.0) }
        assertTrue(value("M40") > .95f && value("M35") > .95f)
    }
    @Test fun restingEyeWideNoiseStaysClosed() {
        motion.offer(1, 1.0, 1.0, raw("eyeWideLeft" to .025f, "jawOpen" to .015f)); settle()
        assertEquals(0f, value("M40"), 0f); assertEquals(0f, value("M31"), 0f)
    }
    @Test fun lipClosureOverridesJaw() {
        motion.offer(1, 1.0, 1.0, vector("jawOpen", "mouthClose", "mouthFunnel")); settle()
        assertEquals(0f, value("M31"), 0f); assertEquals(0f, value("M14"), 0f)
    }
    @Test fun staleFrameAndDecay() {
        motion.offer(1, 1.0, 1.0, vector("eyeBlinkRight")); motion.offer(1, .8, 1.02, vector()); settle()
        assertTrue(value("M34") > .98f)
        repeat(50) { motion.step(1_200_000_000L + it * 12_000_000L, 1.2 + it * .012) }
        assertEquals(0f, value("M34"), 0f)
    }
    @Test fun identityChangeClearsHistory() {
        motion.offer(1, 1.0, 1.0, vector("eyeBlinkLeft")); settle()
        motion.offer(2, 1.1, 1.1, vector()); assertTrue(motion.weights.all { it == 0f })
    }
    @Test fun badInputIsBounded() {
        motion.offer(1, 1.0, 1.0, FloatArray(52) { listOf(Float.NaN, Float.POSITIVE_INFINITY, -4f, 12f)[it % 4] }); settle()
        assertTrue(motion.weights.all { it.isFinite() && it in 0f..1f })
    }
    @Test fun labelOrderIsNotAnABI() {
        val reverse = HeadMotion(labels.reversed(), mapping)
        reverse.offer(1, 1.0, 1.0, vector("eyeBlinkRight").reversedArray()); reverse.step(1L, 1.0)
        assertTrue(reverse.weights[reverse.targets.indexOf("M34")] > 0f)
    }
    @Test fun latePreviousTrackCannotOverwriteCurrentTrack() {
        motion.offer(2, 1.0, 1.0, vector("eyeBlinkLeft"))
        motion.offer(1, 1.02, 1.02, vector("eyeBlinkRight")); settle()
        assertTrue(value("M39") > .98f && value("M34") == 0f)
    }
    @Test fun disabledAndNeutralStayAtRest() {
        motion.offer(1, 1.0, 1.0, vector("_neutral")); settle()
        assertTrue(motion.weights.all { it == 0f }); motion.reset()
        assertTrue(motion.weights.all { it == 0f })
    }
    @Test fun gazeDifferential() {
        motion.offer(1, 1.0, 1.0, vector("eyeLookOutLeft", "eyeLookInRight")); settle()
        assertTrue(value("GazeL") > .9f && value("GazeR") == 0f)
    }
    // ---- 0.3.13 ----
    private fun wear(seconds: Double, vararg pairs: Pair<String, Float>): Double {
        var t = 1.0
        while (t < 1.0 + seconds) { motion.offer(1, t, t, raw(*pairs)); t += 1.0 / 30 }
        return t
    }
    private fun settleAt(t: Double) { repeat(14) { motion.step(5_000_000_000L + it * 11_111_111L, t + it / 90.0) } }
    @Test fun restingBlinkScoreLeavesEyesOpen() {
        // This person's open eyes read eyeBlink 0.30 (0.3.12: 1.7 x 0.30 = half closed).
        val t = wear(6.0, "eyeBlinkLeft" to .30f, "eyeBlinkRight" to .30f, "eyeSquintLeft" to .4f, "eyeSquintRight" to .4f)
        motion.offer(1, t, t, raw("eyeBlinkLeft" to .30f, "eyeBlinkRight" to .30f, "eyeSquintLeft" to .4f, "eyeSquintRight" to .4f))
        settleAt(t)
        assertEquals(0f, value("M39"), .02f); assertEquals(0f, value("M34"), .02f)
        assertEquals(.30f, motion.restLevel("eyeBlinkLeft"), .03f)
    }
    @Test fun blinkStillClosesAfterRestIsLearned() {
        var t = wear(6.0, "eyeBlinkLeft" to .30f, "eyeBlinkRight" to .30f)
        motion.offer(1, t, t, raw("eyeBlinkLeft" to .68f, "eyeBlinkRight" to .68f)); settleAt(t)
        assertTrue(value("M39") > .95f && value("M34") > .95f)
        // Half way between rest and closed is about half closed.
        t += .5; motion.offer(1, t, t, raw("eyeBlinkLeft" to .47f, "eyeBlinkRight" to .47f)); settleAt(t)
        assertTrue(value("M39") in .35f..0.65f)
    }
    @Test fun lowRestingBlinkIsUnchanged() {
        val t = wear(6.0, "eyeBlinkLeft" to .05f, "eyeBlinkRight" to .05f); settleAt(t)
        assertEquals(0f, value("M39"), 0f)
        motion.offer(1, t, t, raw("eyeBlinkLeft" to .6f)); settleAt(t)
        assertTrue(value("M39") > .95f && value("M34") == 0f)
    }
    @Test fun heldWinkIsNotLearnedAsRest() {
        var t = wear(6.0, "eyeBlinkLeft" to .10f, "eyeBlinkRight" to .10f)
        repeat(90) { t += 1.0 / 30; motion.offer(1, t, t, raw("eyeBlinkLeft" to .75f, "eyeBlinkRight" to .10f)) }   // 3 s wink
        settleAt(t)
        assertTrue(value("M39") > .95f); assertEquals(.10f, motion.restLevel("eyeBlinkLeft"), .02f)
    }
    @Test fun ordinarySideGlanceReachesFullGaze() {
        // Raw eyeLook for a full sideways glance is ~0.5-0.6; 0.3.12 gave 0.52 x 1.1 = 0.57 of a 4 mm morph.
        val t = wear(1.0)
        motion.offer(1, t, t, raw("eyeLookOutLeft" to .55f, "eyeLookInRight" to .55f)); settleAt(t)
        assertTrue(value("GazeL") > .95f && value("GazeR") == 0f)
        motion.offer(1, t + .1, t + .1, raw("eyeLookOutLeft" to .25f, "eyeLookInRight" to .25f)); settleAt(t + .1)
        assertTrue(value("GazeL") in .3f..0.7f)
    }
    @Test fun restingGazeNoiseStaysCentred() {
        val t = wear(1.0)
        motion.offer(1, t, t, raw("eyeLookOutLeft" to .07f, "eyeLookInRight" to .05f, "eyeLookInLeft" to .06f, "eyeLookOutRight" to .05f)); settleAt(t)
        assertEquals(0f, value("GazeL"), .03f); assertEquals(0f, value("GazeR"), .03f)
    }
    @Test fun statisticsLineReportsRawQuantiles() {
        wear(6.0, "eyeBlinkLeft" to .30f, "jawOpen" to .1f)
        val line = motion.pollStats()
        assertNotNull(line); assertTrue(line!!.startsWith("expr_raw n=") && "blinkL=0.30/0.30/0.30~" in line && "jaw=0.10" in line)
        assertNull(motion.pollStats())
    }
}
