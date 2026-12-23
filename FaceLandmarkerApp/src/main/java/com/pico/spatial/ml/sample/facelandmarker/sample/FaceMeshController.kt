// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker.sample

import android.Manifest
import android.content.Context
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import com.pico.spatial.ml.sample.facelandmarker.NeutralFit
import com.pico.spatial.ml.sample.facelandmarker.BodyCrop
import com.pico.spatial.ml.sample.facelandmarker.CharacterReport
import com.pico.spatial.ml.sample.facelandmarker.CharacterStore
import com.pico.spatial.ml.sample.facelandmarker.FaceCalibrationProfile
import com.pico.spatial.ml.sample.facelandmarker.FaceEffect
import com.pico.spatial.ml.sample.facelandmarker.FaceGeometry
import com.pico.spatial.ml.sample.facelandmarker.FaceHelmetScene
import com.pico.spatial.ml.sample.facelandmarker.FaceLandmarkerRunner
import com.pico.spatial.ml.sample.facelandmarker.FaceTrackingState
import com.pico.spatial.ml.sample.facelandmarker.TrackedFace
import com.pico.spatial.ml.sample.perception.StagePoseHistory
import com.pico.spatial.ml.sample.facelandmarker.ForegroundDepth
import com.pico.spatial.ml.sample.facelandmarker.FrontMask
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File

const val FACE_MESH_WINDOW_ID = "face_controls"
const val FACE_MESH_WINDOW_TAG = "options"

/** Stage and controls have separate compositions. The Stage exclusively owns this controller. */
object FaceMeshSession {
    private val active = MutableStateFlow<FaceMeshController?>(null)
    val controller = active.asStateFlow()

    fun attach(controller: FaceMeshController) {
        active.value = controller
    }

    fun detach(controller: FaceMeshController) {
        active.compareAndSet(controller, null)
    }
}

/** Owns the sample lifecycle: permission -> tracking -> measured frames -> retained mesh. */
class FaceMeshController(context: Context, parentScope: CoroutineScope) : AutoCloseable {
    private val scope =
        CoroutineScope(
            parentScope.coroutineContext + SupervisorJob(parentScope.coroutineContext[Job])
        )
    val poses = StagePoseHistory()
    private val calibration = NeutralFit()
    var calibrationLabel by mutableStateOf("")
        private set
    private var until = 0L
    fun calibrate() {
        if (closed || !initialized || !live || paused || !visible) return
        calibration.clear(); until = System.nanoTime() + 6_000_000_000L
        calibrationLabel = "请正脸保持自然表情 0/15"
    }
    private fun cancelFit(reason: String) {
        calibration.clear(); until = 0L; calibrationLabel = reason
    }
    private fun sampleFit(face: TrackedFace) {
        if (until == 0L) return
        val frame = face.surfaceFrame ?: return
        if (System.nanoTime() > until) { cancelFit("校准超时，保留旧值"); return }
        val result = calibration.add(face.generation, frame.sequence, face.localVertices)
        if (result != null) {
            fit = result; saveFit(); cancelFit("已应用中位数校准，可继续微调")
        } else calibrationLabel = "请正脸保持自然表情 ${calibration.count}/15"
    }
    private val prefs = context.getSharedPreferences("headlab.fit", Context.MODE_PRIVATE)
    private val axes = listOf("scale", "x", "y", "z")
    private val defaults = listOf(100, 0, -3, 0)
    // 0.4.0: every character pack keeps its own fit; the built-in character keeps the original keys.
    private fun fitKey(axis: String, character: String) = if (character == CharacterStore.BUILTIN) axis else "fit.$character.$axis"
    private fun loadFit(character: String) = axes.mapIndexed { i, k -> prefs.getInt(fitKey(k, character), defaults[i]) }
    var fit by mutableStateOf(loadFit(CharacterStore.BUILTIN))
        private set
    var headStatus by mutableStateOf("")
        private set
    // Default is the base material; the enhanced variant is opt-in.
    var toon by mutableStateOf(false)
        private set
    var lookLabel by mutableStateOf("")
        private set
    var outline by mutableStateOf(true)
        private set
    fun toggleOutline() {
        if (closed || !initialized) return
        outline = renderer.toggleOutline()
    }
    // ---- Real-time toon light (enhanced material only) ----
    var lightLabel by mutableStateOf(FaceHelmetScene.LightMode.BAKED.label)
        private set
    var lightStatus by mutableStateOf("")
        private set
    var lightBusy by mutableStateOf(false)
        private set
    fun cycleLight() {
        if (closed || !initialized || lightBusy) return
        stopLookTest("light")
        val next = renderer.nextLight()
        scope.launch(Dispatchers.Main) {
            setLightInternal(next)
            Log.i("HeadLab", "light_cycle want=$next now=${renderer.lightMode} status=$lightStatus")
        }
    }
    private suspend fun setLightInternal(mode: FaceHelmetScene.LightMode) {
        lightBusy = true
        lightStatus = if (mode != FaceHelmetScene.LightMode.BAKED) "实时材质准备中…" else lightStatus
        try {
            renderer.setLight(mode) { poses.atCapture(System.nanoTime() * 1e-9) }
        } finally {
            lightBusy = false
            lightLabel = renderer.lightMode.label
            lightStatus = renderer.lightStatus
        }
    }

    // Debug-only (marker files/headlab-test-light): enhanced on, WORLD 3 s, VIEW 3 s, back to baked/base.
    private val lightTestMarker = File(context.filesDir, "headlab-test-light")
    // 0.3.17 panel: page 0 使用 · 1 角色 · 2 外观 · 3 遮挡 · 4 高级, and whether the diagnostics block is open. Held here
    // (not in the panel) so a debug marker can open a page for an unattended screenshot.
    var panelTab by mutableStateOf(0)
    var panelDiagnostics by mutableStateOf(false)
    // Debug-only (marker files/headlab-test-ui, content "tab=<0..4> dev=<0|1> [del=<character id>]").
    private val uiTestMarker = File(context.filesDir, "headlab-test-ui")
    private fun armUiTest() {
        if (!debuggable || !uiTestMarker.isFile) return
        val text = runCatching { uiTestMarker.readText() }.getOrDefault("")
        if (!uiTestMarker.delete()) return
        Regex("tab=(\\d)").find(text)?.let { panelTab = it.groupValues[1].toInt().coerceIn(0, 4) }
        panelDiagnostics = "dev=1" in text
        Regex("del=([a-z0-9_-]+)").find(text)?.let { m -> scope.launch(Dispatchers.Main) { delay(5000); deleteCharacter(m.groupValues[1]) } }
        Log.i("HeadLab", "ui_test tab=$panelTab diagnostics=$panelDiagnostics")
    }
    // Debug-only (marker files/headlab-test-live): start live tracking for 12 s, then stop (camera geometry logs).
    private val liveTestMarker = File(context.filesDir, "headlab-test-live")
    // Optional content: space-separated key=value (seconds, effect, profile, neck, body).
    private fun armLiveTest() {
        if (!debuggable || !liveTestMarker.isFile) return
        val options = runCatching { liveTestMarker.readText() }.getOrDefault("").split(Regex("\\s+"))
            .mapNotNull { it.split('=').takeIf { kv -> kv.size == 2 }?.let { kv -> kv[0] to kv[1] } }.toMap()
        if (!liveTestMarker.delete()) return
        Log.i("HeadLab", "live_test_armed permission=$permission options=$options")
        scope.launch(Dispatchers.Main) {
            delay(1500)
            options["profile"]?.let { name -> FaceCalibrationProfile.entries.firstOrNull { it.name == name } }?.let { projection = it }
            selectEffect(options["effect"]?.let { name -> FaceEffect.entries.firstOrNull { it.name == name } } ?: FaceEffect.HEADLAB)
            runner.pacingEnabled = options["pace"] != "0"
            runner.quietPoll = options["poll"] != "0"
            runner.timingProbe = options["timing"] == "1"
            runner.directCrop = options["crop"] != "0"
            runner.stereoProbe = options["stereo"] == "1"
            if (options["stereo"] == "0" && runner.stereoEnabled) toggleStereo()
            startLive()
            delay(2500)
            if (options["neck"] == "1" && !neckOn) neckSwitch(true)
            if (options["body"] == "1" && !bodyOn) bodySwitch(true)
            delay((options["seconds"]?.toLongOrNull() ?: 12L) * 1000L)
            Log.i("HeadLab", "live_test_done status=${runner.status.value} align=${runner.alignment.value}")
            stopLive()
        }
    }
    // Debug-only (marker files/headlab-test-occluder, content "<seconds> <neck|body|both|none> [side]"):
    // neck chain and a synthetic shoulder mask on the preview head, for a screenshot without a person.
    private val occluderTestMarker = File(context.filesDir, "headlab-test-occluder")
    private fun armOccluderTest() {
        if (!debuggable || !occluderTestMarker.isFile) return
        val words = runCatching { occluderTestMarker.readText().trim().split(' ') }.getOrDefault(emptyList())
        if (!occluderTestMarker.delete()) return
        val hold = words.getOrNull(0)?.toLongOrNull() ?: 30L
        val what = words.getOrNull(1) ?: "both"
        Log.i("HeadLab", "occluder_test_armed $words")
        scope.launch(Dispatchers.Main) {
            delay(4000)
            if (words.getOrNull(2) == "side") viewPreset(3)
            var waited = 0
            while (renderer.previewPose() == null && waited++ < 60) delay(250)
            delay(1500)
            val (pose, hmd) = renderer.previewPose() ?: run { Log.w("HeadLab", "occluder_test_abort no_preview"); return@launch }
            if (words.getOrNull(2) != "raw") renderer.debugEffect()
            if (what != "none" && !renderer.setOcclusion(true)) { Log.w("HeadLab", "occluder_test_abort no_pass"); return@launch }
            val toCamera = com.pico.spatial.ml.sample.perception.StageRegistration.inverseRigid(hmd)
            val at = floatArrayOf(pose[3], pose[7], pose[11])
            val cam = DoubleArray(3) { r -> (toCamera[r * 4] * at[0] + toCamera[r * 4 + 1] * at[1] + toCamera[r * 4 + 2] * at[2] + toCamera[r * 4 + 3]).toDouble() }
            val depth = -cam[2]
            val f = 1777.0; val cx = 1612.0; val cy = 1228.0
            val u = cx + f * cam[0] / depth; val v = cy - f * cam[1] / depth
            val crop = checkNotNull(BodyCrop.crop(floatArrayOf(u.toFloat(), v.toFloat(), (.2 * f / depth).toFloat(), 0f)))
            val cell = crop.size / BodyCrop.GRID
            val mask = FloatArray(BodyCrop.GRID * BodyCrop.GRID) {
                val x = ((crop.x0 + (it % BodyCrop.GRID + .5) * cell) - u) / f * depth
                val y = (v - (crop.y0 + (it / BodyCrop.GRID + .5) * cell)) / f * depth
                val shoulder = -.17 - .35 * (kotlin.math.abs(x) - .07).coerceAtLeast(0.0)
                if ((kotlin.math.abs(x) < .06 && y < -.05) || (y < shoulder && kotlin.math.abs(x) < .21)) .95f else .05f
            }
            Log.i("HeadLab", "occluder_test_start what=$what depth=$depth uv=${u.toInt()},${v.toInt()} crop=${crop.x0.toInt()},${crop.y0.toInt()},${crop.size.toInt()}")
            // 0.3.13: the loss fade must leave the occluded opaque head exactly as it was.
            words.firstOrNull { it.startsWith("op=") }?.removePrefix("op=")?.toFloatOrNull()?.let { Log.i("HeadLab", "occluder_test_fade ${renderer.debugLook(emptyMap(), it)}") }
            if ("opcycle" in words) {
                for (v in listOf(.5f, .2f, 0f, .6f, 1f)) { renderer.debugLook(emptyMap(), v); delay(250) }
                Log.i("HeadLab", "occluder_test_fade cycled ${renderer.debugLook(emptyMap(), null)}")
            }
            val end = System.nanoTime() + hold * 1_000_000_000L
            var tick = 0; var cells = 0
            while (System.nanoTime() < end && !live && !closed) {
                val t = System.nanoTime() * 1e-9
                val offset = renderer.debugSync()
                if (tick == 0) Log.i("HeadLab", "occluder_test_stage_to_owner $offset")
                if (what == "neck" || what == "both") renderer.debugNeck(t)
                if ((what == "body" || what == "both") && tick % 6 == 0) {
                    // Sway the silhouette so the mesh size changes like a live mask does.
                    val sway = (2.0 * kotlin.math.sin(tick * .05)).toInt()
                    val moved = FloatArray(mask.size) { mask[(it + sway).coerceIn(0, mask.size - 1)] }
                    val frame = FaceLandmarkerRunner.BodyMaskFrame(
                        tick, t, moved, crop, floatArrayOf(f.toFloat(), f.toFloat(), cx.toFloat(), cy.toFloat()), hmd,
                        depth - .03, v + .094 * f / depth, 0L, at,
                    )
                    cells = renderer.bodyOccluder.update(frame, bodyDepthCm / 100.0)
                }
                if (tick == 30) Log.i("HeadLab", "occluder_test_ready cells=$cells neck=${renderer.neck.shown}")
                tick++
                delay(16)
            }
            renderer.neck.clear(); renderer.bodyOccluder.clear()
            if (!live) renderer.setOcclusion(false)
            Log.i("HeadLab", "occluder_test_done")
        }
    }
    // Debug-only (marker files/headlab-test-morph, content "<seconds> [side] [Name=weight ...] [opacity=x]
    // [shake=degrees] [slide=cm] [shift=cm]"): fixed morph weights / opacity on the preview head, or a
    // scripted head shake, for a screenshot of gaze, hair sway and fade without a person.
    private val morphTestMarker = File(context.filesDir, "headlab-test-morph")
    private fun armMorphTest() {
        if (!debuggable || !morphTestMarker.isFile) return
        val words = runCatching { morphTestMarker.readText().trim().split(Regex("\\s+")) }.getOrDefault(emptyList())
        if (!morphTestMarker.delete()) return
        val hold = words.getOrNull(0)?.toLongOrNull() ?: 20L
        val values = words.mapNotNull { it.split('=').takeIf { kv -> kv.size == 2 }?.let { kv -> kv[1].toFloatOrNull()?.let { v -> kv[0] to v } } }.toMap()
        Log.i("HeadLab", "morph_test_armed $words")
        scope.launch(Dispatchers.Main) {
            delay(4000)
            if ("side" in words) viewPreset(3)
            if ("toon" in words && !toon) switchLookInternal("morph_test")
            var waited = 0
            while (renderer.previewPose() == null && waited++ < 60) delay(250)
            delay(1500)
            if (renderer.previewPose() == null) { Log.w("HeadLab", "morph_test_abort no_preview"); return@launch }
            val shake = values["shake"] ?: 0f; val slide = values["slide"] ?: 0f
            // The options panel sits in front of a freshly placed head: step aside for the screenshot.
            values["shift"]?.let { renderer.debugMove(0f, it * .01f) }
            val info = renderer.debugLook(values - "opacity" - "shake" - "slide" - "shift", values["opacity"])
            Log.i("HeadLab", "morph_test_ready $info")
            val start = System.nanoTime(); var last = 0.0; var lastX = 0.0; var tick = 0
            while (System.nanoTime() - start < hold * 1_000_000_000L && !live && !closed) {
                val t = (System.nanoTime() - start) * 1e-9
                if (shake != 0f || slide != 0f) {
                    val phase = kotlin.math.sin(2 * Math.PI * .8 * t)
                    val angle = shake * phase; val x = slide * .01 * phase
                    renderer.debugMove((angle - last).toFloat(), (x - lastX).toFloat())
                    last = angle; lastX = x
                    if (tick % 20 == 0) Log.i("HeadLab", "morph_test_hair t=${"%.2f".format(t)} yaw=${"%.1f".format(angle)} hair=${renderer.hairInfo()}")
                }
                tick++
                delay(11)
            }
            renderer.debugLook(emptyMap(), 1f)
            Log.i("HeadLab", "morph_test_done")
        }
    }
    // Debug-only (marker files/headlab-test-replay, content "<seconds> [side] [toon] [neck] [walk=cm] [shake=deg]
    // [gap=s] [rest=blink] [blink=held] [gaze=score] [look=0|1|2] [gain=x] [shift=cm] [spin=deg/s wearer head rate]"): synthetic 30 Hz measurements, 85 ms old at display,
    // through the real stabiliser and the live render path (prediction, fade, hair, neck chain, expression
    // mapping) without camera or person. The path is known, so the on-screen error is measured on the device.
    private val replayTestMarker = File(context.filesDir, "headlab-test-replay")
    private fun armReplayTest() {
        if (!debuggable || !replayTestMarker.isFile) return
        val words = runCatching { replayTestMarker.readText().trim().split(Regex("\\s+")) }.getOrDefault(emptyList())
        if (!replayTestMarker.delete()) return
        val hold = (words.getOrNull(0)?.toLongOrNull() ?: 20L).toDouble()
        val values = words.mapNotNull { it.split('=').takeIf { kv -> kv.size == 2 }?.let { kv -> kv[1].toFloatOrNull()?.let { v -> kv[0] to v } } }.toMap()
        Log.i("HeadLab", "replay_test_armed $words")
        scope.launch(Dispatchers.Main) {
            delay(4000)
            if ("side" in words) viewPreset(3)
            if ("toon" in words && !toon) switchLookInternal("replay_test")
            var waited = 0
            while (renderer.previewPose() == null && waited++ < 60) delay(250)
            delay(1500)
            values["shift"]?.let { renderer.debugMove(0f, it * .01f) }
            delay(200)
            val base = renderer.previewStagePose()
            if (base == null || live || closed) { Log.w("HeadLab", "replay_test_abort preview=${base != null} live=$live"); return@launch }
            val names = geometry.blendshapeNames
            fun slot(name: String) = names.indexOf(name).also { require(it >= 0) { name } }
            val blinkL = slot("eyeBlinkLeft"); val blinkR = slot("eyeBlinkRight"); val jaw = slot("jawOpen")
            val outL = slot("eyeLookOutLeft"); val inL = slot("eyeLookInLeft"); val outR = slot("eyeLookOutRight"); val inR = slot("eyeLookInRight")
            val rest = values["rest"] ?: .30f; val gaze = values["gaze"] ?: .70f
            val walk = (values["walk"] ?: 0f) * .01; val shake = Math.toRadians((values["shake"] ?: 0f).toDouble())
            val gap = values["gap"]?.toDouble() ?: 0.0
            fun axis(c: Int): DoubleArray {
                val v = doubleArrayOf(base[c].toDouble(), base[4 + c].toDouble(), base[8 + c].toDouble())
                val n = kotlin.math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); return doubleArrayOf(v[0] / n, v[1] / n, v[2] / n)
            }
            val right = axis(0); val up = axis(1); val forward = axis(2)
            // Row-major face -> Stage: the preview pose moved along its own right axis and turned about its up axis.
            fun pose(dx: Double, dy: Double, dz: Double, angle: Double): FloatArray {
                val c = kotlin.math.cos(angle); val s = kotlin.math.sin(angle); val k = 1 - c
                val r = doubleArrayOf(
                    c + up[0] * up[0] * k, up[0] * up[1] * k - up[2] * s, up[0] * up[2] * k + up[1] * s,
                    up[1] * up[0] * k + up[2] * s, c + up[1] * up[1] * k, up[1] * up[2] * k - up[0] * s,
                    up[2] * up[0] * k - up[1] * s, up[2] * up[1] * k + up[0] * s, c + up[2] * up[2] * k,
                )
                val m = base.copyOf()
                for (row in 0..2) for (col in 0..2)
                    m[row * 4 + col] = (r[row * 3] * base[col] + r[row * 3 + 1] * base[4 + col] + r[row * 3 + 2] * base[8 + col]).toFloat()
                for (row in 0..2) m[row * 4 + 3] = (base[row * 4 + 3] + right[row] * dx + up[row] * dy + forward[row] * dz).toFloat()
                return m
            }
            fun truth(t: Double) = pose(walk * kotlin.math.sin(2 * Math.PI * .5 * t), 0.0, 0.0, shake * kotlin.math.sin(2 * Math.PI * .7 * t))
            // 0-2 s straight ahead, 2-4 s look to one side, 4-6 s to the other; one blink per cycle.
            fun phase(t: Double) = values["look"]?.toInt() ?: ((t / 2.0).toInt() % 3)
            fun shapes(t: Double) = FloatArray(52).also { b ->
                val blink = values["blink"] ?: if (t % 6.0 in 1.0..1.25) .85f else rest
                b[blinkL] = blink; b[blinkR] = blink
                when (phase(t)) { 1 -> { b[outL] = gaze; b[inR] = gaze }; 2 -> { b[inL] = gaze; b[outR] = gaze } }
                b[jaw] = (.2 * maxOf(0.0, kotlin.math.sin(2 * Math.PI * t / 2.5))).toFloat()
            }
            stopLookTest("replay_test")
            renderer.hide(); visible = false; tracking.clear()
            setPlacePending(false); placeLabel = ""
            renderer.beginLive(); applyFit()
            values["gain"]?.let { renderer.predictionGain = it.toDouble() }
            error = null; live = true
            if ("neck" in words) neckSwitch(true, remember = false)
            val stabilizer = com.pico.spatial.ml.sample.facelandmarker.FacePoseMeshStabilizer()
            val random = java.util.Random(11)
            val start = System.nanoTime() * 1e-9
            var sum = 0.0; var worst = 0.0; var turnSum = 0.0; var turnWorst = 0.0; var n = 0; var reportAt = 2.0; var faded = 0
            renderer.shownProbe = { shown, at, alpha ->
                val t = at - start
                if (alpha < 1f && faded++ < 400) Log.i("HeadLab", "replay_fade t=${"%.3f".format(t)} alpha=${"%.2f".format(alpha)}")
                if (alpha >= 1f) {
                    val want = truth(t)
                    var e = 0.0; var d = 0.0; var a = 0.0; var b = 0.0
                    for (row in 0..2) {
                        val diff = (shown[row * 4 + 3] - want[row * 4 + 3]).toDouble()
                        e += diff * right[row]
                        d += shown[row * 4].toDouble() * want[row * 4]; a += shown[row * 4].toDouble() * shown[row * 4]; b += want[row * 4].toDouble() * want[row * 4]
                    }
                    val turn = Math.toDegrees(kotlin.math.acos((d / kotlin.math.sqrt(a * b)).coerceIn(-1.0, 1.0)))
                    sum += e * e; worst = maxOf(worst, kotlin.math.abs(e)); turnSum += turn * turn; turnWorst = maxOf(turnWorst, turn); n++
                }
                if (t > reportAt) {
                    if (n > 0) Log.i("HeadLab", "replay_error t=${"%.1f".format(t)} gain=${renderer.predictionGain} frames=$n " +
                        "side_mm_rms=${"%.1f".format(kotlin.math.sqrt(sum / n) * 1000)} side_mm_max=${"%.1f".format(worst * 1000)} " +
                        "turn_deg_rms=${"%.1f".format(kotlin.math.sqrt(turnSum / n))} turn_deg_max=${"%.1f".format(turnWorst)} " +
                        "gaze_phase=${phase(t)} hair=${renderer.hairInfo()}")
                    reportAt += 2.0; sum = 0.0; worst = 0.0; turnSum = 0.0; turnWorst = 0.0; n = 0
                }
            }
            Log.i("HeadLab", "replay_test_ready walk_cm=${walk * 100} shake_deg=${Math.toDegrees(shake)} gap=$gap rest=$rest gaze=$gaze gain=${renderer.predictionGain} neck=$neckOn")
            var sent = 0; var sequence = 0
            try {
                while (live && !closed) {
                    val t = System.nanoTime() * 1e-9 - start
                    if (t > hold) break
                    // A measurement exposed at c reaches the display side about 68 ms later.
                    while (sent / 30.0 + .068 <= t) {
                        val c = sent / 30.0; sent++
                        if (gap > 0 && c in hold / 2..hold / 2 + gap) continue
                        val identity = if (gap > 0 && c > hold / 2) 2f else 1f
                        val exact = truth(c)
                        // Measurement noise: 0.7 mm across, 4 mm along the camera ray (headset -> face), 0.5 deg.
                        val noisy = pose(
                            walk * kotlin.math.sin(2 * Math.PI * .5 * c) + random.nextGaussian() * .0007, random.nextGaussian() * .0007, 0.0,
                            shake * kotlin.math.sin(2 * Math.PI * .7 * c) + random.nextGaussian() * .0087,
                        )
                        val depth = random.nextGaussian() * .004
                        val eye = poses.atCapture(System.nanoTime() * 1e-9)?.takeIf { it.size == 16 }
                        val ray = DoubleArray(3) { if (eye != null) (noisy[it * 4 + 3] - eye[it * 4 + 3]).toDouble() else forward[it] }
                        val length = kotlin.math.sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).coerceAtLeast(1e-6)
                        for (row in 0..2) noisy[row * 4 + 3] += (ray[row] / length * depth).toFloat()
                        val filtered = stabilizer.update(FloatArray(0), if ("clean" in words) exact else noisy, start + c, identity, "replay",
                            DoubleArray(3) { ray[it] / length }, Math.toRadians((values["spin"] ?: 0f).toDouble())).pose
                        val frame = com.pico.spatial.ml.sample.facelandmarker.FaceFrame(
                            sequence = sequence++, hasFace = true, captureSeconds = start + c, readbackSeconds = System.nanoTime() * 1e-9,
                            freshCameraFrame = true, trackingIdentity = identity, needsDetection = false,
                            captureCameraPose = FloatArray(16), pose = filtered,
                            vertices = FloatArray(478 * 3) { filtered[(it % 3) * 4 + 3] },
                            outputs = com.pico.spatial.ml.sample.facelandmarker.FaceOutputs.ALL, blendshapes = shapes(c), trust = stabilizer.lastTrust.toFloat(),
                        )
                        tracking.offer(frame, System.nanoTime() * 1e-9)
                    }
                    delay(3)
                }
            } finally {
                renderer.shownProbe = null
                renderer.predictionGain = predictPercent / 100.0
            }
            Log.i("HeadLab", "replay_test_done frames=$sent visible=${renderer.visible}")
            stopLive()
        }
    }
    // Debug-only (marker files/headlab-test-calib): head-locked marker grid + one stereo VST
    // exposure saved to files/ for the projection check; the grid stays up for the screenshot.
    private val calibTestMarker = File(context.filesDir, "headlab-test-calib")
    private val calibDir = context.filesDir
    @Volatile private var calibrating = false
    private fun armCalibTest() {
        if (!debuggable || !calibTestMarker.isFile) return
        val hold = calibTestMarker.readText().trim().toLongOrNull() ?: 90L
        if (!calibTestMarker.delete()) return
        Log.i("HeadLab", "calib_test_armed permission=$permission hold=$hold")
        scope.launch(Dispatchers.Main) {
            delay(2500)
            poses.start()
            var hmd: FloatArray? = null
            // The Stage origin is re-centred shortly after launch: wait until the pose holds still.
            var stable = 0
            for (i in 0 until 60) {
                val next = poses.atCapture(System.nanoTime() * 1e-9)
                val prev = hmd
                stable = if (next != null && prev != null && next.indices.all { kotlin.math.abs(next[it] - prev[it]) < 2e-3f }) stable + 1 else 0
                hmd = next
                if (stable >= 8) break
                delay(250)
            }
            Log.i("HeadLab", "calib_pose stable=$stable")
            if (hmd == null) { Log.w("HeadLab", "calib_test_abort no_hmd_pose"); return@launch }
            calibrating = true
            try {
                renderer.hide(); visible = false
                val grid = renderer.showCalibrationGrid(hmd)
                Log.i("HeadLab", "calib_grid_shown")
                val shot = runner.captureCalibration(1624, 1232)
                val after = poses.atCapture(System.nanoTime() * 1e-9)
                if (shot == null) { Log.w("HeadLab", "calib_test_abort no_shot"); return@launch }
                withContext(Dispatchers.IO) {
                    File(calibDir, "calib-left.rgb").writeBytes(shot.left)
                    File(calibDir, "calib-right.rgb").writeBytes(shot.right)
                    File(calibDir, "calib.txt").writeText(
                        "size=${shot.width},${shot.height}\n" +
                            "K=${shot.intrinsics.joinToString(",")}\n" +
                            "leftToHead=${shot.leftToHead.joinToString(",")}\n" +
                            "rightToHead=${shot.rightToHead?.joinToString(",")}\n" +
                            "hmd=${hmd.joinToString(",")}\n" +
                            "hmdAfter=${after?.joinToString(",")}\n" +
                            "grid=$grid\n"
                    )
                }
                Log.i("HeadLab", "calib_ready K=${shot.intrinsics.joinToString(",")} right=${shot.rightToHead != null}")
                delay(hold * 1000)
            } finally {
                renderer.calibrationGrid.hide()
                calibrating = false
                Log.i("HeadLab", "calib_test_done")
            }
        }
    }
    private fun armLightTest() {
        if (!debuggable || !lightTestMarker.isFile || !lightTestMarker.delete()) return
        Log.i("HeadLab", "light_test_armed")
        scope.launch(Dispatchers.Main) {
            val wasToon = renderer.toon
            if (!wasToon && !switchLookInternal("light-test")) { Log.w("HeadLab", "light_test_abort no_toon"); return@launch }
            for (mode in listOf(FaceHelmetScene.LightMode.WORLD, FaceHelmetScene.LightMode.VIEW, FaceHelmetScene.LightMode.BAKED)) {
                setLightInternal(mode)
                Log.i("HeadLab", "light_test_step mode=$mode now=${renderer.lightMode} status=$lightStatus ${renderer.visibilityInfo()}")
                if (mode != FaceHelmetScene.LightMode.BAKED) delay(3000)
            }
            if (!wasToon && renderer.toon) switchLookInternal("light-test-restore")
            Log.i("HeadLab", "light_test_done now=${renderer.lightMode} toon=${renderer.toon}")
        }
    }

    fun switchLook() {
        // A manual switch always wins over the debug look test.
        stopLookTest("manual_switch")
        switchLookInternal("manual")
    }
    private fun switchLookInternal(source: String): Boolean {
        if (closed || !initialized || !renderer.canSwitch) return false
        // Neither the head transform nor the preview placement is touched by a material switch.
        val ok = renderer.switchLook()
        toon = renderer.toon
        lookLabel = renderer.switchStatus
        Log.i("HeadLab", "look_switch source=$source ok=$ok toon=$toon live=$live ${renderer.visibilityInfo()}")
        headStatus = renderer.avatar.status
        visible = renderer.visible
        return ok
    }

    // ---- Debug-only one-shot look test (marker files/headlab-test-look) ----
    private val lookTestMarker = File(context.filesDir, "headlab-test-look")
    private val debuggable = (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
    private var lookTestJob: Job? = null
    private fun stopLookTest(reason: String) {
        val job = lookTestJob ?: return
        lookTestJob = null
        if (job.isActive) {
            Log.i("HeadLab", "look_test_stop reason=$reason")
            job.cancel()
        }
    }
    /** Runs only on debuggable builds and only when the marker exists; the marker is consumed. */
    private fun armLookTest() {
        if (!debuggable || !lookTestMarker.isFile) return
        if (!lookTestMarker.delete()) {
            Log.w("HeadLab", "look_test marker could not be consumed; test skipped")
            return
        }
        Log.i("HeadLab", "look_test_armed marker consumed")
        // Main thread, same as the UI handlers; never touches the runner or the camera.
        lookTestJob = scope.launch(Dispatchers.Main) { runLookTest() }
    }
    private suspend fun runLookTest() {
        val deadline = System.nanoTime() + LOOK_TEST_TIMEOUT_NS
        fun leftPreview() = closed || !initialized || live || effect != FaceEffect.HEADLAB
        try {
            // 1) Wait for a real preview placement with the head's renderable nodes active.
            while (true) {
                if (leftPreview()) { Log.i("HeadLab", "look_test_abort reason=not_in_preview"); return }
                val (active, total) = renderer.activeNodes()
                if (!placePending && renderer.previewShown && active >= LOOK_TEST_NODES) break
                if (System.nanoTime() > deadline) {
                    Log.w(
                        "HeadLab",
                        "look_test_give_up waited=12s placed=${renderer.placed} pending=$placePending " +
                            "shown=${renderer.previewShown} nodes=$active/$total ${renderer.visibilityInfo()}",
                    )
                    return
                }
                delay(100)
            }
            if (!renderer.canSwitch) {
                Log.w("HeadLab", "look_test_abort reason=cannot_switch ${renderer.visibilityInfo()}")
                return
            }
            val base = renderer.eyeProbe()
            if (base == null) { Log.w("HeadLab", "look_test_abort reason=no_eye_probe"); return }
            Log.i("HeadLab", "look_test_begin eyeReadbackErrMm=${mm(base.errorMm)} ${renderer.visibilityInfo()}")
            // 2) base -> enhanced -> base -> enhanced, 350 ms apart.
            var pass = true
            for ((i, wantToon) in booleanArrayOf(false, true, false, true).withIndex()) {
                if (i > 0) delay(LOOK_TEST_INTERVAL_MS)
                if (leftPreview() || !renderer.previewShown) {
                    Log.i("HeadLab", "look_test_abort reason=preview_exit step=${i + 1}")
                    return
                }
                if (System.nanoTime() > deadline) {
                    Log.w("HeadLab", "look_test_give_up reason=deadline step=${i + 1}")
                    return
                }
                val switched = renderer.toon != wantToon
                val ok = if (switched) switchLookInternal("test") else true
                val reached = renderer.toon == wantToon
                val probe = renderer.eyeProbe()
                val driftMm = probe?.let {
                    val dx = (it.position.x - base.position.x).toDouble()
                    val dy = (it.position.y - base.position.y).toDouble()
                    val dz = (it.position.z - base.position.z).toDouble()
                    kotlin.math.sqrt(dx * dx + dy * dy + dz * dz) * 1000
                }
                val eyeSame = probe != null && driftMm != null &&
                    driftMm <= EYE_TOLERANCE_MM && probe.errorMm <= EYE_TOLERANCE_MM
                val shown = renderer.previewShown
                pass = pass && ok && reached && eyeSame && shown
                Log.i(
                    "HeadLab",
                    "look_test_step ${i + 1}/4 target=${if (wantToon) "enhanced" else "base"} switched=$switched " +
                        "ok=$ok reached=$reached status=${renderer.switchStatus.ifEmpty { "-" }} " +
                        "eyeUnchanged=$eyeSame eyeDriftMm=${driftMm?.let { mm(it) } ?: "n/a"} " +
                        "eyeReadbackErrMm=${probe?.let { mm(it.errorMm) } ?: "n/a"} shown=$shown " +
                        renderer.visibilityInfo(),
                )
            }
            Log.i("HeadLab", "look_test_done pass=$pass")
        } finally {
            if (lookTestJob === kotlin.coroutines.coroutineContext[Job]) lookTestJob = null
        }
    }

    // ---- Preview placement: character eye midpoint 40 cm in front of the wearer's eyes ----
    var placeLabel by mutableStateOf("")
        private set
    private var placePending = false
    private var placeSince = 0L
    private var placeWaitLog = 0L
    /** Button: in live mode this explicitly leaves tracking and returns to preview first. */
    fun placeInFront() {
        if (closed || !initialized) return
        stopLookTest("placement_reset")
        // Mark the placement pending first so the cached placement is never shown in between.
        requestPlacement("button")
        if (live) {
            Log.i("HeadLab", "place_button live=true -> leaving tracking for preview")
            stopLive()
        }
    }
    private fun setPlacePending(pending: Boolean) {
        placePending = pending
        renderer.awaitPlacement(pending)
    }
    private fun requestPlacement(reason: String) {
        if (closed) return
        poses.start()
        setPlacePending(true); placeSince = System.nanoTime(); placeWaitLog = 0L
        placeLabel = "等待头显位姿…"
        Log.i("HeadLab", "place_request reason=$reason")
    }
    /** Runs on the preview frame clock; defers until a fresh HMD pose exists. */
    private fun tryPlacement() {
        if (!placePending) return
        val now = System.nanoTime()
        val hmd = poses.atCapture(now * 1e-9)
        if (hmd == null) {
            val waited = (now - placeSince) / 1_000_000_000L
            placeLabel = "等待头显位姿… ${waited}s（未取得新鲜位姿，暂不放置）"
            if (now - placeWaitLog > 2_000_000_000L) {
                Log.i("HeadLab", "place_wait no_fresh_hmd waited=${waited}s")
                placeWaitLog = now
            }
            return
        }
        val failure = renderer.placePreview(hmd)
        setPlacePending(false)
        if (failure != null) {
            placeLabel = "放置失败：$failure"
            return
        }
        placeLabel = renderer.placementInfo
        if (renderer.avatar.available) viewPreset(preview)
    }
    // ---- Hand grab in preview: pinch the head to move it, two hands also rotate ----
    val grabEnabled get() = !closed && initialized && !live && !placePending
    private var grabEvents = 0
    private var grabLogAt = 0L

    fun grabStart() {
        if (!grabEnabled) return
        stopLookTest("grab")
        grabEvents = 0
        renderer.beginGrab("hand")
    }

    fun grabEnd(cancelled: Boolean) {
        if (closed) return
        renderer.endGrab(if (cancelled) "cancel" else "hand")
        if (grabEvents > 0) placeLabel = "已用手移动 · 点「把角色放回面前」可复位"
    }

    /** Incremental two-hand transform delta: drag in view pixels, rotation in view space. */
    fun grab(dx: Float, dy: Float, dz: Float, rotation: com.pico.spatial.core.math.Quat?) {
        if (!grabEnabled) return
        if (!renderer.grabbing) renderer.beginGrab("hand-late")
        renderer.dragBy(dx, dy, dz)
        if (rotation != null) renderer.rotateBy(rotation)
        grabEvents++
        val now = System.nanoTime()
        if (now - grabLogAt > 500_000_000L) {
            grabLogAt = now
            Log.i("HeadLab", "grab_move events=$grabEvents dragPx=(${dx.toInt()},${dy.toInt()},${dz.toInt()}) rot=${rotation != null}")
        }
    }

    fun nudgeYaw(degrees: Float) {
        if (!grabEnabled) return
        stopLookTest("grab_yaw")
        renderer.yawBy(degrees)
        placeLabel = "已手动旋转 · 点「把角色放回面前」可复位"
    }

    fun tune(i: Int, delta: Int) {
        if (!initialized || closed) return
        fit = if (i < 0) defaults else fit.mapIndexed { j, v ->
            if (i != j) v else if (i == 0) (v + delta).coerceIn(85, 135) else (v + delta).coerceIn(-50, 50)
        }
        cancelFit(""); saveFit()
    }
    private fun saveFit() {
        prefs.edit { axes.forEachIndexed { j, key -> putInt(fitKey(key, renderer.character), fit[j]) } }
        applyFit()
    }
    /** Only the live mount uses the user's fit; preview keeps the neutral 100/0/0/0 mount. */
    private fun applyFit() {
        renderer.setLiveFit(fit[0], fit[1], fit[2], fit[3])
        Log.i("HeadLab", "live_fit=${fit.joinToString("/")} live=$live")
    }
    private val geometry = FaceGeometry.load(context)
    /** False in builds made with -PopenBuild=true, which carry no character of their own. */
    val hasBuiltin = context.assets.list("headlab").orEmpty().contains("head.glb")
    val renderer = FaceHelmetScene(geometry,
        context.assets.open("headlab/mapping.tsv").bufferedReader().use { it.readText() }, hasBuiltin)

    // ---- Character packs (0.4.0): made and copied here by the `dimask` command line -------------
    private val store = context.getExternalFilesDir(null)?.let { CharacterStore(File(it, "characters")) }
    private val appVersion = runCatching { context.packageManager.getPackageInfo(context.packageName, 0).versionName }.getOrNull().orEmpty()
    var characters by mutableStateOf<List<CharacterStore.Entry>>(emptyList())
        private set
    var character by mutableStateOf(CharacterStore.BUILTIN)
        private set
    /** Id being loaded, or null. */
    var characterLoading by mutableStateOf<String?>(null)
        private set
    var characterMessage by mutableStateOf("")
        private set
    private var characterError: String? = null
    private var answered: String? = null
    private var reportedLive = false

    fun chooseCharacter(id: String) {
        if (closed || !initialized || live || characterLoading != null || id == character) return
        scope.launch(Dispatchers.Main) { showCharacter(id); report() }
    }

    fun deleteCharacter(id: String) {
        if (closed || !initialized || live || characterLoading != null || id == CharacterStore.BUILTIN) return
        val s = store ?: return
        scope.launch(Dispatchers.Main) {
            if (id == character) showCharacter(CharacterStore.BUILTIN)
            val ok = withContext(Dispatchers.IO) { s.delete(id) }
            characterMessage = if (ok) "已删除" else "没有删干净，请用电脑执行 dimask remove $id"
            if (ok) prefs.edit { axes.forEach { remove(fitKey(it, id)) } }
            characters = withContext(Dispatchers.IO) { s.list() }
            Log.i("HeadLab", "character_delete id=$id ok=$ok")
            report()
        }
    }

    /** Preview only. A failure leaves the previous character in place and is shown in the panel. */
    private suspend fun showCharacter(id: String) {
        val s = store
        if (characterLoading != null || live) return
        stopLookTest("character")
        characterLoading = id; characterMessage = ""
        val failure = try {
            val pack = if (id == CharacterStore.BUILTIN) null
                else withContext(Dispatchers.IO) { requireNotNull(s) { "读不到头显存储" }.read(id) }
            renderer.showCharacter(pack)
        } catch (e: CancellationException) { throw e
        } catch (e: Exception) {
            Log.w("HeadLab", "character_failed id=$id", e)
            e.message ?: e.javaClass.simpleName
        } finally { characterLoading = null }
        characterError = failure
        if (closed) return
        if (failure != null) { characterMessage = "没有换成：$failure"; Log.w("HeadLab", "character_rejected id=$id reason=$failure"); return }
        character = renderer.character
        prefs.edit { putString("character", character) }
        fit = loadFit(character); applyFit()
        cancelFit("")
        toon = renderer.toon; outline = renderer.outlineOn
        lightLabel = renderer.lightMode.label; lightStatus = renderer.lightStatus
        lookLabel = ""; headStatus = renderer.avatar.status
        if (renderer.avatar.available) viewPreset(preview)
        visible = renderer.visible
    }

    /** The character of the last session; without a built-in one, any that works. */
    private suspend fun showUsual(keepError: Boolean = false) {
        val before = characterError to characterMessage
        val wanted = prefs.getString("character", null)?.takeIf { id -> characters.any { it.id == id } }
        if (wanted != null) showCharacter(wanted)
        if (!hasBuiltin && !renderer.avatar.available)
            characters.firstOrNull { it.problem == null && it.id != wanted }?.let { showCharacter(it.id) }
        if (keepError) { characterError = before.first; characterMessage = before.second }
    }

    private suspend fun report() {
        val s = store ?: return
        reportedLive = live
        val r = CharacterReport(answered, character.takeIf { renderer.avatar.available }, live, characterLoading != null,
            renderer.avatar.status, renderer.avatar.variant, characterError, appVersion)
        withContext(Dispatchers.IO) { runCatching { s.report(r, characters) }.onFailure { Log.w("HeadLab", "character_report_failed", it) } }
    }

    /** Watches the characters folder while previewing; nothing is loaded or reloaded during live tracking. */
    private suspend fun watchCharacters() {
        val s = store ?: run { characterMessage = "读不到头显存储，暂时不能导入角色"; return }
        characters = withContext(Dispatchers.IO) { s.prepare(); s.list() }
        // A request answered in an earlier run is not repeated.
        answered = prefs.getString("characterNonce", null)
        var pending = withContext(Dispatchers.IO) { s.request() }.let { it?.select != null && it.nonce != answered }
        if (!pending) { showUsual(); report() }
        while (!closed) {
            // The command line may have started the app just for this request: answer it at once.
            if (!pending) delay(CHARACTER_POLL_MS)
            pending = false
            if (live) { if (!reportedLive) report(); continue }
            if (reportedLive) report()
            val request = withContext(Dispatchers.IO) { s.request() }
            val listed = withContext(Dispatchers.IO) { s.list() }
            fun key(l: List<CharacterStore.Entry>) = l.map { listOf(it.id, it.name, it.problem) }
            val changed = key(listed) != key(characters)
            if (changed) characters = listed
            if (request != null && request.nonce != answered && characterLoading == null) {
                Log.i("HeadLab", "character_request nonce=${request.nonce} select=${request.select}")
                characters = listed
                characterError = null
                request.select?.let { showCharacter(it) }
                if (live) continue
                if (characterError != null && !renderer.avatar.available) showUsual(keepError = true)
                answered = request.nonce
                prefs.edit { putString("characterNonce", request.nonce) }
                report()
            } else if (changed) report()
        }
    }
    val runner =
        FaceLandmarkerRunner(
            context,
            backend = 2,
            poses = poses,
            calibrationProfile = FaceCalibrationProfile.forRom(android.os.Build.FINGERPRINT, android.os.Build.DEVICE),
        )
    // Capture-time alignment (0.3.9): estimated while the wearer moves, applied to registration.
    var alignOn by mutableStateOf(runner.alignEnabled)
        private set
    fun toggleAlign() { runner.alignEnabled = !runner.alignEnabled; alignOn = runner.alignEnabled }
    fun resetAlign() = runner.resetAlignment()
    fun nudgeDepth(step: Double) = runner.nudgeDepthScale(step)
    // 0.3.15: distance from both cameras. On at every launch; the switch is for an A/B look only.
    var stereoOn by mutableStateOf(runner.stereoEnabled)
        private set
    fun toggleStereo() { runner.stereoEnabled = !runner.stereoEnabled; stereoOn = runner.stereoEnabled }
    private val tracking = FaceTrackingState()
    private val surfaces = Channel<TrackedFace>(Channel.CONFLATED)
    private var closed = false
    var effect by mutableStateOf(FaceEffect.MESH)
        private set

    var foreground by mutableStateOf(false)
        private set
    var depthMessage by mutableStateOf("默认关闭 · 仅区分前后，不识别手的类别")
        private set
    var gapMm by mutableStateOf(30)
        private set
    fun cycleGap() { gapMm = when (gapMm) { 30 -> 16; 16 -> 50; else -> 30 } }
    private var sensorJob: Job? = null
    private var depthEpoch=0L

    // ---- Body occluder (0.3.9): person segmentation -> neck/torso depth sheet ----
    var bodyOn by mutableStateOf(false)
        private set
    // 0.3.12: new key. The sheet now sits on the neck axis (the 0.3.9 key held 3/6/10 cm tuned
    // while the sheet was drawn 25.6 cm away from where it was computed).
    var bodyDepthCm by mutableStateOf(prefs.getInt("bodySheetCm", 8))
        private set
    var bodyMessage by mutableStateOf("随追踪自动开启 · 抠出真人脖子和身体，挡住角色垂在身后的长发")
        private set
    private var bodyJob: Job? = null
    // ---- Neck occluder (0.3.12): head-tracked joint chain, no segmentation needed ----
    var neckOn by mutableStateOf(false)
        private set
    private val neckWanted get() = prefs.getBoolean("neckOn", true)
    // 0.3.13: body occlusion starts with tracking. It is not persisted as "off": in the 0.3.12
    // wearing test it had never been switched on, and the hair over the shoulders was read as a
    // segmentation failure. Switching it off lasts until tracking is stopped.
    private var bodyDeclined = false

    // ---- 0.3.13: display-time motion prediction and hair secondary motion ----
    // New key per retune, so a "强" chosen under an older filter is not carried over. 0.3.15: on the
    // recorded 0.3.14 session "强" (as worn) was worse than "标准" for fast motion (overshoot), not better.
    var predictPercent by mutableStateOf(prefs.getInt("predictPct15", 100).takeIf { it in PREDICT_STEPS && it > 0 } ?: 100)
        private set
    val predictLabel get() = when (predictPercent) { 0 -> "关"; 60 -> "弱"; 100 -> "标准"; else -> "强" }
    fun cyclePrediction() {
        predictPercent = PREDICT_STEPS[(PREDICT_STEPS.indexOf(predictPercent) + 1) % PREDICT_STEPS.size]
        renderer.predictionGain = predictPercent / 100.0
        // "Off" is for an A/B look only and is never the state the next launch starts in.
        if (predictPercent > 0) prefs.edit { putInt("predictPct15", predictPercent) }
        Log.i("HeadLab", "predict_gain pct=$predictPercent")
    }
    // 0.3.14: how steady against how quick the head follows; the tuned value is the default.
    var smoothPercent by mutableStateOf(prefs.getInt("smoothPct", 100).takeIf { it in SMOOTH_STEPS } ?: 100)
        private set
    val smoothLabel get() = when (smoothPercent) { 60 -> "更稳"; 100 -> "标准"; else -> "更跟手" }
    fun cycleSmooth() {
        smoothPercent = SMOOTH_STEPS[(SMOOTH_STEPS.indexOf(smoothPercent) + 1) % SMOOTH_STEPS.size]
        prefs.edit { putInt("smoothPct", smoothPercent) }
        runner.response = smoothPercent / 100.0
    }
    // 0.3.14: passthrough display lag compensation. 0 = the head is world-locked (as before).
    var vstLagMs by mutableStateOf(prefs.getInt("vstLagMs", 0).takeIf { it in LAG_STEPS } ?: 0)
        private set
    fun cycleVstLag() {
        vstLagMs = LAG_STEPS[(LAG_STEPS.indexOf(vstLagMs) + 1) % LAG_STEPS.size]
        prefs.edit { putInt("vstLagMs", vstLagMs) }
        Log.i("HeadLab", "vst_lag ms=$vstLagMs")
        runner.note("vst_lag ms=$vstLagMs")
    }
    var hairOn by mutableStateOf(true)
        private set
    fun hairSwitch() {
        hairOn = !hairOn; renderer.hairEnabled = hairOn
        Log.i("HeadLab", "hair_physics on=$hairOn channels=${renderer.avatar.hairChannels}")
    }
    private fun occlusionNeeded() = foreground || bodyOn || neckOn
    private fun releaseOcclusion() { if (!closed && !occlusionNeeded()) renderer.setOcclusion(false) }
    fun neckSwitch(enable: Boolean, remember: Boolean = true) {
        if (remember) prefs.edit { putBoolean("neckOn", enable) }
        neckOn = false; renderer.neckEnabled = false
        releaseOcclusion()
        if (!enable || !live || closed || effect != FaceEffect.HEADLAB || !renderer.neck.ready) return
        if (!renderer.setOcclusion(true)) { releaseOcclusion(); return }
        neckOn = true; renderer.neckEnabled = true
        Log.i("HeadLab", "neck_switch on")
    }
    fun cycleBodyDepth() {
        bodyDepthCm = when (bodyDepthCm) { 8 -> 12; 12 -> 5; else -> 8 }
        prefs.edit { putInt("bodySheetCm", bodyDepthCm) }
        Log.i("HeadLab", "body_depth cm=$bodyDepthCm")
    }
    fun bodySwitch(enable: Boolean, byUser: Boolean = false) {
        if (byUser) bodyDeclined = !enable
        bodyJob?.cancel(); bodyJob = null
        runner.bodyEnabled = false
        renderer.bodyOccluder.clear()
        bodyOn = false
        releaseOcclusion()
        bodyMessage = "已关"
        if (!enable || !live || paused || closed || effect != FaceEffect.HEADLAB) return
        if (!renderer.setOcclusion(true)) {
            releaseOcclusion()
            bodyMessage = "遮挡绘制通道切换失败，保持不透明"; return
        }
        bodyOn = true; runner.bodyEnabled = true
        bodyMessage = "等待人脸与人像分割…"
        Log.i("HeadLab", "body_switch on depth_cm=$bodyDepthCm")
        bodyJob = scope.launch {
            var frames = 0; var since = System.nanoTime(); var lastSeq = -1
            try {
                launch {
                    runner.bodyStatus.collect { msg ->
                        if (msg.isEmpty() || !bodyOn) return@collect
                        // The runner switched segmentation off (e.g. timeout): release the pass too.
                        if (!runner.bodyEnabled) { bodySwitch(false); bodyMessage = msg }
                    }
                }
                runner.body.collect { f ->
                    if (f == null || f.sequence == lastSeq || !bodyOn) return@collect
                    lastSeq = f.sequence
                    val now = System.nanoTime()
                    if (paused || tracking.current(now * 1e-9) == null) { renderer.bodyOccluder.clear(); return@collect }
                    val cells = renderer.bodyOccluder.update(f, bodyDepthCm / 100.0)
                    frames++
                    if (now - since > 1_000_000_000L) {
                        val hz = (frames * 1e9 / (now - since)).toInt()
                        bodyMessage = "人像分割 $hz Hz · 遮挡 $cells 格 · 分割 ${f.inferMillis} ms · 脸后 $bodyDepthCm cm"
                        frames = 0; since = now
                    }
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                Log.w("HeadLab", "body_occluder_failed", e)
                bodyMessage = "身体遮挡出错已关 · ${e.message?.take(48) ?: e.javaClass.simpleName}"
                runner.bodyEnabled = false; bodyOn = false; renderer.bodyOccluder.clear()
                releaseOcclusion()
            }
        }
    }
    fun depthSwitch(enable: Boolean, denied: Boolean = false) {
        val epoch=++depthEpoch
        val old=sensorJob
        old?.cancel()
        renderer.front.clear(); foreground=false
        // Off (or any restart) returns the avatar to the normal opaque path first, unless the
        // body occluder still needs the occlusion pass.
        releaseOcclusion()
        depthMessage=if (denied) "未取得空间数据权限，遮挡已关" else "已关 · 停止深度提交"
        if (!enable || !live || paused || closed || effect!=FaceEffect.HEADLAB) return
        // Independent of the material choice: only the occlusion draw pass is entered here.
        if (!renderer.setOcclusion(true)) {
            releaseOcclusion()
            depthMessage="遮挡绘制通道切换失败，保持不透明"; return
        }
        foreground=true;depthMessage="等待有效面部与深度服务…"
        sensorJob=scope.launch {
            var emptyFrames=0; var lastStatus=0L; var captures=0;var start=System.nanoTime()
            try {
                old?.join()
                var source: ForegroundDepth?=null
                var lastMap: FloatArray?=null; var repeated=0
                while (isActive && epoch==depthEpoch) {
                    val now=System.nanoTime()
                    val face=tracking.current(now*1e-9)
                    val data=face?.surfaceFrame
                    val conn=runner.depthConnection
                    if (conn==null && runner.status.value.startsWith("SpatialML error")) error("面捕服务已停止")
                    if (face==null || data==null || conn==null || now*1e-9-data.captureSeconds !in 0.0..0.15) {
                        renderer.front.clear(); delay(55);continue
                    }
                    val sensor=source ?: withContext(Dispatchers.Default) { ForegroundDepth(conn) }.also { source=it }
                    val begin=System.nanoTime()
                    val map=withContext(Dispatchers.Default) { sensor.next() }
                    val end=System.nanoTime()
                    if (epoch!=depthEpoch) break
                    emptyFrames=if (map.none { it in .14f..4.5f }) emptyFrames+1 else 0
                    check(emptyFrames<8) { "深度无效，请检查设备支持" }
                    repeated=if (lastMap?.contentEquals(map)==true) repeated+1 else 0
                    lastMap=map
                    check(repeated<16) { "深度数据未刷新" }
                    val latest=tracking.current(end*1e-9)
                    val pose=poses.atCapture((begin+(end-begin)/2)*1e-9)
                    val fresh=latest?.surfaceFrame
                    if (pose==null || latest==null || fresh==null || latest.generation!=face.generation ||
                        end-begin>100_000_000L || end*1e-9-fresh.captureSeconds !in 0.0..0.15 || repeated>2) {
                        renderer.front.clear();delay(20);continue
                    }
                    // Depth timestamps are not exposed; avoid painting a stale patch during large HMD shifts.
                    val newer = poses.atCapture(end*1e-9)
                    val older = poses.atCapture(begin*1e-9-.018)
                    if (older != null && newer != null && !FrontMask.stable(older, newer)) {
                        renderer.front.clear();depthMessage="头显快速移动 · 暂隐遮挡";delay(45);continue
                    }
                    val cells=renderer.front.update(map,latest,pose,begin,gapMm)
                    if (epoch!=depthEpoch) break
                    captures++
                    if (end-lastStatus>700_000_000L) {
                        val rate=if (captures>1) "${(captures*1e9/(end-start)).toInt()} Hz" else "启动"
                        depthMessage="深度 $rate · 前景 $cells 格 · 处理 ${(System.nanoTime()-begin)/1_000_000} ms"
                        lastStatus=end; captures=0;start=end
                    }
                    delay((50L-(System.nanoTime()-begin)/1_000_000).coerceAtLeast(2L))
                }
            } catch (e: Exception) {
                if (e is CancellationException && e !is TimeoutCancellationException) throw e
                if (epoch==depthEpoch) depthMessage="遮挡已关 · ${e.message?.take(64) ?: e.javaClass.simpleName}"
            } finally {
                if (epoch==depthEpoch) {
                    foreground=false; renderer.front.clear()
                    releaseOcclusion()
                }
            }
        }
    }
    fun selectEffect(next: FaceEffect) {
        if (closed || !initialized) return
        if (next != FaceEffect.HEADLAB) stopLookTest("effect_change")
        cancelFit("")
        if (next != FaceEffect.HEADLAB && foreground) depthSwitch(false)
        if (next != FaceEffect.HEADLAB && bodyOn) bodySwitch(false)
        if (next != FaceEffect.HEADLAB && neckOn) neckSwitch(false, remember = false)
        else if (next == FaceEffect.HEADLAB && live && !neckOn && neckWanted) neckSwitch(true, remember = false)
        error = null
        Log.i("HeadLab", "select=$next live=$live")
        effect = next
        renderer.select(next)
        runner.setOutputs(next.outputs)
        if (next == FaceEffect.HEADLAB && live && !paused && !bodyOn && !bodyDeclined) bodySwitch(true)
    }

    var initialized by mutableStateOf(false)
        private set

    var paused by mutableStateOf(false)
        private set

    var visible by mutableStateOf(false)
        private set

    var error by mutableStateOf<String?>(null)
    var permission by
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
        private set

    var live by mutableStateOf(false)
        private set
    var preview by mutableStateOf(0)
        private set
    var timings by mutableStateOf("")
        private set
    private var lastStats = 0L
    private var ticks = 0
    fun viewPreset(index: Int) {
        if (closed || !initialized || live || !renderer.avatar.available) return
        selectEffect(FaceEffect.HEADLAB)
        preview = index
        renderer.preview(index)
        if (!renderer.placed && !placePending) requestPlacement("preview_without_placement")
        Log.i("HeadLab", "preview=$index ${renderer.visibilityInfo()}")
        scope.launch {
            delay(1200)
            if (!closed && !live) Log.i("HeadLab", "preview_late ${renderer.visibilityInfo()}")
        }
        headStatus = renderer.avatar.status
        visible = renderer.visible
    }
    var cpuOnly by mutableStateOf(false)
        private set
    val swanDevice = android.os.Build.DEVICE == "swan"
    /** Camera projection used by the next start (0.3.12). Not persisted: the default is per device. */
    var projection by mutableStateOf(runner.profile)
        private set
    private val probeRequest = java.io.File(context.filesDir, "headlab-graph-check")
    fun cpuToggle() { if (!live) cpuOnly = !cpuOnly }
    fun profileToggle() {
        if (live || !swanDevice) return
        projection = when (projection) {
            FaceCalibrationProfile.SWAN_RETAIL -> FaceCalibrationProfile.SERVICE
            FaceCalibrationProfile.SERVICE -> FaceCalibrationProfile.SWAN_STEREO
            FaceCalibrationProfile.SWAN_STEREO -> FaceCalibrationProfile.SWAN_RETAIL
        }
    }
    fun probe() {
        if (!closed && initialized && !live) runner.start(cpuOnly, projection, probe = true)
    }
    fun stopLive() {
        if (closed || !initialized || !live) return
        live = false
        if (foreground) depthSwitch(false)
        if (bodyOn) bodySwitch(false)
        if (neckOn) neckSwitch(false, remember = false)
        runner.stop(); runner.paused = false; paused = false
        cancelFit(""); tracking.clear(); renderer.hide(); visible = false
        error = null; timings = ""; ticks = 0; lastStats = 0L
        Log.i("HeadLab", "live_stop -> preview placed=${renderer.placed}")
        // Returns to the previous world-fixed placement, or requests one if none exists yet.
        if (renderer.avatar.available) viewPreset(0)
    }
    fun retry() {
        if (closed || !live || runner.inProgress.value) return
        stopLive(); startLive()
    }
    fun startLive() {
        if (closed || !initialized || !permission || live || runner.inProgress.value || characterLoading != null || !renderer.avatar.available) return
        stopLookTest("live_start")
        renderer.hide(); visible = false; tracking.clear()
        setPlacePending(false); placeLabel = ""
        renderer.beginLive(); applyFit()
        Log.i("HeadLab", "live_start fit=${fit.joinToString("/")} ${renderer.visibilityInfo()}")
        error = null; live = true; poses.start(); runner.start(cpuOnly, projection)
        bodyDeclined = false
        if (effect == FaceEffect.HEADLAB && neckWanted) neckSwitch(true, remember = false)
        if (effect == FaceEffect.HEADLAB) bodySwitch(true)
    }
    private fun updateTimings(face: TrackedFace?, now: Long) {
        if (lastStats == 0L) lastStats = now
        ticks++
        if (now - lastStats < 1_000_000_000L) return
        val hz = (ticks * 1e9 / (now - lastStats)).toInt()
        ticks = 0; lastStats = now
        fun age(t: Double?): String {
            val ms = (now * 1e-9 - (t ?: return "—")) * 1000
            return if (ms in 0.0..2000.0) ms.toInt().toString() else "—"
        }
        if (face != null && effect == FaceEffect.HEADLAB) Log.i("HeadLab", "live_visibility ${renderer.visibilityInfo()}")
        timings = "回调 $hz Hz · 帧龄(ms) 姿态 ${age(face?.frame?.captureSeconds)} / 表情 ${age(face?.expressionFrame?.captureSeconds)}"
    }
    fun onPermissionResult(granted: Boolean) {
        if (closed) return
        permission = granted
        if (granted && initialized) startLive()
    }

    /** Called only after the SpatialView has finished creating its retained entities. */
    fun onSceneReady() {
        if (closed || initialized) return
        initialized = true
        toon = renderer.toon
        applyFit()
        renderer.predictionGain = predictPercent / 100.0
        renderer.hairEnabled = hairOn
        renderer.statsSink = runner::note
        runner.response = smoothPercent / 100.0
        headStatus = renderer.avatar.status
        // Preview needs the stage HMD pose as well; placement is automatic on first preview.
        poses.start()
        if (renderer.avatar.available) {
            requestPlacement("initial")
            viewPreset(0)
        }
        scope.launch {
            runner.frame.collect { frame ->
                if (!live || paused) return@collect
                try {
                    tracking.offer(frame, System.nanoTime() * 1e-9)?.let { face ->
                        if (frame?.outputs?.mesh == true) {
                            if (effect == FaceEffect.HEADLAB) sampleFit(face) else surfaces.trySend(face)
                        }
                    }
                } catch (failure: IllegalArgumentException) {
                    Log.w(FaceLandmarkerRunner.TAG, "Rejected invalid face measurement", failure)
                }
            }
        }
        scope.launch {
            for (face in surfaces) {
                if (
                    !live || paused ||
                        tracking.current(System.nanoTime() * 1e-9)?.generation != face.generation
                )
                    continue
                try {
                    renderer.updateSurface(face)
                } catch (cancel: CancellationException) {
                    throw cancel
                } catch (failure: Exception) {
                    error = "Mesh update failed: ${failure.message}"
                }
            }
        }
        scope.launch {
            while (isActive) withFrameNanos { nanos ->
                try {
                    if (calibrating) return@withFrameNanos
                    if (!live) {
                        tryPlacement()
                        renderer.previewFrame()
                        if (renderer.lightMode != FaceHelmetScene.LightMode.BAKED) renderer.updateLight(poses.atCapture(System.nanoTime() * 1e-9))
                        visible = renderer.visible
                        return@withFrameNanos
                    }
                    val now = System.nanoTime()
                    if (until != 0L && now > until) cancelFit("校准超时，保留旧值")
                    val face = if (paused) null else tracking.current(now * 1e-9)
                    renderer.front.expire(now,face?.generation)
                    renderer.bodyOccluder.expire(now)
                    renderer.render(face, nanos, poses.atCapture(now * 1e-9), if (vstLagMs > 0) poses.atCapture(now * 1e-9 - vstLagMs * 1e-3) else null)
                    if (renderer.lightMode != FaceHelmetScene.LightMode.BAKED) renderer.updateLight(poses.atCapture(now * 1e-9))
                    updateTimings(face, now)
                    visible = renderer.visible
                    headStatus = renderer.avatar.status
                } catch (cancel: CancellationException) {
                    throw cancel
                } catch (failure: Exception) {
                    renderer.hide()
                    visible = false
                    if (error == null) Log.e("HeadLab", "render_error effect=$effect", failure)
                    error = "渲染失败：${failure.message}"
                }
            }
        }
        scope.launch(Dispatchers.Main) { watchCharacters() }
        // Optional one-shot debug preflight: build and close the graph without any VST submission.
        if (probeRequest.isFile && probeRequest.delete()) probe()
        // Optional one-shot debug look test: preview only, waits for placement, never starts tracking.
        armUiTest()
        armLookTest()
        armLightTest()
        armLiveTest()
        armCalibTest()
        armOccluderTest()
        armMorphTest()
        armReplayTest()
    }

    fun togglePause() {
        if (closed || !initialized) return
        paused = !paused
        runner.paused = paused
        if (paused) {
            if (foreground) depthSwitch(false)
            if (bodyOn) bodySwitch(false)
            if (neckOn) neckSwitch(false, remember = false)
            cancelFit("")
            tracking.clear()
            renderer.hide()
            visible = false
        }
    }

    override fun close() {
        if (closed) return
        stopLookTest("close")
        closed = true
        initialized = false
        ++depthEpoch
        scope.cancel()
        FaceMeshSession.detach(this)
        runner.close()
        surfaces.close()
        poses.close()
        renderer.close()
    }

    private companion object {
        const val LOOK_TEST_TIMEOUT_NS = 12_000_000_000L
        const val LOOK_TEST_INTERVAL_MS = 350L
        const val LOOK_TEST_NODES = 5
        const val EYE_TOLERANCE_MM = 1.0
        const val CHARACTER_POLL_MS = 2000L
        val PREDICT_STEPS = listOf(100, 60, 0, 140)
        val LAG_STEPS = listOf(0, 15, 30, 45)
        val SMOOTH_STEPS = listOf(100, 60, 180)
        fun mm(v: Double) = String.format(java.util.Locale.US, "%.1f", v)
    }
}
