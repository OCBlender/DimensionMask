// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

import kotlin.math.sqrt
import kotlin.math.pow
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.pico.spatial.ml.sample.perception.CaptureTimeAligner
import com.pico.spatial.ml.sample.perception.StagePoseHistory
import com.pico.spatial.ml.sample.perception.StageRegistration
import com.pico.spatial.ml.securemr.SpatialMLInstance
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Owns one inference coroutine and one terminally completed frame at a time. Camera images stay in
 * the service. The app reads pose/mesh packets and registers them at exposure time.
 */
class FaceLandmarkerRunner(
    context: Context,
    private val backend: Int,
    private val poses: StagePoseHistory,
    private val calibrationProfile: FaceCalibrationProfile = FaceCalibrationProfile.SERVICE,
) : AutoCloseable {
    private val appContext = context.applicationContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mutableFrame = MutableStateFlow<FaceFrame?>(null)
    val frame = mutableFrame.asStateFlow()
    private val mutableStatus = MutableStateFlow("Initializing SpatialML…")
    val status = mutableStatus.asStateFlow()

    @Volatile private var selection = FaceOutputs.POSE_MESH

    fun setOutputs(outputs: FaceOutputs) {
        selection = outputs
    }

    @Volatile var paused = false
    private var active: Job? = null
    @Volatile private var instance: SpatialMLInstance? = null
    val depthConnection: SpatialMLInstance? get() = instance?.takeIf { it.ready }
    private var currentProfile = calibrationProfile
    private var route = "准备"
    private val statsFlow = MutableStateFlow("")
    val diagnostics = statsFlow.asStateFlow()
    private val readyFlow = MutableStateFlow(false)
    val inProgress = readyFlow.asStateFlow()

    // ---- Person segmentation for the body occluder (0.3.9) ----
    /** One segmented exposure, already registered: camera-frame plane -> Stage via [cameraToStage]. */
    class BodyMaskFrame(
        val sequence: Int,
        val captureSeconds: Double,
        val mask: FloatArray,
        val crop: BodyCrop.Crop,
        val intrinsics: FloatArray,
        val cameraToStage: FloatArray,
        val faceDepth: Double,
        val chinY: Double,
        val inferMillis: Long,
        /** Stage position of the registered face pose at this exposure. */
        val faceStage: FloatArray,
    )
    @Volatile var bodyEnabled = false
        set(value) {
            if (value) bodyStatusFlow.value = ""
            field = value
        }
    private val bodyFlow = MutableStateFlow<BodyMaskFrame?>(null)
    val body = bodyFlow.asStateFlow()
    private val bodyStatusFlow = MutableStateFlow("")
    val bodyStatus = bodyStatusFlow.asStateFlow()

    // ---- Capture-time alignment (0.3.9): see CaptureTimeAligner ----
    // Calibration state is kept per projection profile (0.3.12): the 0.3.10/0.3.11 values were
    // measured under the service intrinsics and must not leak into the measured profile.
    private val alignPrefs = appContext.getSharedPreferences("headlab.align", Context.MODE_PRIVATE)
    private fun key(name: String) = if (currentProfile == FaceCalibrationProfile.SERVICE) name else "$name.${currentProfile.name}"
    private val aligner = CaptureTimeAligner(0.0, 1.0)
    // ---- Distance (0.3.15) ----
    // The face's distance is single-camera distance x a slow two-camera ratio x the wearer's trim.
    // The motion-parallax search of 0.3.10 stays only for the service profile: on the measured
    // profile it wandered 0.73..1.07 within 40 s of the 0.3.14 wearing test, and its stored values
    // (depthScale/depthAuto) are deliberately not read any more.
    private val depthRatio = DepthRatio()
    @Volatile private var trim = 1.0
    @Volatile private var stereoNote = ""
    /** Session-only switch for an A/B look; two-camera distance is on at every launch. */
    @Volatile var stereoEnabled = true
        set(value) {
            field = value
            if (!value) synchronized(depthRatio) { depthRatio.reset() }
            stereoNote = ""
            alignFlow.value = alignText(null)
            diag("stereo_depth enabled=$value")
        }
    /** 0.3.16: camera requests in step with the 30 Hz camera, see [FramePacer]. Off = the 0.3.15 timing. */
    private val pacer = FramePacer()
    var pacingEnabled: Boolean
        get() = pacer.enabled
        set(value) { pacer.enabled = value }
    /** 0.3.16: do not ask for a result before one can be there. Off = ask every 2 ms from the start (0.3.15). */
    @Volatile var quietPoll = true
    /** 0.3.16: [FaceModelContract.CROP_DIRECT] on the first attempt. Off = the 0.3.15 crop model. */
    @Volatile var directCrop = true
    /** Debug: time the parts of a frame before tracking starts (needs no face). */
    @Volatile var timingProbe = false
    /** Debug: run the two-camera pipelines without a face, to time them on an unworn headset. */
    @Volatile var stereoProbe = false
    val stereoSupported get() = currentProfile.stereo != null
    private fun loadAlignment() {
        val service = currentProfile == FaceCalibrationProfile.SERVICE
        synchronized(aligner) {
            aligner.reset()
            aligner.restore(alignPrefs.getFloat(key("offset"), 0f).toDouble(), if (service) alignPrefs.getFloat(key("depthScale"), 1f).toDouble() else 1.0)
            aligner.depthAuto = service
        }
        trim = alignPrefs.getFloat(key(TRIM_KEY), 1f).toDouble().takeIf { it.isFinite() }?.coerceIn(TRIM_MIN, TRIM_MAX) ?: 1.0
        synchronized(depthRatio) { depthRatio.reset() }
        stereoNote = ""
        alignFlow.value = alignText(null)
    }
    private fun stereoRatio() = if (stereoEnabled && stereoSupported) synchronized(depthRatio) { depthRatio.shown } else 1.0
    /** Factor applied to the single-camera distance of the face, along its viewing ray. */
    val depthScale get() = trim * stereoRatio() * (if (currentProfile == FaceCalibrationProfile.SERVICE) synchronized(aligner) { aligner.depthScale } else 1.0)
    fun nudgeDepthScale(step: Double) {
        trim = (trim + step).coerceIn(TRIM_MIN, TRIM_MAX)
        alignPrefs.edit().putFloat(key(TRIM_KEY), trim.toFloat()).apply()
        alignFlow.value = alignText(null)
        diag("depth_trim value=${"%.3f".format(trim)} total=${"%.3f".format(depthScale)}")
    }
    /**
     * When false the measured corrections are still estimated and logged but not applied. 0.3.11:
     * always on at launch; the switch is only for an A/B look within one session (a persisted "off"
     * silently disabled every correction in the 0.3.10 wearer test).
     */
    @Volatile var alignEnabled = true
        set(value) {
            field = value
            alignFlow.value = alignText(null)
            Log.i(TAG, "time_align enabled=$value")
        }
    private val alignFlow = MutableStateFlow(alignText(null))
    val alignment = alignFlow.asStateFlow()
    init { loadAlignment() }
    fun resetAlignment() {
        synchronized(aligner) { aligner.reset(); aligner.depthAuto = currentProfile == FaceCalibrationProfile.SERVICE }
        trim = 1.0
        synchronized(depthRatio) { depthRatio.reset() }
        alignPrefs.edit().putFloat(key("offset"), 0f).putFloat(key("depthScale"), 1f).remove(key("depthAuto")).remove(key(TRIM_KEY)).apply()
        alignFlow.value = alignText(null)
        diag("time_align reset")
    }
    private fun alignText(e: CaptureTimeAligner.Estimate?): String {
        val (offset, count) = synchronized(aligner) { aligner.offset to aligner.acceptedCount }
        val ms = (offset * 1000).roundToIntSafe()
        val head = (if (alignEnabled) "空间校准已应用：" else "空间校准已关（仅测量）：") +
            "时间 ${if (ms >= 0) "+" else ""}$ms ms（$count 次）"
        val (ratio, measured) = synchronized(depthRatio) { depthRatio.value to depthRatio.samples }
        val source = when {
            !stereoSupported -> "单目"
            !stereoEnabled -> "双目测距已关"
            stereoNote.isNotEmpty() -> stereoNote
            measured == 0 -> "双目测距等待人脸"
            else -> "双目测距 ${"%.3f".format(ratio)}"
        }
        val depth = "距离 ×${"%.2f".format(depthScale)}（$source${if (trim != 1.0) " · 手动 ×${"%.2f".format(trim)}" else ""}）"
        return if (e == null) "$head · $depth"
        else "$head · $depth\n时间对齐最近：${if (e.accepted) "采纳" else "未采纳"} ${(e.offset * 1000).roundToIntSafe()} ms，" +
            "头动 ${e.hmdDegrees.roundToIntSafe()}°，脸扫过 ${e.sweepDegrees.roundToIntSafe()}°，残差 ${e.residualAtStartMm.roundToIntSafe()}→${e.residualMm.roundToIntSafe()} mm"
    }
    // Numeric diagnostics also go to files/headlab-diag.log (logcat rotates within minutes on this
    // device). Only poses/intrinsics/offsets, never images. Rotates at 4 MB.
    private val diagFile = java.io.File(appContext.filesDir, "headlab-diag.log")
    private val recorder = TrackRecorder(java.io.File(appContext.filesDir, "headlab-track.csv"))
    private fun diag(message: String) {
        Log.i(TAG, message)
        runCatching {
            if (diagFile.length() > 4_000_000L) diagFile.renameTo(java.io.File(appContext.filesDir, "headlab-diag.1.log"))
            diagFile.appendText("${java.text.SimpleDateFormat("MM-dd HH:mm:ss.SSS", java.util.Locale.US).format(java.util.Date())} $message\n")
        }
    }
    /** Numeric lines from the display side (expression statistics, prediction) into the same log. */
    fun note(message: String) = diag(message)
    /** 0.3.14 user setting, see [FacePoseMeshStabilizer.response]. */
    @Volatile var response = 1.0
        set(value) { field = value; diag("stabilizer_response value=$value") }
    private fun Double.roundToIntSafe() = if (isFinite()) kotlin.math.round(this).toInt() else 0

    val profile get() = currentProfile
    fun start(cpuOnly: Boolean = false, profile: FaceCalibrationProfile? = null, probe: Boolean = false) {
        if (readyFlow.value || !scope.isActive) return
        val prior = active
        readyFlow.value = true
        statsFlow.value = ""
        mutableStatus.value = if (probe) "自检模型（不提交相机任务）" else "准备追踪"
        active = scope.launch {
            var graph: FaceLandmarkerGraph? = null
            var usedInference = backend
            var stereoCheck = "无双目"
            try {
                prior?.cancelAndJoin()
                currentProfile = profile ?: calibrationProfile
                loadAlignment()
                if (!probe) {
                    mutableStatus.value = "等待头显定位，请戴好头显"
                    withTimeout(12_000) { while (!poses.ready) delay(50) }
                    delay(1_500)
                }
                mutableStatus.value = "连接 SpatialML"
                val connection = SpatialMLInstance.create(appContext)
                instance = connection
                withTimeout(12_000) { while (!connection.ready) delay(50) }
                delay(600)
                val offline = probe && java.io.File(appContext.filesDir, "fixture-full.rgb").length() == 3248L*2464*3 &&
                    java.io.File(appContext.filesDir, "fixture-compact.rgb").length() == 336L*336*3
                val routes = if (cpuOnly) listOf(0 to 0, 0 to 0) else listOf(0 to backend, 0 to backend, 0 to 0, 0 to 0, 1 to backend)
                for ((attempt, pair) in routes.withIndex()) {
                    val (prep, infer) = pair
                    usedInference = infer
                    // 0.3.16: the copy-free crop first; every retry uses the 0.3.15 one.
                    val crop = if (attempt == 0 && directCrop) FaceModelContract.CROP_DIRECT else FaceModelContract.CROP_COMPATIBLE
                    currentCoroutineContext().ensureActive()
                    route = "采样 ${if (prep == 0) "CPU" else "GPU"} / 推理 ${if (infer == 0) "CPU" else "NPU"}"
                    mutableStatus.value = "创建模型 · $route"
                    Log.i(TAG, "graph_attempt prep=$prep inference=$infer crop=$crop probe=$probe")
                    try {
                        graph = FaceLandmarkerGraph.create(appContext, infer, currentProfile, prep, offline, crop)
                        Log.i(TAG, "graph_ok prep=$prep inference=$infer crop=$crop probe=$probe")
                        if (offline) {
                            val good = testOffline(graph)
                            check(good >= 2) { "固定样图检出不足 $good/4" }
                            Log.i(TAG, "fixture_pass hits=$good route=$route")
                            stereoCheck = runCatching { testStereoOffline(graph) }
                                .onFailure { if (it is CancellationException) throw it; Log.w(TAG, "fixture_stereo_failed", it) }
                                .getOrDefault("双目自检出错")
                        }
                        break
                    } catch (e: CancellationException) { throw e }
                    catch (e: Exception) {
                        runCatching { graph?.close() }; graph = null
                        Log.w(TAG, "graph_failed prep=$prep inference=$infer crop=$crop", e)
                        if (attempt == routes.lastIndex) throw e
                        delay(950)
                    }
                }
                val ready = checkNotNull(graph)
                if (probe) {
                    mutableStatus.value = if (offline) "模型自检通过 · 固定样图 · $stereoCheck · $route" else "模型自检通过 · 仅建图 · $route"
                    return@launch
                }
                mutableStatus.value = "相机初始化 · $route"
                val optical = initializeCamera(ready)
                check(connection.ready)
                if (timingProbe) profileStages(ready, usedInference)
                diag("pipeline_ready profile=$currentProfile $route crop=${ready.cropModel} paced=${pacer.enabled} offset_ms=${"%.1f".format(synchronized(aligner) { aligner.offset } * 1000)} trim=${"%.3f".format(trim)} " +
                    "stereo=${ready.stereoAvailable} stereo_on=$stereoEnabled applied=$alignEnabled")
                track(ready, optical)
            } catch (cancel: CancellationException) {
                currentCoroutineContext().ensureActive()
                fail("${mutableStatus.value} 超时，请重试", cancel)
            } catch (error: Exception) {
                fail("${mutableStatus.value} · ${error.message ?: error.javaClass.simpleName}", error)
            } finally {
                withContext(NonCancellable + Dispatchers.Default) { runCatching { graph?.close() } }
                instance = null
                recorder.close()
                mutableFrame.value = null
                bodyFlow.value = null
                readyFlow.value = false
                Log.i(TAG, "runner_stopped probe=$probe")
            }
        }
    }

    private suspend fun testOffline(g:FaceLandmarkerGraph): Int {
        g.setupOfflineTest()
        var hits = 0
        var roi: FloatArray? = null
        for (seq in 1..4) {
            val mode = if (seq == 3) FaceOutputs.POSE_MESH else FaceOutputs.ALL
            val crop = roi?.let(BodyCrop::crop)
            g.submit(seq,(seq-1)/30f,seq < 3 || hits == 0,mode,
                crop?.let { BodyCrop.affine(it, currentProfile.imageTransform) })
            val result = withTimeout(6000) {
                readCompletedFaceResult(seq, { g.resultComplete(seq) }, read = g::readResult)
            }
            val f = FaceOutputPacket.decode(result,mode,System.nanoTime()*1e-9)
            if (g.submittedBody && crop != null) {
                val t0 = System.nanoTime()
                withTimeout(6000) { while (!g.bodyComplete(seq)) delay(2) }
                val mask = g.readBody()
                val face = if (f.hasFace && mode.mesh) BodyCrop.faceInCamera(f.vertices, f.captureCameraPose, f.intrinsics) else null
                val idx = IntArray(BodyCrop.GRID * BodyCrop.GRID * 6)
                val cells = BodyCrop.cells(mask, crop, face?.chinY ?: Double.NEGATIVE_INFINITY, .5f, idx)
                Log.i(TAG, "fixture_body seq=$seq mean=${"%.3f".format(mask.average())} person=${mask.count { it > .5f }} " +
                    "below_chin=$cells crop=${crop.x0.toInt()},${crop.y0.toInt()},${crop.size.toInt()} " +
                    "chin=${face?.chinY?.toInt()} depth_m=${face?.medianDepth?.let { "%.3f".format(it) }} " +
                    "reproj=${face?.let { "%.1f,%.1f".format(it.centreX - f.roi[0], it.centreY - f.roi[1]) }} waitMs=${(System.nanoTime() - t0) / 1_000_000}")
                // Public MediaPipe fixture portrait only; never written for camera frames.
                if (seq == 4) runCatching {
                    java.io.File(appContext.filesDir, "body-mask-fixture.pgm").outputStream().use { out ->
                        out.write("P5 ${BodyCrop.GRID} ${BodyCrop.GRID} 255\n".toByteArray())
                        out.write(ByteArray(mask.size) { (mask[it].coerceIn(0f, 1f) * 255).toInt().toByte() })
                    }
                }
            }
            if (f.hasFace && f.roi.size == 4) roi = f.roi
            if (f.hasFace && f.freshCameraFrame) {
                FacePoseTransform.decompose(f.pose)
                check(f.vertices.size == 1434 && f.vertices.all(Float::isFinite))
                if (mode == FaceOutputs.ALL) check(f.blendshapes.size == 52 && f.blendshapes.all(Float::isFinite))
                hits++
            }
            Log.i(TAG, "fixture_frame seq=$seq valid=${f.hasFace} fresh=${f.freshCameraFrame} points=${f.vertices.size/3} expr=${f.blendshapes.size}")
        }
        return hits
    }

    /**
     * Two-camera self-check without a camera or a person: the right image is the fixture moved left by
     * a known number of pixels, so the measured disparity must equal that shift, also when the right
     * crop is placed for a different (wrong) expectation.
     */
    private suspend fun testStereoOffline(g: FaceLandmarkerGraph): String {
        val geometry = currentProfile.stereo
        if (geometry == null || !g.stereoAvailable) { Log.i(TAG, "fixture_stereo unavailable profile=$currentProfile"); return "无双目" }
        val width = 3248; val height = 2464
        val affine = g.readSampleAffine()
        check(StereoDepth.usable(affine)) { "sample affine ${affine.joinToString()}" }
        val left = java.io.File(appContext.filesDir, "fixture-full.rgb").readBytes()
        val right = ByteArray(left.size)
        var passed = 0
        val cases = listOf(240 to 240.0, 240 to 200.0, 120 to 150.0, 480 to 420.0)
        for ((shift, expected) in cases) {
            right.fill(0)
            for (row in 0 until height) System.arraycopy(left, (row * width + shift) * 3, right, row * width * 3, (width - shift) * 3)
            g.setStereoFixture(left, right)
            val t0 = System.nanoTime()
            g.submitStereo(affine, StereoDepth.rightAffine(affine, expected))
            withTimeout(10_000) { while (!g.stereoDone()) delay(2) }
            val ms = (System.nanoTime() - t0) / 1_000_000
            val marks = g.readStereo()
            val m = StereoDepth.measure(marks.left, marks.right, affine, expected, geometry)
            // A crop placed off by e pixels may cost a few percent of e; the next run is placed from the result.
            val ok = m != null && m.valid && kotlin.math.abs(m.disparity - shift) < 1.0 + .1 * kotlin.math.abs(shift - expected) && kotlin.math.abs(m.vertical) < 2.0 &&
                marks.presenceLeft > 0f && marks.presenceRight > 0f
            if (ok) passed++
            Log.i(TAG, "fixture_stereo shift=$shift placed_for=$expected measured=${m?.let { "%.2f".format(it.disparity) }} " +
                "vertical=${m?.let { "%.2f".format(it.vertical) }} spread=${m?.let { "%.2f".format(it.spread) }} valid=${m?.valid} " +
                "depth_m=${m?.let { "%.3f".format(it.depth) }} presence=${"%.1f".format(marks.presenceLeft)},${"%.1f".format(marks.presenceRight)} " +
                "ms=$ms ok=$ok affine=${affine.joinToString(",") { "%.4f".format(it) }}")
        }
        Log.i(TAG, "fixture_stereo_result passed=$passed of=${cases.size}")
        return "双目 $passed/${cases.size}"
    }

    /** Debug-only (0.3.12): one stereo VST exposure with its calibration; never while tracking. */
    suspend fun captureCalibration(width: Int, height: Int): CalibrationProbe.Shot? {
        if (readyFlow.value) return null
        readyFlow.value = true
        return try {
            withContext(Dispatchers.Default) {
                val connection = SpatialMLInstance.create(appContext)
                withTimeout(12_000) { while (!connection.ready) delay(50) }
                delay(600)
                var shot: CalibrationProbe.Shot? = null
                for (attempt in 0..2) {
                    try { shot = CalibrationProbe(appContext).capture(width, height); break }
                    catch (e: CancellationException) { throw e }
                    catch (e: Exception) { Log.w(TAG, "calib_capture_failed attempt=$attempt", e); delay(950) }
                }
                shot
            }
        } finally {
            readyFlow.value = false
        }
    }

    fun stop() { active?.cancel() }
    private suspend fun initializeCamera(graph: FaceLandmarkerGraph): FloatArray {
        mutableStatus.value = "Initializing camera calibration…"
        graph.submitCameraInitialization()
        withTimeout(15_000) { while (!graph.cameraInitializationComplete()) delay(2) }
        return graph.readInitializedCameraToHead().also {
            Log.i(
                TAG,
                "camera_to_head_calibration source=initialize",
            )
        }
    }

    /** Debug: wall time of the first N parts of a frame, each run [repeats] times. Result in the diag log. */
    private suspend fun profileStages(graph: FaceLandmarkerGraph, backendUsed: Int, repeats: Int = 16) {
        runCatching { graph.buildStages(backendUsed) }.onFailure { if (it is CancellationException) throw it; Log.w(TAG, "stage_profile unavailable", it); return }
        val names = listOf("camera", "camera+roi", "+crop", "+crop+landmarks", "+pose_fit", "+expressions", "+pack")
        var sequence = 900_000
        // Back to back, then with the pause a camera-paced loop has between frames (does idling slow the next run?).
        for (gap in longArrayOf(0, 13)) {
        val medians = ArrayList<String>()
        for (stage in names.indices) {
            val times = ArrayList<Double>()
            for (i in 0 until repeats + 3) {
                if (gap > 0) delay(gap)
                val t0 = System.nanoTime()
                if (!graph.submitStage(stage, ++sequence, 0f)) break
                val ok = withTimeoutOrNull(4_000) { while (!graph.stageDone()) delay(1); true } ?: false
                if (!ok) { diag("stage_profile timeout stage=$stage"); return }
                if (i >= 3) times.add((System.nanoTime() - t0) / 1e6)
            }
            if (times.isEmpty()) { medians.add("${names[stage]}=n/a"); continue }
            times.sort()
            medians.add("${names[stage]}=${"%.1f".format(times[times.size / 2])}(${"%.1f".format(times.first())}..${"%.1f".format(times[times.size * 9 / 10])})")
        }
        diag("stage_profile gap_ms=$gap ms median(min..p90) $route ${medians.joinToString(" ")}")
        }
    }

    private suspend fun track(graph: FaceLandmarkerGraph, optical: FloatArray) {
        recorder.open()
        val origin = SystemClock.elapsedRealtime()
        var sequence = 0
        var acquire = true
        var lastCapture = Double.NEGATIVE_INFINITY
        var lastFreshAt = origin
        val stabilizer = FacePoseMeshStabilizer()
        var misses = 0
        var detected = 0
        var registered = 0
        var lastReport = 0L
        var lastAlign = 0L
        var geometryLogs = 0
        var bodyRoi: FloatArray? = null
        var lastBody = -100
        var bodyFrames = 0
        var bodyReport = 0L
        bodyFlow.value = null
        val geometry = currentProfile.stereo
        var stereoRun: StereoRun? = null
        var stereoWait = 0
        var stereoHint: Double? = null
        var stereoIdentity = Float.NaN
        var stereoRuns = 0
        var stereoUsed = 0
        var stereoReport = 0L
        var stereoClock = System.nanoTime()
        val timing = List(4) { ArrayList<Double>() }
        var lastSubmit = 0L
        var lastTiming = 0L
        val trace = ArrayList<String>()
        val quickest = ArrayDeque<Double>()
        var latencyMs = 0.0
        pacer.reset()
        lastStereoDepth = 0.0
        synchronized(aligner) { aligner.clearSamples() }
        while (currentCoroutineContext().isActive) {
            if (paused) {
                mutableFrame.value = null
                mutableStatus.value = "Paused"
                acquire = true
                stabilizer.reset()
                lastFreshAt = SystemClock.elapsedRealtime()
                misses = 0
                pacer.reset()
                delay(50)
                continue
            }
            sequence++
            val selected = selection
            val bodyCrop =
                if (bodyEnabled && graph.bodyAvailable && selected.mesh && sequence - lastBody >= BODY_EVERY)
                    bodyRoi?.let(BodyCrop::crop)
                else null
            if (!bodyEnabled && bodyFlow.value != null) bodyFlow.value = null
            // 0.3.16: wait for the next camera image instead of fetching the previous one again.
            val wait = pacer.waitBefore(System.nanoTime() * 1e-9)
            if (wait > 0.0) delay(Math.round(wait * 1000).coerceAtLeast(1L))
            val requestedAt = System.nanoTime()
            graph.submit(
                sequence,
                (SystemClock.elapsedRealtime() - origin) / 1000f,
                acquire,
                selected,
                bodyCrop?.let { BodyCrop.affine(it, currentProfile.imageTransform) },
            )
            val submittedAt = System.nanoTime()
            // 0.3.16: no result can be there before the quickest recent pass minus a margin; asking the
            // service every 2 ms from the start only takes CPU time from the pass itself.
            if (quietPoll && quickest.size >= 8) {
                val sleep = (quickest.min() - POLL_MARGIN_MS).toLong()
                if (sleep >= 2) delay(sleep)
            }
            // Read early pose independently, but keep this capture's tensors owned until terminal
            // completion.
            if (graph.submittedEarlyPose) {
                val early =
                    readFrame(
                        sequence,
                        FaceOutputs.POSE,
                        { graph.poseComplete(sequence) },
                        graph::readPoseResult,
                        if (quietPoll) 1 else 2,
                    )
                if (early.hasFace && early.freshCameraFrame && early.captureSeconds > lastCapture)
                    register(early, optical, stabilizer)?.let {
                        if (!paused && selected == selection) mutableFrame.value = it
                    }
            }
            val earlyAt = System.nanoTime()
            if (quickest.size >= POLL_WINDOW) quickest.removeFirst()
            quickest.addLast((earlyAt - submittedAt) / 1e6)
            val raw =
                readFrame(sequence, selected, { graph.resultComplete(sequence) }, graph::readResult, if (quietPoll) 1 else 2)
            pacer.report(requestedAt * 1e-9, raw.captureSeconds, raw.freshCameraFrame)
            val age = System.nanoTime() * 1e-9 - raw.captureSeconds
            if (raw.freshCameraFrame && age in 0.0..1.0) {
                latencyMs = if (latencyMs == 0.0) age * 1000 else latencyMs + .1 * (age * 1000 - latencyMs)
                // 0.3.16: where a frame's age comes from. stale = exposure -> our request (camera side),
                // early/full = request -> pose / all results (our pipeline), period = request to request.
                timing[0].add((submittedAt * 1e-9 - raw.captureSeconds) * 1000)
                timing[1].add((earlyAt - submittedAt) / 1e6)
                timing[2].add((System.nanoTime() - submittedAt) / 1e6)
                if (lastSubmit != 0L) timing[3].add((submittedAt - lastSubmit) / 1e6)
            }
            lastSubmit = submittedAt
            if (timingProbe && trace.size < 400) {
                trace.add("%.2f,%.2f,%d,%.2f,%.2f,%d,%.2f,%.2f".format(submittedAt / 1e6 % 1e7, raw.captureSeconds * 1000 % 1e7,
                    if (raw.freshCameraFrame) 1 else 0, (earlyAt - submittedAt) / 1e6, (System.nanoTime() - submittedAt) / 1e6, if (raw.hasFace) 1 else 0,
                    wait * 1000, pacer.offset * 1000))
                if (trace.size == 400) runCatching {
                    java.io.File(appContext.filesDir, "headlab-timing.csv").writeText("# submit_ms,capture_ms,fresh,early_ms,full_ms,face,wait_ms,pace_ms\n" + trace.joinToString("\n"))
                    diag("timing_trace written passes=${trace.size}")
                }
            }
            if (raw.captureSeconds > lastCapture && age in -.1..2.0) {
                if (lastCapture == Double.NEGATIVE_INFINITY) {
                    Log.i(TAG, "camera_stream_ready seq=$sequence capture=${raw.captureSeconds}")
                    diag("camera_geometry service_K=${graph.readServiceIntrinsics().joinToString(",") { "%.2f".format(it) }} " +
                        "optical=${optical.joinToString(",") { "%.4f".format(it) }} capture_pose=${raw.captureCameraPose.joinToString(",") { "%.4f".format(it) }} " +
                        "profile=$currentProfile")
                }
                lastCapture = raw.captureSeconds
                lastFreshAt = SystemClock.elapsedRealtime()
            }
            check(SystemClock.elapsedRealtime() - lastFreshAt < 3_000) {
                "Camera stream stopped supplying fresh frames. Retry camera capture."
            }
            val presented = register(raw, optical, stabilizer, sample = true)
            bodyRoi = if (raw.hasFace && raw.freshCameraFrame && raw.roi.size == 4) raw.roi else null
            // 0.3.13: publish the face before waiting for the person mask of the same exposure;
            // every third frame used to reach the display 11-36 ms later than the others.
            mutableFrame.value = if (paused || selected != selection) null else presented
            if (graph.submittedBody && bodyCrop != null) {
                lastBody = sequence
                val ok = withTimeoutOrNull(3_000) { while (!graph.bodyComplete(sequence)) delay(2); true } ?: false
                if (!ok) {
                    bodyEnabled = false
                    bodyFlow.value = null
                    bodyStatusFlow.value = "人像分割超时，已关闭"
                    Log.w(TAG, "body_timeout seq=$sequence")
                } else {
                    val inferMs = (System.nanoTime() - submittedAt) / 1_000_000
                    val published = publishBody(raw, graph.readBody(), bodyCrop, optical, inferMs)
                    bodyFrames++
                    val nowMs = SystemClock.elapsedRealtime()
                    if (nowMs - bodyReport >= 2_000) {
                        bodyReport = nowMs
                        diag("body_frame seq=$sequence published=${published != null} total=$bodyFrames ms=$inferMs " +
                            "chin=${published?.chinY?.toInt()} depth_m=${published?.faceDepth?.let { "%.3f".format(it) }} " +
                            "person=${published?.mask?.count { it > .5f }}")
                    }
                }
            }
            if (paused || selected != selection) mutableFrame.value = null
            mutableStatus.value =
                when {
                    paused -> "Paused"
                    raw.hasFace && presented == null -> "已检出人脸，等待匹配头显姿态"
                    presented?.hasFace == true -> "检测到人脸"
                    else -> "相机工作中 · 正在找脸"
                }
            val found = raw.hasFace && raw.freshCameraFrame
            if (found && raw.outputs.mesh && (geometryLogs < 3 || sequence % 30 == 0)) {
                geometryLogs++
                val cam = BodyCrop.faceInCamera(raw.vertices, raw.captureCameraPose, raw.intrinsics)
                diag("face_geometry seq=$sequence roi=${raw.roi.joinToString(",") { "%.1f".format(it) }} " +
                    "K=${raw.intrinsics.joinToString(",") { "%.1f".format(it) }} " +
                    "reproj=${cam?.let { "%.1f,%.1f".format(it.centreX, it.centreY) }} depth_m=${cam?.let { "%.3f".format(it.medianDepth) }} " +
                    "stage=${presented?.let { "%.3f,%.3f,%.3f".format(it.pose[3], it.pose[7], it.pose[11]) }}")
            }
            if (found) detected++
            if (found && presented != null) registered++
            misses = if (found) 0 else misses + 1
            // ---- Two-camera distance (0.3.15): beside the tracking frames, never in their way ----
            if (geometry != null && graph.stereoAvailable) {
                val mono =
                    if (found && raw.outputs.mesh) BodyCrop.faceInCamera(raw.vertices, raw.captureCameraPose, raw.intrinsics)?.medianDepth
                    else null
                if (found && raw.trackingIdentity != stereoIdentity) {
                    stereoIdentity = raw.trackingIdentity
                    synchronized(depthRatio) { depthRatio.relax() }
                    stereoHint = null
                }
                if (misses == 15) synchronized(depthRatio) { depthRatio.relax() }
                lastStereoDepth = 0.0
                val loopNanos = System.nanoTime()
                synchronized(depthRatio) { depthRatio.advance((loopNanos - stereoClock) * 1e-9) }
                stereoClock = loopNanos
                val running = stereoRun
                if (running != null && graph.stereoDone()) {
                    stereoRun = null
                    stereoRuns++
                    val marks = graph.readStereo()
                    val ms = (System.nanoTime() - running.startedNanos) / 1_000_000
                    val m = StereoDepth.measure(marks.left, marks.right, running.affine, running.shift, geometry)
                    val present = marks.presenceLeft > 0f && marks.presenceRight > 0f
                    val steady = mono != null && running.mono > 0 && kotlin.math.abs(mono / running.mono - 1) < STEREO_STEADY
                    var used = false
                    if (m != null && present && steady && mono != null) {
                        val reference = (mono + running.mono) / 2
                        if (m.valid) {
                            used = stereoEnabled && synchronized(depthRatio) { depthRatio.offer(m.depth, reference) }
                            if (used) { stereoUsed++; lastStereoDepth = m.depth; stereoNote = "" }
                        } else if (m.consistent) {
                            // Right face, but the right crop was placed too far off: place the next one from this result.
                            stereoHint = (m.depth / reference).takeIf { it in DepthRatio.MIN..DepthRatio.MAX }
                        }
                    }
                    val nowMs = SystemClock.elapsedRealtime()
                    if (stereoRuns <= 12 || nowMs - stereoReport >= 1_000) {
                        stereoReport = nowMs
                        val (value, count) = synchronized(depthRatio) { depthRatio.value to depthRatio.samples }
                        diag("stereo_depth seq=$sequence from=${running.sequence} ms=$ms disparity=${m?.let { "%.1f".format(it.disparity) }} placed=${"%.1f".format(running.shift)} crop=${"%.0f".format(StereoDepth.cropSide(running.affine))} " +
                            "vertical=${m?.let { "%.2f".format(it.vertical) }} spread=${m?.let { "%.2f".format(it.spread) }} " +
                            "presence=${"%.1f".format(marks.presenceLeft)},${"%.1f".format(marks.presenceRight)} stereo_m=${m?.let { "%.3f".format(it.depth) }} " +
                            "mono_m=${"%.3f".format(running.mono)},${mono?.let { "%.3f".format(it) }} valid=${m?.valid} steady=$steady used=$used " +
                            "ratio=${"%.3f".format(value)} samples=$count runs=$stereoRuns accepted=$stereoUsed")
                        alignFlow.value = alignText(null)
                    }
                } else if (running != null && System.nanoTime() - running.startedNanos > STEREO_TIMEOUT_NANOS) {
                    stereoRun = null
                    graph.abandonStereo()
                    synchronized(depthRatio) { depthRatio.relax() }
                    stereoNote = "双目测距超时，本次追踪改用单目"
                    diag("stereo_depth timeout seq=$sequence from=${running.sequence}")
                    alignFlow.value = alignText(null)
                }
                val wanted = (stereoEnabled && mono != null && presented != null) || (stereoProbe && !found)
                if (wanted && stereoRun == null && graph.stereoAvailable && !graph.stereoPending) {
                    val every = if (synchronized(depthRatio) { depthRatio.settled }) STEREO_EVERY else STEREO_EVERY_FIRST
                    if (++stereoWait >= every) {
                        stereoWait = 0
                        val affine = if (mono != null) graph.readSampleAffine() else PROBE_AFFINE
                        if (StereoDepth.usable(affine)) {
                            val shift = StereoDepth.disparity(geometry, (mono ?: 1.0) * (stereoHint ?: synchronized(depthRatio) { depthRatio.value }))
                            stereoHint = null
                            try {
                                graph.submitStereo(affine, StereoDepth.rightAffine(affine, shift))
                                stereoRun = StereoRun(affine, shift, mono ?: 0.0, System.nanoTime(), sequence)
                            } catch (e: CancellationException) { throw e }
                            catch (e: Exception) {
                                graph.abandonStereo()
                                stereoNote = "双目测距不可用，本次追踪改用单目"
                                Log.w(TAG, "stereo_submit_failed", e)
                                diag("stereo_depth submit_failed ${e.message}")
                            }
                        }
                    }
                }
            }
            acquire = raw.needsDetection || misses >= 3
            val now = SystemClock.elapsedRealtime()
            if (now - lastAlign >= 500) {
                lastAlign = now
                val before = synchronized(aligner) { aligner.offset }
                val e = synchronized(aligner) { aligner.estimate(poses::atCapture) }
                if (e != null) {
                    val after = synchronized(aligner) { aligner.offset }
                    val scaleAfter = synchronized(aligner) { aligner.depthScale }
                    if (e.accepted || now - lastReport >= 1000)
                        diag("time_align est_ms=${"%.1f".format(e.offset * 1000)} accepted=${e.accepted} " +
                            "contrast=${"%.2f".format(e.contrast)} resid_mm=${"%.1f".format(e.residualMm)} " +
                            "resid_start_mm=${"%.1f".format(e.residualAtStartMm)} hmd_deg=${"%.1f".format(e.hmdDegrees)} " +
                            "hmd_cm=${"%.1f".format(e.hmdCentimetres)} sweep_deg=${"%.1f".format(e.sweepDegrees)} " +
                            "scale_est=${"%.3f".format(e.depthScale)} scale_contrast=${"%.2f".format(e.depthContrast)} scale_ok=${e.depthAccepted} " +
                            "frames=${e.frames} offset_ms=${"%.1f".format(after * 1000)} scale=${"%.3f".format(scaleAfter)} applied=$alignEnabled")
                    if (after != before) alignPrefs.edit().putFloat(key("offset"), after.toFloat()).apply()
                    if (e.depthAccepted) alignPrefs.edit().putFloat(key("depthScale"), scaleAfter.toFloat()).apply()
                    alignFlow.value = alignText(e)
                }
            }
            if (now - lastTiming >= 2000 && timing[2].size >= 10) {
                lastTiming = now
                fun mid(v: ArrayList<Double>) = if (v.isEmpty()) "-" else "%.1f".format(v.sorted()[v.size / 2])
                diag("frame_timing stale_ms=${mid(timing[0])} early_ms=${mid(timing[1])} full_ms=${mid(timing[2])} period_ms=${mid(timing[3])} " +
                    "frames=${timing[2].size} tracked=$found early_pose=${graph.submittedEarlyPose} body=${bodyEnabled} mode=$selected " +
                    "paced=${pacer.enabled} pace_ms=${"%.1f".format(pacer.offset * 1000)} on_time=${pacer.onTime} too_early=${pacer.tooEarly} unpaced=${pacer.unpaced} pauses=${pacer.pauses}")
                timing.forEach { it.clear() }
            }
            if (now - lastReport >= 1000) {
                lastReport = now
                statsFlow.value = "$route · 累计 帧 $sequence / 检出 $detected / 配准 $registered" +
                    if (latencyMs > 0) " · 拍摄到出姿态 ${latencyMs.toInt()} ms" else ""
                Log.i(TAG, "live_summary seq=$sequence found=$detected registered=$registered mode=$selected")
            }
            if (sequence == 1 || sequence % 100 == 0)
                Log.i(
                    TAG,
                    "face_frame seq=$sequence detected=${raw.hasFace} registered=${presented != null} capture_fresh=${raw.freshCameraFrame} capture=${raw.captureSeconds}",
                )
            yield()
        }
    }

    private class StereoRun(val affine: FloatArray, val shift: Double, val mono: Double, val startedNanos: Long, val sequence: Int)
    /** Two-camera distance of the latest accepted measurement, for the track recorder; 0 = none this frame. */
    @Volatile private var lastStereoDepth = 0.0

    private suspend fun readFrame(
        sequence: Int,
        outputs: FaceOutputs,
        complete: () -> Boolean,
        read: () -> FloatArray,
        poll: Long = 2,
    ): FaceFrame {
        val packet =
            withTimeout(15_000) { readCompletedFaceResult(sequence, complete, poll, read) }
        return FaceOutputPacket.decode(packet, outputs, System.nanoTime() * 1e-9)
    }

    private fun register(
        raw: FaceFrame,
        optical: FloatArray,
        stabilizer: FacePoseMeshStabilizer,
        sample: Boolean = false,
    ): FaceFrame? {
        // A missing historical pose withholds presentation; never substitute the current pose.
        val offset = if (alignEnabled) synchronized(aligner) { aligner.offset } else 0.0
        val scale = if (alignEnabled) depthScale else 1.0
        val head = poses.atCapture(raw.captureSeconds + offset) ?: return null
        var stage =
            raw.inStage(currentProfile.serviceToStage(head, optical, raw.captureCameraPose))
        if (stage.hasFace) {
            val camera = cameraPoint(raw) ?: return null
            val hmdFromCamera = currentProfile.hmdFromCamera(optical)
            if (sample && stage.freshCameraFrame) synchronized(aligner) { aligner.add(raw.captureSeconds, camera, hmdFromCamera) }
        }
        return if (stage.hasFace && stage.freshCameraFrame) {
            val cameraToStage = StageRegistration.multiply(head, currentProfile.hmdFromCamera(optical))
            // 0.3.15: the distance factor acts along the viewing ray (p' = scale * p in the camera
            // frame), after the filter, so filter and factor never disagree about where the head is.
            // Up to 0.3.14 only camera z was scaled, which slid a face 10 degrees off axis sideways
            // by 1.5 cm at 0.91.
            val eye = floatArrayOf(cameraToStage[3], cameraToStage[7], cameraToStage[11])
            val ray = ViewerMotion.ray(cameraToStage, stage.pose)
            val distance = sqrt((0..2).sumOf { (stage.pose[it * 4 + 3] - cameraToStage[it * 4 + 3]).toDouble().pow(2) })
            val rate = ViewerMotion.rate(
                poses.atCapture(raw.captureSeconds + offset - ViewerMotion.SPAN),
                poses.atCapture(raw.captureSeconds + offset + ViewerMotion.SPAN),
                2 * ViewerMotion.SPAN, distance)
            stabilizer.response = response
            val filtered = stabilizer.update(stage.vertices, stage.pose, stage.captureSeconds, stage.trackingIdentity, currentProfile, ray, rate)
            stage.withPresentationGeometry(filtered).scaledAbout(eye, scale.toFloat()).copy(trust = stabilizer.lastTrust.toFloat()).also { shown ->
                recorder.add(raw.captureSeconds, raw.readbackSeconds, sample, offset, head, stage.copy(vertices = FloatArray(0)).scaledAbout(eye, scale.toFloat()).pose,
                    cameraPoint(raw) ?: DoubleArray(0), raw.roi, shown.pose, rate, scale, lastStereoDepth)
            }
        } else if (stage.hasFace && scale != 1.0) {
            val cameraToStage = StageRegistration.multiply(head, currentProfile.hmdFromCamera(optical))
            stage.scaledAbout(floatArrayOf(cameraToStage[3], cameraToStage[7], cameraToStage[11]), scale.toFloat())
        } else stage
    }

    /** Face anchor in the capture camera frame: inverse(captureCameraPose) * service-frame pose translation. */
    private fun cameraPoint(raw: FaceFrame): DoubleArray? {
        val toCamera = runCatching { StageRegistration.inverseRigid(raw.captureCameraPose) }.getOrNull() ?: return null
        val p = raw.pose
        return DoubleArray(3) { r ->
            (toCamera[r * 4 + 3] + toCamera[r * 4] * p[3] + toCamera[r * 4 + 1] * p[7] + toCamera[r * 4 + 2] * p[11]).toDouble()
        }.takeIf { it.all(Double::isFinite) && it[2] < -.05 }
    }

    /** Registers one person mask at its exposure; skipped without a measured face mesh or HMD pose. */
    private fun publishBody(raw: FaceFrame, mask: FloatArray, crop: BodyCrop.Crop, optical: FloatArray, inferMs: Long): BodyMaskFrame? {
        if (!raw.hasFace || !raw.freshCameraFrame || !raw.outputs.mesh || raw.intrinsics.size != 4 || !mask.all(Float::isFinite)) return null
        val face = BodyCrop.faceInCamera(raw.vertices, raw.captureCameraPose, raw.intrinsics) ?: return null
        val offset = if (alignEnabled) synchronized(aligner) { aligner.offset } else 0.0
        val scale = if (alignEnabled) depthScale else 1.0
        val head = poses.atCapture(raw.captureSeconds + offset) ?: return null
        val serviceToStage = currentProfile.serviceToStage(head, optical, raw.captureCameraPose)
        // Same distance correction as the face: the camera frame scaled about its origin.
        val depthCorrection = FloatArray(16) { if (it == 15) 1f else if (it % 5 == 0) scale.toFloat() else 0f }
        val cameraToStage = StageRegistration.multiply(StageRegistration.multiply(serviceToStage, raw.captureCameraPose), depthCorrection)
        val camera = cameraPoint(raw) ?: return null
        val faceStage = FloatArray(3) { r ->
            (cameraToStage[r * 4] * camera[0] + cameraToStage[r * 4 + 1] * camera[1] + cameraToStage[r * 4 + 2] * camera[2] + cameraToStage[r * 4 + 3]).toFloat()
        }
        val frame = BodyMaskFrame(
            raw.sequence, raw.captureSeconds, mask, crop, raw.intrinsics, cameraToStage,
            face.medianDepth, face.chinY, inferMs, faceStage,
        )
        bodyFlow.value = frame
        return frame
    }

    private fun fail(message: String, cause: Throwable) {
        mutableFrame.value = null
        mutableStatus.value = "SpatialML error: $message"
        Log.e(TAG, mutableStatus.value, cause)
    }

    override fun close() {
        scope.cancel()
    }

    companion object {
        const val TAG = "FaceLandmarker"
        /** Segment every Nth tracked frame (~10 Hz at 30 Hz tracking). */
        const val BODY_EVERY = 3
        /** Two-camera distance: every Nth tracked frame, more often until the ratio has settled. */
        const val POLL_MARGIN_MS = 3.0
        const val POLL_WINDOW = 60
        const val STEREO_EVERY = 10
        const val STEREO_EVERY_FIRST = 3
        /** Single-camera distance may change this much between the frames around a stereo exposure. */
        const val STEREO_STEADY = .03
        const val STEREO_TIMEOUT_NANOS = 2_000_000_000L
        const val TRIM_KEY = "depthTrim15"
        const val TRIM_MIN = .7
        const val TRIM_MAX = 1.3
        /** Centre 512-pixel crop, only to time the pipelines without a face. */
        val PROBE_AFFINE = floatArrayOf(.5f, 0f, -684f, 0f, .5f, -488f)
    }
}

/** Completion and packet sequence must both match before permitting another capture. */
suspend fun readCompletedFaceResult(
    sequence: Int,
    complete: () -> Boolean,
    pollMillis: Long = 2,
    read: () -> FloatArray,
): FloatArray {
    require(pollMillis in 1..10)
    while (!complete()) delay(pollMillis)
    var snapshot = read()
    while (snapshot[0] != sequence.toFloat()) {
        delay(pollMillis)
        snapshot = read()
    }
    return snapshot
}
