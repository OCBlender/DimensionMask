// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

import android.content.Context
import android.util.Log
import com.pico.spatial.ml.sample.facelandmarker.FaceModelContract.HEIGHT
import com.pico.spatial.ml.sample.facelandmarker.FaceModelContract.WIDTH
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession.Companion.ASSIGNMENT
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession.Companion.VST
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession.GraphPipeline
import com.pico.spatial.ml.sample.perception.SpatialMLGraphSession.GraphTensor
import com.pico.spatial.ml.sample.perception.StageRegistration

/**
 * One supported face graph: compact detection, tracked ROI, landmarks/fit, and short publication.
 * Build once. Initialize the camera before submission. Reuse storage only after terminal
 * completion.
 */
class FaceLandmarkerGraph
private constructor(
    private val context: Context,
    backend: Int,
    private val calibration: FaceCalibrationProfile,
    private val prepBackend: Int,
    offline: Boolean,
    private val session: SpatialMLGraphSession,
    /** CPU crop model, see [FaceModelContract.CROP_DIRECT]. */
    val cropModel: String,
) : AutoCloseable {
    private val testStamp = if (offline) session.globalTimestamp() else null
    private val command = session.global(1, 4)
    private val trackState = session.global(1, 24)
    private val roi = session.global(1, 6)
    private val affine = session.global(2, 3)
    private val sampleAffine = session.global(2, 3)
    private val frame = session.global(1, 6)
    private val intrinsics = session.global(3, 3)
    private val serviceIntrinsics = session.global(3, 3)
    private val cameraToHead = session.global(4, 4)
    private val cameraInitializationComplete = session.global(1, 1)
    private var cameraInitializationRun = 0L
    private var cameraInitialized = false
    private val detectorInfo = session.global(1, 3)
    private val compactDetectorMapping =
        session.global(1, 4, CompactFaceDetector.toImage(calibration.imageTransform))
    private val image = session.globalImage()
    private val detectorImage =
        session.globalImage(CompactFaceDetector.VST_SIZE, CompactFaceDetector.VST_SIZE)
    private val scores = session.global(1, 52)
    private val raw = session.global(1, 1434)
    private val validity = session.global(1, 2)
    private val depth = session.global(1, 1)
    private val pose = session.global(4, 4)
    private val worldPose = session.global(4, 4)
    private val rawWorldPose = session.global(4, 4)
    private val poseState = session.global(1, 24)
    private val poseStatus = session.global(1, 1)
    // Capture/tracking metadata are model ABI inputs, not app-side image readbacks.
    private val captureMetadata = session.global(1, 66)
    private val trackingMetadata = session.global(1, 32)
    private val firstScale = session.global(1, 1)
    private val secondScale = session.global(1, 1)
    private val completedSequence = session.global(1, 1)
    private val poseCompletedSequence = session.global(1, 1)
    private val posePacket = session.global(1, FaceOutputs.POSE.packetSize)
    private val resultPackets =
        FaceOutputs.entries.associateWith { session.global(1, it.packetSize) }
    var submittedOutputs = FaceOutputs.POSE_MESH
        private set
    // Person segmentation for the body occluder (0.3.9); optional, the face graph never depends on it.
    private val bodyAffine = session.global(2, 3)
    private val bodyMask = session.global(1, BodyCrop.GRID * BodyCrop.GRID)
    private val bodyCompleted = session.global(1, 1)
    private var bodyPipeline: GraphPipeline? = null
    val bodyAvailable get() = bodyPipeline != null
    var submittedBody = false
        private set
    // Two-camera distance (0.3.15); optional like the body pipeline, tracking never depends on it.
    private class Stereo(
        val left: GraphTensor, val right: GraphTensor,
        val affineLeft: GraphTensor, val affineRight: GraphTensor,
        val rawLeft: GraphTensor, val rawRight: GraphTensor,
        val presenceLeft: GraphTensor, val presenceRight: GraphTensor,
        val done: GraphTensor, val first: GraphPipeline, val second: GraphPipeline,
    )
    private var stereo: Stereo? = null
    // Debug timing (0.3.16): parts of a tracking frame, each ending in its own marker.
    private class Stages(val done: GraphTensor, val marker: GraphPipeline, val capture: GraphPipeline?, val crop: GraphPipeline, val landmarks: GraphPipeline)
    private var stages: Stages? = null
    val stagesAvailable get() = stages != null
    val stereoAvailable get() = stereo != null
    private var stereoBusy = false

    private val settings =
        floatArrayOf(
            WIDTH.toFloat(),
            HEIGHT.toFloat(),
            .25f,
            .5f,
            1f,
            .35f,
            .45f,
            .1f,
            .25f,
            0f,
            .75f,
        )
    private val acquisition: GraphPipeline
    private val tracking: GraphPipeline
    private val common: GraphPipeline
    private val outputs: Map<FaceOutputs, GraphPipeline>
    private val expressions: GraphPipeline
    private val earlyPoseOutput: GraphPipeline
    private val cameraInitialization: GraphPipeline
    var submittedEarlyPose = false
        private set

    init {
        try {
            acquisition = buildProducer(true, backend)
            tracking = buildProducer(false, backend)
            common = buildCommon(backend)
            outputs =
                resultPackets.mapValues { (selection, packet) -> buildOutput(selection, packet) }
            expressions = buildExpressions(backend)
            earlyPoseOutput = buildOutput(FaceOutputs.POSE, posePacket, poseCompletedSequence)
            cameraInitialization = buildCameraInitialization()
            bodyPipeline =
                try {
                    buildBody()
                } catch (error: Exception) {
                    Log.w("FaceLandmarker", "body_segmenter unavailable", error)
                    null
                }
            stereo =
                if (calibration.stereo == null) null
                else
                    try {
                        buildStereo(backend, offline)
                    } catch (error: Exception) {
                        Log.w("FaceLandmarker", "stereo_distance unavailable", error)
                        null
                    }
        } catch (error: Throwable) {
            session.close()
            throw error
        }
    }

    /** Obtain service-owned optical calibration without an app camera client or disk cache. */
    private fun buildCameraInitialization(): GraphPipeline =
        session.pipeline(context).apply {
            val timestamp = timestamp()
            namedOp(VST, emptyMap(), mapOf("left image" to image(128), "timestamp" to timestamp))
            namedOp(
                SERVICE_CAMERA_EXTRINSIC,
                mapOf("timestamp" to timestamp),
                mapOf("left" to cameraToHead),
            )
            op(
                ASSIGNMENT,
                listOf(floats(1, 1, floatArrayOf(1f))),
                listOf(cameraInitializationComplete),
            )
        }

    fun setupOfflineTest() {
        check(testStamp != null && !cameraInitialized)
        fun load(name:String,tensor:GraphTensor) {
            val f = java.io.File(context.filesDir, name)
            require(f.length() == tensor.shape.fold(3, Int::times).toLong())
            session.resetFixture(tensor, f.readBytes())
        }
        load("fixture-compact.rgb",detectorImage)
        load("fixture-full.rgb",image)
        session.reset(serviceIntrinsics, floatArrayOf(2150f,0f,1624f,0f,2150f,1232f,0f,0f,1f))
        session.reset(cameraToHead, FloatArray(16) { if (it%5==0) 1f else 0f })
        cameraInitialized = true
    }

    fun submitCameraInitialization() {
        check(testStamp == null)
        check(cameraInitializationRun == 0L && !cameraInitialized) {
            "Camera initialization may only be submitted once before tracking"
        }
        cameraInitializationRun = cameraInitialization.submit()
    }

    fun cameraInitializationComplete(): Boolean {
        check(cameraInitializationRun != 0L) { "Camera initialization has not been submitted" }
        return session.read(cameraInitializationComplete, 1)[0] == 1f
    }

    /** Read only after the initialization writer finishes; never permit a zero/invalid matrix. */
    fun readInitializedCameraToHead(): FloatArray {
        check(cameraInitializationComplete()) { "Camera initialization is incomplete" }
        val matrix = session.read(cameraToHead, 16)
        require(matrix.all(Float::isFinite)) { "Camera initialization returned non-finite values" }
        require(
            (12..14).all { kotlin.math.abs(matrix[it]) < .000001f } &&
                kotlin.math.abs(matrix[15] - 1f) < .000001f
        ) {
            "Camera initialization did not return a homogeneous transform"
        }
        StageRegistration.inverseRigid(matrix)
        cameraInitialized = true
        return matrix
    }

    /** Adjacent compact and full captures preserve the validated detector-to-image mapping. */
    private fun buildProducer(acquire: Boolean, backend: Int): GraphPipeline =
        session.pipeline(context).apply {
            val timestamp = testStamp ?: timestamp()
            val config = floats(1, settings.size, settings)
            val controlTransform = floats(3, 3, calibration.imageTransform)
            val controlTrial =
                if (calibration == FaceCalibrationProfile.SERVICE) serviceIntrinsics
                else floats(3, 3, calibration.sourceIntrinsics)
            val controlMode = floats(1, 1, floatArrayOf(calibration.modelMode))
            if (testStamp == null) {
                if (acquire)
                    namedOp(
                        VST,
                        emptyMap(),
                        mapOf(
                            "left image" to detectorImage,
                            "timestamp" to timestamp(),
                            "camera matrix" to floats(3, 3),
                        ),
                    )
                namedOp(
                    VST,
                    emptyMap(),
                    mapOf(
                        "left image" to image,
                        "timestamp" to timestamp,
                        "camera matrix" to serviceIntrinsics,
                    ),
                )
            }
            var fine: GraphTensor? = null
            var coarse: GraphTensor? = null
            var fineScore: GraphTensor? = null
            var coarseScore: GraphTensor? = null
            if (acquire) {
                val input = compactDetectorInput(detectorImage, prepBackend)
                fine = floats(512, 16)
                coarse = floats(384, 16)
                fineScore = floats(512, 1)
                coarseScore = floats(384, 1)
                model(
                    "face_detector",
                    mapOf("image" to input),
                    mapOf(
                        "box_coords_1" to fine,
                        "box_coords_2" to coarse,
                        "box_scores_1" to fineScore,
                        "box_scores_2" to coarseScore,
                    ),
                    backend,
                )
            }
            val inputs =
                linkedMapOf<String, GraphTensor>().apply {
                    if (acquire) {
                        put("boxes_fine", checkNotNull(fine))
                        put("boxes_coarse", checkNotNull(coarse))
                        put("scores_fine", checkNotNull(fineScore))
                        put("scores_coarse", checkNotNull(coarseScore))
                    }
                    put("settings", config)
                    put("timestamp", timestamp)
                    put("command", command)
                    put("track_state", trackState)
                    put("service_intrinsics", serviceIntrinsics)
                    put("image_transform", controlTransform)
                    put("calibrated_intrinsics", controlTrial)
                    put("camera_profile", controlMode)
                    put("left_camera_to_xr", cameraToHead)
                    if (acquire)
                        put(
                            "detector_to_source",
                            // This model input name denotes the working image space.
                            // Landmark sampling composes its crop with imageTransform, so
                            // detector coordinates must already be in that calibrated space.
                            compactDetectorMapping,
                        )
                }
            val outputs =
                linkedMapOf(
                    "intrinsics" to intrinsics,
                    "roi" to roi,
                    "affine" to affine,
                    "sample_affine" to sampleAffine,
                    "frame" to frame,
                    "next_track_state" to trackState,
                )
            if (acquire) outputs["detector_info"] = detectorInfo
            outputs["capture_metadata"] = captureMetadata
            model(
                if (acquire) "face_detection_roi_update" else "face_tracking_roi_update",
                inputs,
                outputs,
                0,
            )
        }

    private fun buildCommon(backend: Int): GraphPipeline =
        session.pipeline(context).apply {
            val config = floats(1, settings.size, settings)
            val presence = floats(1, 1)
            val input = preprocess(image, sampleAffine, prepBackend, cropModel)
            model(
                "face_landmark_estimation",
                mapOf("input_12" to input),
                mapOf("Identity" to raw, "Identity_1" to presence, "Identity_2" to floats(1, 1)),
                backend,
            )
            val inputs =
                linkedMapOf(
                    "raw_landmarks" to raw,
                    "presence_logit" to presence,
                    "roi" to roi,
                    "affine" to affine,
                    "settings" to config,
                    "frame" to frame,
                    "intrinsics" to intrinsics,
                    "track_state" to trackState,
                    "left_camera_to_xr" to cameraToHead,
                    "command" to command,
                    "pose_state" to poseState,
                    "capture_metadata" to captureMetadata,
                )
            val outputs =
                linkedMapOf(
                    "next_track_state" to trackState,
                    "validity" to validity,
                    "depth_offset" to depth,
                    "first_scale" to firstScale,
                    "second_scale" to secondScale,
                    "pose" to pose,
                    "next_pose_state" to poseState,
                    "world_pose" to worldPose,
                    "raw_world_pose" to rawWorldPose,
                    "pose_status" to poseStatus,
                    "tracking_metadata" to trackingMetadata,
                )
            model("face_landmark_pose_fit", inputs, outputs, 0)
        }

    /** Crop below the face -> 256 RGB -> person mask pooled to 64x64. CPU keeps it off the NPU path. */
    private fun buildBody(): GraphPipeline =
        session.pipeline(context).apply {
            val input = preprocess(image, bodyAffine, prepBackend, cropModel)
            model("body_segmenter", mapOf("model_input" to input), mapOf("body_mask" to bodyMask), 0)
            completionMarker(bodyCompleted)
        }

    /**
     * One exposure of both cameras, the landmark model on the same crop of each. Its own images and
     * tensors, so it can run beside the tracking frames; one run at a time.
     */
    private fun buildStereo(backend: Int, offline: Boolean): Stereo {
        val left = session.globalImage()
        val right = session.globalImage()
        val affineLeft = session.global(2, 3)
        val affineRight = session.global(2, 3)
        val rawLeft = session.global(1, 1434)
        val rawRight = session.global(1, 1434)
        val presenceLeft = session.global(1, 1)
        val presenceRight = session.global(1, 1)
        val done = session.global(1, 1)
        fun GraphPipeline.landmarks(image: GraphTensor, affine: GraphTensor, raw: GraphTensor, presence: GraphTensor) {
            val input = preprocess(image, affine, prepBackend, cropModel)
            model(
                "face_landmark_estimation",
                mapOf("input_12" to input),
                mapOf("Identity" to raw, "Identity_1" to presence, "Identity_2" to floats(1, 1)),
                backend,
            )
        }
        val first =
            session.pipeline(context).apply {
                // SDK result order: right image, left image, timestamp, camera matrix.
                if (!offline) op(VST, emptyList(), listOf(right, left, timestamp(), floats(3, 3)))
                landmarks(left, affineLeft, rawLeft, presenceLeft)
            }
        val second =
            session.pipeline(context).apply {
                landmarks(right, affineRight, rawRight, presenceRight)
                op(ASSIGNMENT, listOf(floats(1, 1, floatArrayOf(1f))), listOf(done))
            }
        return Stereo(left, right, affineLeft, affineRight, rawLeft, rawRight, presenceLeft, presenceRight, done, first, second)
    }

    private fun buildExpressions(backend: Int): GraphPipeline =
        session.pipeline(context).apply {
            val input = floats(1, 292)
            model(
                "face_blendshape_input_preparation",
                mapOf("raw_landmarks" to raw, "roi" to roi),
                mapOf("blend_input" to input),
                0,
            )
            model(
                "face_blendshapes",
                mapOf("input_points" to input),
                mapOf("tf.__operators__.getitem_3" to scores),
                backend,
            )
        }

    private fun buildOutput(
        outputs: FaceOutputs,
        packet: GraphTensor,
        completion: GraphTensor = completedSequence,
    ): GraphPipeline =
        session.pipeline(context).apply {
            val inputs =
                linkedMapOf(
                    "command" to command,
                    "validity" to validity,
                    "roi" to roi,
                    "tracking_metadata" to trackingMetadata,
                    "camera" to cameraToHead,
                )
            inputs["world_pose"] = rawWorldPose
            if (outputs.mesh) {
                inputs["raw_landmarks"] = raw
                inputs["fit_pose"] = pose
                inputs["first_scale"] = firstScale
                inputs["second_scale"] = secondScale
                inputs["depth"] = depth
            }
            if (outputs.blendshapes) inputs["blendshapes"] = scores
            // One compiled FP32 concatenation, no JS array marshaling or accelerator round trip.
            // CPU preserves sequence/timestamp bits; reduced-precision GPU publication is unsafe.
            val packingModel =
                when (outputs) {
                    FaceOutputs.POSE -> "face_pose_pack"
                    FaceOutputs.POSE_MESH -> "face_pose_mesh_pack"
                    FaceOutputs.ALL -> "face_pose_mesh_blendshapes_pack"
                }
            model(packingModel, inputs, mapOf("result" to packet), 0)
            completionMarker(completion)
        }

    private fun GraphPipeline.completionMarker(sequence: GraphTensor) {
        model(
            "face_completion_marker",
            mapOf("command" to command),
            mapOf("sequence" to sequence),
            0,
        )
    }

    private fun stamp(sequence: Int) {
        testStamp?.let { t ->
            val stamp = java.nio.ByteBuffer.allocate(16).order(java.nio.ByteOrder.nativeOrder())
            stamp.putInt(0).putInt(100).putInt(0).putInt(100000000 + (sequence-1)*33333333)
            session.resetFixture(t, stamp.array())
        }
    }

    /** Early pose is a snapshot only; the next frame must await [resultComplete]. */
    fun submit(
        sequence: Int,
        seconds: Float,
        acquire: Boolean,
        selection: FaceOutputs = FaceOutputs.POSE_MESH,
        body: FloatArray? = null,
    ) {
        stamp(sequence)
        submittedOutputs = selection
        check(cameraInitialized) { "Initialize the camera matrix before submitting a face frame" }
        session.reset(
            command,
            floatArrayOf(sequence.toFloat(), seconds, 1f, if (acquire) 1f else 0f),
        )
        var run = common.submit((if (acquire) acquisition else tracking).submit())
        submittedEarlyPose = !acquire && selection != FaceOutputs.POSE
        if (submittedEarlyPose) run = earlyPoseOutput.submit(run)
        if (selection.blendshapes) run = expressions.submit(run)
        run = outputs.getValue(selection).submit(run)
        // After publication, so face latency is unchanged; the caller awaits [bodyComplete]
        // before the next submission, which keeps the shared camera image alive until then.
        val segment = bodyPipeline
        submittedBody = body != null && segment != null
        if (submittedBody) {
            require(body!!.size == 6 && body.all(Float::isFinite))
            session.reset(bodyAffine, body)
            checkNotNull(segment).submit(run)
        }
    }

    /** Source-pixel -> crop affine the tracker sampled the latest frame with (2x3, row-major). */
    fun readSampleAffine() = session.read(sampleAffine, 6)

    /** Offline test only: the two images the stereo pipelines read instead of a camera exposure. */
    fun setStereoFixture(left: ByteArray, right: ByteArray) {
        check(testStamp != null && !stereoBusy)
        val s = checkNotNull(stereo)
        session.resetFixture(s.left, left)
        session.resetFixture(s.right, right)
    }

    /** Starts one two-camera measurement; nothing else may be started until [stereoDone]. */
    fun submitStereo(leftAffine: FloatArray, rightAffine: FloatArray) {
        val s = checkNotNull(stereo)
        check(cameraInitialized && !stereoBusy)
        require(leftAffine.size == 6 && rightAffine.size == 6 && leftAffine.all(Float::isFinite) && rightAffine.all(Float::isFinite))
        session.reset(s.affineLeft, leftAffine)
        session.reset(s.affineRight, rightAffine)
        session.reset(s.done, floatArrayOf(0f))
        stereoBusy = true
        s.second.submit(s.first.submit())
    }

    val stereoPending get() = stereoBusy

    fun stereoDone(): Boolean {
        val s = stereo ?: return false
        return stereoBusy && session.read(s.done, 1)[0] == 1f
    }

    class StereoLandmarks(val left: FloatArray, val right: FloatArray, val presenceLeft: Float, val presenceRight: Float)

    fun readStereo(): StereoLandmarks {
        val s = checkNotNull(stereo)
        check(stereoDone())
        stereoBusy = false
        return StereoLandmarks(
            session.read(s.rawLeft, 1434), session.read(s.rawRight, 1434),
            session.read(s.presenceLeft, 1)[0], session.read(s.presenceRight, 1)[0],
        )
    }

    /** A run that never finished keeps its tensors: no further stereo runs in this graph. */
    fun abandonStereo() {
        stereo = null
    }

    /** Debug only, built on request: never part of a tracking frame. */
    fun buildStages(backend: Int) {
        if (stages != null) return
        val done = session.global(1, 1)
        val scratch = session.global(1, 1434)
        val marker = session.pipeline(context).apply { op(ASSIGNMENT, listOf(floats(1, 1, floatArrayOf(1f))), listOf(done)) }
        val capture =
            if (testStamp != null) null
            else session.pipeline(context).apply {
                namedOp(VST, emptyMap(), mapOf("left image" to image, "timestamp" to timestamp(), "camera matrix" to floats(3, 3)))
            }
        val crop = session.pipeline(context).apply { preprocess(image, sampleAffine, prepBackend, cropModel) }
        val landmarks = session.pipeline(context).apply {
            val input = preprocess(image, sampleAffine, prepBackend, cropModel)
            model("face_landmark_estimation", mapOf("input_12" to input),
                mapOf("Identity" to scratch, "Identity_1" to floats(1, 1), "Identity_2" to floats(1, 1)), backend)
        }
        stages = Stages(done, marker, capture, crop, landmarks)
    }

    /**
     * Debug: 0 camera only, 1 camera + ROI update, 2 + crop, 3 + crop + landmark model, 4 + pose fit,
     * 5 + expressions, 6 + result packing (a whole frame).
     */
    fun submitStage(stage: Int, sequence: Int, seconds: Float): Boolean {
        val s = checkNotNull(stages)
        check(cameraInitialized)
        stamp(sequence)
        session.reset(command, floatArrayOf(sequence.toFloat(), seconds, 1f, 0f))
        session.reset(s.done, floatArrayOf(0f))
        var run = if (stage == 0) (s.capture ?: return false).submit() else tracking.submit()
        when (stage) {
            2 -> run = s.crop.submit(run)
            3 -> run = s.landmarks.submit(run)
            else -> {
                if (stage >= 4) run = common.submit(run)
                if (stage >= 5) run = expressions.submit(run)
                if (stage >= 6) run = outputs.getValue(FaceOutputs.ALL).submit(run)
            }
        }
        s.marker.submit(run)
        return true
    }

    fun stageDone() = session.read(checkNotNull(stages).done, 1)[0] == 1f

    /** Diagnostics: intrinsics written by the latest VST acquisition (3x3 row-major). */
    fun readServiceIntrinsics() = session.read(serviceIntrinsics, 9)

    fun bodyComplete(sequence: Int) = session.read(bodyCompleted, 1)[0] == sequence.toFloat()

    fun readBody(): FloatArray {
        check(submittedBody)
        return session.read(bodyMask, BodyCrop.GRID * BodyCrop.GRID)
    }

    fun resultComplete(sequence: Int) = session.read(completedSequence, 1)[0] == sequence.toFloat()

    fun poseComplete(sequence: Int) =
        session.read(poseCompletedSequence, 1)[0] == sequence.toFloat()

    fun readResult() =
        session.read(resultPackets.getValue(submittedOutputs), submittedOutputs.packetSize)

    fun readPoseResult(): FloatArray {
        check(submittedEarlyPose)
        return session.read(posePacket, FaceOutputs.POSE.packetSize)
    }

    override fun close() = session.close()

    companion object {
        private const val SERVICE_CAMERA_EXTRINSIC = 22

        fun create(
            context: Context,
            backend: Int,
            calibration: FaceCalibrationProfile,
            prepBackend: Int = FaceModelContract.PREPROCESSING_BACKEND,
            offline: Boolean = false,
            cropModel: String = FaceModelContract.CROP_COMPATIBLE,
        ): FaceLandmarkerGraph {
            val session = SpatialMLGraphSession(WIDTH, HEIGHT, FaceModelContract.ASSETS)
            return try {
                FaceLandmarkerGraph(context, backend, calibration, prepBackend, offline, session, cropModel)
            } catch (failure: Throwable) {
                session.close()
                throw failure
            }
        }
    }
}
