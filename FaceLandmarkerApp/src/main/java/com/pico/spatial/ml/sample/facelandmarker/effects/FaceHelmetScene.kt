// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.ml.sample.perception.StageRegistration
import android.util.Log
import com.pico.spatial.core.container.SpatialViewContent
import com.pico.spatial.core.ecs.AnchorComponent
import com.pico.spatial.core.ecs.AnchorEntity
import com.pico.spatial.core.ecs.CollisionComponent
import com.pico.spatial.core.ecs.DirectionalLightComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.InteractableComponent
import com.pico.spatial.core.ecs.OpacityControllerComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.ViewCoordinateSpace
import com.pico.spatial.core.ecs.anchor.AnchorTarget
import com.pico.spatial.core.ecs.resource.PhysicsMaterialResource
import com.pico.spatial.core.ecs.resource.ShapeResource
import com.pico.spatial.core.math.Color4
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Transform
import com.pico.spatial.core.math.Vector3
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.roundToInt
import kotlin.math.abs
import kotlin.math.sqrt

/** A retained stage-space head plus two independent reference effects. */
class FaceHelmetScene(private val geometry: FaceGeometry, mapping: String, private val hasBuiltin: Boolean = true) : AutoCloseable {
    /** One character: two looks that share one expression state, so a material switch keeps the expression. */
    private class Cast(val pack: CharacterPack?, val motion: HeadMotion) {
        val standard = HeadLabScene(motion, "head", pack)
        val enhanced = HeadLabScene(motion, "toon", pack)
        val available get() = standard.available || enhanced.available
        fun close() { standard.close(); enhanced.close() }
    }
    // 0.4.0: the built-in character stays loaded behind a character pack, so going back to it is
    // instant and a broken pack always leaves something to show.
    private val builtin = Cast(null, HeadMotion(geometry.blendshapeNames, mapping))
    private var cast = builtin
    private val motion get() = cast.motion
    private val standard get() = cast.standard
    private val enhanced get() = cast.enhanced
    /** Id of the character on show; [CharacterStore.BUILTIN] when no pack is loaded. */
    val character get() = cast.pack?.id ?: CharacterStore.BUILTIN
    val characterName get() = cast.pack?.name
    var avatar = standard
        private set
    val canSwitch get() = !closed && standard.available && enhanced.available
    val toon get() = avatar === enhanced
    var switchStatus = ""
        private set

    private val owner = Entity().apply { setName("helmet-placement-owner") }
    private val head =
        Entity().apply {
            setName("tracked-face-pose")
            enabled = false
        }
    private val occlusion = FaceOcclusionScene(geometry)
    val front = FrontSurface(geometry.triangles + FacePaintAtlas.MOUTH_FILL)
    /** Person-mask occluder for neck/torso vs. long hair (0.3.9). */
    val bodyOccluder = BodySurface()
    /** Debug-only projection check (0.3.12). */
    val calibrationGrid = CalibrationGrid()
    /** Depth-only neck chain under the tracked head (0.3.12). */
    val neck = NeckOccluder()
    var neckEnabled = false
        set(value) { field = value; if (!value) neck.clear() }
    /**
     * Parent of everything whose vertices are Stage coordinates (0.3.12). The SpatialView content
     * frame is not the Stage frame (measured: 25.6 cm apart along z), so these meshes sat that far
     * from the head they belong to until this root carried the Stage -> owner transform.
     */
    private val stageRoot = Entity().apply { setName("stage-space") }
    private var stageSyncFrames = 0
    private fun syncStageRoot() {
        val local = stageToOwner()
        checkNotNull(stageRoot.components.get<TransformComponent>()).apply {
            position = local.position; quaternion = local.quaternion; scaleVector = local.scale
        }
    }

    // ---- 0.3.13: display-time prediction, hair secondary motion, loss fade ----
    private val predictor = PosePredictor()
    /** Lead multiplier: 0 draws the last measurement as it is, 1 extrapolates by the whole frame age. */
    var predictionGain = 1.0
    private val hair = HairSway()
    var hairEnabled = true
        set(value) { field = value; if (!value) { hair.reset(); standard.sway(null); enhanced.sway(null) } }
    val hairAvailable get() = !closed && (standard.hairChannels > 0 || enhanced.hairChannels > 0)
    /** Numeric diagnostics (expression statistics, prediction) for the on-device diag log. */
    var statsSink: ((String) -> Unit)? = null
    /** Debug-only (replay test): the pose put on screen by a live frame, its time and opacity. */
    var shownProbe: ((FloatArray, Double, Float) -> Unit)? = null
    private var appearedAt = Double.NaN
    private var fade: OpacityControllerComponent? = null
    private var fadeValue = 1f
    var fadeEnabled = true
    private var debugHold = false
    private var motionReportAt = 0.0
    private var motionPeak = 0.0
    private var turnPeak = 0.0
    private var leadPeak = 0.0
    private var motionFrames = 0
    private var movingFrames = 0
    private var turningFrames = 0
    private var ageSum = 0.0
    private var trustSum = 0.0

    /**
     * Loss fade: an opacity controller on the head root, present only while the head is not fully
     * opaque. At 1 it is removed again, so the steady state is exactly the plain opaque head that
     * the depth-only occluders were verified against. Values within 1 % are not rewritten.
     */
    private fun applyFade(alpha: Float) {
        val a = if (fadeEnabled) alpha.coerceIn(0f, 1f) else 1f
        if (kotlin.math.abs(a - fadeValue) < .01f && !(a == 1f && fadeValue != 1f) && !(a == 0f && fadeValue != 0f)) return
        try {
            if (a >= 1f) {
                if (fade != null) { head.components.remove(OpacityControllerComponent::class.java); fade = null }
            } else {
                val c = fade ?: OpacityControllerComponent(a).also { head.components.set(it); fade = it }
                c.opacity = a
            }
            fadeValue = a
        } catch (e: Exception) {
            Log.w("HeadLab", "fade_unavailable; head stays opaque", e)
            fadeEnabled = false; fadeValue = 1f
            runCatching { head.components.remove(OpacityControllerComponent::class.java) }; fade = null
        }
    }

    private fun stepHair(pose: FloatArray, seconds: Double) {
        if (!hairEnabled || debugHold) return
        hair.step(pose, seconds)
        avatar.sway(hair.weights)
    }

    /** Debug-only: fixed morph weights / head opacity on the preview head for a screenshot. */
    fun debugLook(weights: Map<String, Float>, opacity: Float?): String {
        debugHold = weights.isNotEmpty()
        val written = if (weights.isNotEmpty()) avatar.debugWeights(weights) else 0
        if (opacity != null) { fadeEnabled = true; applyFade(opacity) }
        return "written=$written opacity=$fadeValue fade=${fade != null} hair=${avatar.hairChannels}"
    }
    private var surfaceGeneration = -1L
    private var surfaceSequence = -1
    private var renderedSequence = -1
    private var renderedGeneration = -1L
    private var renderedSurfaceSequence = -1
    private var renderedExpressionSequence = -1
    private var selected = FaceEffect.MESH
    private var appliedEffect: FaceEffect? = null
    private val controls = AnchorEntity(AnchorTarget.createCameraTarget())
    private var optionsLauncher: Entity? = null
    private val launcherAnchor = AnchorEntity(AnchorTarget.createCameraTarget())

    // ---- Preview placement: stage-fixed, computed from a cached fresh HMD snapshot ----
    private var previewIndex = -1
    private var previewLogged = false
    private var previewing = false
    private var hmdSnapshot: FloatArray? = null
    private var previewSide = false
    private var previewStage: Transform? = null
    // Row-major root matrix returned by PreviewPlacement.pose for the current placement.
    private var previewMatrix: FloatArray? = null
    // Bumped on each new placement; the head is shown only after previewFrame/preview wrote it.
    private var placementRevision = 0L
    private var appliedRevision = -1L
    // A new placement was requested and no fresh HMD pose has been consumed yet: stay hidden.
    private var placementPending = false
    val placed get() = previewStage != null
    var placementInfo = ""
        private set

    // Live fit (user calibration). Preview always uses the neutral 100/0/0/0 mount.
    private var liveFit = intArrayOf(100, 0, 0, 0)
    private var occlusionWanted = false

    fun visibilityInfo() =
        "root=${owner.selfEnabled}/${owner.enabledInHierarchy} head=${head.selfEnabled}/${head.enabledInHierarchy} " +
            "mode=${if (previewing) "preview" else "live"} placed=$placed fit=${avatar.fitInfo} ${avatar.visibilityInfo()}"
    private var ready = false
    private var visibilityRevision = 0L
    private var closed = false
    private var applied = 0

    val visible
        get() = !closed && head.enabledInHierarchy && (selected != FaceEffect.HEADLAB || avatar.active)

    suspend fun initialize(content: SpatialViewContent, launcher: Entity?) {
        this.content = content
        optionsLauncher = launcher
        createGrabHandle()
        // 0.3.19: was (.48, -.45, -1) = 1.2 m away and ~26° off axis, reported as too far to use. Now
        // within arm's reach, ~17° right and ~19° below the line of sight.
        launcherAnchor.components.get<AnchorComponent>()?.positionOffset = Vector3(.17f, -.19f, -.55f)
        launcher?.let { launcherAnchor.addChild(it) }
        content.addEntity(launcherAnchor)
        content.addEntity(owner)
        owner.addChild(stageRoot)
        stageRoot.addChild(calibrationGrid.root)
        owner.addChild(head)
        controls.components.get<AnchorComponent>()?.positionOffset = Vector3(0f, -.28f, -1f)
        controls.addChild(light("helmet-key", .55f, -.35f, 1500f, Color4(1f, .95f, .9f, 1f)))
        controls.addChild(light("helmet-fill", -.8f, .1f, 350f, Color4(.8f, .9f, 1f, 1f)))
        content.addEntity(controls)
        occlusion.initialize(head)
        front.attach(stageRoot, occlusion.ordering, occlusion.depthMaterial)
        bodyOccluder.attach(stageRoot, occlusion.ordering, occlusion.depthMaterial)
        runCatching { neck.initialize(stageRoot, occlusion.ordering, occlusion.depthMaterial) }
            .onFailure { Log.w("HeadLab", "neck_occluder_unavailable", it) }
        syncStageRoot()
        if (hasBuiltin) {
            enhanced.initialize(head, occlusion.ordering)
            standard.initialize(head, occlusion.ordering)
        } else { enhanced.absent(NO_CHARACTER); standard.absent(NO_CHARACTER) }
        // Default: base material. Fall back to the enhanced variant only if the base one failed.
        avatar = if (standard.available || !enhanced.available) standard else enhanced
        Log.i("HeadLab", "avatar_default variant=${avatar.variant} head=${standard.available} toon=${enhanced.available}")
        applyFit()
        ready = true
    }

    // ---- Character packs (0.4.0) -------------------------------------------------------------

    /**
     * Shows [pack], or the built-in character for null. Preview only. The new heads are loaded
     * completely before the old ones are hidden; on failure the old character stays and the reason
     * is returned.
     */
    suspend fun showCharacter(pack: CharacterPack?): String? {
        if (closed || !ready) return "场景还没有准备好"
        val next = if (pack == null) builtin else {
            val table = try { HeadMotion(geometry.blendshapeNames, pack.mapping) }
                catch (e: Exception) { return "表情映射表有错误：${e.message ?: e.javaClass.simpleName}" }
            Cast(pack, table)
        }
        var shown = false
        try {
            if (pack != null) {
                next.standard.initialize(head, occlusion.ordering)
                if (pack.toon != null) next.enhanced.initialize(head, occlusion.ordering)
            }
            currentCoroutineContext().ensureActive()
            if (closed) return "已关闭"
            if (pack != null && !next.available) return next.standard.status
            val old = cast
            if (old === next) { shown = true; return null }
            if (lightMode != LightMode.BAKED) { old.enhanced.useRealtime(null); lightMode = LightMode.BAKED; lightFrame = null; lightStatus = "" }
            old.standard.occlusionPass(false); old.enhanced.occlusionPass(false)
            old.standard.reset(); old.enhanced.reset()
            old.standard.sway(null); old.enhanced.sway(null); hair.reset()
            val outline = old.enhanced.outlineOn
            cast = next
            shown = true
            avatar = if ((pack?.toonFirst == true || !next.standard.available) && next.enhanced.available) next.enhanced else next.standard
            next.standard.setOutline(outline); next.enhanced.setOutline(outline)
            switchStatus = ""
            applyFit()
            if (occlusionWanted) avatar.occlusionPass(true)
            if (previewing && previewIndex >= 0 && avatar.available) avatar.preview(previewIndex)
            if (!avatar.available) head.enabled = false
            previewLogged = false
            if (old !== builtin) old.close()
            Log.i("HeadLab", "character_shown id=$character variant=${avatar.variant} head=${next.standard.available} toon=${next.enhanced.available} status=${avatar.status}")
            return null
        } finally {
            if (!shown && next !== builtin) next.close()
        }
    }

    /** Stage -> owner-local transform: Stage-coordinate meshes under [owner] must carry it. */
    fun stageToOwner(): Transform =
        owner.convertTransformFrom(Transform(Vector3(0f, 0f, 0f), Quat.identity(), Vector3(1f, 1f, 1f)), null)

    /** Debug-only: marker grid at known HMD-frame directions; returns its description. */
    fun showCalibrationGrid(hmd: FloatArray): String {
        val local = stageToOwner()
        syncStageRoot()
        Log.i("HeadLab", "stage_to_owner p=${local.position.x},${local.position.y},${local.position.z} " +
            "q=${local.quaternion.x},${local.quaternion.y},${local.quaternion.z},${local.quaternion.w} s=${local.scale.x}")
        return calibrationGrid.show(hmd)
    }

    // ---- Fit isolation ---------------------------------------------------------------------

    fun setLiveFit(size: Int, x: Int, y: Int, z: Int) {
        liveFit = intArrayOf(size, x, y, z)
        applyFit()
    }

    private fun applyFit() {
        val f = if (previewing) PREVIEW_FIT else liveFit
        standard.fit(f[0], f[1], f[2], f[3]); enhanced.fit(f[0], f[1], f[2], f[3])
    }

    /** Leaves preview: restores the user's live fit. Head transform is then owned by [render]. */
    fun beginLive() {
        if (closed) return
        previewing = false; previewIndex = -1
        if (grabbing) endGrab("live")
        syncGrabHandle()
        applyFit()
        Log.i("HeadLab", "mode=live fit=${avatar.fitInfo}")
    }

    // ---- Preview -----------------------------------------------------------------------------

    /**
     * Places the preview root from a fresh 4x4 row-major stage HMD matrix. The snapshot is cached
     * so later side/neutral preset changes re-use it: the head stays fixed in the world.
     * Returns null on success, or a reason.
     */
    fun placePreview(hmd: FloatArray): String? {
        if (closed) return "已关闭"
        if (hmd.size != 16 || !hmd.all(Float::isFinite)) return "头显位姿无效"
        val snapshot = hmd.copyOf()
        val placement =
            try {
                compose(snapshot, previewSide)
            } catch (e: Exception) {
                Log.w("HeadLab", "preview_compose_failed side=$previewSide", e)
                val reason = "放置计算失败：${e.message ?: e.javaClass.simpleName}"
                Log.w("HeadLab", "preview_place_failed reason=$reason")
                return reason
            }
        // Measured PMX eye midpoint (not the model root) relative to the wearer, in camera axes.
        val eye = eyeMetrics(snapshot, placement.matrix)
        hmdSnapshot = snapshot
        commit(placement)
        if (lightMode == LightMode.WORLD) lightFrame = hmdRotation(snapshot)
        placementInfo = "已固定 · 眼心距头显 ${eye.cm} cm"
        Log.i(
            "HeadLab",
            "preview_place eyeDistanceMm=${eye.distanceMm} uiCm=${eye.cm} camForwardMm=${mm(eye.forward * 1000)} " +
                "forwardResidualMm=${mm((eye.forward - PreviewPlacement.DISTANCE) * 1000)} " +
                "lateralResidualMm=${mm(eye.lateral * 1000)} verticalResidualMm=${mm(eye.vertical * 1000)} " +
                "side=$previewSide rev=$placementRevision variant=${avatar.variant} fit=${avatar.fitInfo}",
        )
        previewLogged = false
        return null
    }

    /** Debug-only (0.3.12): preview face -> Stage pose and the HMD pose it was placed from. */
    fun previewPose(): Pair<FloatArray, FloatArray>? {
        val pose = previewMatrix ?: return null
        return pose.copyOf() to (hmdSnapshot ?: return null).copyOf()
    }
    /** Debug-only (0.3.12): what the first live pose does to the face depth surface. */
    fun debugEffect() { occlusion.setEffect(FaceEffect.HEADLAB) }
    /** Debug-only (0.3.12): drives the neck chain from the preview head, so no person is needed. */
    fun debugNeck(seconds: Double) { previewMatrix?.let { neck.update(it, seconds) } }
    fun debugSync(): String { syncStageRoot(); val t = stageToOwner(); return "${t.position.x},${t.position.y},${t.position.z}" }

    private class Placement(val matrix: FloatArray, val stage: Transform)

    /** Computes the stage transform via the collaborator's pure placement function. Throws on failure. */
    private fun compose(hmd: FloatArray, side: Boolean): Placement {
        val matrix = PreviewPlacement.pose(hmd, side)
        val pose = FacePoseTransform.decompose(matrix)
        val q = pose.quaternion
        return Placement(
            matrix,
            Transform(
                Vector3(pose.position[0], pose.position[1], pose.position[2]),
                Quat(q[0], q[1], q[2], q[3]),
                Vector3(pose.scale, pose.scale, pose.scale),
            ),
        )
    }

    private fun commit(p: Placement) {
        previewStage = p.stage
        previewMatrix = p.matrix
        placementRevision++
    }

    /** Eye midpoint offset from the HMD, expressed along the HMD's local axes (forward = -Z). */
    private class EyeMetrics(val distance: Double, val forward: Double, val lateral: Double, val vertical: Double) {
        val distanceMm get() = (distance * 1000).roundToInt()
        val cm get() = (distance * 100).roundToInt()
    }

    private fun eyeMetrics(hmd: FloatArray, pose: FloatArray): EyeMetrics {
        val e = eyeStage(pose)
        val dx = e[0] - hmd[3]; val dy = e[1] - hmd[7]; val dz = e[2] - hmd[11]
        // Camera axes are the HMD rotation columns; project instead of logging raw HMD coordinates.
        val lateral = dx * hmd[0] + dy * hmd[4] + dz * hmd[8]
        val vertical = dx * hmd[1] + dy * hmd[5] + dz * hmd[9]
        val forward = -(dx * hmd[2] + dy * hmd[6] + dz * hmd[10])
        return EyeMetrics(sqrt(dx * dx + dy * dy + dz * dz), forward, lateral, vertical)
    }

    /**
     * Called by the controller around a placement request. While pending, the preview head stays
     * hidden even if an older placement exists; it reappears only after a fresh pose was consumed.
     */
    fun awaitPlacement(pending: Boolean) {
        if (closed) return
        placementPending = pending
        if (pending && previewing && head.selfEnabled) head.enabled = false
        if (pending && grabbing) endGrab("replace")
        syncGrabHandle()
        Log.i("HeadLab", "preview_wait pending=$pending placed=$placed previewing=$previewing")
    }

    /** Writes the current placement into the head; false when there is nothing valid to show. */
    private fun applyPreviewTransform(): Boolean {
        val stage = previewStage ?: return false
        if (placementPending) return false
        val local = owner.convertTransformFrom(stage, null)
        val t = checkNotNull(head.components.get<TransformComponent>())
        t.position = local.position; t.quaternion = local.quaternion; t.scaleVector = local.scale
        appliedRevision = placementRevision
        return true
    }

    // ---- Hand grab (preview only) --------------------------------------------------------------

    private var content: SpatialViewContent? = null
    /** Invisible sphere around the head that receives pinch/drag; enabled only in preview. */
    val grabHandle = Entity().apply { setName("headlab-grab-handle"); enabled = false }
    var grabbing = false
        private set
    private var grabMovedMm = 0.0
    private var grabTurnedDeg = 0.0

    private fun createGrabHandle() {
        grabHandle.components.set(InteractableComponent())
        grabHandle.components.set(
            CollisionComponent(listOf(ShapeResource.createSphere(GRAB_RADIUS)), PhysicsMaterialResource())
        )
        checkNotNull(grabHandle.components.get<TransformComponent>()).position =
            Vector3(0f, GRAB_CENTER_Y, GRAB_CENTER_Z)
        head.addChild(grabHandle)
    }

    /** The grab handle is live only while a placed preview is showing. */
    private fun syncGrabHandle() {
        val want = previewing && previewStage != null && !placementPending
        if (grabHandle.selfEnabled != want) grabHandle.enabled = want
    }

    val canGrab get() = !closed && previewing && previewStage != null && !placementPending

    fun beginGrab(source: String) {
        if (!canGrab) return
        grabbing = true; grabMovedMm = 0.0; grabTurnedDeg = 0.0
        Log.i("HeadLab", "grab_start source=$source ${visibilityInfo()}")
    }

    fun endGrab(source: String) {
        if (!grabbing) return
        grabbing = false
        Log.i("HeadLab", "grab_end source=$source movedMm=${mm(grabMovedMm)} turnedDeg=${mm(grabTurnedDeg)} rev=$placementRevision")
    }

    /**
     * Moves the placed preview by a gesture delta given in the SpatialView's global view space
     * (pixels). Converted with the view content's own converter, so units and axes follow the SDK.
     */
    fun dragBy(dx: Float, dy: Float, dz: Float) {
        val c = content ?: return
        if (!canGrab) return
        val space = c.localSpatialCoordinateSpace
        val a = c.convertPosition(Vector3(0f, 0f, 0f), ViewCoordinateSpace.Global, space)
        val b = c.convertPosition(Vector3(dx, dy, dz), ViewCoordinateSpace.Global, space)
        val delta = Vector3(b.x - a.x, b.y - a.y, b.z - a.z)
        if (!delta.x.isFinite() || !delta.y.isFinite() || !delta.z.isFinite()) return
        val len = sqrt((delta.x * delta.x + delta.y * delta.y + delta.z * delta.z).toDouble())
        if (len > MAX_STEP_M) return            // ignore a bogus jump rather than teleporting the head
        updatePlacement { local -> Transform(local.position + delta, local.quaternion, local.scale) }
        grabMovedMm += len * 1000
    }

    /** View-space -> content-local linear map, measured from the SDK position converter. */
    private fun viewToLocal(c: SpatialViewContent): DoubleArray {
        val space = c.localSpatialCoordinateSpace
        val o = c.convertPosition(Vector3(0f, 0f, 0f), ViewCoordinateSpace.Global, space)
        val m = DoubleArray(9)
        for (axis in 0 until 3) {
            val e = c.convertPosition(
                Vector3(if (axis == 0) PROBE_PX else 0f, if (axis == 1) PROBE_PX else 0f, if (axis == 2) PROBE_PX else 0f),
                ViewCoordinateSpace.Global, space,
            )
            m[axis] = ((e.x - o.x) / PROBE_PX).toDouble()
            m[3 + axis] = ((e.y - o.y) / PROBE_PX).toDouble()
            m[6 + axis] = ((e.z - o.z) / PROBE_PX).toDouble()
        }
        return m
    }

    private var rotateLogs = 0

    /**
     * Rotates the placed preview about the cranium centre by a two-hand rotation delta given in
     * view space. The delta is conjugated by the measured view->local map (see [GrabMath]).
     */
    fun rotateBy(rotation: Quat) {
        val c = content ?: return
        if (!canGrab || !rotation.isFinite()) return
        val local = try {
            GrabMath.viewToLocal(viewToLocal(c), doubleArrayOf(rotation.x.toDouble(), rotation.y.toDouble(),
                rotation.z.toDouble(), rotation.w.toDouble()))
        } catch (e: IllegalArgumentException) {
            Log.w("HeadLab", "grab_rotate_skipped ${e.message}"); return
        }
        if (local.any { !it.isFinite() } || GrabMath.angleDeg(local) < 1e-3) return
        if (rotateLogs < 6) {
            rotateLogs++
            val sdk = c.convertRotation(rotation, ViewCoordinateSpace.Global, c.localSpatialCoordinateSpace)
            Log.i("HeadLab", "grab_rotate view=(${f4(rotation.x)},${f4(rotation.y)},${f4(rotation.z)},${f4(rotation.w)}) " +
                "local=(${local.joinToString(",") { f4(it.toFloat()) }}) sdk=(${f4(sdk.x)},${f4(sdk.y)},${f4(sdk.z)},${f4(sdk.w)})")
        }
        // 0.3.9: keep only the twist about Remi's own vertical axis (through the cranium centre);
        // the full 3-DOF delta let hand jitter tilt the head, so the axis felt off-vertical.
        val stage = previewStage ?: return
        val q = owner.convertTransformFrom(stage, null).quaternion
        val angle = GrabMath.twistAbout(local, doubleArrayOf(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble()))
        if (!angle.isFinite() || abs(angle) < 1e-4) return
        turn(GrabMath.yaw(angle), parentFrame = false, pivot = GrabMath.HEAD_PIVOT)
    }

    /** Debug-only (0.3.13): silent yaw / shift of the placed preview, to exercise the hair physics. */
    fun debugMove(degrees: Float, dx: Float) {
        if (!canGrab) return
        if (degrees != 0f) turn(GrabMath.yaw(Math.toRadians(degrees.toDouble())), parentFrame = false, pivot = GrabMath.HEAD_PIVOT)
        if (dx != 0f) updatePlacement { local -> Transform(local.position + Vector3(dx, 0f, 0f), local.quaternion, local.scale) }
    }
    fun hairInfo() = hair.weights.joinToString("/") { f4(it) }

    /** Yaw about Remi's own vertical axis through the cranium centre (panel buttons). */
    fun yawBy(degrees: Float) {
        if (!canGrab) return
        turn(GrabMath.yaw(Math.toRadians(degrees.toDouble())), parentFrame = false, pivot = GrabMath.HEAD_PIVOT)
        Log.i("HeadLab", "grab_yaw deg=$degrees rev=$placementRevision")
    }

    private fun turn(delta: DoubleArray, parentFrame: Boolean, pivot: DoubleArray) {
        updatePlacement { local ->
            val q = local.quaternion
            val r = GrabMath.turnAbout(
                doubleArrayOf(local.position.x.toDouble(), local.position.y.toDouble(), local.position.z.toDouble()),
                doubleArrayOf(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble()),
                local.scale.x.toDouble(), pivot, delta, parentFrame,
            )
            Transform(
                Vector3(r[0].toFloat(), r[1].toFloat(), r[2].toFloat()),
                Quat(r[3].toFloat(), r[4].toFloat(), r[5].toFloat(), r[6].toFloat()),
                local.scale,
            )
        }
        if (grabbing) grabTurnedDeg += GrabMath.angleDeg(delta)
    }

    /** Edits the stage-fixed preview pose in owner space and stores it back as the placement. */
    private inline fun updatePlacement(edit: (Transform) -> Transform) {
        val stage = previewStage ?: return
        val local = owner.convertTransformFrom(stage, null)
        val next = edit(local)
        previewStage = owner.convertTransformTo(next, null)
        previewMatrix = null              // the eye probe refers to button placements only
        placementRevision++
        applyPreviewTransform()
    }

    // ---- Debug probes (used by the controller's one-shot look test) --------------------------

    /** Preview is really placed: a fresh placement was written into the head and the avatar shows. */
    val previewShown
        get() = !closed && previewing && previewIndex >= 0 && previewStage != null && !placementPending &&
            appliedRevision == placementRevision && head.enabledInHierarchy && avatar.active

    /** Active / total renderable nodes of the current variant. */
    fun activeNodes(): Pair<Int, Int> {
        val m = NODES.find(avatar.visibilityInfo()) ?: return 0 to 0
        return m.groupValues[1].toInt() to m.groupValues[2].toInt()
    }

    /** Eye midpoint read back from the head entity (owner space) and its error vs. the placement. */
    class EyeProbe(val position: Vector3, val errorMm: Double)

    fun eyeProbe(): EyeProbe? {
        if (closed || !previewing) return null
        val m = previewMatrix ?: return null
        val e = eyeStage(m)
        val expected = owner.convertPositionFrom(Vector3(e[0].toFloat(), e[1].toFloat(), e[2].toFloat()), null)
        val actual = owner.convertPositionFrom(
            Vector3(PreviewPlacement.EYE_X.toFloat(), PreviewPlacement.EYE_Y.toFloat(), PreviewPlacement.EYE_Z.toFloat()),
            head,
        )
        val dx = (actual.x - expected.x).toDouble()
        val dy = (actual.y - expected.y).toDouble()
        val dz = (actual.z - expected.z).toDouble()
        return EyeProbe(actual, sqrt(dx * dx + dy * dy + dz * dz) * 1000)
    }

    /** Static model inspection; no service or camera face frame is constructed. */
    fun preview(index: Int) {
        if (closed || !avatar.available) return
        if (!previewing) { previewing = true; applyFit() }
        previewIndex = index; previewLogged = false
        occlusion.setEffect(FaceEffect.HEADLAB)
        val side = index == 3
        if (side != previewSide) {
            val snapshot = hmdSnapshot
            if (snapshot == null) previewSide = side
            else if (previewMatrix == null && previewStage != null) {
                // Hand-placed: keep where the user put her, only swing to/from the side view
                // about her eye midpoint (same local rotation PreviewPlacement uses).
                val eye = doubleArrayOf(PreviewPlacement.EYE_X, PreviewPlacement.EYE_Y, PreviewPlacement.EYE_Z)
                turn(GrabMath.yaw(if (side) PreviewPlacement.SIDE_YAW else -PreviewPlacement.SIDE_YAW), parentFrame = false, pivot = eye)
                previewSide = side
                Log.i("HeadLab", "preview_side side=$side (hand placement kept, local turn)")
            } else {
                try {
                    commit(compose(snapshot, side))
                    previewSide = side
                    Log.i("HeadLab", "preview_side side=$side (same world anchor, cached HMD)")
                } catch (e: Exception) {
                    Log.w("HeadLab", "preview_compose_failed side=$side; keeping side=$previewSide", e)
                }
            }
        }
        avatar.preview(index)
        // Never render at the stage origin or at a superseded placement: the head is enabled only
        // after the current fresh-pose placement has been written into its transform.
        head.enabled = applyPreviewTransform()
        Log.i("HeadLab", "preview_index=$index placed=$placed pending=$placementPending variant=${avatar.variant} fit=${avatar.fitInfo}")
    }

    /** The placed preview head as a row-major head -> Stage matrix (also after a manual move). */
    fun previewStagePose(): FloatArray? = previewStage?.let { s ->
        PosePredictor.matrix(
            doubleArrayOf(s.position.x.toDouble(), s.position.y.toDouble(), s.position.z.toDouble()),
            doubleArrayOf(s.quaternion.x.toDouble(), s.quaternion.y.toDouble(), s.quaternion.z.toDouble(), s.quaternion.w.toDouble()),
            s.scale.x.toDouble(),
        )
    }
    fun previewFrame() {
        if (closed || previewIndex < 0 || !avatar.available) return
        if (!applyPreviewTransform()) {
            if (head.selfEnabled) head.enabled = false
            return
        }
        if (!head.selfEnabled) head.enabled = true
        syncGrabHandle()
        previewStagePose()?.let { stepHair(it, System.nanoTime() * 1e-9) }
        if (!previewLogged && avatar.active) {
            val probe = eyeProbe()
            Log.i(
                "HeadLab",
                "preview_applied index=$previewIndex side=$previewSide rev=$placementRevision " +
                    "eyeReadbackErrMm=${probe?.let { mm(it.errorMm) } ?: "n/a"} ${visibilityInfo()}",
            )
            previewLogged = true
        }
    }

    // ---- Material switch ---------------------------------------------------------------------

    /**
     * Enables the other variant first, verifies it is displayable, and only then hides the old
     * one. On failure the old variant stays as it was. The head transform is never touched.
     */
    fun switchLook(): Boolean {
        if (closed || !canSwitch) {
            switchStatus = "两个头模未都就绪，无法切换"
            return false
        }
        val from = avatar
        val to = if (from === enhanced) standard else enhanced
        val expectVisible = from.displayable(true)
        Log.i(
            "HeadLab",
            "look_switch_begin from=${from.variant} to=${to.variant} mode=${if (previewing) "preview" else "live"} " +
                "preview=$previewIndex expectVisible=$expectVisible occlusion=$occlusionWanted ${visibilityInfo()}",
        )
        var ok = try {
            applyFit()
            if (previewing && previewIndex >= 0) to.preview(previewIndex) else to.takeOver(from)
            to.displayable(expectVisible)
        } catch (e: Exception) {
            Log.w("HeadLab", "look_switch_enable_failed to=${to.variant}", e)
            false
        }
        if (ok && occlusionWanted && !to.occlusionPass(true)) {
            Log.w("HeadLab", "look_switch occlusion pass rejected on ${to.variant}; rolling back")
            ok = false
        }
        if (!ok) {
            runCatching { to.occlusionPass(false) }
            to.release()
            switchStatus = "切换失败，保留${label(from)}"
            Log.w("HeadLab", "look_switch_failed kept=${from.variant} ${visibilityInfo()}")
            return false
        }
        // New variant verified: now retire the old one (restore its opaque pass first).
        if (from.occluding) from.occlusionPass(false)
        from.release()
        avatar = to
        switchStatus = "已切换到${label(to)}"
        Log.i("HeadLab", "look_switch_done now=${to.variant} visible=$visible ${visibilityInfo()}")
        return true
    }

    private fun label(s: HeadLabScene) = if (s === enhanced) "强化材质" else "基础材质"

    // ---- Outline shells (enhanced GLB only; the base GLB has none) ----------------------------

    val outlineAvailable get() = !closed && enhanced.available && enhanced.outlineCount > 0
    val outlineOn get() = enhanced.outlineOn

    fun toggleOutline(): Boolean {
        if (!outlineAvailable) return false
        val next = !enhanced.outlineOn
        enhanced.setOutline(next); standard.setOutline(next)
        Log.i("HeadLab", "outline_switch on=$next ${visibilityInfo()}")
        return next
    }

    // ---- Real-time toon light (0.3.8, experimental) -------------------------------------------

    enum class LightMode(val label: String) {
        BAKED("光照 · 烘焙"),
        WORLD("光照 · 实时（世界固定）"),
        VIEW("光照 · 实时（跟随视角）"),
    }
    var lightMode = LightMode.BAKED
        private set
    var lightStatus = ""
        private set
    private var toonLight: ToonLighting? = null
    private var lightFailed = false
    // Stage rotation (x, y, z, w) that the key is attached to: captured once (WORLD) or the HMD (VIEW).
    private var lightFrame: DoubleArray? = null
    private var lightLogAt = 0L

    val lightAvailable get() = !closed && cast === builtin && enhanced.available && !lightFailed

    var lightLoading = false
        private set

    fun nextLight() = LightMode.values()[(lightMode.ordinal + 1) % LightMode.values().size]

    /** Switches the enhanced head between the baked look and the real-time ShaderGraph light.
     * The first real-time switch loads resources on IO (a few seconds); the head stays baked meanwhile. */
    suspend fun setLight(mode: LightMode, hmd: () -> FloatArray?): Boolean {
        if (closed || cast !== builtin || !enhanced.available) { lightStatus = "强化头模未就绪"; return false }
        if (mode == LightMode.BAKED) {
            enhanced.useRealtime(null)
            lightMode = mode; lightFrame = null
            lightStatus = "烘焙光：头部固定的正面主光（0.3.7 外观）"
            Log.i("HeadLab", "rt_light mode=$mode")
            return true
        }
        if (lightLoading) return false
        val rt = toonLight ?: try {
            lightLoading = true
            lightStatus = "实时材质加载中…（首次约数秒，期间保持烘焙）"
            ToonLighting.load().also {
                if (closed) { it.close(); return false }
                toonLight = it
            }
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Throwable) {
            lightFailed = true
            lightStatus = "实时材质加载失败，保留烘焙：${e.message ?: e.javaClass.simpleName}"
            Log.w("HeadLab", "rt_load_failed", e)
            return false
        } finally {
            lightLoading = false
        }
        if (!enhanced.useRealtime(rt)) {
            enhanced.useRealtime(null)
            lightStatus = "实时材质没有挂上，保留烘焙"
            return false
        }
        lightMode = mode
        lightFrame = null
        val pose = hmd()
        captureLight(pose)
        updateLight(pose)
        lightStatus = if (mode == LightMode.WORLD) "实时光：主光固定在开启时你的右上前方，转头/走动时阴影随之变化"
            else "实时光：主光跟随你的视角（右上前方），从侧面看会出现背光侧阴影"
        Log.i("HeadLab", "rt_light mode=$mode frame=${lightFrame?.joinToString { f4(it.toFloat()) }}")
        return true
    }

    private fun hmdRotation(hmd: FloatArray?): DoubleArray? {
        if (hmd == null || hmd.size != 16 || !hmd.all(Float::isFinite)) return null
        val m = doubleArrayOf(
            hmd[0].toDouble(), hmd[1].toDouble(), hmd[2].toDouble(),
            hmd[4].toDouble(), hmd[5].toDouble(), hmd[6].toDouble(),
            hmd[8].toDouble(), hmd[9].toDouble(), hmd[10].toDouble(),
        )
        return GrabMath.normalize(GrabMath.matToQuat(m))
    }

    /** Head rotation in stage space (x, y, z, w), read back from the entity. */
    private fun headStageRotation(): DoubleArray? {
        val t = head.components.get<TransformComponent>() ?: return null
        val stage = owner.convertTransformTo(Transform(t.position, t.quaternion, t.scaleVector), null)
        val q = stage.quaternion
        val r = doubleArrayOf(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble())
        return if (r.all(Double::isFinite) && r.any { it != 0.0 }) GrabMath.normalize(r) else null
    }

    /** WORLD: freeze the key where the viewer's upper-right-front is now (fallback: the head's own key). */
    private fun captureLight(hmd: FloatArray?) {
        if (lightMode != LightMode.WORLD) return
        lightFrame = hmdRotation(hmd) ?: headStageRotation()
    }

    /** Per display frame while the real-time light is on: key -> head object space -> parameters. */
    fun updateLight(hmd: FloatArray?) {
        val rt = toonLight ?: return
        if (closed || lightMode == LightMode.BAKED || !enhanced.realtime) return
        if (lightMode == LightMode.VIEW) hmdRotation(hmd)?.let { lightFrame = it }
        if (lightMode == LightMode.WORLD && lightFrame == null) captureLight(hmd)
        val frame = lightFrame ?: return
        val headQ = headStageRotation() ?: return
        val body = ToonLightMath.toLocal(headQ, ToonLightMath.toWorld(frame, ToonLightMath.BODY))
        val hair = ToonLightMath.toLocal(headQ, ToonLightMath.toWorld(frame, ToonLightMath.HAIR))
        try {
            rt.apply(body, hair)
        } catch (e: Exception) {
            Log.w("HeadLab", "rt_apply_failed; back to baked", e)
            enhanced.useRealtime(null); lightMode = LightMode.BAKED; lightFrame = null
            lightStatus = "实时光参数写入失败，已回到烘焙"
            return
        }
        val now = System.nanoTime()
        if (now - lightLogAt > 2_000_000_000L) {
            lightLogAt = now
            Log.i(
                "HeadLab",
                "rt_light_tick mode=$lightMode body=(${f4(body[0].toFloat())},${f4(body[1].toFloat())},${f4(body[2].toFloat())}) " +
                    "sdfW=${f4(ToonLightMath.sdfW(body).toFloat())} side=${ToonLightMath.sdfSide(body).toInt()} " +
                    "updates=${rt.updates} variant=${avatar.variant} shown=${head.enabledInHierarchy}",
            )
        }
    }

    // ---- Foreground occlusion draw pass --------------------------------------------------------

    /** Temporarily moves the current avatar into the occlusion draw pass; off restores opaque. */
    fun setOcclusion(enable: Boolean): Boolean {
        if (closed) return !enable
        occlusionWanted = enable
        val ok = avatar.occlusionPass(enable)
        if (!enable) {
            // Make sure the hidden variant is opaque too.
            standard.occlusionPass(false); enhanced.occlusionPass(false)
        }
        if (!ok && enable) occlusionWanted = false
        Log.i("HeadLab", "occlusion_request enable=$enable ok=$ok variant=${avatar.variant}")
        return ok
    }

    // ---- Live --------------------------------------------------------------------------------

    fun select(effect: FaceEffect) {
        renderedGeneration = -1L
        appliedEffect = null
        selected = effect
        if (effect != FaceEffect.HEADLAB) avatar.reset()
    }

    /** Uploads only surface shape. This coroutine never owns the head transform or visibility. */
    suspend fun updateSurface(face: TrackedFace) {
        val revision = visibilityRevision
        check(!closed && ready)
        val surface = checkNotNull(face.surfaceFrame)
        occlusion.update(surface, face.localVertices)
        currentCoroutineContext().ensureActive()
        if (closed || revision != visibilityRevision) return
        surfaceGeneration = face.generation
        surfaceSequence = surface.sequence
    }

    /** Called on the display frame clock, even between inference completions and during uploads. */
    fun render(face: TrackedFace?, frameTimeNanos: Long, hmd: FloatArray? = null, hmdBefore: FloatArray? = null) {
        if (closed) return
        val now = System.nanoTime() * 1e-9
        if (
            face == null ||
                now - checkNotNull(face.frame.readbackSeconds) !in
                    0.0..FaceTrackingState.HOLD_SECONDS
        ) {
            if (head.selfEnabled || surfaceGeneration != -1L) hide()
            return
        }
        val frame = face.frame
        // The first appearance/new identity needs its own measured depth surface. A shape update
        // on this same track retains the previous local surface beneath the latest rigid pose.
        if (selected != FaceEffect.HEADLAB && surfaceGeneration != face.generation) {
            head.enabled = false
            return
        }
        val poseChanged =
            renderedSequence != frame.sequence ||
                renderedGeneration != face.generation ||
                appliedEffect != selected
        val changed =
            poseChanged ||
                renderedSurfaceSequence != (face.surfaceFrame?.sequence ?: -1) ||
                renderedExpressionSequence != (face.expressionFrame?.sequence ?: -1)
        if (poseChanged) {
            if (renderedGeneration != face.generation || !appearedAt.isFinite()) {
                predictor.reset(); hair.reset(); appearedAt = now
            }
            predictor.offer(frame.pose, frame.captureSeconds, frame.trust.toDouble())
        }
        // 0.3.13: the head is re-posed on every display frame, extrapolated from the last
        // measurements to "now", instead of standing still until the next 30 Hz result.
        val viewer = hmd?.takeIf { it.size == 16 }?.let { doubleArrayOf(it[3].toDouble(), it[7].toDouble(), it[11].toDouble()) }
        val predicted = (if (predictionGain > 0.0) runCatching { predictor.predict(now, predictionGain, viewer) }.getOrNull() else null) ?: frame.pose
        // 0.3.14, optional: if the passthrough picture on the displays is older than the head pose the
        // head is drawn with, a world-locked head slides off the person whenever the wearer turns.
        // Moving it by the headset's own motion over that lag puts it back on the picture.
        val shown = if (hmd != null && hmdBefore != null && hmd.size == 16 && hmdBefore.size == 16)
            runCatching { StageRegistration.multiply(StageRegistration.multiply(hmd, StageRegistration.inverseRigid(hmdBefore)), predicted) }
                .getOrNull()?.takeIf { m -> m.all { it.isFinite() } } ?: predicted
        else predicted
        val pose = runCatching { FacePoseTransform.decompose(shown) }.getOrElse { FacePoseTransform.decompose(frame.pose) }
        run {
            val q = pose.quaternion
            val stage =
                Transform(
                    Vector3(pose.position[0], pose.position[1], pose.position[2]),
                    Quat(q[0], q[1], q[2], q[3]),
                    Vector3(pose.scale, pose.scale, pose.scale),
                )
            val local = owner.convertTransformFrom(stage, null)
            val transform = checkNotNull(head.components.get<TransformComponent>())
            if (stageSyncFrames++ % 90 == 0) syncStageRoot()
            bodyOccluder.follow(pose.position)
            if (neckEnabled && selected == FaceEffect.HEADLAB) neck.update(shown, now) else neck.clear()
            transform.position = local.position
            transform.quaternion = local.quaternion
            transform.scaleVector = local.scale
        }
        if (selected == FaceEffect.HEADLAB) stepHair(shown, now)
        // Fade in on (re)acquisition, fade out while the last measurement ages towards the hold limit.
        val age = now - checkNotNull(frame.readbackSeconds)
        applyFade(minOf(
            ((now - appearedAt) / FADE_IN_SECONDS).toFloat(),
            (1.0 - (age - FADE_OUT_START) / (FaceTrackingState.HOLD_SECONDS - FADE_OUT_START - FADE_OUT_MARGIN)).toFloat(),
        ))
        shownProbe?.invoke(shown, now, fadeValue)
        motionPeak = maxOf(motionPeak, predictor.lastSpeed); turnPeak = maxOf(turnPeak, predictor.lastTurn); leadPeak = maxOf(leadPeak, predictor.lastLead)
        // Share of display frames on which the head was being predicted: with a person sitting still
        // it should be near zero; if it is not, measurement noise is being read as motion.
        motionFrames++; ageSum += now - frame.captureSeconds; trustSum += frame.trust
        if (predictor.lastSpeed > PosePredictor.SPEED_START) movingFrames++
        if (predictor.lastTurn > PosePredictor.TURN_START) turningFrames++
        if (now - motionReportAt > 5.0) {
            if (motionFrames > 30)
                statsSink?.invoke("pose_predict gain=${f4(predictionGain.toFloat())} lead_ms=${mm(leadPeak * 1000)} peak_cm_s=${mm(motionPeak * 100)} " +
                    "peak_deg_s=${mm(Math.toDegrees(turnPeak))} moving_pct=${movingFrames * 100 / motionFrames} turning_pct=${turningFrames * 100 / motionFrames} " +
                    "age_ms=${mm(ageSum / motionFrames * 1000)} trust_pct=${(trustSum / motionFrames * 100).toInt()} vst_lag=${hmdBefore != null} frames=$motionFrames hair=${hair.weights.joinToString("/") { f4(it) }}")
            motionFrames = 0; movingFrames = 0; turningFrames = 0; ageSum = 0.0; trustSum = 0.0
            motionReportAt = now; motionPeak = 0.0; turnPeak = 0.0; leadPeak = 0.0
        }
        if (changed) {
            val switching = appliedEffect != selected || renderedGeneration != face.generation
            if (appliedEffect != selected) {
                occlusion.setEffect(selected)
                appliedEffect = selected
            }
            head.enabled = true
            if (selected == FaceEffect.HEADLAB) {
                avatar.offer(face)
                motion.pollStats()?.let { line ->
                    statsSink?.invoke("$line rest=${f4(motion.restLevel("eyeBlinkLeft"))}/${f4(motion.restLevel("eyeBlinkRight"))}")
                }
            }
            renderedSequence = frame.sequence
            renderedGeneration = face.generation
            renderedSurfaceSequence = face.surfaceFrame?.sequence ?: -1
            renderedExpressionSequence = face.expressionFrame?.sequence ?: -1
            head.enabled = true
            if (selected == FaceEffect.HEADLAB) avatar.advance(frameTimeNanos)
            if (switching) Log.i("HeadLab", "first_pose effect=$selected visible=$visible avatar=${avatar.variant}/${avatar.active} fit=${avatar.fitInfo} frame=${frame.sequence}")
            if (!poseChanged) return
            applied++
            if (applied == 1 || applied % 120 == 0)
                Log.i(
                    FaceLandmarkerRunner.TAG,
                    "face_effect_pose_applied frame=${frame.sequence} effect=$selected generation=${face.generation} " +
                        "stage=(${fmt(pose.position[0])},${fmt(pose.position[1])},${fmt(pose.position[2])})",
                )
            return
        }
        head.enabled = true
        if (selected == FaceEffect.HEADLAB) avatar.advance(frameTimeNanos)
        // Expression motion continues on display frames while acquisition runs independently.
        return
    }

    /** Hides live content. The cached preview placement is kept so preview can return to it. */
    fun hide() {
        if (!closed) {
            front.clear()
            bodyOccluder.clear()
            neck.clear()
            avatar.reset()
            predictor.reset(); hair.reset(); standard.sway(null); enhanced.sway(null)
            appearedAt = Double.NaN
            applyFade(1f)
            visibilityRevision++
            head.enabled = false
            previewIndex = -1
            if (grabbing) endGrab("hide")
            syncGrabHandle()
            surfaceGeneration = -1L
            surfaceSequence = -1
            renderedSequence = -1
            renderedSurfaceSequence = -1
            renderedExpressionSequence = -1
            renderedGeneration = -1L
        }
    }

    private fun light(name: String, yaw: Float, pitch: Float, lux: Float, color: Color4) =
        Entity().apply {
            setName(name)
            checkNotNull(components.get<TransformComponent>()).quaternion =
                Quat(Vector3(0f, 1f, 0f), yaw) * Quat(Vector3(1f, 0f, 0f), pitch)
            components.set(DirectionalLightComponent(color, lux, false))
        }

    override fun close() {
        if (closed) return
        closed = true
        if (cast !== builtin) cast.close()
        builtin.close()
        toonLight?.close(); toonLight = null
        front.close()
        bodyOccluder.close()
        calibrationGrid.close()
        neck.close()
        occlusion.close()
        optionsLauncher?.removeFromParent()
        optionsLauncher = null
        launcherAnchor.destroy(true)
        controls.destroy(true)
        owner.destroy(true)
        ready = false
    }

    companion object {
        const val NO_CHARACTER = "还没有角色 · 打开「角色」页看怎么导入"
        const val MAX_POSE_AGE_SECONDS = FaceTrackingState.HOLD_SECONDS
        /** Loss fade (0.3.13): opaque until the last measurement is this old, gone just before the hold ends. */
        const val FADE_OUT_START = .17
        const val FADE_OUT_MARGIN = .03
        const val FADE_IN_SECONDS = .15
        private val PREVIEW_FIT = intArrayOf(100, 0, 0, 0)
        private fun fmt(v: Float) = String.format(java.util.Locale.US, "%.3f", v)
        private fun mm(v: Double) = String.format(java.util.Locale.US, "%.1f", v)
        // Grab sphere around the face in head-local metres (eye midpoint ~ (0, .023, .040)).
        private const val GRAB_RADIUS = .14f
        private val GRAB_CENTER_Y = GrabMath.HEAD_PIVOT[1].toFloat()
        private val GRAB_CENTER_Z = GrabMath.HEAD_PIVOT[2].toFloat()
        private const val PROBE_PX = 1000f
        private fun f4(v: Float) = String.format(java.util.Locale.US, "%.4f", v)
        // A single gesture step above this is treated as a tracking glitch and dropped.
        private const val MAX_STEP_M = .5
        private val NODES = Regex("""nodes=(\d+)/(\d+)""")

        /** Row-major root matrix · measured PMX eye midpoint (model space) -> stage, metres. */
        private fun eyeStage(m: FloatArray): DoubleArray {
            val x = PreviewPlacement.EYE_X; val y = PreviewPlacement.EYE_Y; val z = PreviewPlacement.EYE_Z
            return DoubleArray(3) { r -> m[r * 4] * x + m[r * 4 + 1] * y + m[r * 4 + 2] * z + m[r * 4 + 3] }
        }
    }
}
