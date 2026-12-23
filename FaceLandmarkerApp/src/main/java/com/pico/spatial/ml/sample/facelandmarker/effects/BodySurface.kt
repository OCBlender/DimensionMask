package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.ShaderGraphMaterial
import com.pico.spatial.ml.sample.perception.StageRegistration
import kotlinx.coroutines.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * Stage-space depth-only sheet built from the person mask (0.3.9; smooth outline 0.3.12): the
 * real neck, shoulders and torso, placed a few centimetres behind the face, so the character's long hair hanging behind
 * them is hidden like a Douyin-style head effect. The mesh holds only the silhouette in use (see [BodyCrop.contour]).
 */
class BodySurface : AutoCloseable {
    private val entity = Entity().apply { setName("body-depth"); enabled = false }
    private val mutex = Mutex()
    private val preparation = FaceMeshPreparation()
    private var material: ShaderGraphMaterial? = null
    private var ordering: FaceRenderOrder? = null
    private var mesh: MeshResource? = null
    private var closed = false
    private var writing = false
    private var revision = 0L
    private var expires = 0L
    private var smoothed: FloatArray? = null
    private var smoothedAt = Double.NEGATIVE_INFINITY
    private var shape = 0 to 0

    fun attach(parent: Entity, order: FaceRenderOrder, surface: ShaderGraphMaterial) {
        parent.addChild(entity); order.depthFace(entity); material = surface; ordering = order
    }

    fun clear() {
        if (!closed) entity.enabled = false
        revision++; expires = 0L; smoothed = null; anchor = null; displayed = null
    }

    // Between two segmentation results (~10 Hz) the sheet rides along with the tracked head, so a
    // person who walks does not leave their silhouette behind. Translation only.
    private var anchor: FloatArray? = null
    private var displayed: FloatArray? = null
    private fun applyOffset() {
        val from = anchor; val to = displayed
        var dx = 0f; var dy = 0f; var dz = 0f
        if (from != null && to != null) {
            dx = to[0] - from[0]; dy = to[1] - from[1]; dz = to[2] - from[2]
            // A larger jump between mask and pose is a re-detection, not motion.
            if (dx * dx + dy * dy + dz * dz > MAX_FOLLOW_M * MAX_FOLLOW_M) { dx = 0f; dy = 0f; dz = 0f }
        }
        checkNotNull(entity.components.get<com.pico.spatial.core.ecs.TransformComponent>()).position =
            com.pico.spatial.core.math.Vector3(dx, dy, dz)
    }
    /** [faceStage]: Stage position of the face pose currently displayed. */
    fun follow(faceStage: FloatArray) {
        if (closed) return
        displayed = faceStage.copyOf()
        if (entity.selfEnabled) applyOffset()
    }

    /** Hides a sheet that has not been refreshed recently (tracking lost or segmentation stalled). */
    fun expire(now: Long) {
        if (expires != 0L && now > expires) clear()
    }

    /** Returns the number of occluding cells, 0 when nothing is shown. */
    suspend fun update(frame: FaceLandmarkerRunner.BodyMaskFrame, behindFaceM: Double): Int = mutex.withLock {
        if (closed) return@withLock 0
        val saved = revision
        // Light temporal smoothing against mask flicker; restart after a gap.
        val previous = smoothed
        val mask = if (previous != null && frame.captureSeconds - smoothedAt in 0.0..0.4)
            FloatArray(frame.mask.size) { .45f * previous[it] + .55f * frame.mask[it] }
        else frame.mask.copyOf()
        smoothed = mask; smoothedAt = frame.captureSeconds
        val t0 = System.nanoTime()
        val data = withContext(Dispatchers.Default) {
            // World up (Stage +Y) seen from the camera: the second row of the camera -> Stage rotation.
            val up = floatArrayOf(frame.cameraToStage[4], frame.cameraToStage[5], frame.cameraToStage[6])
            val sheet = BodyCrop.contour(mask, frame.crop, frame.chinY, THRESHOLD, frame.intrinsics, frame.faceDepth + behindFaceM, up)
            if (sheet.triangles == 0) return@withContext null
            val stage = StageRegistration.transformVertices(frame.cameraToStage, sheet.vertices)
            if (!stage.all(Float::isFinite)) return@withContext null
            Triple(preparation.prepare(stage, sheet.indices.asList()), sheet.triangles, sheet.vertices.size)
        }
        val t1 = System.nanoTime()
        if (closed || saved != revision) return@withLock 0
        if (data == null) { entity.enabled = false; return@withLock 0 }
        val current = mesh
        var fresh: MeshResource? = null
        writing = true
        try {
            withContext(Dispatchers.IO) {
                val d = data.first
                // In-place replacement only between meshes of the same size.
                if (current == null || shape != (data.third to data.second) || !current.replaceWithMeshModel(d.model, d.bounds)) {
                    fresh = MeshResource.createWithMeshModel(d.model, d.bounds, "BodyDepth").apply { toGlobal() }
                }
            }
            val uploadMs = (System.nanoTime() - t1) / 1_000_000
            if (uploadMs > 60) android.util.Log.w("HeadLab", "body_upload_slow prep_ms=${(t1 - t0) / 1_000_000} upload_ms=$uploadMs triangles=${data.second}")
            currentCoroutineContext().ensureActive()
            if (closed || saved != revision) return@withLock 0
            fresh?.let { next ->
                entity.components.set(ModelComponent(next, checkNotNull(material)))
                ordering?.depthFace(entity)
                mesh = next; fresh = null; current?.close()
            }
            shape = data.third to data.second
            expires = System.nanoTime() + HOLD_NS
            anchor = frame.faceStage
            applyOffset()
            entity.enabled = true
            data.second
        } finally {
            fresh?.close(); writing = false
            if (closed) { mesh?.close(); mesh = null }
        }
    }

    override fun close() {
        if (closed) return
        clear(); closed = true; entity.destroy(true); material = null
        if (!writing) { mesh?.close(); mesh = null }
    }

    companion object {
        const val THRESHOLD = .5f
        /** Segmentation runs at ~10 Hz; keep the last sheet a little longer than one period. */
        const val HOLD_NS = 400_000_000L
        const val MAX_FOLLOW_M = .25f
    }
}
