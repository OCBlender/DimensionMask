package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.ShaderGraphMaterial
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Depth-only neck below the tracked head (0.3.12): [NeckChain] segments drawn as overlapping
 * elliptical tubes, so the real neck shows through the character's back hair. Static meshes; only
 * the segment transforms change per frame. The parent must be the Stage-space root.
 */
class NeckOccluder : AutoCloseable {
    private val root = Entity().apply { setName("neck-depth"); enabled = false }
    private val segments = mutableListOf<Entity>()
    private val meshes = mutableListOf<MeshResource>()
    private var torsoYaw: Double? = null
    private var lastSeconds = 0.0
    private var closed = false
    val ready get() = segments.size == NeckChain.SEGMENTS && !closed
    val shown get() = !closed && root.selfEnabled

    suspend fun initialize(parent: Entity, order: FaceRenderOrder, material: ShaderGraphMaterial) {
        check(segments.isEmpty() && !closed)
        val preparation = FaceMeshPreparation()
        val built = withContext(Dispatchers.IO) {
            List(NeckChain.SEGMENTS) { i ->
                val (vertices, indices) = NeckChain.tube(i)
                val data = preparation.prepare(vertices, indices.asList())
                MeshResource.createWithMeshModel(data.model, data.bounds, "NeckDepth$i").apply { toGlobal() }
            }
        }
        if (closed) { built.forEach { it.close() }; return }
        built.forEachIndexed { i, mesh ->
            val entity = Entity().apply { setName("neck-depth-$i"); components.set(ModelComponent(mesh, material)) }
            order.depthFace(entity)
            root.addChild(entity)
            segments += entity; meshes += mesh
        }
        parent.addChild(root)
    }

    /** [pose]: row-major face -> Stage similarity of the frame being displayed. */
    fun update(pose: FloatArray, seconds: Double) {
        if (!ready) return
        val yaw = NeckChain.followYaw(torsoYaw, NeckChain.headYaw(pose), seconds - lastSeconds)
        torsoYaw = yaw; lastSeconds = seconds
        val scale = kotlin.math.sqrt((0..2).sumOf { pose[it * 4].toDouble() * pose[it * 4] }).toFloat()
        NeckChain.solve(pose, yaw).forEachIndexed { i, s ->
            checkNotNull(segments[i].components.get<TransformComponent>()).apply {
                position = Vector3(s.position[0].toFloat(), s.position[1].toFloat(), s.position[2].toFloat())
                quaternion = Quat(s.quaternion[0].toFloat(), s.quaternion[1].toFloat(), s.quaternion[2].toFloat(), s.quaternion[3].toFloat())
                scaleVector = Vector3(scale, scale, scale)
            }
        }
        if (!root.selfEnabled) root.enabled = true
    }

    fun clear() {
        if (!closed && root.selfEnabled) root.enabled = false
        torsoYaw = null
    }

    override fun close() {
        if (closed) return
        closed = true
        root.destroy(true)
        meshes.forEach { runCatching { it.close() } }; meshes.clear(); segments.clear()
    }
}
