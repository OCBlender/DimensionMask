package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.ShaderGraphMaterial
import com.pico.spatial.ml.sample.perception.StageRegistration
import kotlinx.coroutines.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/** Stage-space depth-only mesh. Its parent is the scene's Stage-space root (0.3.12), never the avatar. */
class FrontSurface(private val triangles: List<Int>) : AutoCloseable {
    private val entity = Entity().apply { setName("near-face-depth"); enabled = false }
    private val mutex = Mutex()
    private val preparation = FaceMeshPreparation()
    private var material: ShaderGraphMaterial? = null
    private var ordering: FaceRenderOrder? = null
    private var mesh: MeshResource? = null
    private var closed = false
    private var writing = false
    private var pointCount = -1
    private var busyGeneration = -1L
    private var revision = 0L
    private var generation = -1L
    private var expires = 0L
    fun attach(parent: Entity, order: FaceRenderOrder, surface: ShaderGraphMaterial) {
        parent.addChild(entity); order.depthFace(entity); material = surface; ordering = order
    }
    fun clear() {
        if (!closed) entity.enabled = false
        revision++; generation = -1L; expires = 0L
    }
    fun expire(now: Long, id: Long?) {
        if (generation != -1L && (now > expires || generation != id)) clear()
        if (busyGeneration != -1L && busyGeneration != id) { clear(); busyGeneration = -1L }
    }
    suspend fun update(depth: FloatArray, face: TrackedFace, headset: FloatArray, stamp: Long, gap: Int): Int = mutex.withLock {
        if (closed) return@withLock 0
        busyGeneration = face.generation
        val saved = revision
        val frame = face.surfaceFrame ?: run { clear(); return@withLock 0 }
        val data = withContext(Dispatchers.Default) {
            val local = StageRegistration.transformVertices(StageRegistration.inverseRigid(headset), frame.vertices)
            val result = FrontMask.build(depth, local, triangles, gap) ?: return@withContext null
            val stage = StageRegistration.transformVertices(headset, result.points)
            preparation.prepare(stage, result.indices) to result.cells
        }
        if (closed || saved != revision) return@withLock 0
        if (data == null || System.nanoTime()-stamp > 100_000_000L) {clear(); return@withLock 0}
        val current=mesh
        var fresh: MeshResource?=null
        writing=true
        try {
            withContext(Dispatchers.IO) {
                val d=data.first
                if (current == null || pointCount != data.second || !current.replaceWithMeshModel(d.model,d.bounds)) {
                    fresh=MeshResource.createWithMeshModel(d.model,d.bounds,"NearFace").apply { toGlobal() }
                }
            }
            currentCoroutineContext().ensureActive()
            if (closed || saved != revision) return@withLock 0
            fresh?.let { next ->
                entity.components.set(ModelComponent(next,checkNotNull(material)))
                ordering?.depthFace(entity)
                mesh=next;fresh=null;current?.close()
            }
            pointCount=data.second
            generation=face.generation;expires=stamp+125_000_000L
            entity.enabled=System.nanoTime()<expires
            data.second
        } finally {
            fresh?.close();writing=false
            if (closed) {mesh?.close();mesh=null}
        }
    }
    override fun close() {
        if (closed) return
        clear();closed=true;entity.destroy(true);material=null
        if (!writing) {mesh?.close();mesh=null}
    }
}
