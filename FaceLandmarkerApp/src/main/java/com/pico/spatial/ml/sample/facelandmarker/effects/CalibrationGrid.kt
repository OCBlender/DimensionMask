package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.resource.BlendingMode
import com.pico.spatial.core.ecs.resource.MaterialCullingMode
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Color4

/**
 * Debug-only (0.3.12): Stage-fixed marker quads at known directions in the HMD frame, used to
 * measure how the compositor projects app content against the passthrough image. FAR and NEAR
 * layers separate the viewpoint from the projection; one AXIS marker sits on the HMD forward axis.
 */
class CalibrationGrid : AutoCloseable {
    val root = Entity().apply { setName("calibration-grid"); enabled = false }
    private val meshes = mutableListOf<MeshResource>()
    private val materials = mutableListOf<UnlitMaterial>()
    private val nodes = mutableListOf<Entity>()

    class Layer(val name: String, val depth: Float, val tans: List<Pair<Float, Float>>, val half: Float, val color: Color4)

    /** [hmd] is the row-major head -> Stage matrix. Returns a description of what was drawn. */
    fun show(hmd: FloatArray): String {
        hide()
        val preparation = FaceMeshPreparation()
        for (layer in LAYERS) {
            val vertices = FloatArray(layer.tans.size * 12)
            val indices = ArrayList<Int>(layer.tans.size * 6)
            layer.tans.forEachIndexed { n, (tx, ty) ->
                val d = layer.depth
                val h = layer.half * d
                val corners = arrayOf(-h to -h, h to -h, h to h, -h to h)
                corners.forEachIndexed { c, (ox, oy) ->
                    val x = tx * d + ox; val y = ty * d + oy; val z = -d
                    val o = (n * 4 + c) * 3
                    for (r in 0..2) vertices[o + r] = hmd[r * 4] * x + hmd[r * 4 + 1] * y + hmd[r * 4 + 2] * z + hmd[r * 4 + 3]
                }
                val b = n * 4
                indices += listOf(b, b + 1, b + 2, b, b + 2, b + 3)
            }
            val data = preparation.prepare(vertices, indices)
            val mesh = MeshResource.createWithMeshModel(data.model, data.bounds, "Calib${layer.name}")
            val material = UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                setBaseColor(layer.color); setCullingMode(MaterialCullingMode.NONE)
                setDepthTest(false); setDepthWrite(false); setApplyToneMapping(false)
            }
            meshes += mesh; materials += material
            root.addChild(Entity().apply { setName("calib-${layer.name}"); components.set(ModelComponent(mesh, material)) }.also { nodes += it })
        }
        root.enabled = true
        return LAYERS.joinToString(";") { l -> "${l.name}:d=${l.depth}:half=${l.half}:" + l.tans.joinToString("|") { "${it.first},${it.second}" } }
    }

    fun hide() {
        root.enabled = false
        nodes.forEach { it.destroy(true) }; nodes.clear()
        meshes.forEach { runCatching { it.close() } }; meshes.clear()
        materials.clear()
    }

    override fun close() { hide(); root.destroy(true) }

    companion object {
        private fun grid(xs: List<Float>, ys: List<Float>) = ys.flatMap { y -> xs.map { x -> x to y } }
        val LAYERS = listOf(
            Layer("far", 6f, grid(listOf(-.7f, -.5f, -.3f, -.1f, .1f, .3f, .5f, .7f), listOf(-.5f, -.3f, -.1f, .1f, .3f, .5f)), .012f, Color4(1f, 0f, 1f, 1f)),
            Layer("near", 1.5f, grid(listOf(-.6f, -.4f, -.2f, .2f, .4f, .6f), listOf(-.4f, -.2f, .2f, .4f)), .012f, Color4(0f, 1f, 0f, 1f)),
            Layer("axis", 6f, listOf(0f to 0f), .02f, Color4(0f, 0f, 1f, 1f)),
        )
    }
}
