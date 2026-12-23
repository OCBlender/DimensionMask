package com.pico.spatial.ml.sample.facelandmarker

import android.util.Log
import com.pico.spatial.core.ecs.LoadType
import com.pico.spatial.core.ecs.resource.AssetBundle
import com.pico.spatial.core.ecs.resource.MaterialCullingMode
import com.pico.spatial.core.ecs.resource.ShaderGraphMaterial
import com.pico.spatial.core.ecs.resource.TextureColorSpace
import com.pico.spatial.core.ecs.resource.TextureCreateOption
import com.pico.spatial.core.ecs.resource.TextureResource
import com.pico.spatial.core.math.Vector3
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.abs

/**
 * Real-time toon light for the enhanced head (0.3.8, experimental).
 *
 * Two ShaderGraph materials from toonrt/toon-rt.bundle (authored in Spatial Editor, FaceProbe
 * rt/make_usda.py): ToonFace = toon face SDF threshold + N·L fallback, ToonHair = N·L + Hair_N.b
 * terminator offset. Both pick per pixel between a fully lit and a fully shadowed albedo baked by
 * FaceProbe rt/bake_rt.py, and output unlit colour (no tone mapping), so the frontal key gives
 * the same image as the baked 0.3.7 textures. The light direction is set every frame.
 *
 * The SDK exposes no real-world light direction, so the key is virtual: either fixed in the world
 * where it was when enabled, or locked to the viewer. Nothing here reads the camera image.
 */
class ToonLighting private constructor(
    private val bundle: AssetBundle,
    val face: ShaderGraphMaterial,
    val hair: ShaderGraphMaterial,
    private val textures: List<TextureResource>,
) : AutoCloseable {
    private val last = DoubleArray(7) { Double.NaN }
    var updates = 0
        private set

    /** Light directions in the head object frame (towards the light). Skips tiny changes. */
    fun apply(body: DoubleArray, hairKey: DoubleArray) {
        val w = ToonLightMath.sdfW(body); val side = ToonLightMath.sdfSide(body)
        val next = doubleArrayOf(body[0], body[1], body[2], hairKey[0], hairKey[1], hairKey[2], w + 10 * side)
        if (next.indices.all { abs(next[it] - last[it]) < EPS }) return
        face.setParameter("LightDir", Vector3(body[0].toFloat(), body[1].toFloat(), body[2].toFloat()))
        face.setParameter("SdfW", w.toFloat())
        face.setParameter("SdfSide", side.toFloat())
        hair.setParameter("LightDir", Vector3(hairKey[0].toFloat(), hairKey[1].toFloat(), hairKey[2].toFloat()))
        next.copyInto(last)
        updates++
    }

    override fun close() {
        runCatching { face.close() }; runCatching { hair.close() }
        textures.forEach { runCatching { it.close() } }
        runCatching { bundle.close() }
    }

    companion object {
        const val BUNDLE = "asset://toonrt/toon-rt.bundle"
        private val SCENE_PREFIXES = listOf("Scenes/Hi/Root/", "Hi/Root/")
        private const val EPS = 1e-3

        private fun material(bundle: AssetBundle, name: String): ShaderGraphMaterial {
            var failure: Throwable? = null
            for (prefix in SCENE_PREFIXES) {
                try {
                    val m = ShaderGraphMaterial.loadFromAssetBundle(bundle, prefix + name)
                    if (m.valid) { Log.i("HeadLab", "rt_material path=$prefix$name"); return m }
                    m.close()
                } catch (e: Exception) { failure = e }
            }
            throw IllegalStateException("material $name not in bundle", failure)
        }

        private fun texture(path: String, raw: Boolean) =
            TextureResource(
                "headlab/rt/$path",
                LoadType.FROM_ASSETS,
                TextureCreateOption().apply {
                    name = path
                    colorSpace = if (raw) TextureColorSpace.RAW else TextureColorSpace.SRGB
                },
            ).also { it.toGlobal(); check(it.valid) { "texture $path invalid" } }

        private class Loaded(
            val bundle: AssetBundle,
            val face: ShaderGraphMaterial,
            val hair: ShaderGraphMaterial,
            val tex: Map<String, TextureResource>,
        )

        /** Synchronous resource loads (several seconds): run on the IO dispatcher, as the SDK
         * recommends for synchronous loaders. Everything or nothing. */
        private fun loadResources(): Loaded {
            val bundle = AssetBundle.load(BUNDLE)
            val owned = mutableListOf<AutoCloseable>()
            try {
                val face = material(bundle, "ToonFace").also { owned.add(it); it.toGlobal() }
                val hair = material(bundle, "ToonHair").also { owned.add(it); it.toGlobal() }
                val tex = listOf(
                    "face_lit.png" to false, "face_shadow.png" to false, "face_sdf.png" to true,
                    "hair_lit.png" to false, "hair_shadow.png" to false, "hair_data.png" to true,
                ).associate { (p, raw) -> p to texture(p, raw).also(owned::add) }
                return Loaded(bundle, face, hair, tex)
            } catch (e: Throwable) {
                owned.forEach { runCatching { it.close() } }
                runCatching { bundle.close() }
                throw e
            }
        }

        /** Loads on IO, binds parameters on the caller (main) thread; throws on any failure. */
        suspend fun load(): ToonLighting {
            val t0 = System.nanoTime()
            val loaded = withContext(Dispatchers.IO) { loadResources() }
            val t1 = System.nanoTime()
            val bundle = loaded.bundle; val face = loaded.face; val hair = loaded.hair; val tex = loaded.tex
            try {
                Log.i("HeadLab", "rt_params face=${face.getParameterNames().sorted()} hair=${hair.getParameterNames().sorted()}")
                face.setParameter("LitTex", tex.getValue("face_lit.png"))
                face.setParameter("ShadowTex", tex.getValue("face_shadow.png"))
                face.setParameter("SdfTex", tex.getValue("face_sdf.png"))
                face.setParameter("SdfSharp", 20f)
                face.setParameter("NdlBias", .333f)
                face.setParameter("NdlSharp", 12f)
                face.setParameter("Strength", 1f)
                hair.setParameter("LitTex", tex.getValue("hair_lit.png"))
                hair.setParameter("ShadowTex", tex.getValue("hair_shadow.png"))
                hair.setParameter("DataTex", tex.getValue("hair_data.png"))
                hair.setParameter("OffScale", 4f)
                hair.setParameter("Bias", .333f)
                hair.setParameter("Sharp", 12f)
                hair.setParameter("Strength", 1f)
                for (m in listOf(face, hair)) {
                    m.setCullingMode(MaterialCullingMode.NONE)
                    m.setDepthTest(true); m.setDepthWrite(true)
                }
                val rt = ToonLighting(bundle, face, hair, tex.values.toList())
                rt.apply(ToonLightMath.BODY, ToonLightMath.HAIR)
                Log.i(
                    "HeadLab",
                    "rt_loaded ioMs=${(t1 - t0) / 1_000_000} bindMs=${(System.nanoTime() - t1) / 1_000_000} " +
                        "textures=${tex.size} blend=${face.getBlendingMode()} cull=${face.getCullingMode()}",
                )
                return rt
            } catch (e: Throwable) {
                runCatching { face.close() }; runCatching { hair.close() }
                tex.values.forEach { runCatching { it.close() } }
                runCatching { bundle.close() }
                throw e
            }
        }
    }
}
