package com.pico.spatial.ml.sample.facelandmarker

import android.util.Log
import com.pico.spatial.core.ecs.BlendShapeControllerComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.resource.Material
import com.pico.spatial.core.ecs.resource.MaterialCullingMode
import com.pico.spatial.core.ecs.resource.PhysicallyBasedMaterial
import com.pico.spatial.core.ecs.resource.ShaderGraphMaterial
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Vector3
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.abs

/**
 * Single transform below the sample’s registered pose. Model coordinates: metres, +Z forward.
 * Both variants render through the normal opaque path; the transparent draw-order pass is only
 * entered while foreground occlusion is explicitly enabled (see [occlusionPass]).
 */
class HeadLabScene(private val motion: HeadMotion, val variant: String, private val pack: CharacterPack? = null) : AutoCloseable {
    private val mount = Entity().apply { setName("HeadLabFit-$variant"); enabled = false }
    val active get() = !closed && available && mount.enabledInHierarchy
    private val renderables = mutableListOf<Entity>()
    fun visibilityInfo(): String =
        "$variant mount=${mount.selfEnabled}/${mount.enabledInHierarchy} nodes=${renderables.count { it.enabledInHierarchy }}/${renderables.size} pass=${if (occluding) "occlusion" else "opaque"}"
    private val transform = checkNotNull(mount.components.get<TransformComponent>())
    private class Link(val control: BlendShapeControllerComponent, val slot: Int, val source: Int) {
        var previous = Float.NaN
    }
    private val links = mutableListOf<Link>()
    /** Hair-sway morph slots (0.3.13); source = index into [HairSway.TARGETS]. */
    private val hairLinks = mutableListOf<Link>()
    val hairChannels get() = hairLinks.size
    private var closed = false
    private var generation = -1L
    private var rejected = false
    private var order: FaceRenderOrder? = null
    var available = false
        private set
    var status = "头模载入中"
        private set
    var fitInfo = ""
        private set

    /** Nothing to load: an app build without a built-in character. */
    fun absent(reason: String) { if (!available) status = reason }

    fun fit(size: Int, x: Int, y: Int, z: Int) {
        val scale = size.coerceIn(85, 135) * .01f
        transform.scaleVector = Vector3(scale, scale, scale)
        fun metres(mm: Int) = mm.coerceIn(-50, 50) * .001f
        transform.position = Vector3(metres(x), metres(y), metres(z))
        fitInfo = "$size/$x/$y/$z"
    }

    suspend fun initialize(parent: Entity, order: FaceRenderOrder) {
        this.order = order
        parent.addChild(mount)
        var loaded: Entity? = null
        try {
            // 0.4.0: a character pack brings its own files; the built-in character stays in the assets.
            val source = if (pack == null) "asset://headlab/$variant.glb"
                else "file://${checkNotNull(if (variant == "toon") pack.toon else pack.base).absolutePath}"
            val model = Entity.loadSuspend(source)
            loaded = model
            currentCoroutineContext().ensureActive()
            check(!closed)
            mount.addChild(model)
            val bounds = model.getVisualBounds(mount, recursive = true, enabledOnly = false)
            check(!bounds.isEmpty() && bounds.size.x in (if (pack == null) .19f.. .39f else .10f..1.25f)) { "尺寸异常 ${bounds.size}" }
            fun visit(node: Entity) {
                if (node.components.get<ModelComponent>() != null) renderables.add(node)
                val names = node.components.get<ModelComponent>()?.mesh?.getBlendShapeNames().orEmpty()
                if (names.isNotEmpty()) {
                    if (node.components.get<BlendShapeControllerComponent>() == null) {
                        node.components.set(BlendShapeControllerComponent())
                    }
                    val c = checkNotNull(node.components.get<BlendShapeControllerComponent>())
                    names.forEachIndexed { slot, label ->
                        val source = motion.targets.indexOf(label)
                        if (source >= 0) links.add(Link(c, slot, source))
                        val sway = HairSway.TARGETS.indexOf(label)
                        if (sway >= 0) hairLinks.add(Link(c, slot, sway))
                    }
                    Log.i("HeadLab", "$variant node=${node.getName()} mesh channels=${names.size}, matched=${links.size} hair=${hairLinks.size}")
                }
                node.getChildren().forEach(::visit)
            }
            visit(model)
            check(renderables.isNotEmpty()) { "没有可渲染节点" }
            // Both GLBs carry their own vertex colours; neither is forced into the transparent
            // pass here. The occlusion pass is applied on demand and restored when disabled.
            prepareMaterials()
            val count = links.map { it.source }.distinct().size
            status = if (count == 0) "静态头模 · 未识别形态键名称"
                else "头模就绪 · 已匹配 $count/${motion.targets.size} 路驱动"
            Log.i("HeadLab", "$variant $status renderables=${renderables.size} pass=opaque")
            available = true
        } catch (cancel: CancellationException) {
            throw cancel
        } catch (e: Exception) {
            status = if (pack == null) "头模加载失败，可切换网格：${e.message}" 
                else if ("INVALID_CONTENT" in e.message.orEmpty()) "模型文件损坏，请重新生成角色包" else "模型打不开：${e.message?.take(80)}"
            Log.e("HeadLab", "$variant $status", e)
        } finally {
            if (!available) { links.clear(); hairLinks.clear(); renderables.clear(); loaded?.destroy(true) }
        }
    }

    // ---- Outline shells and exact-colour unlit output (0.3.5) ----------------------------------

    /** Inverted-hull outline nodes baked into the GLB (node name ends with "_Outline"). */
    private val outlines = mutableListOf<Entity>()
    val outlineCount get() = outlines.size
    var outlineOn = true
        private set

    private fun isOutline(node: Entity) =
        node.getName().endsWith("_Outline") ||
            node.components.get<ModelComponent>()?.materials?.any {
                (it as? UnlitMaterial)?.getName()?.startsWith("Outline") == true
            } == true

    /**
     * Outline shells have reversed winding: back-face culling keeps only the far half of the
     * slightly inflated shell, which shows as a silhouette line. The GLB also says
     * doubleSided=false; the culling mode is set explicitly so a loader default cannot turn the
     * shell into a solid cover. The enhanced variant draws its baked texture colours without tone
     * mapping so the authored toon palette is not shifted.
     */
    private fun prepareMaterials() {
        outlines.clear()
        renderables.forEach { node ->
            val shell = isOutline(node)
            if (shell) outlines.add(node)
            node.components.get<ModelComponent>()?.materials?.forEach { m ->
                when (m) {
                    is UnlitMaterial -> {
                        val before = "cull=${m.getCullingMode()} tone=${m.isApplyToneMapping()} blend=${m.getBlendingMode()} cut=${m.getOpacityThreshold()}"
                        if (shell) m.setCullingMode(MaterialCullingMode.BACK)
                        if (variant == "toon" || pack != null) m.setApplyToneMapping(false)
                        Log.i("HeadLab", "material variant=$variant node=${node.getName()} name=${m.getName()} unlit $before -> cull=${m.getCullingMode()} tone=${m.isApplyToneMapping()} outline=$shell")
                    }
                    is PhysicallyBasedMaterial -> {
                        if (shell) m.setCullingMode(MaterialCullingMode.BACK)
                        Log.i("HeadLab", "material variant=$variant node=${node.getName()} pbr cull=${m.getCullingMode()} outline=$shell")
                    }
                    else -> Log.i("HeadLab", "material variant=$variant node=${node.getName()} other=${m.javaClass.simpleName}")
                }
            }
        }
        setOutline(outlineOn)
    }

    fun setOutline(on: Boolean) {
        outlineOn = on
        outlines.forEach { it.enabled = on }
        if (outlines.isNotEmpty()) Log.i("HeadLab", "outline variant=$variant on=$on shells=${outlines.size}")
    }

    // ---- Real-time toon light (0.3.8, enhanced variant only) ----------------------------------

    private class Swap(val model: ModelComponent, val slot: Int, val original: Material)
    private val swaps = mutableListOf<Swap>()
    val realtime get() = swaps.isNotEmpty()

    /**
     * Puts the real-time ShaderGraph materials on the slots that use the baked Porcelain (face +
     * brows) and Rose (hair) materials; null restores the original baked materials. Outlines,
     * crown and ears stay baked. The foreground-occlusion pass is re-applied around the swap.
     */
    fun useRealtime(rt: ToonLighting?): Boolean {
        if (closed || !available) return rt == null
        val wasOccluding = occluding
        if (wasOccluding) occlusionPass(false)
        swaps.forEach { runCatching { it.model.materials[it.slot] = it.original }
            .onFailure { e -> Log.w("HeadLab", "rt_restore_failed slot=${it.slot}", e) } }
        swaps.clear()
        var face = 0; var hair = 0
        if (rt != null) {
            renderables.forEach { node ->
                val model = node.components.get<ModelComponent>() ?: return@forEach
                for (slot in 0 until model.materials.size) {
                    val m = model.materials[slot]
                    val target = when ((m as? UnlitMaterial)?.getName()) {
                        "Porcelain" -> rt.face.also { face++ }
                        "Rose" -> rt.hair.also { hair++ }
                        else -> null
                    } ?: continue
                    // Keep the baked material alive while it is off the model, so it can go back.
                    runCatching { m.toGlobal() }
                    swaps.add(Swap(model, slot, m))
                    model.materials[slot] = target
                }
            }
        }
        if (wasOccluding) occlusionPass(true)
        val ok = rt == null || (face > 0 && hair > 0)
        Log.i("HeadLab", "rt_swap variant=$variant on=${rt != null} faceSlots=$face hairSlots=$hair ok=$ok occlusion=$occluding")
        return ok
    }

    fun preview(index: Int) {
        if (closed || !available) return
        mount.enabled = true
        val preset = pack?.preset(index)
        links.forEach { link ->
            val label = motion.targets[link.source]
            val weight = when {
                preset != null -> preset[label] ?: 0f
                index == 1 && label == "M39" -> 1f
                index == 2 && label in listOf("M18", "M24") -> .85f
                index == 2 && label == "M31" -> .52f
                else -> 0f
            }
            if (!link.control.setBlendShapeWeight(link.slot, weight)) status = "预览写入异常：$label"
            link.previous = weight
        }
    }

    /** Debug-only (0.3.13): fixed weights by morph name on the preview head, e.g. GazeL=1. */
    fun debugWeights(values: Map<String, Float>): Int {
        if (closed || !available) return 0
        var written = 0
        links.forEach { l ->
            val w = values[motion.targets[l.source]] ?: return@forEach
            if (l.control.setBlendShapeWeight(l.slot, w)) { l.previous = w; written++ }
        }
        hairLinks.forEach { l ->
            val w = values[HairSway.TARGETS[l.source]] ?: return@forEach
            if (l.control.setBlendShapeWeight(l.slot, w)) { l.previous = w; written++ }
        }
        return written
    }

    /** Hair secondary motion: [weights] in [HairSway.TARGETS] order (null = back to rest). */
    fun sway(weights: FloatArray?) {
        if (closed || !available || hairLinks.isEmpty()) return
        hairLinks.forEach { l ->
            val w = weights?.get(l.source) ?: 0f
            if (!l.previous.isFinite() || abs(l.previous - w) > .002f || (w == 0f && l.previous != 0f)) {
                if (l.control.setBlendShapeWeight(l.slot, w)) l.previous = w
            }
        }
    }

    fun offer(face: TrackedFace) {
        if (face.generation < generation) return
        if (!available || closed) return
        if (generation != face.generation) {
            reset(); generation = face.generation
        }
        mount.enabled = true
        val f = face.expressionFrame ?: return
        motion.offer(face.generation, f.captureSeconds, f.readbackSeconds, face.expressions)
    }

    fun advance(nanos: Long) {
        if (!available || closed || !mount.enabledInHierarchy) return
        motion.step(nanos, System.nanoTime() * 1e-9)
        push()
    }

    /** Writes the shared motion weights without stepping time (used on hand-over). */
    private fun push() {
        links.forEach { l ->
            val w = motion.weights[l.source]
            if (!l.previous.isFinite() || abs(l.previous - w) > .001f || (w == 0f && l.previous != 0f)) {
                if (l.control.setBlendShapeWeight(l.slot, w)) l.previous = w
                else if (!rejected) {
                    rejected = true
                    status = "权重写入异常，请核对设备 SDK"
                    Log.w("HeadLab", "$variant $status")
                }
            }
        }
    }

    /**
     * Live hand-over from [from]: same track generation, same shared motion state and the same
     * mount visibility. The caller's head transform is untouched, so the world pose is kept.
     */
    fun takeOver(from: HeadLabScene) {
        if (closed || !available) return
        generation = from.generation
        rejected = false
        links.forEach { it.previous = Float.NaN }
        hairLinks.forEach { it.previous = Float.NaN }
        mount.enabled = from.mount.selfEnabled
        if (mount.selfEnabled) push()
    }

    /** True when this variant can actually be displayed in its current state. */
    fun displayable(expectVisible: Boolean): Boolean {
        if (closed || !available || renderables.isEmpty()) return false
        if (!expectVisible) return true
        if (!mount.selfEnabled) return false
        return if (mount.enabledInHierarchy) renderables.any { it.enabledInHierarchy }
            else renderables.any { it.selfEnabled }
    }

    /** Hides this variant without touching the shared motion (counterpart of [takeOver]). */
    fun release() {
        if (closed) return
        mount.enabled = false; generation = -1L; rejected = false
        links.forEach { it.previous = Float.NaN }; hairLinks.forEach { it.previous = Float.NaN }
    }

    fun reset() {
        mount.enabled = false; generation = -1L; motion.reset(); rejected = false
        links.forEach { it.previous = Float.NaN }; hairLinks.forEach { it.previous = Float.NaN }
    }

    // ---- Occlusion pass ------------------------------------------------------------------------

    private var grouped = false
    var occluding = false
        private set

    /**
     * Lets the depth-only surfaces (hand, neck, body) cut this model: the renderables join the
     * occluders' draw-order group once and keep their own opaque materials.
     *
     * Device check 0.3.12 (preview head + neck/body occluders, composited screenshot): opaque
     * materials in the group are cut correctly. The 0.3.4-0.3.11 version also switched every
     * material to TRANSPARENT blending, which made the whole unlit head invisible while any
     * occluder was on, and its restore re-applied TRANSPARENT to the material shared by face and
     * brows. No DrawOrderGroupComponent removal API is known, so membership is kept after disable;
     * without occluder entities it has no visible effect.
     */
    fun occlusionPass(enable: Boolean): Boolean {
        if (closed || !available) return !enable
        if (enable == occluding) return true
        return try {
            if (enable && !grouped) {
                val o = checkNotNull(order) { "缺少绘制顺序" }
                renderables.forEach { o.model(it) }
                grouped = true
            }
            occluding = enable
            Log.i("HeadLab", "occlusion_pass variant=$variant ${if (enable) "on" else "off"} renderables=${renderables.size} materials=opaque")
            true
        } catch (e: Exception) {
            Log.w("HeadLab", "occlusion_pass variant=$variant enable=$enable failed", e)
            false
        }
    }

    override fun close() {
        if (closed) return
        closed = true; links.clear(); hairLinks.clear(); renderables.clear()
        swaps.forEach { runCatching { it.original.close() } }; swaps.clear()
        mount.destroy(true)
    }
}
