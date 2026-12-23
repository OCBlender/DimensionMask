package com.pico.spatial.ml.sample.facelandmarker

import java.io.File
import org.json.JSONException
import org.json.JSONObject

/**
 * A character made with the `dimask` command line (see dimask/ in this repository): a folder with a
 * manifest, one or two GLB heads already in the app's head space, and an expression table.
 * Anything in the folder may be wrong; [read] reports that in words the panel can show.
 */
class CharacterPack private constructor(
    val id: String,
    val name: String,
    val author: String,
    val base: File,
    val toon: File?,
    val toonFirst: Boolean,
    val mapping: String,
    private val presets: Map<String, Map<String, Float>>,
) {
    /** Morph weights of the panel's preview buttons: 1 = blink, 2 = smile, others = neutral. */
    fun preset(index: Int): Map<String, Float> = when (index) {
        1 -> presets["blink"]
        2 -> presets["smile"]
        else -> null
    }.orEmpty()

    companion object {
        const val VERSION = 1
        const val MANIFEST = "character.json"
        val ID = Regex("[a-z0-9][a-z0-9_-]{0,39}")
        private val FILE = Regex("[a-z0-9][a-z0-9_-]{0,39}\\.(glb|tsv)")
        private const val MAX_TEXT = 1_000_000L
        private const val MAX_GLB = 200_000_000L

        /** Throws [IllegalArgumentException] with a readable message when the pack cannot be used. */
        fun read(dir: File): CharacterPack {
            val file = File(dir, MANIFEST)
            require(file.isFile) { "缺少 $MANIFEST" }
            require(file.length() <= MAX_TEXT) { "$MANIFEST 过大" }
            val m = try { JSONObject(file.readText()) } catch (e: JSONException) { throw IllegalArgumentException("$MANIFEST 不是有效的 JSON", e) }
            require(m.optString("format") == "dimask.character") { "不是角色包" }
            require(m.optInt("version") == VERSION) { "角色包版本 ${m.optInt("version")} 与应用不匹配" }
            val id = m.optString("id")
            require(ID.matches(id) && id == dir.name) { "角色编号与文件夹名不一致" }
            val name = m.optString("name").replace(Regex("\\s+"), " ").trim().take(40)
            require(name.isNotEmpty()) { "角色没有名字" }
            fun part(label: String, limit: Long): File {
                require(FILE.matches(label)) { "文件名无效：${label.take(40)}" }
                return File(dir, label).also {
                    require(it.isFile) { "缺少 $label" }
                    require(it.length() in 1..limit) { "$label 大小异常" }
                }
            }
            val models = requireNotNull(m.optJSONObject("models")) { "角色包没有模型" }
            val toon = models.optString("toon").takeIf { it.isNotEmpty() }?.let { part(it, MAX_GLB) }
            val presets = m.optJSONObject("presets")?.let { all ->
                all.keys().asSequence().associateWith { key ->
                    val weights = all.optJSONObject(key) ?: JSONObject()
                    weights.keys().asSequence().associateWith { weights.optDouble(it, 0.0).takeIf(Double::isFinite)?.coerceIn(0.0, 1.0)?.toFloat() ?: 0f }
                }
            }.orEmpty()
            return CharacterPack(
                id, name, m.optString("author").replace(Regex("\\s+"), " ").trim().take(60),
                part(models.optString("base"), MAX_GLB), toon, toon != null && m.optString("default_look", "toon") == "toon",
                part(m.optString("mapping"), MAX_TEXT).readText(), presets,
            )
        }
    }
}

/** What the app tells the command line after a request (state.json). */
class CharacterReport(
    val nonce: String?, val current: String?, val live: Boolean, val busy: Boolean,
    val status: String, val look: String, val error: String?, val version: String,
)

/**
 * The characters folder in the app's own external storage. `dimask` copies packs there over adb,
 * leaves request.json, and reads the answer from state.json. Blocking I/O: call off the main thread.
 */
class CharacterStore(private val root: File) {
    class Entry(val id: String, val name: String, val author: String, val thumb: File?, val problem: String?)
    class Request(val nonce: String, val select: String?)

    fun prepare() { root.mkdirs() }

    fun list(): List<Entry> = root.listFiles().orEmpty()
        .filter { it.isDirectory && CharacterPack.ID.matches(it.name) }
        .map { dir ->
            val thumb = File(dir, "thumb.png").takeIf { it.isFile && it.length() < 2_000_000L }
            try {
                val p = CharacterPack.read(dir)
                Entry(p.id, p.name, p.author, thumb, null)
            } catch (e: Exception) {
                Entry(dir.name, dir.name, "", thumb, e.message ?: e.javaClass.simpleName)
            }
        }.sortedBy { it.name }

    fun read(id: String): CharacterPack {
        require(CharacterPack.ID.matches(id)) { "角色编号无效" }
        val dir = File(root, id)
        require(dir.isDirectory) { "头显里没有这个角色" }
        return CharacterPack.read(dir)
    }

    fun delete(id: String): Boolean = CharacterPack.ID.matches(id) && File(root, id).deleteRecursively()

    /** The latest request, or null when there is none (or it is half written). */
    fun request(): Request? {
        val file = File(root, "request.json")
        if (!file.isFile || file.length() > 4096) return null
        return try {
            val r = JSONObject(file.readText())
            val nonce = r.optString("nonce").take(64)
            if (nonce.isEmpty()) null else Request(nonce, if (r.isNull("select")) null else r.optString("select"))
        } catch (e: Exception) { null }
    }

    fun report(r: CharacterReport, entries: List<Entry>) {
        val list = org.json.JSONArray()
        entries.forEach { e -> list.put(JSONObject().put("id", e.id).put("name", e.name).put("problem", e.problem ?: JSONObject.NULL)) }
        val text = JSONObject()
            .put("nonce", r.nonce ?: JSONObject.NULL).put("current", r.current ?: JSONObject.NULL)
            .put("live", r.live).put("busy", r.busy).put("status", r.status).put("look", r.look)
            .put("error", r.error ?: JSONObject.NULL).put("app", r.version).put("characters", list).toString(1)
        val temp = File(root, "state.tmp")
        temp.writeText(text)
        val target = File(root, "state.json")
        if (!temp.renameTo(target)) { target.delete(); temp.renameTo(target) }
    }

    companion object {
        /** Id of the character shipped inside the app. */
        const val BUILTIN = "builtin"
    }
}
