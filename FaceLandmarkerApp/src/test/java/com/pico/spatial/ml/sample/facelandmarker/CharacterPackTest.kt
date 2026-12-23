package com.pico.spatial.ml.sample.facelandmarker

import java.io.File
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** The same contract is checked from the other side by dimask/tests (fixture: dimask/tests/fixture). */
class CharacterPackTest {
    @get:Rule val temp = TemporaryFolder()
    private val fixture = File("../dimask/tests/fixture")
    private val names = File("../face-landmarker/pipeline/SpatialML/face-landmarker/data/face_geometry.json").readText()
        .substringAfter("\"blendshapeNames\"").substringAfter('[').substringBefore(']').split(',').map { it.trim().trim('"') }

    private fun pack(id: String = "sample", edit: (JSONObject) -> Unit = {}): File {
        val dir = File(temp.root, id).apply { mkdirs() }
        val m = JSONObject(File(fixture, "character.json").readText()).put("id", id).also(edit)
        File(dir, "character.json").writeText(m.toString())
        File(dir, "mapping.tsv").writeText(File(fixture, "mapping.tsv").readText())
        File(dir, "head.glb").writeText("x"); File(dir, "toon.glb").writeText("x")
        return dir
    }
    private fun reason(block: () -> Unit) = assertThrows(IllegalArgumentException::class.java) { block() }.message.orEmpty()

    @Test fun readsWhatDimaskWrites() {
        val p = CharacterPack.read(pack())
        assertEquals("sample", p.id); assertTrue(p.name.isNotEmpty())
        assertTrue(p.toonFirst && p.toon != null)
        assertEquals(1f, p.preset(1).getValue("BlinkL"), 0f)
        assertTrue(p.preset(2).isNotEmpty() && p.preset(0).isEmpty() && p.preset(3).isEmpty())
    }
    @Test fun expressionTableDrivesTheHead() {
        val motion = HeadMotion(names, CharacterPack.read(pack()).mapping)
        val raw = FloatArray(52) { if (names[it] == "eyeBlinkLeft" || names[it] == "jawOpen") .9f else 0f }
        motion.offer(1, 1.0, 1.0, raw)
        repeat(12) { motion.step(1_000_000_000L + it * 11_111_111L, 1.0 + it / 90.0) }
        fun value(k: String) = motion.weights[motion.targets.indexOf(k)]
        assertTrue(value("BlinkL") > .95f && value("BlinkR") < .05f && value("A") > .9f)
    }
    @Test fun baseLookAloneIsEnough() {
        val p = CharacterPack.read(pack { it.getJSONObject("models").remove("toon") })
        assertNull(p.toon); assertFalse(p.toonFirst)
    }
    @Test fun refusesFilesOutsideTheFolder() {
        for (name in listOf("../other/head.glb", "/sdcard/head.glb", "a\\b.glb", "head.apk", "..glb"))
            assertTrue(name, "文件名" in reason { CharacterPack.read(pack { it.getJSONObject("models").put("base", name) }) })
    }
    @Test fun explainsWhatIsWrong() {
        assertTrue("编号" in reason { CharacterPack.read(pack { it.put("id", "other") }) })
        assertTrue("版本" in reason { CharacterPack.read(pack { it.put("version", 2) }) })
        assertTrue("名字" in reason { CharacterPack.read(pack { it.put("name", "  ") }) })
        assertTrue("没有模型" in reason { CharacterPack.read(pack { it.remove("models") }) })
        assertTrue("head.glb" in reason { CharacterPack.read(pack().also { File(it, "head.glb").delete() }) })
        assertTrue("JSON" in reason { CharacterPack.read(pack().also { File(it, "character.json").writeText("{") }) })
    }
    @Test fun storeListsGoodAndBrokenPacks() {
        pack("good"); pack("broken").also { File(it, "mapping.tsv").delete() }
        File(temp.root, ".incoming-x").mkdirs(); File(temp.root, "Not A Pack").mkdirs()
        val list = CharacterStore(temp.root).list().associateBy { it.id }
        assertEquals(setOf("good", "broken"), list.keys)
        assertNull(list.getValue("good").problem); assertTrue("mapping.tsv" in list.getValue("broken").problem!!)
    }
    @Test fun requestAndAnswer() {
        val store = CharacterStore(temp.root)
        assertNull(store.request())
        File(temp.root, "request.json").writeText("{\"nonce\": \"ab")
        assertNull(store.request())
        File(temp.root, "request.json").writeText("""{"nonce": "abc", "select": null}""")
        assertEquals("abc", store.request()!!.nonce); assertNull(store.request()!!.select)
        File(temp.root, "request.json").writeText("""{"nonce": "abd", "select": "good"}""")
        assertEquals("good", store.request()!!.select)
        pack("good")
        repeat(2) { store.report(CharacterReport("abd", "good", false, false, "头模就绪", "toon", null, "0.4.0"), store.list()) }
        val s = JSONObject(File(temp.root, "state.json").readText())
        assertEquals("abd", s.getString("nonce")); assertEquals("good", s.getString("current"))
        assertTrue(s.isNull("error")); assertEquals(1, s.getJSONArray("characters").length())
        assertFalse(File(temp.root, "state.tmp").exists())
    }
    @Test fun deletesOnlyNamedCharacters() {
        val store = CharacterStore(temp.root); pack("good"); pack("other")
        assertFalse(store.delete("..")); assertFalse(store.delete("")); assertTrue(store.delete("good"))
        assertEquals(listOf("other"), store.list().map { it.id })
    }
}
