// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker.sample

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.pico.spatial.ml.sample.facelandmarker.CharacterStore
import com.pico.spatial.ml.sample.facelandmarker.FaceEffect
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.ButtonDefaults
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.SegmentControl
import com.pico.spatial.ui.design.SegmentItem
import com.pico.spatial.ui.design.Switch
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.platform.containers.LocalSpatialNavigator
import com.pico.spatial.ui.platform.containers.closeStage
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val SPATIAL_PERMISSION = "com.picovr.permission.SPATIAL_DATA"
private val Accent = Color(0xFFFF5FA8)
private val Good = Color(0xFF5BE49B)
private val Busy = Color(0xFFFFC857)
private val Bad = Color(0xFFFF7B7B)
private val CardColor = Color.White.copy(alpha = .07f)
private val PAGES = listOf("使用", "角色", "外观", "遮挡", "高级")

/** What the wearer needs to know right now, in plain words. */
private class PanelStatus(val color: Color, val title: String, val hint: String)

private fun panelStatus(controller: FaceMeshController, status: String): PanelStatus {
    val error = controller.error
    return when {
        error != null -> PanelStatus(Bad, "出错了", error)
        !controller.initialized -> PanelStatus(Busy, "正在准备角色…", "第一次打开需要几秒钟")
        !controller.live && controller.characterLoading != null -> PanelStatus(Busy, "正在换角色…", "需要几秒钟，请稍等")
        !controller.live && !controller.renderer.avatar.available && !controller.hasBuiltin && controller.characters.isEmpty() ->
            PanelStatus(Busy, "还没有角色", "打开「角色」页，看怎么把自己的模型放进来")
        !controller.live ->
            if (controller.renderer.avatar.available) PanelStatus(Good, "准备好了", "角色就在你面前，可以先用手摆弄一下")
            else PanelStatus(Bad, "角色没有载入", controller.headStatus)
        controller.paused -> PanelStatus(Busy, "已暂停", "点「继续」恢复换脸")
        status.startsWith("SpatialML error") || status.startsWith("Error") ->
            PanelStatus(Bad, "换脸没能启动", status.removePrefix("SpatialML error: ") + "　点「重试」再来一次")
        status == "检测到人脸" || controller.visible -> PanelStatus(Good, "已贴上", "角色正跟着对方的脸动")
        "头显定位" in status -> PanelStatus(Busy, "请戴好头显", "头显定位好之后会自动继续")
        "已检出人脸" in status -> PanelStatus(Busy, "找到人脸了", "马上贴上…")
        "正在找脸" in status -> PanelStatus(Busy, "正在找人脸…", "请对方正对着你，站在约 1 米远、光线亮一些的地方")
        // The raw start-up stage (model route, camera calibration…) stays in 高级 › 诊断.
        else -> PanelStatus(Busy, "正在启动相机…", "需要几秒钟，请稍等")
    }
}

/**
 * Controls hosted in a movable WindowContainer; the system caption bar provides native drag. Reads
 * the shared [FaceMeshController] owned by the Stage composition.
 *
 * 0.3.17 layout: a status line that is always visible, then four pages sized to need no scrolling
 * (a first-time wearer rarely finds a scroll gesture). 「使用」 holds what a newcomer needs, 「外观」
 * and 「遮挡」 the switches, 「高级」 tuning and diagnostics.
 */
@Composable
fun FaceMeshPanel() {
    val activeController by FaceMeshSession.controller.collectAsStateWithLifecycle()
    val controller = activeController
    if (controller == null) {
        PicoTheme { Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { Text("正在打开…") } }
        return
    }
    val navigator = LocalSpatialNavigator.current
    val scope = rememberCoroutineScope()
    val context = LocalContext.current
    val status by controller.runner.status.collectAsStateWithLifecycle()
    val running by controller.runner.inProgress.collectAsStateWithLifecycle()
    val cameraRequest =
        rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { controller.onPermissionResult(it) }
    val depthRequest =
        rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            controller.depthSwitch(granted, !granted)
        }
    val version = remember {
        runCatching { context.packageManager.getPackageInfo(context.packageName, 0).versionName }.getOrNull().orEmpty()
    }

    PicoTheme {
        Column(
            Modifier.fillMaxSize().padding(horizontal = 22.dp, vertical = 18.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text("次元面具", style = PicoTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
                    Hint("把动漫角色的脸，戴到对面的人脸上")
                }
                Button(
                    onClick = {
                        scope.launch {
                            navigator.closeWindowContainer(FACE_MESH_WINDOW_ID, FACE_MESH_WINDOW_TAG)
                            closeStage()
                        }
                    },
                    size = ButtonDefaults.Small,
                ) { Text("退出应用") }
            }
            StatusLine(panelStatus(controller, status))
            SegmentControl(Modifier.fillMaxWidth()) {
                PAGES.forEachIndexed { index, name ->
                    SegmentItem(
                        selected = controller.panelTab == index,
                        onClick = { controller.panelTab = index },
                        modifier = Modifier.weight(1f),
                        title = { TabLabel(name, controller.panelTab == index) },
                    )
                }
            }
            // One scroll position per page.
            key(controller.panelTab) {
                Column(
                    Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    when (controller.panelTab) {
                        0 -> UsePage(controller, running) {
                            if (controller.permission) controller.startLive() else cameraRequest.launch(Manifest.permission.CAMERA)
                        }
                        1 -> CharacterPage(controller)
                        2 -> LookPage(controller)
                        3 -> OcclusionPage(controller) {
                            val granted = ContextCompat.checkSelfPermission(context, SPATIAL_PERMISSION) == PackageManager.PERMISSION_GRANTED
                            when {
                                controller.foreground -> controller.depthSwitch(false)
                                granted -> controller.depthSwitch(true)
                                else -> depthRequest.launch(SPATIAL_PERMISSION)
                            }
                        }
                        else -> AdvancedPage(controller, running, status, version)
                    }
                }
            }
        }
    }
}

// ---- 使用 -------------------------------------------------------------------------------------

@Composable
private fun UsePage(controller: FaceMeshController, running: Boolean, start: () -> Unit) {
    val ready = controller.initialized && controller.renderer.avatar.available
    if (!controller.live) {
        Card("三步上手") {
            Step(1, "点按钮", "眼睛看着按钮，拇指和食指轻轻捏一下")
            Step(2, "摆角色", "伸手捏住角色可以拖动，两只手一起捏住可以旋转")
            Step(3, "换脸", "请朋友站在你对面约 1 米处，然后点下面的「开始换脸」")
        }
        Button(
            onClick = start,
            modifier = Modifier.fillMaxWidth(),
            enabled = ready && !running && controller.characterLoading == null,
            size = ButtonDefaults.Max,
            colors = ButtonDefaults.buttonColors(Accent, Color.White),
        ) { Text("开始换脸") }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            // Re-anchors the preview: character eye midpoint 40 cm in front of the wearer, fixed in the world.
            Button(onClick = controller::placeInFront, modifier = Modifier.weight(1f), enabled = ready) { Text("把角色放回面前") }
            Button(onClick = { controller.nudgeYaw(15f) }, enabled = controller.grabEnabled && controller.renderer.placed) { Text("向左转") }
            Button(onClick = { controller.nudgeYaw(-15f) }, enabled = controller.grabEnabled && controller.renderer.placed) { Text("向右转") }
        }
        Hint(
            if (controller.placeLabel.startsWith("等待") || controller.placeLabel.startsWith("放置失败")) controller.placeLabel
            else "找不到角色时点「把角色放回面前」，它会回到你眼前 40 厘米处。面板挡住视线时，捏住面板正下方的小圆点就能把它拖走。"
        )
    } else {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(onClick = controller::togglePause, modifier = Modifier.weight(1f), size = ButtonDefaults.Max) {
                Text(if (controller.paused) "继续" else "暂停")
            }
            if (!running) Button(onClick = controller::retry, modifier = Modifier.weight(1f), size = ButtonDefaults.Max) { Text("重试") }
            Button(
                onClick = controller::stopLive,
                modifier = Modifier.weight(1f),
                size = ButtonDefaults.Max,
                colors = ButtonDefaults.buttonColors(Accent, Color.White),
            ) { Text("结束换脸") }
        }
        Card("贴得不准？") {
            Hint("角色浮在脸的前面，点「推远」；陷进脸里，点「拉近」。每点一次动一点，可以连点。")
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Button(onClick = { controller.nudgeDepth(-.02) }, modifier = Modifier.weight(1f)) { Text("拉近") }
                Button(onClick = { controller.nudgeDepth(.02) }, modifier = Modifier.weight(1f)) { Text("推远") }
                Button(onClick = controller::resetAlign, modifier = Modifier.weight(1f)) { Text("重新对齐") }
            }
        }
    }
}

// ---- 角色 -------------------------------------------------------------------------------------

@Composable
private fun CharacterPage(controller: FaceMeshController) {
    if (controller.live) {
        Card("换角色") { Hint("先在「使用」页点「结束换脸」，再来换角色。") }
        return
    }
    val idle = controller.initialized && controller.characterLoading == null
    Card("选一个角色") {
        if (controller.hasBuiltin) CharacterRow("内置角色", "应用自带", null, controller.character == CharacterStore.BUILTIN, idle, null) {
            controller.chooseCharacter(CharacterStore.BUILTIN)
        }
        controller.characters.forEach { c ->
            key(c.id) {
                CharacterRow(
                    c.name,
                    when {
                        c.problem != null -> "打不开：${c.problem}"
                        controller.characterLoading == c.id -> "正在载入…"
                        c.author.isNotEmpty() -> "模型作者：${c.author}"
                        else -> "自己导入的角色"
                    },
                    c.thumb, controller.character == c.id, idle, { controller.deleteCharacter(c.id) },
                    selectable = c.problem == null,
                ) { controller.chooseCharacter(c.id) }
            }
        }
        if (controller.characters.isEmpty()) Hint(if (controller.hasBuiltin) "还没有导入别的角色。" else "还没有角色，照下面的步骤导入一个。")
        if (controller.characterMessage.isNotEmpty()) Hint(controller.characterMessage)
    }
    Card("导入自己的模型") {
        Step(1, "在电脑上装 dimask", "它会把 VRM、PMX 或 GLB 模型变成这里能用的角色")
        Step(2, "用数据线连上头显", "让 AI 助手执行，或自己输入：dimask build 模型文件，再 dimask install 角色文件夹")
        Step(3, "等几秒", "保持这个应用开着，新角色会自动出现在上面并换上")
    }
}

@Composable
private fun CharacterRow(
    name: String, hint: String, thumb: File?, selected: Boolean, enabled: Boolean, onDelete: (() -> Unit)?,
    selectable: Boolean = true, onSelect: () -> Unit,
) {
    var asking by remember { mutableStateOf(false) }
    val picture by produceState<ImageBitmap?>(null, thumb?.path, thumb?.lastModified()) {
        value = withContext(Dispatchers.IO) { thumb?.let(::loadThumb) }
    }
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Box(Modifier.size(56.dp).clip(RoundedCornerShape(14.dp)).background(CardColor), contentAlignment = Alignment.Center) {
            val p = picture
            if (p != null) Image(p, contentDescription = null, modifier = Modifier.fillMaxSize())
            else Text(name.take(1), style = PicoTheme.typography.titleMedium)
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(name, style = PicoTheme.typography.bodyLarge, fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal)
            Hint(if (asking) "删除后要重新从电脑导入" else hint)
        }
        if (asking) {
            Button(onClick = { asking = false }, size = ButtonDefaults.Small) { Text("不删") }
            Button(onClick = { asking = false; onDelete?.invoke() }, enabled = enabled, size = ButtonDefaults.Small,
                colors = ButtonDefaults.buttonColors(Bad, Color.White)) { Text("确定删除") }
        } else {
            if (onDelete != null) Button(onClick = { asking = true }, enabled = enabled, size = ButtonDefaults.Small) { Text("删除") }
            if (selected) Text("使用中", color = Good, style = PicoTheme.typography.bodyLarge)
            else if (selectable) Button(onClick = onSelect, enabled = enabled, size = ButtonDefaults.Small) { Text("换上") }
        }
    }
}

/** Pack thumbnails are 256 px; anything larger is sampled down before it is decoded. */
private fun loadThumb(file: File): ImageBitmap? = runCatching {
    val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(file.path, o)
    val size = maxOf(o.outWidth, o.outHeight)
    if (size !in 1..4096) return null
    BitmapFactory.decodeFile(file.path, BitmapFactory.Options().apply { inSampleSize = maxOf(1, size / 256) })?.asImageBitmap()
}.getOrNull()

// ---- 外观 -------------------------------------------------------------------------------------

@Composable
private fun LookPage(controller: FaceMeshController) {
    if (controller.effect == FaceEffect.HEADLAB) {
        Card("角色外观") {
            SwitchRow("强化材质", if (controller.character == CharacterStore.BUILTIN) "更接近游戏里的画面；关掉是基础材质"
                else "带阴影和轮廓线；关掉是模型原来的贴图", controller.toon,
                enabled = controller.initialized && controller.renderer.canSwitch) { controller.switchLook() }
            if (controller.toon && controller.renderer.outlineAvailable)
                SwitchRow("描边", "给角色加上动画风格的轮廓线", controller.outline) { controller.toggleOutline() }
            SwitchRow("头发飘动", "头发会随着动作自然摆动", controller.hairOn,
                enabled = controller.renderer.hairAvailable) { controller.hairSwitch() }
            if (controller.toon && controller.renderer.lightAvailable)
                ChoiceRow("光照", controller.lightStatus.ifEmpty { "点右边的按钮换一种打光方式" },
                    controller.lightLabel.removePrefix("光照 · "), enabled = !controller.lightBusy, onClick = controller::cycleLight)
        }
    } else {
        Card("角色外观") { Hint("校准网格开着的时候不能调外观。") }
    }
    if (!controller.live) {
        Card("试试表情") {
            SegmentControl(Modifier.fillMaxWidth()) {
                listOf("自然", "眨眼", "微笑", "侧脸").forEachIndexed { index, name ->
                    SegmentItem(
                        selected = controller.preview == index,
                        onClick = { controller.viewPreset(index) },
                        modifier = Modifier.weight(1f),
                        title = { TabLabel(name, controller.preview == index) },
                    )
                }
            }
        }
    }
}

// ---- 遮挡 -------------------------------------------------------------------------------------

@Composable
private fun OcclusionPage(controller: FaceMeshController, foregroundSwitch: () -> Unit) {
    val live = controller.live && controller.effect == FaceEffect.HEADLAB
    Card(if (live) "让真人挡在角色前面" else "开始换脸后才能调整") {
        SwitchRow(
            "前景遮挡",
            if (controller.depthMessage.startsWith("未取得")) "没有拿到空间数据权限。请再点一次开关，并在弹窗里选「允许」"
            else "手或杯子伸到脸前面时，不会被角色盖住",
            controller.foreground, enabled = live && !controller.paused,
        ) { foregroundSwitch() }
        SwitchRow("身体遮挡", "露出对方的肩膀和身体，角色的长发垂在身后", controller.bodyOn,
            enabled = live && !controller.paused) { controller.bodySwitch(!controller.bodyOn, byUser = true) }
        SwitchRow("颈部遮挡", "露出对方的脖子，角色的头像是长在对方身上", controller.neckOn,
            enabled = live) { controller.neckSwitch(!controller.neckOn) }
    }
}

// ---- 高级 -------------------------------------------------------------------------------------

@Composable
private fun AdvancedPage(controller: FaceMeshController, running: Boolean, status: String, version: String) {
    if (controller.live && controller.effect == FaceEffect.HEADLAB) {
        Card("跟踪手感") {
            ChoiceRow("跟踪平滑", "角色还在抖选「更稳」；跟不上动作选「更跟手」", controller.smoothLabel, onClick = controller::cycleSmooth)
            ChoiceRow("运动预测", "对方走动时提前预判位置，减少拖尾", controller.predictLabel, onClick = controller::cyclePrediction)
            ChoiceRow("透视延迟补偿", "你自己转头时角色会滑开，就逐档试；变得更糟就调回「关」",
                if (controller.vstLagMs == 0) "关" else "${controller.vstLagMs} ms", onClick = controller::cycleVstLag)
        }
        Card("贴合微调") {
            // Fit only applies to the live mount; preview always uses 100/0/0/0.
            listOf("大小 %", "左右 mm", "上下 mm", "前后 mm").forEachIndexed { index, name ->
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(name, Modifier.weight(1f), style = PicoTheme.typography.bodyLarge)
                    Button(onClick = { controller.tune(index, -2) }, size = ButtonDefaults.Small) { Text("−") }
                    Text("${controller.fit[index]}", Modifier.width(56.dp), textAlign = TextAlign.Center, style = PicoTheme.typography.bodyLarge)
                    Button(onClick = { controller.tune(index, 2) }, size = ButtonDefaults.Small) { Text("＋") }
                }
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Button(onClick = { controller.tune(-1, 0) }, modifier = Modifier.weight(1f)) { Text("恢复默认") }
                Button(onClick = controller::calibrate, modifier = Modifier.weight(1f), enabled = !controller.paused && controller.visible) {
                    Text("自动校准")
                }
            }
            Hint(controller.calibrationLabel.ifEmpty { "自动校准：请对方正脸、表情自然地保持约 1 秒。" })
        }
    } else {
        Card("换脸时可调") { Hint("跟踪手感和贴合微调会在开始换脸后出现在这里。") }
    }
    Card("诊断") {
        SwitchRow("显示诊断信息", "排查问题时才需要，平时不用打开", controller.panelDiagnostics) { controller.panelDiagnostics = it }
        if (controller.panelDiagnostics) Diagnostics(controller, running, status)
    }
    Hint("次元面具 $version")
}

/** Everything the 0.3.16 diagnostic panel showed that a normal session does not need. */
@Composable
private fun Diagnostics(controller: FaceMeshController, running: Boolean, status: String) {
    val stats by controller.runner.diagnostics.collectAsStateWithLifecycle()
    val alignment by controller.runner.alignment.collectAsStateWithLifecycle()
    val lines = listOf(status, controller.headStatus, controller.placeLabel, controller.lookLabel) +
        if (controller.live) listOf(stats, alignment, controller.timings, controller.depthMessage, controller.bodyMessage) else emptyList()
    for (line in lines) if (line.isNotEmpty()) Hint(line)
    if (controller.live) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            // 0.3.9: camera/HMD clock alignment; 0.3.15: distance from both cameras. Both are A/B switches only.
            Button(onClick = controller::toggleAlign, size = ButtonDefaults.Small) { Text(if (controller.alignOn) "空间校准 · 开" else "空间校准 · 关") }
            if (controller.runner.stereoSupported)
                Button(onClick = controller::toggleStereo, size = ButtonDefaults.Small) { Text(if (controller.stereoOn) "双目测距 · 开" else "双目测距 · 关") }
            if (!running) Button(onClick = controller::retry, size = ButtonDefaults.Small) { Text("重新启动") }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = controller::cycleGap, size = ButtonDefaults.Small) { Text("前景阈值 ${controller.gapMm} mm") }
            Button(onClick = controller::cycleBodyDepth, size = ButtonDefaults.Small) { Text("身体 · 脸后 ${controller.bodyDepthCm} cm") }
            Button(
                onClick = { controller.selectEffect(if (controller.effect == FaceEffect.MESH) FaceEffect.HEADLAB else FaceEffect.MESH) },
                size = ButtonDefaults.Small,
            ) { Text(if (controller.effect == FaceEffect.MESH) "校准网格 · 开" else "校准网格 · 关") }
        }
    } else if (controller.initialized) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = controller::probe, enabled = !running, size = ButtonDefaults.Small) { Text("模型自检") }
            Button(onClick = controller::cpuToggle, enabled = !running, size = ButtonDefaults.Small) {
                Text(if (controller.cpuOnly) "后端 · 全 CPU" else "后端 · 自动")
            }
            if (controller.swanDevice)
                Button(onClick = controller::profileToggle, enabled = !running, size = ButtonDefaults.Small) {
                    Text("投影 · ${controller.projection.label}")
                }
        }
    }
}

// ---- pieces -----------------------------------------------------------------------------------

@Composable
private fun StatusLine(status: PanelStatus) {
    Row(
        Modifier.fillMaxWidth().background(status.color.copy(alpha = .14f), RoundedCornerShape(20.dp)).padding(horizontal = 18.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Box(Modifier.size(14.dp).background(status.color, CircleShape))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(status.title, style = PicoTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            if (status.hint.isNotEmpty()) Hint(status.hint)
        }
    }
}

@Composable
private fun Card(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column(
        Modifier.fillMaxWidth().background(CardColor, RoundedCornerShape(20.dp)).padding(horizontal = 18.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(title, style = PicoTheme.typography.titleSmall, color = PicoTheme.colorScheme.labelSecondary)
        content()
    }
}

@Composable
private fun Hint(text: String) {
    Text(text, style = PicoTheme.typography.bodyMedium, color = PicoTheme.colorScheme.labelSecondary)
}

/** Segment label: the default leaves the unselected ones too faint to notice as choices. */
@Composable
private fun TabLabel(text: String, selected: Boolean) {
    Text(
        text,
        style = PicoTheme.typography.bodyLarge,
        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
        color = if (selected) PicoTheme.colorScheme.labelPrimary else PicoTheme.colorScheme.labelSecondary,
    )
}

@Composable
private fun Step(number: Int, title: String, text: String) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Box(Modifier.size(32.dp).background(Accent, CircleShape), contentAlignment = Alignment.Center) {
            Text("$number", style = PicoTheme.typography.titleSmall, color = Color.White, fontWeight = FontWeight.SemiBold)
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(title, style = PicoTheme.typography.bodyLarge, fontWeight = FontWeight.SemiBold)
            Hint(text)
        }
    }
}

@Composable
private fun SwitchRow(title: String, hint: String, checked: Boolean, enabled: Boolean = true, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(title, style = PicoTheme.typography.bodyLarge)
            if (hint.isNotEmpty()) Hint(hint)
        }
        Switch(checked = checked, onCheckedChange = onChange, enabled = enabled)
    }
}

/** A setting with a few values: the button shows the current one and steps to the next. */
@Composable
private fun ChoiceRow(title: String, hint: String, value: String, enabled: Boolean = true, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(title, style = PicoTheme.typography.bodyLarge)
            if (hint.isNotEmpty()) Hint(hint)
        }
        Button(onClick = onClick, enabled = enabled, size = ButtonDefaults.Small) { Text(value) }
    }
}
