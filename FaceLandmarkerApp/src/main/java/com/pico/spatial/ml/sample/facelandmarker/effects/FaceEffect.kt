// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

enum class FaceEffect(val label: String, val description: String) {
    MESH("校准网格", "先看双眼网格是否贴合鼻梁与下巴，再切换头模。"),
    HEADLAB("内置角色", "正面看向对方，测试单眨眼、张口和微笑。"),
    HELMET("Opening helmet", "A hinged faceplate opens to reveal your face."),
    CLOSED_HELMET("Closed helmet", "A solid face cover follows your head, with no moving visor."),
    EYES("Buggy eyes + grin", "Big blinking eyes and an oversized toothy grin follow your face."),
    PIGTAILS("Red pigtails", "Outward red braids and blue bows follow your head."),
    FLAG("USA cheek flags", "A USA flag on each cheek follows your face."),
    TEAM("Team colors", "Blue and gold face paint follows the measured face mesh.");

    val outputs: FaceOutputs
        get() = if (this == HEADLAB || this == EYES) FaceOutputs.ALL else FaceOutputs.POSE_MESH
}
