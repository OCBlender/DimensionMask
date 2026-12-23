# 次元面具

一个 PICO 头显上的混合现实应用：把动漫角色的头实时贴到对面的人脸上，支持把别人做的 VRM / PMX / GLB 模型导入成自己的角色。

## 功能

- 实时人脸跟踪：PICO Spatial SDK 的人脸关键点，把角色的额头、眼睛、嘴和下巴对齐到真人脸上。
- 表情与视线：支持 52 个 ARKit 风格表情通道、眨眼、口型、眉毛和眼球注视；头发随动作摆动。
- 角色包：应用里自带一个基础角色；也可以从「角色」页导入、切换、删除自己的角色，每个角色单独保存贴合微调。
- 导入工具 `dimask`：在电脑上把 VRM 0.x / 1.0、PMX、GLB 模型切成头部、对齐五官、接好表情，生成预览图，再用数据线装进头显。附带给 AI 助手用的 skill。

## 用 `dimask` 导入自己的模型

需要 Python 3.10+、`adb`，头显打开开发者模式和 USB 调试。

```sh
cd dimask
uv build
uv tool install dist/dimask-0.1.0-py3-none-any.whl
dimask doctor
dimask skill
dimask build 我的角色.vrm -o 我的角色 --name 我的角色 --id my-character
dimask install 我的角色
```

详细说明见 [dimask/README.md](dimask/README.md)，AI 助手用的 skill 见 [dimask/skill/dimask-character/SKILL.md](dimask/skill/dimask-character/SKILL.md)。

## 构建

需要 JDK 17 以上、Android SDK 35。依赖全部来自公开仓库（Google Maven、Maven Central、PICO Spatial SDK 的公开 Volcengine 仓库）。

```sh
./gradlew :FaceLandmarkerApp:testDebugUnitTest
./gradlew assembleRelease
```

输出在 `FaceLandmarkerApp/build/outputs/apk/release/`。发布包由平台签名；本机调试用 `./gradlew assembleDebug`。

## 目录

- `FaceLandmarkerApp/`：应用本体（Kotlin + Jetpack Compose，PICO Spatial SDK 6.3.4）。
- `face-landmarker/`、`perception/`：人脸关键点与空间感知模块。
- `dimask/`：电脑端导入命令行与 skill。
