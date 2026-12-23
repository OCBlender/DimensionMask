# dimask：把你的角色装进「次元面具」

次元面具是 PICO 头显上的 MR 应用，把动漫角色的头实时贴到对面的人脸上。`dimask` 是它的导入工具：给它一个 VRM、PMX 或 GLB 模型，它会切出头部、对齐五官、接好表情，再通过数据线装进头显。

可以自己敲命令，也可以装上附带的 skill，让 AI 助手替你做。

## 准备

- 电脑上有 Python 3.10 以上，以及 [Android platform-tools](https://developer.android.com/tools/releases/platform-tools)（提供 `adb`）
- 头显打开开发者模式和 USB 调试，用数据线连电脑
- 头显里装好次元面具（从 PICO VibeLab 或发布包安装），装完打开一次。开放版不带任何角色，第一次打开会提示导入

安装：

```
uv tool install dimask-0.1.0-py3-none-any.whl
```

没有 uv 时用 `pip install dimask-0.1.0-py3-none-any.whl`。然后运行 `dimask doctor`，它会逐项检查，并告诉你下一步缺什么。

## 让 AI 助手导入

```
dimask skill
```

这会把 skill 装到 Claude Code 的用户目录。Codex 用 `dimask skill --agent codex`，其他助手用 `dimask skill --dir 它的skills文件夹`。

之后直接说：“把 我的角色.vrm 导入次元面具。”

## 自己动手

```
dimask build 我的角色.vrm -o 我的角色 --name 我的角色 --id my-character
dimask install 我的角色
```

第一条命令生成一个文件夹，里面的 `preview.png` 展示各个角度和表情，装之前先看一眼。第二条把它装进头显，应用会自动换上。以后在应用的「角色」页切换。

结果不满意时用参数调整，例如 `--exclude 帽子`、`--size 1.05`、`--yaw 180`。完整写法见 [recipe.md](skill/dimask-character/references/recipe.md)，报错见 [troubleshooting.md](skill/dimask-character/references/troubleshooting.md)。

## 支持的模型

| 格式 | 说明 |
| --- | --- |
| VRM 0.x / 1.0 | 效果最稳，VRoid Studio 导出的可以直接用 |
| PMX | MMD 模型，贴图要和 `.pmx` 放在原来的相对位置 |
| GLB / glTF | 需要头骨和形态键；认识 ARKit 52 个形态键的命名 |

FBX 和 .blend 先在 Blender 里导出成 GLB。

表情取决于模型自带的形态键：有眨眼和张嘴就能用，左右眨眼、眉毛、口型越全越生动。视线用眼球骨骼，头发会随动作摆动。

## 角色包里有什么

`head.glb` 原贴图外观，`toon.glb` 带阴影和描边的外观，`mapping.tsv` 表情对应表，`character.json` 说明，`preview.png` 和 `thumb.png` 图片，`recipe.json` 生成参数。`dimask export` 可以把它压成一个 `.dimask` 文件。

头显里的位置：`/sdcard/Android/data/local.ldk.headlab/files/characters/<id>/`。卸载应用会一起删除。

## 开发

```
uv venv && uv pip install -e ".[test]"
pytest
```

测试用的模型由代码生成，不需要下载。
