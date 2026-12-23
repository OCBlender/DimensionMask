---
name: dimask-character
description: 用 dimask 命令行把用户自己的角色模型（VRM / PMX / GLB）做成「次元面具」（Dimension Mask，PICO 头显上的 MR 换脸应用）能用的角色，检查预览图、调整对齐和表情映射，并通过 USB 装进头显。当用户说要把某个模型、VRoid 角色、MMD 模型导入次元面具 / dimask，要换一个角色的脸，或导入后的角色大小、位置、眨眼、张嘴、头发不对时使用。
---

# 把模型导入次元面具

输入一个模型文件，输出一个“角色包”文件夹，再装进头显。对齐、表情映射、描边都是自动的；你的工作是看预览图判断好坏，不对就改参数重做。

所有命令都加 `--json`：标准输出只有一个 JSON 对象，`ok` 为 `false` 时看 `error` 和 `hint`，照 `hint` 做。退出码：0 成功，1 没做成，2 参数写错。

## 步骤

**1. 确认工具能用**

```
dimask doctor --json
```

没有连头显也能做第 2 到 4 步。命令不存在时，让用户按 README 安装 dimask。

**2. 看模型里有什么**

```
dimask inspect 模型.vrm --json
```

- `materials` 里 `in_head` 是归到头部的三角形数。头发、耳朵、角、帽子应该大于 0，衣服应该是 0。
- `channels` 是自动找到的表情来源，`unmapped` 是没找到的。至少要有眨眼（`BlinkL`、`BlinkR`）和张嘴（`A`）；ARKit 模型对应 `eyeBlinkLeft`、`jawOpen`。
- `bones` 里没有 `head` 时，整个文件会被当成头，要用 `--exclude` 去掉身体。

**3. 生成角色包**

```
dimask build 模型.vrm -o 输出文件夹 --name "显示的名字" --id my-character --json
```

`--id` 只能用小写字母、数字、`-`、`_`。同一个 id 再装一次会覆盖头显里的旧版本。原模型文件不会被改动。

**4. 打开 `preview.png` 看**

必须真的看这张图，`ok: true` 只说明文件能用，不说明好看。左右两侧的短线是眼睛和下巴应在的高度。逐格检查：

| 看什么 | 不对时 |
| --- | --- |
| 正面：两眼在上短线、下巴在下短线 | `--eye-y`、`--chin-y`（用模型文件自己的单位） |
| 看到的是脸，不是后脑勺 | `--yaw 180` |
| 头发、耳朵、饰品齐全 | `--include 材质名的一部分` |
| 没有衣服、身体、奇怪的碎片 | `--exclude 材质名的一部分` |
| 眨眼：图右侧（角色自己的左眼）那只闭上 | 在 recipe 的 `channels` 里指定 `BlinkL`、`BlinkR` |
| 张嘴、微笑、眉毛、视线自然 | 同上，指定对应通道 |
| 眼白、脸颊上没有整块的白或黑 | 看 `report` 里的 `hidden_layers`，用 `--exclude` 去掉多余图层 |

参数多的时候写成 JSON 文件，用 `--recipe` 传入。角色包里的 `recipe.json` 是这次用的完整参数，复制出来改最省事。写法见 [references/recipe.md](references/recipe.md)。改完重新 `build`，再看图，直到满意。

**5. 装进头显**

请用户戴上头显、打开「次元面具」并停在预览画面（不是正在换脸），然后：

```
dimask install 输出文件夹 --json
```

`shown: true` 表示应用已经载入并换上了这个角色。`app_status` 里的“已匹配 N/M 路驱动”应该两个数相等。

**6. 告诉用户结果**

说明角色名字、哪些表情能动、哪些没有。应用里在「角色」页切换和删除，「外观」页开关描边与头发飘动。戴上后贴合不准，在「高级」页微调，每个角色分别记住。

## 其他命令

```
dimask list --json                 # 头显里有哪些角色
dimask select my-character --json  # 换上某个角色；builtin 是应用自带的（开放版没有）
dimask remove my-character --json  # 从头显删除
dimask status --json               # 应用自己报告的状态和错误
dimask screenshot 图.jpeg --json    # 头显截图，需要 pico-cli
dimask export 输出文件夹 -o 角色.dimask --json   # 打包成一个文件，可以直接 install
```

出错时查 [references/troubleshooting.md](references/troubleshooting.md)。

## 规则

- `remove` 和覆盖已有 id 会丢掉头显里的旧角色，先用 `dimask list` 确认，并得到用户同意。
- 用户要把 `.dimask` 发给别人时，先把结果里 `license` 的内容告诉用户：很多模型不允许改造或再分发。
- 不要手改 `character.json`、`mapping.tsv` 或 GLB；改 recipe 后重新生成。
