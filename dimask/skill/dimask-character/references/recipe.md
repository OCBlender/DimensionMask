# recipe 写法

一个 JSON 对象，只写要改的键，其余用默认值。命令行参数优先于 recipe。

```json
{
  "exclude": ["Halo"],
  "size": 1.03,
  "channels": {
    "SmileL": [["Fcl_MTH_Fun", 0.8, "L"]],
    "SmileR": [["Fcl_MTH_Fun", 0.8, "R"]],
    "BrowSadL": null
  }
}
```

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `include` | `[]` | 材质名或网格名含这些文字的，整块算进头部 |
| `exclude` | `[]` | 材质名或网格名含这些文字的，去掉 |
| `yaw` | 自动 | 绕竖直轴转多少度；脸朝后时填 180 |
| `size` | `1.0` | 在自动大小上再乘的倍数 |
| `offset_mm` | `[0,0,0]` | 平移，毫米：角色自己的左、上、前 |
| `eye_y` | 自动 | 眼睛中线高度，用模型文件的单位 |
| `chin_y` | 自动 | 下巴高度，用模型文件的单位 |
| `keep_neck` | `false` | 保留脖子。默认去掉，因为会露出真人的脖子 |
| `style` | `auto` | `basic` 用日式口型和左右眨眼；`arkit` 用 52 个 ARKit 形态键 |
| `channels` | `{}` | 手动指定表情，见下 |
| `outlines` | `true` | 描边 |
| `max_texture` | `2048` | 单张贴图最长边 |
| `texture_budget` | `12.0` | 所有贴图合计的百万像素数 |
| `default_look` | `toon` | 换上时先显示哪种外观；`base` 是原贴图、没有阴影和描边 |

## 通道

`basic` 的通道名：

- 眼睛：`BlinkL` `BlinkR` 闭眼，`WideL` `WideR` 睁大，`GazeL` `GazeR` `GazeU` `GazeD` 视线
- 眉毛：`BrowUpL/R` 抬，`BrowDownL/R` 皱，`BrowSadL/R` 八字
- 嘴：`A` `I` `U` `O` 口型，`SmileL/R` 嘴角上扬，`FrownL/R` 嘴角下垂

`L`、`R` 是角色自己的左右。也可以直接写 ARKit 名字，例如 `cheekPuff`；应用跟踪的 51 个里没有 `tongueOut`。

每个通道的值是形态键列表 `[名字, 强度, 区域]`，几项会相加；写 `null` 表示不要这个通道。

- 名字用 `dimask inspect` 里 `morphs` 列出的写法。
- 强度 1.0 是形态键的满值，可以小于 1。
- 区域可省略。整张脸的表情只想要一部分时填：`L`、`R` 取半边，`eyes`、`brow`、`mouth` 取部位，可以组合成 `L+brow`。
