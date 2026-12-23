# 出错时

| 现象 | 做法 |
| --- | --- |
| `.fbx`、`.blend` 不支持 | 在 Blender 里导出 GLB，勾选形态键（Shape Keys）和蒙皮（Skinning）；VRChat 模型也这样导 |
| `compressed geometry` | 照 `hint` 里的命令去掉压缩，或导出时不要勾压缩 |
| `cannot tell where the eyes are` | 从模型里量出眼睛和下巴的高度，传 `--eye-y`、`--chin-y` |
| `nothing is attached to the head bone` | 看 `inspect` 的 `materials`，用 `--include` 写出头部的材质名 |
| PMX 贴图缺失 | 保持 PMX 和贴图文件夹的相对位置不变；从压缩包里整个解压，不要只拿 `.pmx` |
| 头发跟着身体动，被切掉 | 头发没有绑在头骨下面：`--include 头发材质名` |
| `no morph found for` | 看 `inspect` 的 `morphs`，在 recipe 的 `channels` 里指定；模型本来就没有就做不出来 |
| 一睁眼就半闭，或嘴合不上 | 形态键方向或强度不对，把该通道的强度调小，或换一个形态键 |
| 三角形太多的警告 | 在 Blender 里给头发减面后再导出 |

## 连接头显

| 现象 | 做法 |
| --- | --- |
| `adb was not found` | 安装 Android platform-tools 并加进 PATH |
| `no headset is connected` | 用数据线连接；在头显的开发者设置里打开 USB 调试 |
| `has not allowed this computer` | 戴上头显，在弹窗里点允许 |
| `several devices are connected` | 加 `--serial`，用提示里列出的编号 |
| `the app has never been started` | `dimask launch`，等应用打开后重试 |
| `the app did not answer` | 头显休眠了，或应用不在最前面。唤醒后打开应用，再 `dimask select 角色id` |
| `the app is in live mode` | 在应用里点「结束换脸」，会自动换上 |
| `the app could not show` | 后面是应用给的原因；用 `dimask validate 文件夹` 检查，重新 `build` 再装 |
| 弹出「系统负载过高」 | 没人戴时头显会反复休眠和唤醒，系统把这当成掉帧。戴上后点「忽略」；戴着仍然出现，就给头发减面 |

应用在换角色失败时会保留原来的角色，不会损坏已有内容。
