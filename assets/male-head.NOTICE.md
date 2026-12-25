# MotionLab 男性头部外观

头部源自 [MakeHuman / MPFB 的 HM08](https://github.com/makehumancommunity/mpfb2/tree/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data)，使用 3dobjs/base.obj 及 targets 下的形态数据。原始网格文件标明 © 2020 Data Collection AB、Joel Palmius、Jonas Hauquier。原始图形资产为 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)，见[上游许可 C、D 节](https://github.com/makehumancommunity/mpfb2/blob/30c159e4632ce72a6c0c6ec9650987cf432608cc/LICENSE.md)。没有打包 MPFB 插件代码。人体肌肉和骨骼另见 [human-muscle-rig 声明](human-muscle-rig.NOTICE.md)。

## 如何调整脸型

[scripts/build-head.py](../scripts/build-head.py) 顶端的 params 保存形态权重。当前采用青年男性目标、方脸 0.24、下巴宽度增量 0.14、下巴突出增量 0.18、眉弓前移 0.18、面部脂肪减少 0.18。均为美术参数，与模拟器中的体型和模型力量无关。它们没有人口统计学意义。

脚本将基础网格和形态目标混合，裁出头部，细分、调整颈缘并添加眼球、虹膜、高光、眉毛、口腔遮挡和短发。眼睛固定睁开，视线朝头部正前方。大幅调整比例后，需重新配准眼睑、眉毛、嘴唇、发际线和颈部。请从正面、侧面和卧推俯视检查。

## 复现

male-head.json 保留为生成初始头模的基础数据。只有重新生成资源时才需要 Python、NumPy 和 SciPy。生成时使用 NumPy 2.3.5 与 SciPy 1.17.0。在 MPFB 源码目录选取上述版本，设置 MPFB_ROOT 指向它的根目录。在 MotionLab 根目录执行以下命令。

```sh
python scripts/build-head.py "$MPFB_ROOT/src/mpfb/data"
npm test
npm run build -- --hosted
```

生成物包含以 20000 为比例的有符号 16 位坐标、8 位 sRGB 顶点色和 16 位三角形索引，二进制按小端序编码再转为 Base64。渲染层依据人体外壳中 head 单元的范围配准至头骨。完整与局部模式沿用同一份数据，骨骼视图恢复原始颅骨与下颌。

## V1 加载时的备用外观

V2 下载或解码期间，渲染器会先显示 `athletic-head.json`。它沿用上述 HM08 基模的三角面和头骨绑定，按用户提供的三视图调整下颌、眼睑、眉弓和头发，并从三个角度采样肤色。它是美术近似模型，没有对参考人物进行扫描。上述 CC0 声明只涉及基础网格，不代表对参考人物肖像或参考图的授权。

为避免重复发布用户原图，仓库保留拟合后的网格和顶点色作为备用资源。使用原始 2048 × 682 三视图及上述基模可通过 `python scripts/fit-head.py <三视图文件>` 重新拟合，另需 Pillow。运行 `npm run thumbnails` 可同步更新动作菜单。后脑轮廓在绑定空间内统一调整，动作为头骨提供姿态，不修改颈部关节、惯性和力学参数。

## Portrait V2

[模型文件](MotionLab-Portrait-V2.glb) · [模型三视图](../docs/MotionLab-Portrait-V2.jpg) · [生成脚本](../scripts/build-portrait.mjs) · [显示适配器](../src/render/portrait.js)

![V2 的正面、斜侧面与侧面](../docs/MotionLab-Portrait-V2.jpg)

V2 以 V1 的绑定姿态为基础，微调下颌、耳朵、鼻尖和发型。把参考图的正面、斜侧面与侧面投影混合后，按区域展开 UV 并填充纹理边缘。用户提供的原始三视图不随仓库发布。CC0 仅描述上游基础网格，不涵盖人物形象或参考图。

| 项目 | 约定 |
| --- | --- |
| 坐标 | 米，Y 轴向上，头骨局部空间。直接沿用现有 head 节点，不再乘一次逆绑定矩阵 |
| 数据 | 27,913 顶点，53,100 三角形，单个静态网格，16 位索引，单张 2048 × 2048 内嵌 JPEG |
| 材质 | KHR_materials_unlit，sRGB，贴图纵轴不翻转。参考光影已烘焙，避免二次打光 |
| 显示 | Easy 和 Pro 使用同一个头骨节点。完整、局部模式可显示，骨骼模式恢复原颅骨与下颌 |
| 构建 | Site 使用带内容哈希的独立 GLB，离线 HTML 内嵌相同字节。WebGL 与 Canvas 共用解码结果 |
| 边界 | 只更新外观，不改质量、关节、肌肉、接触点和求解器。无表情控制，后脑与背侧发型为补全，颈缘近看可见接缝 |

### 维护与验证

正常构建直接使用已提交的 GLB。重新生成需要上面的 V1 文件、用户提供的同一张 2048 × 682 三视图和带 WebP 支持的 ImageMagick（convert 命令）。脚本中的地标与投影曲线仅针对这组参考图。换图时需要重新配准。先写入临时文件进行核对。

```sh
node scripts/build-portrait.mjs /path/to/reference.webp /tmp/portrait.glb
cmp /tmp/portrait.glb assets/MotionLab-Portrait-V2.glb
npm run thumbnails
npm test
npm run offline
npm run build:full
```

确认版本的 SHA-256 为 `08f96d926339be125638a9055dbad4db6c8fcf7d5cc1b4de3ed02afb2eef36bb`。更换 JPEG 编码器可能改变输出字节。更换资产前检查纹理方向和发际线、五个动作的头颈衔接、卧推全程与凳面的距离，以及切换动作、暂停、关闭头部图层和加载失败的情况。若更换 GLB 布局，请同时调整读取器与测试。

### 完成动作时的嘴型

V2 的 GLB 保持静态，运行时通过 `src/render/speech.js` 控制下颌、唇角与口腔。时间轴自然播放到结尾时由 `src/main.js` 通知播放控制器。骨骼模式隐藏外观，关闭音频、离开页面或切换动作时停止播放并复位。首次使用默认开启，音量为 70%。点击扬声器或将音量拉到零可静音，再次点击可恢复之前的音量。当前浏览器记住音量和静音状态，无法使用本地存储时只在本页保留。原始生物力学模型及求解时间轴不参与音频处理。

两条语音均由用户提供的录音剪辑，已做降噪、淡入淡出及电平匹配。只保留剪辑后的单声道 MP3。音频使用独立的 Web Audio 时钟，播放倍速只影响运动。修改录音后应同步调整 `src/presentation/cheers.js` 的秒数、张口幅度和唇角展开度，尤其是双唇音前的闭合时间。

| 文件 | 剪辑长度 | 关键闭唇区间 |
| --- | --- | --- |
| `cheers/yeah-buddy.mp3` | 1.010 秒 | 0.475–0.545 秒 |
| `cheers/light-weight-baby.mp3` | 1.425 秒 | 0.520–0.565 秒及 0.760–0.792 秒 |

运行 `node --test tests/cheers.test.mjs tests/head-pose.test.mjs` 检查音频状态、嘴型复位和卧推支撑。浏览器中分别检查单次、循环、进度拖动与开关中断。
