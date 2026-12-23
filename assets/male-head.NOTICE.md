# MotionLab 男性头部外观

头部源自 [MakeHuman / MPFB 的 HM08](https://github.com/makehumancommunity/mpfb2/tree/30c159e4632ce72a6c0c6ec9650987cf432608cc/src/mpfb/data)，使用 3dobjs/base.obj 及 targets 下的形态数据。原始网格文件标明 © 2020 Data Collection AB、Joel Palmius、Jonas Hauquier。原始图形资产为 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)，见[上游许可 C、D 节](https://github.com/makehumancommunity/mpfb2/blob/30c159e4632ce72a6c0c6ec9650987cf432608cc/LICENSE.md)。没有打包 MPFB 插件代码。人体肌肉和骨骼另见 [human-muscle-rig 声明](human-muscle-rig.NOTICE.md)。

## 如何调整脸型

[scripts/build-head.py](../scripts/build-head.py) 顶端的 params 保存形态权重。当前采用青年男性目标、方脸 0.24、下巴宽度增量 0.14、下巴突出增量 0.18、眉弓前移 0.18、面部脂肪减少 0.18。均为美术参数，与模拟器中的体型和模型力量无关。它们没有人口统计学意义。

脚本将基础网格和形态目标混合，裁出头部，细分、调整颈缘并添加眼球、虹膜、高光、眉毛、口腔遮挡和短发。眼睛固定睁开，视线朝头部正前方。大幅调整比例后，需重新配准眼睑、眉毛、嘴唇、发际线和颈部。请从正面、侧面和卧推俯视检查。

## 复现

日常开发直接使用 male-head.json。只有重新生成资源时才需要 Python、NumPy 和 SciPy。生成时使用 NumPy 2.3.5 与 SciPy 1.17.0。在 MPFB 源码目录选取上述版本，设置 MPFB_ROOT 指向它的根目录。在 MotionLab 根目录执行以下命令。

```sh
python scripts/build-head.py "$MPFB_ROOT/src/mpfb/data"
npm test
npm run build -- --hosted
```

生成物包含以 20000 为比例的有符号 16 位坐标、8 位 sRGB 顶点色和 16 位三角形索引，二进制按小端序编码再转为 Base64。渲染层依据人体外壳中 head 单元的范围配准至头骨。完整与局部模式沿用同一份数据，骨骼视图恢复原始颅骨与下颌。
