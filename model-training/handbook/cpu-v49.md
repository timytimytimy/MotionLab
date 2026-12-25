# 四段足移植与固定后足加载

![右足静态对照](cpu-v49/foot.svg)

## 供体和边界

锁定 [D’Hondt 等的实现](https://github.com/Lars-DHondt-KUL/3dpredictsim/tree/e963f4a5e3224e9e176942579629f89e02245422)，保留[原许可](cpu-v49/LICENSE)。按 FootModel/RunStaticFootCompression.m 选择 mtjcf3、MG_exp5_table 和 Natali2010。mtjc3 少一个 f，跗中轴和肌力均不同。原静态入口和步态优化 getSettingsNominalModel 使用的韧带设置也不同。

- 保留跟骨、中足、前足和整趾。中足与前足焊接，跟骨固定，实际只有跗中和跖趾两个自由度。五个球仅作几何定位，没有开启地面接触。路径绕过跖骨头下侧。合并肌束 FDB 和筋膜同路线，各算一次。
- [50 个姿态](cpu-v49/foot.csv)覆盖两侧，跗中角 −10 至 10°，整趾角 −15 至 45°。两引擎路径长度最大差 0.000242 mm 以内，力臂最大差 0.01768 mm 以内。分别对每轴做 1e−6 rad 中心差分，OpenSim 与自身差分最大差 0.01766 mm，MuJoCo 小于 5e−8 mm。几何接近不证明组织参数正确。
- [加载对照](cpu-v49/load.csv)使用前足 s3 与 s4 中点竖直向上集中力，包含重力、上游跗中韧带表、筋膜与 OpenSim 合并肌静态平衡。报告维持整趾角的夹具力矩。只求跗中一轴的稳定平衡。直接调用上游 CasADi 表，独立进程隔离 OpenSim 自带的不同版本。肌肉采用供体 XML Thelen2003 的 600 N、19.7 mm 最适纤维长和 125 mm 腱松弛长。上游优化脚本另设 23 和 123 mm，故本台架不能称作复现其步态或完整胫骨加载实验。
- 逐侧比较 0、15、30° 整趾，移除合并肌、激活 1%、25%，外载从 0 到 400 N。原公式在松弛区最低产生 −0.69 N 的非物理压力。单独在松弛长度以下令张力为零。两套各 90 个工况都求得 84 个平衡，六个零载 25% 激活工况在预定角域没有夹住根。保留失败。两套有载结果相同，零载最大角差约 0.104°。
- 整趾 0°、200 N 时移除合并肌与激活 25% 的跗中角分别为 2.989°、1.908°，筋膜张力 378.06、236.42 N。移除肌束也移除了其被动作用。只看激活变化应与 1% 的 2.817°、354.52 N 对照。不能外推单块肌力。

## 尚未通过

供体不含独立拇趾。原始跟骨与中足各有一个零主惯量。当前宿主每足约 1.182 kg，供体约 1.681 kg。直接叠加或覆盖会改变惯性。先验收质量、质心、惯量、跨段附着和接触区，再测无夹具加载卸载、外在肌传递、足压和单侧失载。不得把夹具姿态写入正式训练样本。

## 复现

使用 OpenSim 4.6、MuJoCo 3.6.0、CasADi 3.8.2。在上述固定提交的检出目录设置 DONOR。脚本验证两个文件的 SHA256。

```bash
export FOOT_OSIM="$DONOR/OpenSimModel/subject1/Fal_s1_mtjcf3_FK_sc_FDB2_MTc5_cspx10_cg9_o1x10.osim"
export FOOT_LIG="$DONOR/Polynomials/Fal_s1_mtjcf3_FK_sc_FDB2_MTc5/f_getMtjLigamentMoment_exp5"
mkdir -p out49
python scripts/foot_donor.py "$FOOT_OSIM" out49
python scripts/foot_load.py "$FOOT_OSIM" "$FOOT_LIG" out49
python scripts/plot_foot.py "$FOOT_OSIM" out49/load.csv > out49/foot.svg
diff -ru --exclude LICENSE handbook/cpu-v49 out49
PYTHONPATH=scripts python -m unittest discover -s tests -p test_foot_donor.py
```
