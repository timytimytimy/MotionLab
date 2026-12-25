# CPU 70 · 骨间距、肩胛支撑方向与假反力

![骨间距](cpu-v70/rib.svg)

[双侧提肌](cpu-v69.md)接入后仍有肩带残差。以下证据回答支撑方向能否补缺口，不把所需反力解释为人体实测。

## 先核对接触面

- 在原联动模型取 8 个抬举角，转入独立肩带。对左右肩胛与肋骨，使用 [FCL](https://github.com/berkeleyautomation/python-fcl) 的三角网格 BVH 查询。再用顶点对上界、面中心包围球、边面相交、点面和边边距离独立复核。16 组绝对差均小于 1e-8 m。[原始三角面间距](cpu-v70/rib.csv) 5.03–10.56 mm。整块凸包均给出负间距，不能把它直接用于内部软组织接触。骨面开口和网格分辨率会影响结果。
- [40 个虚功检查](cpu-v70/virtual.csv)对 4 个姿态、双侧各五个独立轴，分别扰动 1e-5 和 5e-6 rad，每次重新搜索最近面。最近点法向的相对雅可比与距离导数最大差 6.67e-10 m/rad。未证明最近三角形切换处光滑。

## 同姿态力矩反事实

采用 CPU 67 的自由基座平衡和固定法向支撑。肩抬举 15° 时，左右骨面间距约 8.08 与 8.05 mm。在离线矩阵中加入各一列沿最近点法向、等大反向的内部作用，根六轴广义力为零。只允许压缩方向。线性规划求单侧五轴所需最小力和允许最大力，另用受限最小二乘核对联合残差。实际注入力始终是零。

| 屈膝 | 右侧单独最小力 | 左侧单独最小力 | 增列后双侧上肢 20 轴残差 | 增列后全身 84 轴残差 |
|---|---:|---:|---:|---:|
| [46°](cpu-v70/direction_46.csv) | 26.40 N | 26.39 N | <1e-8 | [3.248](cpu-v70/joint_46.csv) |
| [62°](cpu-v70/direction_62.csv) | 61.17 N | 60.96 N | <1e-8 | [0.145](cpu-v70/joint_62.csv) |
| [90°](cpu-v70/direction_90.csv) | 121.06 N | 120.32 N | <1e-8 | [7.464](cpu-v70/joint_90.csv) |

相同间距下最小需求不同，允许区间存在重叠。最小二乘报告的力只是一个可行样例。不能据此辨识厚度、材料或真实压力。现阶段仍拒绝加入常数法向力、按残差倒推接触刚度或使用刚性等式。应与[双点肩胛模型](https://doi.org/10.1007/s10439-025-03915-8)和[已有供体复核](cpu-v22.md)对比，使用独立骨运动和软组织证据。

## 复现

[72 模块 255 项](cpu-v70/regression.csv)含 438 路隔离与几何退化测试。FCL 仅用于离线核对。

```bash
set -e
python -m pip install python-fcl==0.7.0.11
mkdir -p out70
for job in rib_blade rib_virtual; do
  python scripts/$job.py "$TSM_DIR" out70
done
for deg in 46 62 90; do
  python scripts/scapula_direction.py "$TSM_DIR" "$DN_PROBE" out70 "$deg"
done
python scripts/rib_plot.py out70 >out70/rib.svg
PYTHONPATH=scripts:tests python -m unittest test_surface_distance -v
```
