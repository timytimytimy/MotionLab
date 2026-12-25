# CPU 29 · 腹直肌上端交点的网格归属

[上轮五段候选](cpu-v28.md) · [逐组件统计](cpu-v29/rib.csv) · [同姿态换网格](cpu-v29/history.csv)

当前 MuscleMimic 和本地 myo_sim 0.3.0 的 thorax.stl 字节相同，SHA256 为 8af304432bf2ca7d9c07de763badbb1df4fab7df7629d499329d5411fa46c212。按共享顶点分连通分量，单面邻接边作为开放边。这里的闭合只表示未找到开放边，不能证明水密、无自交或组织类型。双面三角形求交从胸廓侧逆序计量，保留每个交点。采用 CPU 28 种子 2801 的 2,048 个姿态加中立位。

| 当前网格 | 中立位距上端 | 全部样本 | 该组件开放边 |
|---|---:|---:|---:|
| 右侧首交点，组件 15 | 0.2453 mm | 2,049 | 0 |
| 左侧首交点，组件 15 | 0.2453 mm | 2,049 | 0 |
| 左侧第二交点，组件 25 | 1.5302 mm | 2,049 | 318 |
| 左侧第三交点，组件 25 | 10.3303 mm | 2,049 | 318 |

[MyoSim 上游变更](https://github.com/MyoHub/myo_sim/commit/cd6efca02dfb4d6b72bfcfd0e4402ae9c1730408)把 0.87 倍 ribcage_s.stl 替换成带平移的 thorax.stl。按旧 XML 变换复算，旧网格有 25 个闭合组件，新版有 25 个闭合组件和 11 个开放组件。旧网格中两侧都与闭合部分多次相交。这里仅替换显示网格，未复原整套旧版骨段和附着，不能直接比较解剖精度。当前左侧多出的两个交点不能据此认定为穿骨，也不能按外观猜测组件身份后删除。仍需有标注的独立骨面和附着范围。几何筛查本身不改变物理碰撞或肌肉。

## 复现

沿用 CPU 28 供体。将 [历史网格](https://github.com/MyoHub/myo_sim/blob/cd6efca02dfb4d6b72bfcfd0e4402ae9c1730408/meshes/ribcage_s.stl) 置于 OLD_RIB，脚本核验 SHA256。仅发布统计。

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=model-training/scripts:$PYTHONPATH MECHANICS_DIR=donors
mkdir -p "$W/out"
python model-training/scripts/rib_surface.py donors "$W/out"
python model-training/scripts/rib_history.py donors "$OLD_RIB" "$W/out"
python -m unittest discover -s model-training/tests -p test_rib_surface.py
```
