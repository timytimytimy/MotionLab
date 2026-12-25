# CPU 27 · 路径对照也需要验收

[30 路回放](cpu-v27/reference.csv) · [联动肩](cpu-v27/linked.csv) · [独立肩](cpu-v27/free.csv) · [两版 OpenSim](cpu-v27/objects.csv)

## 不把不同模型直接相减当成转换误差

在 [CPU 26](cpu-v26.md) 的 30 个窗口中，19 个回放的上肢输入含超出 MoBL 范围的肩旋转。该标记针对输入向量，未必影响每条肌束。EDC 供体手指固定，腕部坐标也不同。腰椎按宿主逐坐标写入 RT-model，未强制其自身耦合。此表仅为定位，禁止外推验收结论。

另起 16 组线段，每组 65 姿态，使用 Exact 的腕映射、双侧与 MoBL 共同的主坐标范围。联动肩和独立肩采用相同七轴输入，独立肩另抽胸锁及肩锁五轴，并在供体实现位置前显式覆盖这五个从属值。它是运动学反事实，不是供体约束动力学。抽查肩至手的骨段变换，最大原点差约 2.012 mm，旋转差小于 0.001°。未核实骨间碰撞、负重可达性或每种变体覆盖。

- live 复用当前 CPU 人体的 DELT2 移动点，其余保留原路径。每路最大相邻差所在格二分 21 次，联动和独立肩的 BIClong 仍有约 40.30 mm 跳变。DELT3 约 2.36 mm，PECM1 分别约 2.23、2.52 mm。仅细分一格不足以排除其他异常。
- chord 使用供体固定与移动点的折线，去掉所有绕行，仅作消融。平滑不能证明不穿骨。供体本身也在 BIClong 找到约 109.22 mm 跳变，且两套肩状态的 DELT3 和 PECM1 各出现两次非有限值。MAE 只统计有限配对，另列缺失，出现一例即阻断。
- 原始宽角探索出现过 1.246 m 的 LAT1 局部弧长。收紧到从属关节容许的主坐标交集后重测，上表按新网格统计，不能混用。

## 可独立复核的缓存异常

![路径点局部重建与世界坐标报告值](cpu-v27/cache.svg)

OpenSim 4.6，构建 85aaf64。[Point](https://github.com/opensim-org/opensim-core/blob/85aaf64/OpenSim/Simulation/Model/Point.cpp) 缓存世界坐标 location，[PathWrapPoint](https://github.com/opensim-org/opensim-core/blob/85aaf64/OpenSim/Simulation/Wrap/PathWrapPoint.cpp) 写入局部 wrap_location，[GeometryPath](https://github.com/opensim-org/opensim-core/blob/85aaf64/OpenSim/Simulation/Model/GeometryPath.cpp) 可能迭代求解多绕行体，再按相邻点及曲面长度计算总长。

对每个激活绕行点用当前骨段变换重建位置。先复算并核验引擎报告的路径长度，再对坐标差大于 1e−8 m 的点只失效 location，未改坐标、肌肉、绕行体或关节。mob7_full 的 10,400 个肌束姿态组合中 811 个有差异。LAT1 线 14 步 13 的最大偏差为 908.385 mm。再取与旧版 NoTremor 五个共用主轴相交的范围，mob7、arm7 分别有 758、1,007 个组合出现差异。两者有关联，不能当独立解剖验证。三组刷新后最大偏差小于 2e−13 mm。

缓存失效只用于定位。原先计算的总长不会自动同步，干预前后原始指标逐项一致。BIClong 在无坐标差时仍跳变，不能把所有问题归因于缓存。后续分别验收弧长、分支及力臂，未经验证的状态不得进入曲线拟合、奖励标定或教师数据。

## 复现

沿用第七轮 arm7、mob7 与 CPU 26 供体目录。固定版本的测试重现错误，升级版本须重做对照。

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=model-training/scripts:$PYTHONPATH MECHANICS_DIR=donors
python model-training/scripts/wrap_reference.py donors model-training/handbook/cpu-v26/candidate.csv "$W/check"
python model-training/scripts/arm_domain.py donors "$W/check"
python model-training/scripts/arm_domain.py donors "$W/check" --free
python model-training/scripts/arm_source_check.py donors "$W/check"
python -m unittest discover -s model-training/tests -p test_arm_domain.py
```
