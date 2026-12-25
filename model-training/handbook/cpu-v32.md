# CPU 32 · 肱二头肌长头的两个绕行面

**上游肘部改动无法修复本模型肩部跳变。** [MyoHub 的修改](https://github.com/MyoHub/myo_sim/commit/88e6cd713c407de16b3e52251ae8f9117459f429)将肘部球移出长头路径。以临时 XML 在两侧分别做四组复测，默认路径不变。

|配置|共同角域最大相邻差 mm|对该段二分 21 次后 mm|
|---|---:|---:|
|[原版](cpu-v32/host.csv)|40.093|40.300|
|[去肘部球](cpu-v32/elbow.csv)|40.093|40.300|
|[去肩部球](cpu-v32/shoulder.csv)|2.408|0.00000115|
|[去两球](cpu-v32/elbow_shoulder.csv)|2.408|0.00000115|

沿用 CPU 27 的 16 条路径，每条 65 帧。最大差所在区间会随配置改变，二分只定位该区间。肘角另扫 1025 点、五个旋前旋后值，两端外扩 0.13 rad，其他坐标居中。在本扫描未复现上游肘部异常，未排除其他姿态、不同模型版本或动态越限的风险。

## 为什么不能直接去球

1. [联动](cpu-v32/linked.csv)与[独立肩带](cpu-v32/free.csv)分别核对右侧 P2–P3。只释放方向选择，保留半径 20 mm 的球，与解析切线加最短圆弧对照。独立编译去肩球副本，做长度差分消除其余路径。最大误差小于 1.4e−12 mm，局部最大步差降至 2.408 mm。该实验没有保持原解剖绕行侧。
2. 另取 OpenSim 原路径点及肱骨变换，检查原椭球的平移和旋转。P3 局部位置与宿主差 4.101 mm。每组 1040 帧中有 1032 帧直线进入供体椭球，121 帧端点本身就在椭球内。原供体的绕行范围为 2–5，检查只针对 2–3，不将辅助椭球解释为骨骼。直接用供体椭球替换球并强制绕行不成立。
3. [右肱骨显示网格](cpu-v32/mesh.csv)单连通分量、45 条开放边。原 P3 直线相交 583 帧，自由短弧相交 582 帧。只恢复供体 P3 后分别 634 和 626 帧，弓高从 100 降至 25 μm 时后一组有一帧分类变化。[九方向射线](cpu-v32/parity.csv)检查原 P2 有 6 帧全奇、23 帧混合。原直线有 506 帧两次交点、70 帧超过两次。开放表面只能报告相交。不能据此调整半径或删除方向约束。

下一步分开验证肩胛与肱骨的骨性配准、结节间沟路径、前臂旋转相关移动点。检查真实动作范围的力臂、做功和左右一致性。不得将此处的绕行消融直接投入训练。

## 复现

沿用 CPU 27 供体，在 model-training 下执行

```bash
mkdir -p out32
for mode in host elbow shoulder elbow_shoulder; do
  python scripts/biceps_branch.py "$MECHANICS_DIR" out32 "$mode"
done
for mode in linked free; do
  python scripts/biceps_sphere.py "$MECHANICS_DIR" out32 "$mode"
done
python scripts/biceps_mesh.py "$MECHANICS_DIR" out32
python scripts/biceps_parity.py "$MECHANICS_DIR" out32
PYTHONPATH=scripts python -m unittest discover -s tests -p test_biceps.py -v
```
