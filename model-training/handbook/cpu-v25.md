# CPU 25 · 腰髂肋肌长弧与附着点入体

[上次单轴试验](cpu-v15.md) · [边界原版](cpu-v25/baseline.csv) · [双侧候选](cpu-v25/switch.csv) · [组合轴](cpu-v25/rays.csv) · [独立抽样](cpu-v25/holdout.csv)

![端点在外时的长度误差，右列单列入体次数](cpu-v25/arcs.svg)

## 两种故障

1. **选错长弧**。在校正腰椎坐标的 416 路模型中，IL_L2、L3、L4 左右六路均指定 sidesite。独立 RT-model 同名肌束的 Cylinder 全程有效、quadrant=all。它是另一供体，不能由此证明历史转换器出错。[MuJoCo 3.6.0 wrap_circle](https://github.com/google-deepmind/mujoco/blob/3.6.0/src/engine/engine_util_misc.c) 有方向点时按切点合向量与方向点打分，无方向点时比较两解。仅取消这六个方向点，保留圆柱、角域、附着点与肌力。显式调用 il_boundary.allow_both_sides，仅用于新建的 CPU 诊断模型，不改变已发布权重对应的环境。
2. **附着点入体**。同一原生函数对端点在内的情况返回不绕行。圆柱轴向余量在本轮所有切换点都超过 43 mm，端盖无法解释。此时不存在从内部点出发且完全在柱外的切线路径。不能用更换选侧、加密采样或调肌力消除几何矛盾。下一步须检验绕行区域与骨性附着的空间关系，寻找有独立来源的分段路径或随骨段运动的导向体。

## 检验

六个独立主坐标沿 33 条线段运动，含一条单轴。65 点粗扫，点数变化处二分 36 次。比较切换两侧实际长度差和长度雅可比沿线积分的梯形估计，相当于单位张力下的虚功检查。半窗从 1e−4 缩至 1e−8，单位为线段比例。只统计发现的 56 处变化，粗网格可能漏掉同一格内的多次变化及点数相同的跳变。

- 原版最细窗有 8 处误差超过 800 mm。第 29 条（从 0 编号）IL_L3_l 在比例 0.936829 附近出现 902.316 mm 跳变。新候选 30 处端点未入体的最大积分残差 2.78e−6 mm，26 处入体切换最大仍有 0.49118 mm，缩窗后保留。
- 独立种子 1287 随机抽 2,048 个关节域姿态。对每条肌路分别标记内外。端点在外时，展开圆柱表面，按两条切线、最短弧和轴向差求独立解析长度。9,379 个外部样本的候选最大误差小于 3e−11 mm，另外 2,909 个入体样本无此参照。其余 410 路在配对姿态长度逐位一致。原版 IL_L4_l 也有一例超过 930 mm 的偏差，单看绕行点数不足以发现。
- 关节域组合压力测试不能推出真实动作中的发生率。尚未证明所有姿态、力矩、被动力、参考长度、DN 后端和闭环仿真有效。候选禁止直接放行。

## 复现

沿用 CPU 15 供体目录。以下从仓库根执行。

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=model-training/scripts:$PYTHONPATH MECHANICS_DIR=donors
python model-training/scripts/il_boundary.py donors "$W/base"
python model-training/scripts/il_boundary.py donors "$W/both" --all
python model-training/scripts/il_holdout.py donors "$W/both"
python -m unittest discover -s model-training/tests -p test_il.py
```
