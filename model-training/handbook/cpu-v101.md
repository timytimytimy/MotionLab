# CPU 101–104 · 手掌位姿、腕角与真实骨段转动

## CPU 101 与 103 · 手腕自由度对照

在五份私有 W0 开发文件上重建同一手掌六维目标，原独立肩带十轴加腕偏移和屈伸，腕部四条轴用 OpenSim 原样条。对每一帧，在手掌误差线性化等式和共同范围内，以 Clarabel 最小化与原动作的坐标平方距离，重新线性化直到误差分量低于 1e-9，至多 24 次。与 CPU 97 的差异还包括初值和求解器，因此只在本表内比较腕部自由度。固定腕轴若原值已越界则保持最近边界，最大改动 0.087°。所有结果重放完整 FK，检查肩胛与肋骨相交及区间分离。

|允许调整的腕轴|右完整文件|左完整文件|右未解 / 相交帧|左未解 / 相交帧|
|---|---:|---:|---:|---:|
|无|[3](cpu-v101/arm_r_fixed.csv)|[1](cpu-v101/arm_l_fixed.csv)|42 / 3|211 / 3|
|仅偏移|[4](cpu-v103/arm_r_preserve_flexion.csv)|[2](cpu-v103/arm_l_preserve_flexion.csv)|16 / 0|142 / 20|
|仅屈伸|[5](cpu-v103/arm_r_preserve_deviation.csv)|[4](cpu-v103/arm_l_preserve_deviation.csv)|0 / 0|24 / 13|
|两轴|[5](cpu-v101/arm_r_free.csv)|[5](cpu-v101/arm_l_free.csv)|0 / 0|0 / 0|

两轴开放时，左右各 2746 帧及各 2741 条帧间边全部通过当前几何检查。最大单步坐标变化右 8.05°、左 6.12°，肩胛真实单步转动右 1.45°、左 1.55°。腕屈伸最大变化右 14.34°、左 19.98°。只可作为保留手掌位姿的运动学候选，不能作为保留腕部发力的教师标签。未验证其他自碰撞、器械或动力学。

## CPU 102 · 旧结果归因

重跑 CPU 97，在最大坐标跳变所在同一条边取骨段世界系旋转及盂肱相对转动。[左侧](cpu-v102/condition_l.csv)抬臂平面角跳 97°，肩胛 3.21°，肱骨 1.02°，相对转动 2.55°。相对角速度雅可比条件数从 36.82 升至 956.10，表明局部坐标接近奇异。[右侧](cpu-v102/condition_r.csv)最坏边两端条件数都低于 5。不能把 97° 当作真实肱骨旋转，也不能直接忽略，肌路、控制输入和速度可能仍依赖该坐标。

## CPU 104 · 保留手掌不等于保留腕矩

在同一个独立人体上对比重定向前后第三掌指关节中心与腕部两轴雅可比。取平移雅可比差的最大奇异值，对应任意单位方向点力产生的最大广义力矩变化。另比较 ECRB、ECRL、ECU、FCR、FCU 五路长度与力臂。中心差分对照两侧三个腕姿。

[左侧](cpu-v104/cost_l.csv)和[右侧](cpu-v104/cost_r.csv)掌指锚点最大偏差低于 0.000002 mm，但等效力臂变化最大分别达 10.98、14.62 mm，肌路长度变化最大 7.02、5.02 mm。单位力仅做灵敏度分析，不代表杠铃合力或肌腱实际受力。保留腕角的负重任务仍拒绝。累计[86 模块 294 项](cpu-v104/regression.csv)。

## 复现

沿用 CPU 83 私有 KIT_DEV_FILES，不发布动作、转换文件或权重。

```bash
set -eu
mkdir -p out{101..104}
for s in l r; do
  for mode in fixed free; do python scripts/palm_redundancy.py "$TSM_DIR" out101 "$s" "$mode"; done
  python scripts/chart_condition.py "$TSM_DIR" out102 "$s"
  for mode in preserve_flexion preserve_deviation; do python scripts/palm_redundancy.py "$TSM_DIR" out103 "$s" "$mode"; done
  python scripts/palm_cost.py "$TSM_DIR" out104 "$s"
done
```
