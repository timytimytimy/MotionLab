# CPU 17 · 肩带初始化与双手力矩分解

[上一轮](cpu-v16.md) · [逐轴证据](cpu-v17/) · [验收标准](body-acceptance.md)

## 解除联动时保留原始骨段位姿

旧站姿把肩关节抬起 15°。解除联动后，锁骨与肩胛双侧共十轴默认为零，全部在范围端点。联合募集组部分轴在第一个积分步结束后出现止挡反力，见 [1 ms](cpu-v17/stop1joint.csv) 与 [0.25 ms](cpu-v17/stop0.25joint.csv)。不能据此推断每个任务都必须借助限位。

原变换中 unrotscap 和 unrothum 跟随 shoulder_elv。旧实验删除这些坐标，直接复制联动角并匹配肱骨方向后，[肩胛方向仍差 3.94°](cpu-v17/pose_copy.csv)。新候选保留十个变换，仅移除胸锁和肩锁轴的十个从属关系，首次前向时从原模型提取对应角度。后续无肩胛跟踪、位置回写或额外关节力矩。保留原实验作对照。

[运动学](cpu-v17/rank.csv)在 0、5、15、30、45、60、90、120、150° 核对原联动宿主的双侧锁骨、肩胛、肱骨、尺骨和头状骨。采样误差为零。非零抬臂时三段旋转雅可比秩为 8。零度最小奇异值约 3.16e-7，接近奇异，不能凭数值满秩宣布通过。这验证了与旧联动几何的一致性，仍需独立肩胛供体对照。

[原生动力学](cpu-v17/chart.csv)用相同 15° 联动初态、500 ms 固定激活、三种分配和两种步长。肩带十轴限位角冲量合计均为零。附加十条变换的软约束偏移按 1 ms 采样，最差约 0.0391°。但[静力重放](cpu-v17/seed_axes_source.csv)的全身残差约 7.53 N·m，最大单轴为肩锁 r1。与旧全零初态的 0.145 N·m 不同，两者物理位姿不同。保留候选，继续查肌束方向、骨段配准和工作长度，不调限位。

## 手部是否缺乏驱动

[逐轴](cpu-v17/digit.csv)与[逐肌束](cpu-v17/budget.csv)记录旧站姿下重力、关节被动矩、肌肉基线矩及可用主动矩。每手 20 轴矩阵满行秩，40 个轴单独求解的目标均在区间内，但每手一起求解仍差约 0.1025 N·m。单轴检验允许其他轴力矩变化。

[仅在力矩方程内的反事实](cpu-v17/ablation.csv)显示，右手去掉重力后约 0.10246 N·m，扣除所有肌肉基线矩后约 0.00166 N·m。允许虚构的反向推力时接近零。无名指的指浅屈肌、指深屈肌跨轴贡献明显。反事实只用于辨认单向肌腱和被动张力的影响，不能作为训练资产。全指伸直静止不作为新的准入项。原有握放、对掌、短程传力、接触及真实任务可达性标准仍有效。

## 复现

沿用 CPU 15 的 DN_PROBE 和依赖。测试 20 个模块 95 项通过，含已知失效复现。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MECHANICS_DIR=donors
D=model-training/scripts
W=$(mktemp -d)
E="$W/evidence17"
mkdir -p "$E"
python "$D/digit_budget.py" donors "$DN_PROBE" "$E"
python "$D/shoulder_seed.py" donors "$DN_PROBE" "$E" 1 joint copy > "$W/copy"
for mode in joint reserve economy; do
  for ms in 1 0.25; do
    python "$D/stop_history.py" donors "$DN_PROBE" "$E" "$ms" "$mode"
    python "$D/shoulder_seed.py" donors "$DN_PROBE" "$E" "$ms" "$mode" source > "$W/src$mode.$ms"
  done
done
python "$D/chart_check.py" donors "$W" "$E"
python -m unittest discover -s model-training/tests -v
```
