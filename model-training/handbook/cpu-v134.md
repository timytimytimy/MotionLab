# CPU 134 · 只换初始募集，腕部还会先越界吗？

沿用 [CPU 133](cpu-v133.md) 的同一人、五帧、T4、两组肩带图输入和 5 / 20 kg 自由杆。原始来源与变换见上一章，均为 [CC BY 4.0 光学归档](https://zenodo.org/records/18399031) 的派生诊断，不含真人负重观测。每帧只改初始激活及其平衡肌纤维状态，接下来保持相同指令规则。两组都采用手部几何表面对照，步长 0.5 ms，源域边界、时限、肌力参数与接触求解不变。

![首次越界时间，灰色为徒手激活，绿色为重新募集](cpu-v134/paired.svg)

## 配对结果

| 20 次配对 | 徒手激活 | 按持杆姿态重新募集 |
| --- | --- | --- |
| 首次终止中位时间 | 20.25 ms | 39.25 ms |
| 双手与上背同时受力累计时间中位数 | 13 ms | 29.5 ms |
| 初始上肢最大绝对力矩残差范围 | 32.25–36.50 N·m | 1.17–7.51 N·m |
| 首次越界 | 20 次均含左腕 | 10 次中指掌指外展，10 次左拇指腕掌屈伸 |
| 达到 100 ms 时限 | 0/20 | 0/20 |

[逐次配对](cpu-v134/paired.csv)均延长。30° 组最先越界的是中指掌指外展，60° 组为左拇指腕掌屈伸。旧结果不能概括为腕部绝对力量不足。重算上肢激活改变了整条力链，部分姿态的腕力矩残差反而上升。当前只证明首次失败对初始募集敏感，未证明稳定负重。查看 [5 kg](cpu-v134/surface_5.csv)、[20 kg](cpu-v134/surface_20.csv) 及逐步垂直力 [5 kg](cpu-v134/traces_5.csv)、[20 kg](cpu-v134/traces_20.csv)。

## 初始力矩如何求解

[募集器](../scripts/trc_recruit.py)对左右肩带、肩肘前臂腕和双手共 64 个独立角，以当前几何重算力臂、被动项和肌力上下界。在 428 路里只重分配对这些轴有非零增量的通道。杆起初和上背有间隙，初始计算未指定杆的支撑力。全身和杆随后自由积分，未施加优化出的外力或额外关节力矩。

1. 用线性规划最小化最大绝对力矩残差。对偶向量须满足 1 范数上界并重算同一最优值。
2. 保持该最优值，最小化与徒手初值的归一化肌力分量 L1 距离。
3. 逐路反求激活，用原始非线性肌肉模型重算，要求力与力矩复算误差分别不超过 10⁻⁶ N 与 10⁻⁶ N·m。每个试验保存主导对偶轴和残差。

30° 组的对偶涉及胸锁和肩锁关节。60° 组还涉及手臂和手指。这个下界只适用于当前静态端点力区间和无外加支撑的初态，不能外推到有接触反力或非零速度的全部可行姿态。

## 杆与身体完全不传力的对照

保留同一姿态、杆质量 20 kg 和时间积分，仅禁用杆的碰撞，逐步要求三处力为零、杆按离散重力自由落体。此对照无训练用途。

- [旧激活](cpu-v134/flight_prior.csv) 10 次中仍有 8 次腕屈伸先越界，另两次为食指掌指外展。故仅修正杆的接触力不能消除腕失效。
- [重新募集](cpu-v134/flight_recruit.csv) 30° 组在 55–63 ms 因右肘屈伸停止，60° 组在 13.5–14 ms 因左食指掌指外展停止。后者比接触开启时更早。不能假定撤去器械一定更稳。

两组都应继续核对肩带力矩可行域、手指跨关节力臂与关节边界，并在有实际接触支持的初态重算。只要求证明存在短时可行的动作区间，持续调力和逐指策略留给 RL。未用夹具、加大关节范围或强行回写姿态。

## 复验

从 [CPU 133](cpu-v133.md) 准备 U、S、O。新结果目录记为 N，公开文件只保留统计。两个飞行对照分别保存，禁止覆盖接触试验。

```bash
set -eu
mkdir -p "$N" "$N/prior" "$N/recruit"
for kg in 5 20; do
  python scripts/trc_combined.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" handbook/cpu-v106/poses.csv "$N" "$kg" 10 --interior --extend --recruit
done
for mode in prior recruit; do
  flags=()
  if [[ "$mode" == recruit ]]; then flags+=(--recruit); fi
  python scripts/trc_combined.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" handbook/cpu-v106/poses.csv "$N/$mode" 20 10 --interior --extend --flight "${flags[@]}"
  cp "$N/$mode/surface_20.csv" "$N/flight_$mode.csv"
done
python scripts/trc_recruit_report.py "$O" "$N"
PYTHONPATH=scripts:tests python -m unittest test_trc_equipment test_trc_support test_trc_reset test_trc_reduced test_squat_transition test_trc_recruit
```

28 项针对性回归通过，含 [3 个优化器测试](../tests/test_trc_recruit.py)。全量回归收据沿用 CPU 133 的 342 项，未把两次重复计数。仍不放行。