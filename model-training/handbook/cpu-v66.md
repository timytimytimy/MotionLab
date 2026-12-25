# CPU 66 · 静态切向支撑能否通过肌肉传递

沿用 [CPU 65](cpu-v65.md) 的 90° 屈膝。每次仅取静态解中的支撑力重算目标，再按原 436 路全身有界最小二乘重新分配和反解激活。没有把下肢单独解的肌力直接交给全身，也没有向脚施加外力。固定法向、最小切向力、最小增力比例和两解中点各自做 1、0.5、0.25 ms 三组 100 ms 开环回放，监测每脚地面对人体的力。报告中的静态残差为全身联合力矩残差。

[同起点差分](cpu-v66/delta.csv)以各步长固定法向方案为基准，比较横向 Y 分量。前 10 ms，三种非零方案 × 两脚 × 三步长共 18 项，全部响应同向，增量误差最大 1.202 N，但实际绝对力与目标最大差 18.053 N。最后 10 ms 增量误差最大 45.128 N，不能把开环跟踪视为通过。10–100 ms 是完整后段，90–100 ms 是其子集。

[固定法向](cpu-v66/transfer_fixed_1.csv)与[中点](cpu-v66/transfer_midpoint_1.csv)均出现静态 8 点、前向起始 4 点。原流程先把骨盆抬到刚好接触，再用旧高度生成静态目标。start_z_shift_mm 是第一个子步结束后的高度差，约 1.06 mm，包含该步运动。calcaneus_travel_mm 记录跟骨中心平面位移，不等于接触点滑动。见[承重重置](cpu-v67.md)。

```bash
set -e
mkdir -p out66
for ms in 1 0.5 0.25; do
  for mode in fixed shear midpoint reserve; do
    python scripts/knee_transfer.py "$TSM_DIR" "$DN_PROBE" out66 "$mode" "$ms"
  done
done
python scripts/transfer_summary.py out66 transfer
```
