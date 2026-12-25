# CPU 69 · 双侧肩胛提肌接入动态候选

![配对静态下界](cpu-v69/levator.svg)

延续 [CPU 21](cpu-v21.md) 供体按骨段选取方案。启用完整路径时保留原 436 个名字与次序，末尾追加 probe_LevatorScapulae_r 和 probe_LevatorScapulae_l。每侧 11 条按原供体 Millard 模型复制并验证，共 438 路可独立兴奋。无新增关节驱动。新入口为 Session(..., include_levator=True, fiber_start="static")，交互默认站立。以下屈膝回放单独采用 CPU 67 承重重置。两者不共用起点。

## 分别验证物理和控制

- 3 种屈膝 × 3 个步长 × 2 种配置共 18 次 100 ms 回放。逐次断言起始位姿完全相同，原 436 路矩阵、力上下界及全身目标绝对差不超过 1e-8。重新求联合募集，差异不能全部归给某一束的直接力矩。重构后再次生成 9 份配对表，逐字节一致。
- 肩带十轴下界在 [46°](cpu-v69/levator_46_1.csv) 从 4.104 降至 2.854，[62°](cpu-v69/levator_62_1.csv) 从 8.135 降至 6.603，[90°](cpu-v69/levator_90_1.csv) 从 12.422 降至 11.327。90° 右侧提肌张力由 55.82 到 47.15 N。全身仍不可行。
- 同一站立快照只给一侧提肌兴奋 1 持续 10 ms，然后恢复基准。三步长的两侧干预均仅有目标一路激活变化，对侧激活差为零。末次力评估在 20 ms 边界前一个物理子步，目标侧增量 37.80–40.06 N，对侧约 −0.31 至 −0.28 N。力的耦合不等于控制串路。[1 ms](cpu-v69/control_1.csv) · [0.5 ms](cpu-v69/control_0.5.csv) · [0.25 ms](cpu-v69/control_0.25.csv)
- 快照恢复后对照两次 10 ms 动作的激活、肩锁角、末次提肌力和最终位置速度逐元素一致。拒绝跨布局恢复和错误长度指令。436 路 WM 试验入口拒绝 438 路输入，尚未迁移旧权重，未改默认训练布局。

```bash
set -e
mkdir -p out69
for ms in 1 0.5 0.25; do
  for deg in 46 62 90; do
    python scripts/levator_replay.py "$TSM_DIR" "$DN_PROBE" out69 "$ms" "$deg"
  done
  python scripts/levator_control.py "$TSM_DIR" "$DN_PROBE" out69 "$ms"
done
python scripts/levator_plot.py out69 >out69/levator.svg
PYTHONPATH=scripts:tests python -m unittest test_levator_control test_combined_drive test_checkpoint -v
```
