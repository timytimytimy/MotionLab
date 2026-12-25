# CPU 99 · 深蹲环境的逐物理步观测

[CPU 98](cpu-v98.md)的深度复核需要在真实物理步上取样。SquatClock 现在在每次积分结束、下一次控制请求前，记录绝对步号和完整 qpos。Session 的 info.poststep_qpos 只给复核链使用，策略观测仍为当前 qpos、qvel 和 activation。每窗口单独清空，失败窗口不返回旧姿态。恢复时从下一物理步开始，控制边界不重复采样。CPU 诊断开启完整姿态副本，批量训练前应单测内存和吞吐。

438 路候选，静态纤维初始化，固定初始兴奋，四个 10 ms 窗口。[1 ms](cpu-v99/clock_1.csv)、[0.5 ms](cpu-v99/clock_0.5.csv)、[0.25 ms](cpu-v99/clock_0.25.csv)每窗口分别有 10、20、40 个不同的 136 维姿态，共 280 个时刻。末点与环境观测逐元素相等。第二个周期存档，经 JSON 往返恢复，第三个周期整段重建的姿态和时钟完全一致。

尚未有独立体表深度标定。复核器须按相同人体版本重算每步体表标记，输出绝对步号和左右深度。不得把步末 qpos 当作同一步积分之前的接触力状态。以上仅验证采样与恢复，并非完成深蹲。

```bash
mkdir -p out99
for ms in 1 0.5 0.25; do python scripts/poststep_check.py "$TSM_DIR" "$DN_PROBE" out99 "$ms"; done
```
