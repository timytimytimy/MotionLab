# CPU 149 · 40 mm 到 120 mm 的迁移和站立抗扰

[进度](../PROGRESS.md) · [四维策略](dip-policy.md) · [14 组记录](cpu-v149/results.json) · [复核脚本](../scripts/transfer_review.py)

本轮只做冻结评估。438 路人体、100 Hz 控制、1.50 s 上限，物理步长为 0.5 / 0.25 ms。目标按重心相对初始高度的下降量定义。过线时需有支撑且双膝屈曲均超过 0.35 rad，返回后连续 50 窗满足原稳定条件。失败时间取物理时钟，峰值与关节角取已接受的完整控制窗。未改变人体、关节范围、接触参数、奖励或通过标准。

## 同一初值换目标

用本地重建的站姿反馈和早期蹲起样本重新计算双腿协同基底，按归档的两批各 6 个候选分数重放种子 7 的采样，按种子 9 还原 6 个共同反馈候选。用双步长成功且粗步长峰值与训练前记录相同的唯一条目定位矩阵。未重新搜索、拟合或更新权重。用两档旧任务的峰值、时长、终局核对重建。缺少本机训练后的私有权重时，这项复现只代表搜索初值。

| 目标 | 峰值 mm | 结束 ms | 最后完整窗的双踝角度，右 / 左 | 判定 |
|---|---|---|---|---|
| 40，粗 | 42.77 | 1310 | 12.11° / 12.10° | 恢复 |
| 40，细 | 42.92 | 1310 | 12.12° / 12.12° | 恢复 |
| 120，粗 | 57.45 | 759.5 | 29.85° / 29.85° | 双踝越界 |
| 120，细 | 57.41 | 759.25 | 29.85° / 29.85° | 双踝越界 |

每一档中，前 42 窗的物理观测逐项相同。搜索初始化只读取“达标前、达标后”两位。40 mm 在 420 ms 后切换请求，120 mm 至终止均未切换。低层募集依然按姿态和速度反馈。750 ms 时两踝距上限约 0.15°，仍以约 16.3°/s 背屈。在匀速外推下只够约 9 ms，短于一个控制窗。不能等越界才响应。PPO 更新后可读另外七个特征，迁移效果需另测。此结果没有证明四维接口表达能力不足或踝关节模型错误。

## 120 mm 独立控制对照

在副本中求左右对称的静态目标，同时保持重心相对双脚的水平位置、要求的垂直下降和前后足高度差。固定骨盆整体倾角的这次最小二乘求解在踝上限停止，三项残差为 −3.07、+4.10、−9.86 mm。放开目标姿态的整体俯仰后可同时满足三项。在线只改变反馈目标，经 438 路兴奋控制，不覆盖仿真位姿。

| 对照 | 峰值 mm，粗 / 细 | 终止 ms，粗 / 细 | 首次失败 |
|---|---|---|---|
| 最小化三关节相对活动量和整体转角的平方和 | 44.13 / 41.87 | 224 / 210 | 肩胛预测间隙无效 |
| 一次真人倾角变化作为离线条件 | 121.26 / 121.36 | 416.5 / 421 | 双踝越界 |
| 同一倾角，按当前下降速度提前 40 ms 预判 | 120.05 / 未跑 | 415.5 / 未跑 | 肩胛预测间隙无效 |
| 同一倾角，按 CPU 147 的节拍给定指令 | 115.13 / 未跑 | 439.5 / 未跑 | 双踝越界 |

- 自由求解给出整体前倾 44.55°，150 ms 捕获点越过后缘，随后前掌卸力。另一组从 [CPU 143](cpu-v143.md) 的单次重建中，用初始双脚跟到趾的水平合方向定义前向，取 T12 到 C7 连线在首次下降 120 mm 时相对起点的矢状面倾角变化，线性插值得 12.75°。将这一变化用作模型整体俯仰近似。两个角度的解剖含义不同，未经个体标定。仅作离线诊断，没有输入整段真人轨迹。
- 该倾角对应静态髋、膝、踝约 53.48°、68.51°、29.22°。细步长 420 ms 时踝已到 29.97°，仍以约 33°/s 背屈。达深与完成往返分别记录。
- 拒绝的候选位姿不计入有效动作。failure.last_gap_mm 为该子步起点间隙，candidate_gap_mm 为预测探针截至拒绝时的各侧历史最小间隙，零值不能量化穿透深度。rejected_step 从 1 开始，stop_ms 记录该子步开始。仅在诊断入口捕获此特定异常，保留拒绝原因，不能送入更新。尚需从失败前快照区分预测迭代越界与实际接触不可行。

## 扰动与水平冲量

CPU 148 单指令控制器保持站姿请求 0。在 [200, 300) ms 向躯干质心施加 ±5% 体重的水平力，每个物理步通过 MuJoCo 映射外力，净冲量 ±4.13305 N·s。仅此实验有外部扰动。逐窗复算质量乘重心水平速度增量，扣除足地和外力冲量。根据扰动结束后的 120 个窗口计算稳定数和末尾连续稳定数。沿用原超时，未将静站标为蹲起成功。

| 方向与步长 | 稳定窗 / 末尾连续窗 | 躯干角速度峰值 / 末窗峰值 rad/s | 最大滑移 mm | 水平冲量残差峰值 N·s |
|---|---|---|---|---|
| 后，粗 | 120 / 120 | 0.194 / 0.170 | 0.333 | 0.000492 |
| 后，细 | 120 / 120 | 0.205 / 0.174 | 0.327 | 0.000525 |
| 前，粗 | 87 / 0 | 0.662 / 0.529 | 1.089 | 0.000760 |
| 前，细 | 86 / 0 | 0.667 / 0.544 | 1.134 | 0.000525 |

前推两档的末窗均超过原 0.5 rad/s 稳定门槛。四组均无前后足卸力记录。该结果只描述手写控制器。四维策略仍需单独测。首要比较是在既有物理环境中让策略使用踝剩余范围、角速度、重心速度和躯干姿态进行提前协调，保持现有输入作消融。仅在可复现的物理错误出现时修复对应环节。

## 复跑

公开数据仅含仿真量和汇总。标准库命令复算时序、达标与恢复、足部反力分解、水平冲量、配对前缀、拒绝步骤与索引。记录一致不等于任务通过。完整复跑按[本机说明](../LOCAL_CODEX.md)准备私有人体和 CPU 143 的 id/base.csv。以下在 model-training 下执行，O 为仓库外私有目录。

```bash
python scripts/transfer_review.py handbook/cpu-v149
python -m unittest test_dip_transfer test_dip_intent test_dip_policy test_dip_balance test_rib_backward test_squat_judge test_squat_transition
set -e
: "${O:?private output directory}"
P="$O/transfer149"
mkdir -p "$P/data"
python scripts/stand_regulate.py "$P/data" --ms 0.5 --discrete
python scripts/dip_feedback.py "$P/data" --ms 0.5 --discrete
for h in 0.5 0.25; do
  python scripts/dip_transfer.py "$P" --ms "$h"
  python scripts/dip_push.py "$P" --ms "$h"
  python scripts/dip_intent.py "$P" --task shallow --ms "$h"
  python scripts/dip_intent.py "$P" --task shallow --ms "$h" --trunk-csv "$O/id/base.csv"
done
for flag in --anticipate --cycle; do
  python scripts/dip_intent.py "$P" --task shallow --trunk-csv "$O/id/base.csv" "$flag"
done
python scripts/dip_transfer.py "$P" --audit
python scripts/transfer_review.py "$P" "$O/public149"
python scripts/transfer_review.py "$O/public149"
python scripts/dip_comparison.py "$P" "$O/MotionLab-Transfer-149.mp4" --transfer --keys warm-dip-0.5 warm-shallow-0.5 markers-intent-0.5 --labels '四维初值  ·  40 mm' '同一初值  ·  120 mm' '真人倾角对照  ·  120 mm'
```

本机已有匹配的 policy.zip 和 decoder.npz 时单独重放。先检查 40 mm 恢复，再读 policy-shallow 的结果。保持原件私有，不需要重训。

```bash
C="$O/dip-policy/cross"
for h in 0.5 0.25; do
  python scripts/dip_transfer.py "$P" --trained "$C" --ms "$h" || exit 1
done
python scripts/dip_transfer.py "$P" --audit
```
