# CPU 60 · 物理检查点与隐藏肌纤维状态

## 恢复

在 100 Hz 已完成、非终局的窗口保存 MuJoCo 积分状态（含 warmstart）、416 路肌纤维状态、436 路激活、双侧 OpenSim State.Y、子步时钟、原始足位和支撑记录。恢复时重新建立求解器，设回 Y 后先在 OpenSim 重建 Dynamics 缓存。遗漏这一步会在肩带激活读取时报缓存过期。位置、速度和激活不足以完整恢复。

- 存档保留动作名称、版本、积分方式、主体几何与动力学字段、动态库和供体文件的联合指纹，并检查 JSON 内容校验和。只读本人受控存档，校验和不能证明来源可信。严格限定同一代码和设备环境。只在任务层另存审核版本、时钟、连续计数、锁存状态及上一势值。回调应是无状态审核器。
- 给主体和肩带发送逐窗口变化的指令，在 20 ms 保存 JSON，重建后直接恢复至该时刻，续跑 40 ms。对比[1 ms Euler](cpu-v60/resume_1_euler.csv)、[0.5 ms split](cpu-v60/resume_0.5_split.csv)、[0.25 ms RK4](cpu-v60/resume_0.25_rk4.csv)，每个窗口的身体观测、标志与支撑统计完全一致。另测 left_half 模式及合成任务到底后连续 50 步锁定，错误时钟和篡改样本应拒绝。
- 仅验证 CPU 环境重建。未测跨版本、跨进程与 Warp 恢复。未保存训练器、外部随机流、网络优化器、动作历史或回放库，不代表 W0 短训复载通过。

## 为什么 WM 要保留肌纤维状态

静态初始化后扰动三次，构造只将 416 路纤维长度换为初始值的反事实。三种步长下恢复前的身体位置、速度、激活完全相同，施加同一后续指令。下一步激活差仍为零，但两脚中较大的周期均力差为 [69.91 N](cpu-v60/fiber_1.csv)、[70.21 N](cpu-v60/fiber_0.5.csv)、[70.35 N](cpu-v60/fiber_0.25.csv)。反事实不保证能由自然动作到达，只验证转移函数依赖未观测状态。不得把重置后的组合用作训练样本。

## 复现

```bash
set -e
mkdir -p out60
for p in "1 euler" "0.5 split" "0.25 rk4"
do
  read -r ms method <<< "$p"
  python scripts/checkpoint_probe.py "$TSM_DIR" "$DN_PROBE" out60 "$ms" "$method"
  python scripts/fiber_memory.py "$TSM_DIR" "$DN_PROBE" out60 "$ms"
done
PYTHONPATH=scripts:tests python -m unittest test_checkpoint -v
```
