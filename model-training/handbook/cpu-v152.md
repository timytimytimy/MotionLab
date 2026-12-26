# CPU 152 · 冻结策略的抗扰、起身和学习输入

[进度](../PROGRESS.md) · [本机 PPO 结果](ppo-pulse.md) · [80 mm 对照](cpu-v151.md) · [逐窗姿态](cpu-v152/states.json)

**决定**　保留原搜索策略和 9 维观测作为基线。现有手写踝部反馈在 40 mm 前推下提供了一个能恢复的例子，不能替代策略学习。后推、80 mm 和 120 mm 都未过关。新增两种后推下不越界的超时案例和一套可选学习输入，未做权重更新。

## 先解决被排除的后推回合

本机抗扰 PPO 在后推下 24 次中有 13 次无效，进入更新的其余 11 次全成功。为检验能否稳定产生有效失败，取同一搜索档案首个有效超时初值，冻结四维策略。仅使用训练时刻 450 ms 和训练首轮的强弱档，推力持续 50 ms。达深后仍要求连续 500 ms 稳定。四条轨迹都沿用原分配器。

| 扰动 | 重心下降峰值 | 最长连续稳定 | 判定 |
|---|---:|---:|---|
| [无](cpu-v152/course/pulse0.json) | 41.06 mm | 370 ms | 有效超时 |
| [向后 3 N](cpu-v152/course/pulse1.json) | 41.08 mm | 350 ms | 有效超时 |
| [向后 6 N](cpu-v152/course/pulse2.json) | 41.10 mm | 340 ms | 有效超时 |
| [向前 6 N](cpu-v152/course/pulse3.json) | 41.02 mm | 420 ms | 有效超时 |

四条前 45 窗相同。各自完成 150 窗，未触发物理拒绝。无推力峰值相对本机归档差 −0.00000922 mm，沿用 dip_transfer 跨机复核的 0.001 mm 精度，稳定窗和终止类型相同。该初值无扰动也超时，只能证明找到物理有效的练习条件。它与成功初值的运动分布不同。**禁止把这些冻结轨迹混入新策略的 PPO 批次。** 需要在当前策略下重新采样，单独报告各方向有效成功、有效失败、无效回合数。

## 初始动作不变，扩充可学输入

- 原 Dip 接口默认不变。仅带 observation_layout=balance-v1 的独立 decoder 启用 11 维输入。保持两项阶段标记、下降比例、稳定进度和两项协同状态。水平位置取重心相对双足位置减去初始值，按目标下降量 D 缩放。水平和垂直速度按 D / T 缩放，T = √(初始重心高度 H / 重力加速度)。增加躯干相对初始前倾角和绕世界横轴的角速度，尺度分别为 D / H、D / (H T)。没有输入外力、方向、时刻或未来轨迹。
- [实测响应](cpu-v152/inputs.json)在 ±20 N 条件下分别从重置跑到 250 ms，合计 52 个物理观测逐元素复现。水平速度差 0.02464 m/s，归一化后差 0.1911，新增角速度特征差 0.6730。阶段初值只读取前两列，所以四维动作差仍为零。数值变大无法证明更容易学习。
- 另用超时初值建立相同线性动作头的 SB3 策略，存盘重载后对四个完整回合的 600 个决策逐项复算，[最大动作差为零](cpu-v152/reload.json)。没有训练。只验证两组阶段初值，旧九维策略网络、价值网络和优化器不能直接套用。

## 手写反馈只作物理对照

用 CPU 149 的 40 mm 搜索基线、CPU 151 的 80 mm middle11，均未加载已训练权重。仅在达深后改变分配器输入。每组配对到首次达深为止的 1,154 维原始观测完全一致。前后推在 200–250 ms 施加于躯干质心，冲量分别 ±1 N·s。复用原接触和肌肉动力学。这里的 ±20 N 作为回归集，不再视为新留出集。

| 40 mm | 原控制 | 仅踝部反馈 | 踝髋腰反馈 |
|---|---|---|---|
| 0.5 ms 无扰动 | 1.31 s 恢复 | 1.33 s 恢复 | 稳定 130 ms 后超时 |
| 0.5 ms 前推 | 稳定 310 ms 后超时 | [1.46 s 恢复](cpu-v152/dip-ankle-0.5-20.json) | 最长 120 ms，超时 |
| 0.5 ms 后推 | 1003 ms 腰椎越界 | [1420.5 ms 腰椎越界](cpu-v152/dip-ankle-0.5--20.json) | 最长 140 ms，超时 |
| 0.25 ms 无扰动 | 1.31 s 恢复 | 1.33 s 恢复 | 未测 |
| 0.25 ms 前推 | 最长 300 ms，超时 | [1.45 s 恢复](cpu-v152/dip-ankle-0.25-20.json) | 未测 |
| 0.25 ms 后推 | 848.75 ms 左肘越界 | 1428.5 ms 腰椎越界 | 未测 |

踝部对照复用 Balance 的 momentum 方式。按重心位置、速度、全身角动量和上窗双足反力求目标压力中心，误差反馈只加到双踝目标，再经全身有界肌肉分配。其他肌肉仍可联动。前推恢复过程中，两档步长分别有 30 / 10 ms 的完整窗口双侧后足平均力为零。连续站稳判定成立，但不能认定全程足底负荷稳定。前推粗步长右膝肌肉合力矩绝对峰值 64.56 N·m，右股外侧肌峰值张力 1258 N，见[窗口曲线](cpu-v152/loads-dip-ankle-0.5-20.json)。

**80 mm**　两档原轨迹见 CPU 151。加踝髋腰反馈后分别在 508 / 507.25 ms 触发胸腰越界。0.5 ms 去掉额外脊柱指令仍在 533 ms 越界。到 500 ms，原控制、踝髋腰、踝髋、仅踝的右髋屈曲角分别为 28.57°、1.80°、−2.27°、28.51°，T12/L1 角分别为 −3.27°、−25.28°、−16.46°、−3.28°。这两种以站立姿态为目标的反馈在本次试验中过早伸髋，未获得协调恢复。仅踝对照后移减轻，但双侧前足共 210 ms 整窗卸力，933 ms 后下一肩胛候选相交。停止对这组手写反馈继续扫参。

## 证据边界

- 新跑 17 组对照，复用 4 组无扰动原轨迹，另做 4 组训练条件探测。本轮 81 + 8 项定向测试通过。重放用公开摘要核验计时、终止、力矩、足底分区、水平冲量和共同前缀。真正逐项比对需要本地私有数组。失败的部分窗口不计动作样本。
- 躯干与各关节角由观测离线计算。states 的 demand 为固定分配矩阵投影的兴奋偏移，不能解释成实际张力或力矩。反馈列记录控制时刻输入，未启用的反馈项记零。受力曲线沿用 CPU 151 的子步核对。力与力矩是窗口均值，激活是窗末值。没有独立关节反力、真人肌电或组织载荷结论。
- 下一步在两种初值上分开复验原输入和新输入，训练时从当前策略采集完整回合。固定策略、探索噪声、奖励、预算与选择规则，仅改变观测。额外留出未用于选择的扰动时刻，按种子和方向记录响应及失败。仅当原无扰动动作保持、抗扰净改善并且失败初值有学习进展时才考虑替换基线。未批准正式训练。

## 复跑

在 model-training 下，公开记录可用标准库核验。私有复算准备 [CPU 149](cpu-v149.md#复跑)和 [CPU 151](cpu-v151.md#复跑)的私有输入与原始输出。以下命令只做冻结推理和重放。为控制内存，依次执行。O 设为仓库外的私有目录。

```bash
python -S scripts/recovery_review.py handbook/cpu-v152
set -e
: "${O:?private output directory}"
P="$O/bridge151"
R="$(mktemp -d "$O/recovery152.XXXXXXXX")"
for h in 0.5 0.25; do
  python scripts/recovery_pair.py "$P" "$R" --task dip --ms "$h" --force 20 -20
  python scripts/recovery_pair.py "$P" "$R" --task dip --ms "$h" --mode ankle --force 0 20 -20
  python scripts/recovery_pair.py "$P" "$R" --task bridge --ms "$h" --mode balance
done
python scripts/recovery_pair.py "$P" "$R" --task dip --mode balance --force 0 20 -20
for mode in hip ankle; do
  python scripts/recovery_pair.py "$P" "$R" --task bridge --mode "$mode"
done
for i in 0 1 2 3; do
  python scripts/recovery_course.py "$P" "$R/course" "$i"
done
python scripts/recovery_states.py "$O/transfer149" "$P" "$R"
python scripts/recovery_inputs.py "$P/cross" "$R/inputs" "$R"
python scripts/recovery_review.py "$R" "$R/public"
python -S scripts/recovery_review.py "$R/public"
export SQUAT_FONT="${SQUAT_FONT:-/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc}"
python scripts/recovery_movie.py "$R" "$R/MotionLab-Recovery-152.mp4"
python -m unittest test_bridge_pair test_dip_transfer test_dip_intent test_dip_policy test_dip_balance test_rib_backward test_rib_replay test_squat_judge test_squat_transition test_rib_native test_support_clock test_squat_batch test_squat_dev test_squat_replay test_squat_live test_dip_train
python -m unittest test_recovery_pair
```

新输入的私有目录为 `$R/inputs`。其中 decoder.npz 自带输入版本，actor.npy 为原搜索初值。与原有 dip_train 的线性动作头兼容。该目录留作后续配对实验，不覆盖旧权重。不要上传私有数组、模型、原始观测或权重。
