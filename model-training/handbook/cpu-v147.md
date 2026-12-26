# CPU 147 · 为什么膝盖伸回去了，人还在后倒

[进度](../PROGRESS.md) · [CPU 146 基线](cpu-v146.md) · [汇总](cpu-v147/results.json) · [复放](cpu-v147/replays.json)

## 从同一条指令找第一处分歧

[记录脚本](../scripts/dip_balance.py)重新生成 CPU 146 的 438 路兴奋命令，并用保存的动作重放。[0.5 ms](cpu-v147/dip-original-0.5.json) 和 [0.25 ms](cpu-v147/dip-original-0.25.json) 的各自命令和 151 个观测均与原记录逐项一致。重心与压力中心沿向前为正的世界 x 轴表示，零点固定在初始双侧跟骨和趾骨原点的平均 x。原环境判定仍使用当前足部参考点，所以末帧绝对值与上次报告相差约 9 mm。

每个物理步用原生接触六维力及接触位置在世界原点求合力与力矩。窗口压力中心为 −ΣMy / ΣFz。按原验收的跟骨前后轴和踝中心把每足分成前后两组，所有接触竖直力之和与 Gym 核对。文中“前掌”指前组。它不能代表具体趾骨受力，也不代表传感器压力分布。后缘取各子步实际受压点最小 x 的窗口均值。

| 动作事件 | 0.5 ms | 0.25 ms |
|---|---:|---:|
| 由向前转为持续向后，100 Hz 端点 | 410 ms | 410 ms |
| 线性倒立摆捕获点越过后缘 | 620 ms | 620 ms |
| 重心投影越过后缘 | 810 ms | 810 ms |
| 水平偏移超 100 mm | 880 ms | 880 ms |
| 右前组第一次卸力，子步起点 | 911.0 ms | 911.75 ms |
| 左前组第一次卸力 | 912.0 ms | 912.75 ms |

**先有后向冲量，才有前掌卸力。** 粗步长在 600 ms，重心约 −44 mm，压力中心约 +4 mm，右前组竖直力仍为 237 N，双脚水平合力约 −57 N。膝角在 1 s 左右接近初值时，重心已经继续向后，速度约 −0.30 m/s。强制固定脚趾会改变这个因果过程。

[独立动量检查](../scripts/dip_momentum.py)从存档重新算全身动量。对固定地面原点的俯仰角动量，每窗用重力矩的端点梯形积分和实际接触角冲量复算。原 0.5 ms 回合的[终点](cpu-v147/momentum-dip-original-0.5.json)为 −93.46 N·m·s，累计差约 +0.083 N·m·s。结果包含时间离散、存档精度和模型数值误差，不把小残差解释成严格守恒。

[定姿募集范围](../scripts/dip_reserve.py)另用 416 路躯干及四肢宿主肌肉的静态端点张力和当姿力臂做线性规划，附加 22 路保持不变。每次只放开一个目标轴，保留其余独立轴的静态肌肉矩。以 1 s 的右踝为例，按当前激活在固定长度下平衡约 +12.95 N·m，区间上端约 +55.30 N·m。模型有静态背屈余量。[十个姿态](cpu-v147/reserve.json)各数组依次为最小、同激活静态值、最大。这是固定姿势下的力区间估计，忽略激活速度、力速关系和足底可用支撑等动态限制。不能断言当时能立即恢复。

## 如何把平衡反馈接入肌肉

参考[捕获点推导](https://scaron.info/robotics/capture-point.html)，记录 ξ = x + vₓ√(z/g) 作为简化诊断。实际变高蹲起并不满足恒高、零质心角动量假设。该指标不参与成功判定。实验控制器另取初始重心在地面投影 x₀，计算绕此固定点的俯仰角动量 H = Hcom + m[zvₓ − (x−x₀)v_z]。平地上有 Ḣ = mg(x−x₀) − Fz(p−x₀)。在简化倒立摆下取临界阻尼、自然频率 ω = √(g/z)，得到本次实验的压力中心目标

$$
p^*=x_0+2[mg(x-x_0)+\omega H]/F_z.
$$

实际实现用上一完整 10 ms 窗口的压力中心和双足载荷，首窗用等分体重及 x₀。踝侧按各自竖直力乘压力位置误差给出背屈矩修正，转为起点估计容量的比例。压力积分器采用已有反馈的 40 ms 时间尺度。这是控制设计假设，未标定为生理参数。躯干相对起点的俯仰误差加同样的速度预测，一路反馈给双髋，另一路沿俯仰雅可比投影到腰椎主轴和独立 T12/L1 轴，采用归一化最小范数修正。

只通过有界募集发送兴奋，关节动力学、重力、肌力、摩擦、肩胛接触参数及失败阈值保持不变。控制器读取仿真内部状态和上一窗的接触信息，包含策略观测之外的量。直接 PPO 没有自动获得这些信号。压力积分器和上一次接触属于控制器状态，保存动作可以复放，单独的 Gym 快照不能恢复这部分记忆。

## 从阻止后倒到按时站稳

先固定 CPU 146 的 BackwardTrial 做对照。表内均为 0.5 ms，默认 150 个控制窗，合格条件为先下降至少 40 mm 且双膝均超过 0.35 rad、有支撑，再连续 50 窗满足原环境的稳定条件。失败均保留在[完整索引](cpu-v147/results.json)。旧接触在单侧单步存在正能量误差，只用于定位原因。

| 控制变化 | 最大下降 mm | 结果 |
|---|---:|---|
| 原角度反馈 | 58.07 | 后倒，0 窗 |
| 角动量和压力反馈 momentum | 63.99 | 1037.5 ms 腰椎越界 |
| 另加髋反馈 combined | 66.27 | 895.5 ms 左肘越界 |
| 另加脊柱反馈 spine，省去髋反馈 | 64.12 | 1058 ms 腰椎越界 |
| 两者都加 upright | 66.05 | 末尾连续 30 窗 |
| upright 加膝部承重估算 gravity | 45.11 | 36 窗 |
| gravity 加目标角速度 motion | 47.14 | 39 窗 |
| gravity 加躯干制动 damped | 45.96 | 47 窗 |
| 两项都加 damped_motion | 48.35 | 1490 ms 完成 50 窗 |

upright 在两档步长都只稳定 30 窗。另开 200 窗对照，前 150 窗记录一致，均到 1700 ms 才完成。延时结果不计通过。单纯提前折返、改用五次多项式或仅加目标角速度也没有在原时限通过。

承重估算在独立的计划姿态上计算。假定双足等分体重、矢状面合力线经过重心，取重力与支撑的广义力之差映射到独立膝轴，减去起点值。只修正募集需求，支撑力由模拟接触产生。角速度项采用 1 s 正弦平方目标的解析导数和已有 40 ms 预测时间。躯干项按双髋中点上方身体的等效转动惯量 I = 7.368 kg·m²、双髋容量除活动范围之和 K = 590.33 N·m/rad 估计速度提前量 2√(I/K) = 0.2234 s。这个近似用于控制器，不改变模型刚度。

## 在主线离散接触上复验

同一初态、两档物理步长，独立跑 [0.5 ms](cpu-v147/dip-damped_motion-0.5-discrete.json) 和 [0.25 ms](cpu-v147/dip-damped_motion-0.25-discrete.json)。使用 DiscreteTrial 和原 1.50 s 截止时间。均在 1.49 s 结束，只有一个控制窗余量。这是带预设节拍和关节目标的物理可行性证据。没有学习、没有负重、没有达到完整深蹲深度。

| 量 | 0.5 ms | 0.25 ms |
|---|---:|---:|
| 最大重心下降 / mm | 48.350 | 48.032 |
| 最低点时刻 / ms | 550 | 540 |
| 跟骨最大水平移动 / mm | 1.011 | 1.003 |
| 单侧单步最大正能量差 / J | 6.89×10⁻¹² | 7.95×10⁻¹³ |
| 全程累计俯仰角冲量误差 / N·m·s | 0.00135 | 0.00063 |
| 最后 50 窗末端的双膝绝对角峰值 / rad | 0.21344 | 0.21290 |
| 同期躯干角速度端点峰值 / rad/s | 0.4330 | 0.4337 |

[支撑时钟](../scripts/support_clock.py)在子步开始采髋膝和躯干速度，环境曲线的平均膝角在窗口结束记录。细步长 gravity 早期 200 ms 窗末为 17.202°，不能拿下一窗的起点覆盖前一窗的峰值。保留环境原判定，公开检查同时核对窗口起始膝角和成功区间全部 50 个结束点的双侧髋膝、躯干速度、水平偏移。后者由存档观测独立重建。两档均通过。公开摘要不含完整子步状态，无法取代私有复放。

[受力复放](../scripts/dip_load.py)跳过控制器，重放 438 路指令。核对初始及后续全部观测、终止、稳定计数和接触正功峰值。逐子步重算右腿肌肉力臂与张力乘积，检查投影至独立轴后的力矩，再比较 [0.5 ms](cpu-v147/load-damped_motion-0.5-discrete.json) 和 [0.25 ms](cpu-v147/load-damped_motion-0.25-discrete.json) 各自的髋踝窗口均值。以粗步长最低点为例，右髋 +5.89、膝 −72.22、踝 −5.39 N·m，屈髋、屈膝、背屈为正。这里给出各关节对应轴的肌肉合力矩。关节反力、人体真实肌电和组织应力不能从三个力矩直接读出。

## 为什么策略很难自己启动

[等幅对照](../scripts/dip_direction.py)使用离散接触，冻结 seed 7 的初始网络。以站姿反馈上相对兴奋映射 odds 产生的实际扰动为基准。协同方向由髋膝踝目标变化通过有界募集一次求出，整个探测期方向固定。每 10 ms 通过有界投影匹配相对当窗反馈基线的实际 438 路兴奋 RMS。开环保留初始肌肉兴奋。四组最后一窗的扰动 RMS 均为 0.00494。包含反馈在内的总变化不设为相等。

| 300 ms 探测 | 峰值下降 mm | 末帧下降 mm | 末帧双膝均角 | 末窗支撑 N |
|---|---:|---:|---:|---:|
| 站立反馈 + 随机 | 0.26 | 0.09 | 11.63° | 831 |
| 站立反馈 + 协同 | 1.07 | 1.07 | 12.71° | 830 |
| 保留初始兴奋 + 随机 | 0.23 | −2.75 | 5.23° | 824 |
| 保留初始兴奋 + 协同 | 14.44 | 14.44 | 26.35° | 725 |

[完整四组记录](cpu-v147/directions.json)表明在相同协同指令幅度下，回到站姿的反馈显著压缩了下降量。固定方向与逐窗随机同时改变了方向和时间相关性，单种子不能分离这两种影响。探测只做 300 ms，不计蹲起成功。另做的 upright 静站冻结对照使用 a·|a| 叠加后限幅，离散接触粗步长保持 150 窗。它与上轮训练的 odds 策略接口不同，不可混报。

下一步只在开发环境比较可调的髋膝踝协同指令与固定站姿反馈。保留足底和躯干平衡，先做相同持续时间的固定随机方向对照与多种子冻结复测。自主组不得读节拍、目标关节序列或未来状态。完整记录下降、回升、连续稳定窗、双足支撑、侧别能量及失败原因。不得把控制器演示当作策略成绩。

## 复跑

本轮公开检查通过 34 个回合、2 份独立复放记录、两份成功回合受力重放和 4 组探测。回归 66 项通过，新增幅度匹配反例后重跑本轮 6 项通过。

在 model-training 下只核对公开结果可执行 `python scripts/balance_review.py handbook/cpu-v147`。完整复现需按[本机说明](../LOCAL_CODEX.md)准备私有资源和软件环境，设置 O 为新的私有输出目录，视频还需 FFmpeg、Pillow 和中文字体。下列为 Bash 命令。原始控制、人体、单肌时间序列和存档不提交。

```bash
set -e
: "${O:?set O to a private directory}"
P="$O/balance147"
mkdir -p "$P"
python scripts/dip_feedback.py "$O/dip146"
python scripts/dip_reserve.py "$O/dip146" "$P/reserve.json"
for ms in 0.5 0.25
do
  python scripts/dip_balance.py "$P" --src "$O/dip146" --ms "$ms"
  for mode in upright gravity damped_motion
  do
    python scripts/dip_balance.py "$P" --mode "$mode" --ms "$ms"
  done
  python scripts/dip_balance.py "$P" --mode upright --ms "$ms" --horizon 200
  python scripts/dip_balance.py "$P" --mode upright --ms "$ms" --task stand
  python scripts/dip_balance.py "$P" --mode upright --ms "$ms" --task stand --frozen
  python scripts/dip_balance.py "$P" --mode damped_motion --ms "$ms" --discrete
  python scripts/dip_load.py "$P" --balance --discrete --ms "$ms"
done
for mode in capture pressure integral torso split momentum combined spine pivot elastic event smooth tracking proximal leg motion damped
do
  python scripts/dip_balance.py "$P" --mode "$mode"
done
python scripts/dip_balance.py "$P" --mode upright --task stand --frozen --discrete
python scripts/dip_direction.py "$P/direction"
python scripts/dip_replay.py "$P" dip-upright-0.5-h200 --short dip-upright-0.5
python scripts/dip_replay.py "$P" stand-upright-0.5-frozen
python scripts/dip_momentum.py "$P" dip-original-0.5 dip-original-0.25 dip-upright-0.5 dip-upright-0.25 dip-momentum-0.5 dip-upright-0.5-h200 dip-upright-0.25-h200 dip-damped_motion-0.5-discrete dip-damped_motion-0.25-discrete
python scripts/balance_review.py "$P" "$O/public147"
python scripts/dip_movie.py "$P" "$O/MotionLab-Recovery-147.mp4" --balance
python scripts/dip_comparison.py "$P" "$O/MotionLab-Balance-147.mp4" --keys dip-original-0.5 dip-momentum-0.5 dip-upright-0.5-h200 --labels 原角度反馈 增加角动量与足底反馈 再加髋与脊柱反馈
```
