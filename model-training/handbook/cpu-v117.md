# CPU 117–121 · 旧策略反馈失配与深蹲动量复核

**两项结论**　旧解码器不可直接接收新纤维力。深蹲台架的竖直冲量缺口与身体动量变化吻合。没有修改力学参数、增加外力、锁关节或训练策略。

![旧解码器反馈和台架动量](cpu-v121/transfer.svg)

## CPU 117 · 恢复与断点

重建 CPU 环境，公开权重 SHA256 与 [原记录](cpu-v18.md)一致。前次中断结果未保留，重跑 [CPU 113–114](cpu-v113.md)。旧人体的四组合成 FK 对照、动作及接触侧录完整性通过。1、0.5、0.25 ms 各五个观测时刻，13 项逐项替换，共 195 行。三个 20 ms 断点若直接取重置后的接触读数，单项最大差为 580.56、584.57、587.10 N。重放上个已解子步的四路接触以及上一动作后，观测、动作、下一窗口状态和报告逐项复现。

[逐字段](cpu-v117/live_1.0.csv) · [1 ms](cpu-v117/split_1.0.csv) · [0.5 ms](cpu-v117/split_0.5.csv) · [0.25 ms](cpu-v117/split_0.25.csv)

## CPU 118 · 总支撑不足的去向

沿用 [CPU 67](cpu-v67.md) 五组条件，不改原募集。15 个回放逐行对照旧记录的目标、实测力、触点数及骨盆末高。用质心雅可比和子树动量两条路径交叉验证。对 3500 个积分步分别计算动量变化减去足底及重力冲量，拆为根部施力、求解残差、速度积分和姿态变化导致的雅可比输运。两种足地接触读数逐步互验。记录每轴净差及逐步绝对差之和，后者防止正负抵消。

| 步长 | 五条件三轴最大 100 ms 净差 N·s | 根部额外冲量 N·s |
| --- | ---: | ---: |
| 1 ms | 0.002242 | 0 |
| 0.5 ms | 0.001121 | 0 |
| 0.25 ms | 0.000561 | 0 |

[固定分配 0.25 ms](cpu-v118/impulse_fixed_0.25.csv) 地面 +65.62616、重力 −82.66886、动量变化 −17.04317 N·s。差约 −0.00047 N·s，主要来自离散输运，随步长减半而约减半。支撑不足对应真实的模拟下沉。此项不能证明肌力、静态可行性、分段足、压力或摩擦准确。继续检查关节余量和初态，主动恢复交给 RL，不调接触刚度去消除开环下沉。

## CPU 119–120 · 定位两条放大通道

每个步长分别以旧人体投影 P、新几何配旧公式 G、新纤维力 F 驱动三个独立回合，每个回合再在同状态下计算三种输入。使用原 354 路解码器、随机任务编码器和 84 个初始输出为 0.1 的新通道。饱和按低于 0.001 或高于 0.999 计，仅用于诊断。10–40 ms 的 36 个状态中，F 输入最大绝对归一化值 10706–15322，352–354 路饱和，潜变量固定为零仍有 351–354 路饱和。[同状态对照](cpu-v119/compare_F_1.csv)

最大牛顿差不等于最大网络影响。1 ms 步长的 10 ms 时刻比目鱼肌误差达 2258 N，但旧模型的 LAT1 和 LAT1_left 长度约 0.261 m，旧长度范围 0.377294–0.454060 m，归一化肌长约 −0.97，旧公式输出零。归一化除数只有 0.010002 和 0.010361 N，新的百牛级拉力会被放大四个数量级。沿 F 回放逐一把 354 个 G 肌力换成 F，反向也逐项换回。三个步长的 12 个非初始时刻中，每次只有左右 LAT1 两列能单独使超过 340 路饱和。两侧分别单换后为 347–351 路。[逐列干预摘要](cpu-v120/swap_1.csv)保留两侧和最极端干预，未对仿真施加这些反事实动作。

## CPU 121 · 兼容入口

[Compatible.infer](../scripts/compat_feedback.py) 将原 2141 维重建输入仅用于旧网络，另行返回当前人体的全部 13 项反馈和局部输入。当前肌力继续参与物理积分。不能把旧投影当作真实解剖或奖励依据。保留真实输入对照，不把 LAT1 物理通道清零或截断。旧头按原 354 列先做 sigmoid 再按名称合并，消除整批 438 列先做 sigmoid 时末列约 2.91e−11 的浮点差。

[1 ms](cpu-v121/compat_1.csv) · [0.5 ms](cpu-v121/compat_0.5.csv) · [0.25 ms](cpu-v121/compat_0.25.csv) 各五次同潜变量比较，354 路与原解码器逐元素相同，返回的真实反馈与独立重读逐项相同。10–40 ms 兼容路径独立回放为 73–92 路饱和。零时刻仍有 238 路，原策略编码器需要参考，此处指令编码器未经训练。不能据此认定旧策略已迁移。保留随机直连组，旧权重组需单独评估初态分布及真实反馈分支。

## 复现

沿用 CPU 113 环境，PyTorch 2.6.0 CPU、MuJoCo 3.6.0、OpenSim 4.6。只加载锁定上游所需 Python 模块，未调用 MS-Human 编译入口、运动库或 GPU。先按 CPU 113 执行反馈拆分，再在 model-training 运行

```bash
set -eu
mkdir -p out118 out119 out120 out121
for ms in 1 0.5 0.25
do
  for mode in fixed inverse reserve shear midpoint
  do
    python scripts/knee_impulse.py "$TSM_DIR" "$DN_PROBE" handbook/cpu-v67 out118 "$ms" "$mode"
  done
  for mode in P G F
  do
    python scripts/feedback_compare.py out119 "$ms" "$mode"
  done
  python scripts/force_swap.py out120 "$ms"
  python scripts/compat_probe.py out121 "$ms"
done
python scripts/feedback_plot.py out118 out119 out121 >out121/transfer.svg
python -m unittest -v test_feedback_interventions test_live_feedback test_command_actor test_impulse_audit test_loaded_start test_checkpoint test_body_session test_bar_surface test_bar_balance test_support_clock
```

本轮 26 项针对性测试通过。历史 300 项未在重建环境全量重跑。
