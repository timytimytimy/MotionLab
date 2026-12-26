# CPU 132 · 连续膝动力学、动作输入与回合终止

[总表](pre-rl-review.md) · [本轮收据](cpu-v132/receipt.json) · [回归清单](cpu-v132/regression.csv) · [训练前复验](cpu-v132/review.json)

**消除了当前五次无杠底部在 100 ms 内的膝平移越界。** 这是独立坐标 CPU 对照实现，未替换生产后端。模型、数据和签收仍不足以开正式训练。沿用 [CPU 130](cpu-v130.md) 的同一开发样本组与供体配置。数据来源为 [Capital University of Physical Education and Sports](https://zenodo.org/records/18399031) 的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 光学记录。以下为同一参与者五次姿态重建后的仿真派生统计。

![骨盆高度变化，右图采用放大纵轴](cpu-v132/knees.svg)

## 处理原因

上一轮发现膝平移等式需要传递显著反力。仅修正该方向仍会让其余从属坐标偏离源曲线。按 OpenSim 的双侧胫骨及髌骨运动关系，从状态中消去 14 个从属坐标，主膝屈伸保持自由。每步从独立状态计算从属位置、速度基 P 和曲率项 c，求解

\[
\dot q=P u,\qquad a=P\dot u+c,\qquad
P^\top(Ma+b-\tau_{passive}-\tau_{muscle}-J^\top f)=0.
\]

此处位置导数按 MuJoCo 广义速度约定理解，浮动基四元数使用 mj_integratePos。各膝从属项为样条二阶导数乘主轴速度平方。只积分独立速度与位置，未向已完成的原生步写入纠偏量。试探加速度的约束力交给 mj_constraintUpdate，每步通过 mj_inverse 复核投影残差和反力功率。没有新增关节锁、外力、摩擦或激活增益。此法保留 MuJoCo 的接触力计算，外层用 SciPy 求独立加速度，计算成本尚不适合大规模并行。

[25 次对照](cpu-v132/comparison.csv)共 5500 步。[抽样轨迹](cpu-v132/paths.csv)每 10 ms 记录一次步末位移及最后一步的支撑力。0.5 ms 下的均值如下。

| 表达 | 100 ms 骨盆平均下沉 | 全部五次累计越界步数 |
| --- | ---: | ---: |
| 不消去任何轴 | 10.650 mm | 891 |
| 仅消去两侧第二平移轴 | 9.828 mm | 144 |
| 消去双膝全部 14 个从属坐标 | 0.083 mm | 0 |

无消元组逐步核对 [CPU 130](cpu-v130.md) 的原生正向积分。全膝组在 1、0.5、0.25 ms 的 15 次中均无范围越界。按质心雅可比与子树速度交叉计算动量，减去重力和全部地面冲量，三档最大净误差分别为 9.59e-5、4.74e-5、2.37e-5 N·s 以内。其他关节的角度耦合偏差仍可达约 0.83°。不能从膝部通过推断全身通过。

## 长窗口和动作接口

- 固定激活延长到 500 ms，[全膝](cpu-v132/boundary_knees.csv)与[再消去 12 个腰椎从属坐标](cpu-v132/boundary_trunk.csv)均在 394、401、433、474 ms 发生四次提前终止。两次中指关节越界，两次 L5/S1 侧屈超过供体范围，另一条达到时限。两组首个失效轴与时间一致。未在供体域外计算肌力。不能把固定激活持续站稳作为 RL 的前提，也不能将域外轨迹作为合法样本。仍需独立验证越界前的肌力、边界及可控性。
- [指令脉冲](cpu-v132/pulse.csv)在 10–20 ms 施加逐路与初始激活相反方向的极端指令。358 路宿主和 8 路拇指使用 MuJoCo 原生激活动力学。肩带和脊柱按原 OpenSim 模型先读取整组导数，再同步更新。五次均有 428 路激活变化，10 ms 后再恢复初始指令。本试验不证明每路输出力都有效或可独立辨识。
- [交互接口](../scripts/trc_session.py)每 10 ms 接收一次有界指令，内部 20 步，返回当前位姿、速度及激活共 699 维，未输入未来参考。观测不含全部纤维状态，不能视为完整存档。[双次回放](cpu-v132/session.csv)逐项核对状态和冲量，两次右食指外展越界触发终止，三次到达时限。禁止在结束后继续 step。未接正式奖励或器械。
- 下一步统一实物接触台架和动作接口，在相同版本验证手指释放、上背支撑、足底与卸载，并复核脊柱来源域和中指边界。对控制失败保留终止信号，禁止为达整次技能反向修改人体。W0 原有 354 路、旧环境 438 路均不能按索引直连此候选。

## 复验

在 model-training 下使用 CPU 130 的 U、S 和默认原生完整轨迹 D，B 与 O 取新的私有轨迹和统计目录。

```bash
set -eu
mkdir -p "$B" "$O"
python scripts/trc_reduced.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" "$B" 100 5 none_0.5 pair_0.5 knees_0.5 knees_1 knees_0.25
python scripts/trc_compare.py "$B" "$D" "$O"
for mode in knees trunk; do
  python scripts/trc_boundary.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" "$O" "$mode"
done
for test in control session; do
  python "scripts/trc_$test.py" "$TSM_DIR" "$DN_PROBE" "$U" "$S" "$O"
done
python scripts/trc_receipt.py "$O"
```

收据校验覆盖、数值、动作响应、终止和重放一致性，始终保留 training_authorized=false。
