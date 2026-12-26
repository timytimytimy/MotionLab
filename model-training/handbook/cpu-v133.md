# CPU 133 · 从双手首触到自由杆动力学

本轮区分三种证据。手指能到杆面、上背能改变自由杆动量、身体能在可行域内同时用手和上背支撑，三项分别核验。正式 RL 仍未放行。

![自由杆的垂直支撑与高度](cpu-v133/load.svg)

图中为五个初态的均值和范围。左侧每点统计过去 10 ms 的垂直冲量除以同窗重力冲量，右侧为相对放置高度。手在身前，不能据此推断握力。

## 数据和模型边界

沿用 [CPU 130](cpu-v130.md) 和 [CPU 132](cpu-v132.md) 的单人五个徒手底部，帧号 240、654、1080、1496、1911。原始光学数据来自 [Capital University of Physical Education and Sports 的归档](https://zenodo.org/records/18399031)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本文为重定向、重新求解和加杆后的派生诊断。没有该受试者持杆的实测压力或握力。原始动作、供体、私有状态和检查点不入库。

### 先修复双手互穿

原姿态把未观测腕角置零。手的接触掩码没有拦截双手互穿，独立测距发现重叠 13.03–18.30 mm。另一个错误是把保存的物理腕分量直接当源角再映射一次。[重载](../scripts/trc_rig.py)先逆解同名耦合曲线，检查往返一致。

[分离求解](../scripts/trc_separate.py)在源域交集内改左右共四个腕坐标，按所有手部胶囊和椭球含边距的支撑函数寻找分隔面。四个法向初值，取可行解里腕角改动最小者。保留手指和近端局部角，重算根部平衡。[五个解](cpu-v133/clearance.csv)最大腕角 32.0–42.0°，重复求解 qpos 一致，不能当实测腕姿。[428 路静力非线性回算](cpu-v133/static.csv)最大关节残差 2.12×10⁻⁹ N·m，峰值激活 0.995，余量很小。

### 独立检查碰撞和受力

[自由圆柱](../scripts/trc_equipment.py)长 2.2 m、直径 29 mm，质量均匀，无杠铃片。杆有六个自由度。沿重力方向从胸廓代理上方二分搜索首次接触，留 1 µm 初始间隙。仅靠重力和原生接触，未给杆施加外力、焊接或稳定器。

只让杆碰胸廓时，[独立 FCL 三角面检查](cpu-v133/thorax_invalid.csv)在五次都发现杆同时穿过左右肩胛，原受力结果作废。给原有左右肩胛网格启用杆碰撞位后，[五帧各 18 个命名骨网格](cpu-v133/bones.csv)初始相交 0/90。原生求解使用碰撞凸包，实际软组织厚度、压力中心和动态穿透仍须独立标定。

固定初始激活，5 帧 × 2 种质量 × 2 种初速度，共 20 次、4000 步。步长 0.5 ms，每 10 ms 复核双足冲量汇总，逐步检查杆三轴动量。初速为零时的[全窗统计](cpu-v133/loads.csv)如下。

| 杆 | 100 ms 总支撑冲量 / 重力冲量 | 杆下降 | 骨盆下降 | 最大原生重叠 |
| --- | --- | --- | --- | --- |
| [5 kg](cpu-v133/load_5.csv) | 81.5–85.3% | 8.63–10.31 mm | 2.24–2.38 mm | 0.89 mm |
| [20 kg](cpu-v133/load_20.csv) | 63.2–64.7% | 19.67–20.14 mm | 6.29–6.66 mm | 1.46 mm |

双手在重力组各窗口末最小间距 2.09 mm，未逐子步测双手距离。后足最小法向力 179 N 以上。杆的单步动量残差最大 3.69×10⁻¹³ N·s。向上初速 0.5 m/s 的对照全程无接触，轨迹吻合离散抛体解。它检验离开支撑后的自由飞行，未验证主动撤杠。承重组所有窗口都出现肩胛支撑，但合冲量小于重力冲量，不能签收稳定承重。

### 手指与上背共同接触

把 [CPU 106](cpu-v106.md) 的 780 mm 双手台架解应用到同一人体，替换双臂及肩带姿态。[40 组中 35 组](cpu-v133/grasp.csv)端点误差小于 0.001 mm，90° 图的 T2 五次未达。胸廓代理仍离杆 26.2–38.1 mm。[另查 35 × 18 个上背骨网格](cpu-v133/grip_mesh.csv)，无相交，最近的是肩胛，间隙约 0.000063–0.142 mm。这里的图角和 T2/T4 不能直接标成高低杠。

用有限圆柱轴截面投影胶囊和椭球并排除端帽，规避原生最近距离偶发返回零。[逐指首触](../scripts/trc_touch.py)从四指屈曲路径的 32 段里找首次过零并求根。拇指同向屈曲未命中，改查每个独立轴两端，按角行程最小选取。70 个拇指均走腕掌屈曲轴下端方向。最终在同一手型上[复算 350 次首触](cpu-v133/touch.csv)，残余间隙绝对值小于 10⁻⁹ mm。拇指与指骨最小间隔仍达 38.67 mm，未证明对握、力闭合或持杆。

### 同时带载的反例和复验

[合并台架](../scripts/trc_combined.py)使用上述双手与上背同时定位，杆不再沿竖直方向搜索。沿用该帧原徒手激活，在新姿态重算肌力并核对状态，接触由原生求解。每次最多 10 ms，越出源域立即停止。不能把徒手激活当作稳杠控制器。

原始求根在多指同时接触时停滞。[降维积分器](../scripts/trc_reduced.py)在原方程未闭合时，以质量矩阵 Cholesky 分解变换变量，用 MuJoCo 原生约束代价和力做 BFGS 初值，再对原方程求根。保留原单位 10⁻⁶ 残差、原生逆动力学、反力功率和冲量复核。追加 25 项针对性回归通过。

- [5 kg](cpu-v133/combined_5.csv) 和 [20 kg](cpu-v133/combined_20.csv) 各 35 次，全部在第一步 0.5 ms 越界。双手都有力，但存在最大 0.575 mm 正间距传力，上背还没有力。每个失败姿态至少一个越界轴的初始余量不超过 7×10⁻⁸ rad。
- 单独对照手部几何表面，去掉原来 1 mm 的提前接触边距，其他条件不变。[5 kg](cpu-v133/surface_5.csv) 与 [20 kg](cpu-v133/surface_20.csv) 的正间距传力降到零，仍全部首步失败。原模型和对照分开记录，未据此修改正式接触参数。

[内部姿态重求](../scripts/trc_interior.py)固定杆位、握距与肩带图输入，每臂 7 个角，约束握点与杆轴方向的 5 个独立分量，最大化源域内最小角余量。仅优化初态，动力学无新增关节锁。端点误差均小于 0.001 mm。[手臂最小余量](cpu-v133/inside_interior_20.csv)为 0.198–5.447°，部分姿态改动达 45°。上臂抬高角还影响虚拟反旋轴，须重新检查。[FCL](cpu-v133/inside_grip_mesh.csv) 和[原生初态](cpu-v133/inside_combined_start_20.csv)均检出 T2 的 15 组与肩胛相交，全部剔除。

剩下 20 个 T4 初态各做原边距和表面对照，每组均试 5 和 20 kg。0° 组肩锁关节首步越界，90° 组腕很快越界。30° 和 60° 两组各五帧都完成 10 ms。[5 kg 原边距](cpu-v133/inside_combined_5.csv)和[20 kg 原边距](cpu-v133/inside_combined_20.csv)仍有正距离受力。[5 kg 表面](cpu-v133/inside_surface_5.csv)及[20 kg 表面](cpu-v133/inside_surface_20.csv)不依赖该效应。

![三处共同接触累计时间](cpu-v133/joint.svg)

两组的表面对照延长到 100 ms 上限。[20 次汇总](cpu-v133/joint.csv)复核前 10 ms 杆高和接触计数，均与短窗相符。每次左右手和上背同时接触累计 11–16.5 ms。**20 次均在 19–24.5 ms 因腕屈伸轴越界终止**，均含左腕。左右手各给杆净向下冲量，上背给杆净向上冲量。这是夹压，不能解释为双手向上举杆。逐步力和重叠见 [5 kg](cpu-v133/traces_5.csv) 和 [20 kg](cpu-v133/traces_20.csv)。接触判据是正法向力，累计时间不保证连续。徒手激活移到持杆姿态没有重新募集，不能从失败断定人体无法持杆。下一项应在该姿态重新解初始肌力，再对照腕耦合和外力矩，不提高关节上限。

## 训练接口与恢复

[带杆接口](../scripts/trc_resume.py)每 10 ms 接收 428 路指令，返回 712 维运动及激活向量（无杆 699，加杆 7 个位置量和 6 个速度量）。肌纤维等隐藏状态由重放恢复。归档记录初态、动作、目标状态、供体、通道、物理参数指纹与引擎版本。它需要从开头重新计算，耗时随历史长度增加。

- [实杆仿真断点](cpu-v133/replay.csv)在 10 ms 保存，经 JSON 往返后逐项比较后三窗的观测、足底、接触、时钟和边界信息。5/5 一致。反向大幅指令使食指掌指外展触界，五次都正确终止。另有 20 个自由杆短窗试验按时截断。
- [真实动力学反例](cpu-v133/negative.csv)给深蹲底部伪造完美站立标签，五次都因实际状态拒绝，无奖励，不进训练集。
- Task 另存启动指令、裁判配置、评审摘要、事件、阶段及奖励势，并重放复核。评审必须是可复算的纯函数。[合成测试](../tests/test_trc_equipment.py)覆盖丢杆 −5、从底部恢复后连续 50 窗锁定成功，拒绝被修改的评审或状态。仍缺真人标定的双侧深度、锁定和留杆正例。不得拿合成通过代替带杆成功或优化器重载。

## 数据与旧权重

[W0 清单](cpu-v133/intake.json)对照上游原始拆分，本机仅有 5/1080 条、2746 帧。缺训练 967 条及测试 108 条。两边受试者目录有 21 个重合，原版留出成绩不能解释为跨人泛化。按原协议复现，专项评估另做隔离。

[冻结权重](cpu-v133/weights.json)哈希、CPU 精确重载、非零梯度通过。[输出层迁移](cpu-v133/transfer.json)在五条开发动作上各运行 100 步，按名字复制 354 路中的 296 路到 428 路输出，最大误差 5.96×10⁻⁸，错误顺序对照为 1.0。原有 58 路不沿用，新增 132 路（手 62、脊柱 40、肩带 22、拇指 8）未训练。零 logit 经 sigmoid 后的 0.5 只是检验哨兵，严禁直接给人体。观察和目标仍来自原教师，未证明自主控制。

[101 个模块 342 项回归](cpu-v133/regression.csv)通过。[正式检查](cpu-v133/review.json)返回 1，缺同版人体证据包。D0 两个归档摘要和结构正确，99 条 TRC 中 19 条深蹲，仍隔离。回归后追加的多指求解复核另计。未启动正式训练。

## 复验路线

从 model-training 运行。按 [CPU 130](cpu-v130.md) 和 [CPU 132](cpu-v132.md) 准备 U（上肢底部）和 S（原 428 静力结果）。H、X、O 为新的私有工作目录。按 [CPU 20](cpu-v20.md) 设置 W0_WEIGHTS、KIT_DEV_FILES 以及供体路径，准备 python-fcl。原始动作和姿态不得复制进公开目录。

```bash
set -eu
mkdir -p "$H" "$X" "$O" "$O/control"
python scripts/trc_separate.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" "$H"
cp "$H/clearance.csv" "$O/"
python scripts/trc_static.py "$TSM_DIR" "$DN_PROBE" "$U" "$H" "$X" "$O"
for k in touch grip_mesh; do
  python "scripts/trc_$k.py" "$TSM_DIR" "$DN_PROBE" "$U" "$S" handbook/cpu-v106/poses.csv "$O"
done
python scripts/trc_bones.py "$TSM_DIR" "$DN_PROBE" "$U" "$X" "$O/control" --thorax-only
cp "$O/control/bones.csv" "$O/thorax_invalid.csv"
for k in bones resume events transfer; do
  python "scripts/trc_$k.py" "$TSM_DIR" "$DN_PROBE" "$U" "$X" "$O"
done
for kg in 5 20; do
  python scripts/trc_load.py "$TSM_DIR" "$DN_PROBE" "$U" "$X" "$O" "$kg" 10
  python scripts/trc_combined.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" handbook/cpu-v106/poses.csv "$O" "$kg" 1
done
python scripts/trc_load_report.py "$O"
mkdir "$O/inside" "$O/extended"
python scripts/trc_grip_mesh.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" handbook/cpu-v106/poses.csv "$O/inside" --interior
for kg in 5 20; do
  python scripts/trc_combined.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" handbook/cpu-v106/poses.csv "$O/inside" "$kg" 1 --interior
  python scripts/trc_combined.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" handbook/cpu-v106/poses.csv "$O/extended" "$kg" 10 --interior --extend
  cp "$O/extended/surface_$kg.csv" "$O/extended_surface_$kg.csv"
  cp "$O/extended/traces_$kg.csv" "$O/"
done
for f in "$O"/inside/*.csv; do cp "$f" "$O/inside_${f##*/}"; done
python scripts/trc_combined_report.py "$O"
python scripts/w0_weights.py "$W0_WEIGHTS" > "$O/weights.json"
```

在配置好 [W0](01-reproduce.md) 的原版工作树中运行 w0_intake.py --weights "$W0_WEIGHTS"，清单不全时返回 1。按[总验收入口](pre-rl-review.md)在新目录重跑回归与原始归档检查。GPU 仅在持久盘装齐授权数据后用于锁定环境的 108 条评估、600 轮短跑及恢复。

下一步用独立标志和接触压力标定上背及手部，按同版关节域重新找可受力的内部姿态，逐项核验高低杠、卧推和传统、相扑硬拉。只需证明存在可行的短程承重和释放，不要求先手写完整控制策略。六模块、五变体的独立审查仍不可省略。
