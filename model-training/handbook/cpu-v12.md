# CPU 12 · 连续站立、路径切换与逐指承重

[路线](../README.md) · [进度](../PROGRESS.md) · [上一轮基线](cpu-v11.md)

**结论**　四项 P0 都有可复现实验，仍有验收缺口。单手使用规定升降台和短杆，全身站立不持杆，整身起拉只算几何。三个实验分开解释。没有改动默认模型、肌力、摩擦、关节范围或预训练权重。无 GPU 训练。

## P0 一　从瞬时投影到连续足地接触

[全身记录](cpu-v12/body.csv)含 42 个短程、8 个两秒目标试验和 1 个半步长复测。沿用源角样条和非线性消元，根节点漂浮。令实体速度为 Pu，曲率加速度为 c。动力学使用 PᵀMP 和 Pᵀ(τ−Mc)。每步用当前位姿计算肌腱长度、力臂 R 与碰撞，主坐标限位单独列不等式。各接触投影相对速度，以间隙除以步长作为法向项，用二阶锥处理摩擦。这个离散近似还需独立核查滑移和摩擦引起的分离。

按 L−hRu 预测末端长度，用 0.1 微米中心差分计算纤维力对长度的导数，和关节阻尼一起隐式线性化。以解出的新速度重算纤维力和冲量残差。power_error_W 核对肌腱与关节瞬时虚功，peak_impulse_defect 为约化方程残差最大分量，包含平移和转动两类单位。二者都不能证明全过程能量正确。min_gap_mm 仅包含已报告地面接触。下一步用独立几何重算漏检、法向互补、切向耗散与累计能量，扩大步长对照至长时跌倒和滑移。

## P0 二　绕行和来源

- [躯干 210 路](cpu-v12/torso.csv)对照 MyoSim 同源 XML。对无绕行且骨段列表恰好反序者先反转路径。缺独立源的 46 路共 134 点，骨段差异为零，局部位置最大差 0.0048 mm。不能据此签收这 46 路或上一轮 26 路手内肌。wrap_diff 只核数量。对屈伸和 T12–L1 各扫 101 点，用相邻长度变化与梯形力臂积分找异常。
- [分支二分](cpu-v12/sw.csv)显示双侧 IL_L2 在 T12–L1 屈伸 0.07746285 rad 进入绕行，缩小差分后趋于连续。0.08545960 rad 时端点跨过圆柱表面，路径点由 4 降至 2。两侧各取 1e−8 rad，长度突减 0.04795 mm，力臂跳约 18.21 mm。腹直肌对照切换未见同量级跳变。四次记录站立均未经历该 IL_L2 分支切换。不能把本次失稳归因于它。
- [右肩独立对照](cpu-v12/arm.csv)用 MoBL OpenSim 的长度导数，三组抬举平面与旋转，每组 63 点。移动点候选令 DELT2 最大误差从 45.194 降至 0.049 mm。INFSP 仍差 3.934 mm，需对齐源环面、椭球与当前圆柱，逐一检查切点。下轮在相同骨段坐标下复现原始绕行，留出组合姿态和反向扫描。禁止通过平滑和缩小绕行半径消除跳变。

## P0 三　独立肩带与胸腰受扰

先求足底非负法向力平衡根部，再以 416 路低高激活的等长力为界求关节残差最小解。逐路二分 14 轮，每次固定长度积分 250 ms。仅用来初始化，步进时重新解接触。联动肩带初始残差范数 325.93 → 0.151，独立肩带 325.87 → 13.37，根部残差近零，余项主要是关节力矩。1 ms 步长、无推力，前 100 ms 骨盆变化分别由 −14.31 改为 −0.21 mm、由 −14.19 改为 +0.27 mm。可见旧静态激活直接迁移到弹性纤维会引入初始失衡。

[时间序列](cpu-v12/track.csv)以骨盆初始高度为零。推力为第 20 至 40 ms 在胸廓质心施加世界 X 向 100 N。固定初始募集与每 10 ms 根据重心、关节状态重新分配激活做配对，沿用站立控制增益。独立肩带比联动多 10 个自由轴，两模型初姿也有差别，因果比较限于各自组内。

| 肩带与控制 | 步长 ms | 结果 | 骨盆变化 mm | T12–L1 屈伸 |
|---|---:|---|---:|---:|
| 独立，固定 | 1 | 1749 ms 高度偏差超过 150 mm 终止 | −147.85（1745 ms） | −22.82° |
| 独立，反馈 | 1 | 2 s | −3.51 | −0.422° |
| 独立，反馈 | 0.5 | 2 s | −3.39 | −0.439° |
| 联动，反馈 | 1 | 2 s | −1.36 | −0.274° |

无推力的独立固定组也在 1741 ms 终止。视频每 20 ms 取样，终止后保留最后画面。[肩带](cpu-v12/shoulders.csv)每 10 ms 记录，右肩锁 r1 到达 0.552 rad 上限，1 ms 反馈末值约 30.16°。控制目标中没有独立肩带轴。[绕行端点](cpu-v12/inside.csv)每步检查，反馈仍有 16 路入体，独立固定组增加双侧腹直肌。下一步记录限位冲量及直接肌肉力矩，做对齐初姿、左右和正反扰动，复测触限是否提供支撑。不得直接把站立时间当人体有效性。

## P0 四　全身纤维与独立变激活参考

新增 DiffNeuSim CPU 逐肌激活入口，保留标量接口和形状检查。全身使用 M416C-SRC 原参数，状态随步传递。另设[下肢 80 路独立试验](cpu-v12/vary.csv)，沿用已对齐的参数副本，规定髋膝踝运动 0.5 s。第 j 路激励为 0.4 + 0.3 sin(4πt + jπ/4)。OpenSim Manager 积分后，把同一时刻实测激活、肌腱单元总长交给另一套纤维积分器。每 2 ms 比较肌腱力。

| 步长 ms | 跨肌束最大绝对误差 N | 各自除以最大等长力后的最大误差 |
|---:|---:|---:|
| 2 | 19.108 | 0.517% |
| 1 | 9.587 | 0.288% |
| 0.5 | 4.802 | 0.153% |
| 0.25 | 2.403 | 0.079% |

误差随步长收敛。本试验隔离了纤维积分，未验证激励到激活、几何转换或其余 336 路。下一步对同一激励独立积分激活，逐路输出相位差、功和储能。

## P1 一　可复用方案与手指独立募集

| 上游 | 可复用内容 | 本轮边界 |
|---|---|---|
| [MyoHand](https://github.com/MyoHub/myo_sim/blob/main/myo_sim/models/arm/README_hand.md) 与 [MyoSuite](https://github.com/MyoHub/myosuite) | 右手 23 自由度、39 个执行器，腕指模型、左右力臂检查和任务框架 | 上游说明接触几何为人工设计，接触特性经过优化。同源模型只用于定位。不能将 39 维策略直接写入本台架 |
| [GraspIt!](https://github.com/graspit-simulator/graspit/blob/master/src/grasp.cpp) | 接触雅可比、抓取矩阵、外力与手指力矩的平衡思路 | 按本项目坐标重建，保留指间自接触，单有力闭合不足以证明肌肉能做到 |
| [OpenSim 静态优化](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim24/pages/54001889/How%2BStatic%2BOptimization%2BWorks) | 用激活代价解决肌肉冗余 | 本轮另加未知接触力及下一控制周期激活可达区间。没有调用 OpenSim 求解手部控制 |
| [Clarabel](https://clarabel.org/stable/python/getting_started_py/) | 直接使用二次目标、等式、非负和二阶锥 | 与 MuJoCo 几何和肌肉动力学接口组合，检查力矩残差、摩擦锥、激活上下界 |

没有找到可直接给当前双排腕骨、左右镜像手和自由重量短杆使用且经独立验证的成套控制器。实现见 [hand_allocation.py](../scripts/hand_allocation.py)。

1. 复用上一轮从地面预握和升降台，250 ms 后每 10 ms 决策。按当前非零力臂选择肌肉，在腕指 22 个约化自由度上构造肌力矩矩阵，记录样例有 36 路。用 MuJoCo 激活动力学将 0 和 1 激励前推 10 ms 确定边界，再二分反解目标激活对应的激励。
2. 原控制右手 10 kg 的 35 个快照中，只取间隙 ≤ 1e−8 m 的接触，独立募集也有 7 帧无接触、27 帧无解、1 帧关节力矩有缺口。允许全部邻近点会得到 12 帧精确解，但可能使用未接触点。500 ms 时 10 个邻近点仅 3 个贴合。
3. 在当前状态副本上用既有刚体求解器前推一个物理步，已知升降台下一步速度，保留预测法向力大于 1e−6 N 的候选。预测与仿真共用模型，使用真实惯量。按接触坐标及摩擦系数缩放相对雅可比，求杆的六维静平衡和腕指力矩平衡，先最小化激活平方和。不可行时保持杆平衡，最小化关节力矩残差。仍无解则退回旧控制。只有激励送入仿真，不注入预测接触力或补偿力矩。
4. [试验汇总](cpu-v12/hand.csv)中 new 的开环行是同一轨迹多种诊断，闭环为仅当前贴合点，pred 为一步预测，stress 为压力测试，dig 为独立和分组对照。空白计数代表未出现。各次取最后 500 ms 的最低片缘高度、手部竖直力均值和最大地面反力。不是随机种子成功率。

| 试验 | 实测结果 |
|---|---|
| 仅当前接触，左右各 0.5、1、2 ms | 5 kg 六次保持，10 kg 六次均落地 |
| 一步预测，相同步长 | 5 kg 和 10 kg 各六次保持。10 kg 离地 95.25–98.26 mm，地面反力为零。2 ms 右手受力前间隙最大 0.951 mm，0.5 ms 为 0.181 mm，仍需连续碰撞验证 |
| 1 ms，10 kg，2 s 主动伸指 | 左右手均卸载，最后 500 ms 手部平均竖直力为零，地面重新承重。杆仍可能滚动 |
| 1 ms，10 kg，平衡目标只给 5 kg | 两侧均掉杆。仅改目标重量，预测器仍有真实模型，尚非盲重 |
| 1 ms，15 kg | 片缘最低 62.65 / 62.78 mm，仍有漂移，仅为压力测试 |
| 1 ms，10 kg，把 FDP2–5 和 FDS2–5 各组目标激活绑定 | 右 44.49、左 43.94 mm。其他肌肉仍可独立。分组也能提起，接触预测是关键改动 |

**暴露的问题**　10 kg 预测组每次 175 次求解均为 joint_deficit，动力学保持不意味着存在精确静态募集。0.5 ms 时最大力矩残差约 2.405 N·m，未随步长单调变小。[目标激活](cpu-v12/targets.csv)只代表计划。[实际承重](cpu-v12/digits.csv)从求解后手对负载的冲量逐步累加，0 为掌部等非指骨接触，1–5 从拇指到小指。竖直分量带符号，包括摩擦，法向力另列。

| 1 ms、10 kg、末 500 ms 平均竖直力 N | 掌等 | 拇 | 食 | 中 | 环 | 小 |
|---|---:|---:|---:|---:|---:|---:|
| 右手独立 | 0 | ≈0 | 6.64 | 26.92 | 11.06 | 53.48 |
| 左手独立 | 0 | ≈0 | 6.68 | 26.72 | 11.25 | 53.45 |
| 右手分组 | −12.61 | ≈0 | 21.04 | 52.10 | 7.50 | 30.05 |

独立时小指承担约 54.5%，拇指直接法向力也接近零。尚不能解释为人体正常分布。下轮从相同初姿做对掌、接触胶囊和指节位置单改，逐节记录压心、滑移、腕矩、限位冲量。以匹配杆径、腕姿和负重的实测指节压力留出验证，区分挤压力与竖直承重。另用上一周期手杆反力、杆加速度与地面反力估计质量，在离地前保留不确定区间。独立预测模型遮蔽真实质量，测试估重误差、偏心、松手和重抓。不得写死各指比例。

## P1 二　直臂双手起拉

[几何明细](cpu-v12/reach.csv)从上轮 11 个姿态插值到 225–325 mm 共 201 个高度。每手去重后 19 个胶囊，算胶囊中心线至实际杆轴的最短距离，扣除半径并检查端部。右手全程仍差 0.253–0.444 mm，左手全程只有一个胶囊穿入 0.088–0.244 mm。代理握点到达不能证明握住。先联合求腕姿、对掌和多指无穿透预接触，再测固定站位、双足支撑、直臂、两端离地与主动卸载。20 kg 整身试验未通过前不进入专项训练。

## 复现

沿用[上轮](cpu-v11.md)的依赖和 donors，C 指向 DiffNeuSim 1.1.1 的 diffneusim/core。必须重编动态库。工作目录为仓库根。影像来自模拟状态，时间放慢。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MECHANICS_DIR=donors
D=model-training/scripts
W=$(mktemp -d)
export DN_PROBE="$W/dn12.so"
g++ -O2 -std=c++17 -shared -fPIC -I"$C" -I"$C/include" "$D/dn_probe.cpp" -o "$DN_PROBE"
python "$D/fiber_motion.py" donors "$DN_PROBE" vary > "$W/vary12"
python "$D/path_donors.py" donors "$MYOSIM_MODELS" > "$W/torso12"
python "$D/path_donors.py" donors arm > "$W/arm12"
python "$D/path_switch.py" donors > "$W/sw12"
python "$D/source_reach.py" donors derived > "$W/ik11"
python "$D/reach_contacts.py" donors "$W/ik11" > "$W/reach12"
for m in linked free; do
  python "$D/body_rollout.py" donors "$DN_PROBE" "$m" > "$W/$m.b12"
  python "$D/body_rollout.py" donors "$DN_PROBE" "$m" recruit > "$W/$m.rec12"
  python "$D/body_rollout.py" donors "$DN_PROBE" "$m" hold > "$W/$m.hold12"
  python "$D/body_rollout.py" donors "$DN_PROBE" "$m" hold feedback > "$W/$m.feedback12"
done
for x in 'free recruited 1' 'free feedback 1' 'linked feedback 1' 'free feedback 0.5'; do
  set -- $x
  n="$1-$2-$3"
  python "$D/hold_capture.py" donors "$DN_PROBE" "$@" "$W/$n.npz" > "$W/$n.cap"
done
for s in r l; do
  python "$D/hand_allocation.py" donors "$s" > "$W/$s.new12"
  python "$D/hand_allocation.py" donors "$s" predict > "$W/$s.pred12"
  python "$D/hand_allocation.py" donors "$s" stress > "$W/$s.stress12"
  python "$D/digit_load.py" donors "$s" > "$W/$s.dig12"
done
python "$D/rollout_report.py" "$W" "$W/evidence"
python -m unittest discover -s model-training/tests -v
MUJOCO_GL=egl python "$D/render_balance.py" donors "$W" "$W/balance.mp4"
MUJOCO_GL=egl python "$D/render_allocation.py" donors "$W/allocation.mp4"
```
