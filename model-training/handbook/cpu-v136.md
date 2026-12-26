# CPU 136 · 指位、握力分配和可控性

[本机接手](../LOCAL_CODEX.md) · [总验收](pre-rl-review.md) · [逐模块回归](cpu-v136/regression.csv) · [验收输出](cpu-v136/review.json)

**20 kg、250 ms、五个开发起点。** 原始指位固定兴奋跑满 1 次，联合定位后跑满 4 次。只在第一个 10 ms 窗口把左右 RI5 兴奋指令设为 1，随后回到各自初态的固定指令，五次均跑满。在 0.5 和 0.25 ms 两种物理步长下结论一致。首个脉冲是诊断动作，不写入环境、策略或奖励。未训练或测量一次完整深蹲。

![五个姿势的启动对照](cpu-v136/episodes.svg)

## 起始几何为什么失真

沿用 [CPU 135](cpu-v135.md) 的 428 路候选和同一开发对象，原始动作来自 [Capital University of Physical Education and Sports](https://zenodo.org/records/18399031)，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。这里的握法、杠铃、肌力和运动是重定向后的仿真，不是实测的负重动作。正式 438 路基线不变。

- 旧的[分指搜索](../scripts/trc_digits.py)按无杠单指静态可行性分别选种子，[闭合](../scripts/trc_touch.py)只增加长指屈曲。双手小指外展都从约 +12.89° 开始，距编译域上限仅 2.11°。食指至小指的远节骨段坐标沿杆轴发生倒序，最小相邻间距约 −10.84 mm。无名指和小指的外层胶囊重叠约 10.97 mm。单独把小指放回角度中点并重新求杆相切，[重叠反而增加到约 12.82 mm](cpu-v136/center.csv)。
- 已有掌部代理在默认姿势就有重叠。单指中点实验用小指和其他指的外层几何对照。正式的这组[相对间隙筛查](../scripts/trc_spacing.py)在每只手内取不同手指的指节代理，按每一对的 `min(默认有符号间距, 0)` 检查有无新增重叠。该筛查仅用于比较初态，动态压入仍照实报告。没有开放或关闭碰撞对、缩小指垫、改变摩擦和关节限位。
- 在[双侧骨网格复查](cpu-v136/interior_mesh_20.csv)中，每手 15 个骨网格，跨指 90 对。旧起点没发现三角面相交，最小间距约 0.32 mm。外层重叠和轴向倒序都不能直接解释成骨头相交。新版起点最小骨间距超过 3.58 mm。指尖顺序按远节骨段原点投影度量，不等于软组织触点位置。

## 哪些力推动了小指

在 MuJoCo 逆向接触复算完成后、关节积分前读取同一时刻的力和雅可比。用接触点相对关节轴的力臂独立计算法向和切向力矩，核对方向及约束总矩。对每侧七路过轴肌肉逐路复算，核对惯性项、偏置、被动和肌肉合矩。两侧共 9,212 个轴时刻，方程最大差小于 3.86×10⁻¹⁰ Nm。见[逐侧分解](cpu-v136/torque.csv)和[每 10 ms 汇总](cpu-v136/windows.csv)。

旧起点 20 kg 组的平均肌力矩为 +15.0 至 +21.4 mNm，法向贡献 +2.8 至 +10.9 mNm，切向贡献 −22.3 至 −12.1 mNm。5 kg 组的法向贡献为负。外展方向由关节坐标定义。只看法向力会遗漏反向的摩擦矩。这次验证了编译模型内的力矩闭合，未把合矩闭合当作独立解剖验证。

## 初态对照和反例

[全部 40 次固定兴奋记录](cpu-v136/comparison.csv)使用同一组五帧，固定足部、上肢近端、拇指、背部、杆位和质量。改变几何后重新求全身静态募集，故测得几何与初始募集的联合效应。每侧在第 240 帧求解一次，复用于另四帧，不按结果挑选姿势。

| 初态 | 5 kg 达到 250 ms | 20 kg 达到 250 ms | 关键观察 |
| --- | ---: | ---: | --- |
| CPU 135 原始指位 | 5/5 | 1/5 | 四个重杆起点触及小指外展上限 |
| 四指同时排序、靠近角度中点 | 0/5 | 0/5 | 小指近节多出切点，全身静力解成立，重杆约 34 ms 就触及下限 |
| 上行相同几何，先最小化双手法向力之和 | 4/5 | 0/5 | 重杆首个越界转到腕或拇指 |
| 同时给关节和非目标接触面留余量 | 5/5 | 4/5 | 只有重杆第 240 帧在 241 ms 触及下限 |

1. 新建每手 16 个变量，固定每根长指原目标指垫的杆面相切等式，检查其他指垫、跨指间距和远节顺序。[只追求接近角度中点](cpu-v136/balance_20.csv)时，每手小指近节也触杆，共 14 个支撑点。第 240 帧左小指深屈肌 FDP5 初始力约 139 N，初始合肌矩 −0.327 Nm。静力平衡没有保证实际接触能立即给出规划反力。
2. [最小握力对照](cpu-v136/minimum_20.csv)先用线性规划最小化双手所有内锥系数之和，用对偶解复算下界，固定最优值后再最小化肌力增量平方和。法向力之和没有包含肩胛和足部。这个对照排除了单纯减少握力足以修复问题的假设。
3. 最后使用同一个无量纲余量，最大化各坐标至两端的归一化距离和各非目标指垫相对原始正间隙的保留比例的最小值。使用局部 SLSQP 解，不宣称全局最优。[5 kg](cpu-v136/interior_balance_5.csv) 和 [20 kg](cpu-v136/interior_balance_20.csv) 均恢复为 10 个指垫与双肩胛相切。第 240 帧左 FDP5 约 13.93 N。这里的 `admit` 仅允许写入带 `allow_training=False` 的私有诊断起点。

## 动力学复核及交付边界

- 固定兴奋的两档步长见[5 kg 原步长](cpu-v136/trial_5_500.csv)、[半步长](cpu-v136/trial_5_250.csv)、[20 kg 原步长](cpu-v136/trial_20_500.csv)、[半步长](cpu-v136/trial_20_250.csv)。唯一重杆失败从 241 变为 239 ms。记录每个子步的远节顺序和相对重叠，每 10 ms 和终点另查骨网格。十个起点都保持了指序。动态代理仍有最多约 5.88 mm 的额外指间重叠，杆与接触代理最大重叠约 6.76 mm。保留问题，不能签收手部接触标定。
- [双侧 RI5 干预](cpu-v136/pulse_20.csv)只改变 428 路中的两路，做等时 0 与 1 两个端点对照。第 240 帧分别在 238 ms 终止和到达 250 ms。两手五帧的 20 ms 角度变化方向全部一致。[高端指令半步长复验](cpu-v136/burst_20_250.csv)五次均到 250 ms。最初一步没有共同承重，之后三处共同接触 249.75 ms。杆末端仍下移约 9–10 mm。此结果支持把逐指纠偏交给策略，不证明长期稳定或最大握力。
- 视频使用第 654 帧 20 kg，左右分别是旧指位和新指位，均为固定兴奋，旧版 208 ms 终止后冻结。按每 2 ms 取一帧渲染。额外对该案例[每个物理边界的 30 个手部网格](cpu-v136/rod_bound.csv)计算三维凸包投影到杆法平面的分离下界。新指位 501 个边界，最小下界 1.96 mm。这个逐步结论只覆盖视频案例，不外推到其他姿势或连续时间。
- 下一步独立校准压力、接触面积和压入，检查默认代理重叠、手部惯量与释放。优先把同版胸腰、上背、髋膝足和器械验收串起来。不得把测试脉冲固化成环境补偿。五变体、D0、W0 和独立签收条件不变。

## 复现

从仓库根目录执行 `python3 model-training/scripts/trc_hand_review.py`。真实重算按[本机说明](../LOCAL_CODEX.md)设置环境后执行 `bash model-training/scripts/local_hands.sh`，输出在私有目录。该脚本重建新版起点，执行两档固定兴奋、指令端点和半步长正向探针。输出目录里的 NPZ 不得提交。

以下为补充对照命令。激活同一环境，进入 model-training，`O` 指向上述脚本打印的绝对目录，`D` 指向解压的私有包。视频另需 EGL、FFmpeg、Pillow 与 Noto Sans CJK 字体。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/scripts:$PWD/tests"
args=("$D/donors" "$O/probe.so" "$D/upper")
python scripts/trc_finger_start.py "${args[@]}" "$D" "$O"
for mode in original ordered minimum interior; do
  dest="$O/$mode"
  mkdir "$dest"
  source_dir="$dest"
  if [[ "$mode" == original ]]; then source_dir="$D"; fi
  if [[ "$mode" == interior ]]; then source_dir="$O"; fi
  for kg in 5 20; do
    if [[ "$mode" == ordered || "$mode" == minimum ]]; then
      options=()
      if [[ "$mode" == minimum ]]; then options+=(--minimal); fi
      python scripts/trc_hand_fit.py "${args[@]}" "$D" "$dest" "$dest/private_$kg" "$kg" "${options[@]}"
    fi
    python scripts/trc_pinky.py "${args[@]}" "$source_dir" "$dest" "$kg"
  done
done
python scripts/trc_mcp_report.py "$O/original" handbook/cpu-v135 "$O"
python scripts/trc_hand_compare.py "$O" "$O/original" "$O/ordered" "$O/minimum" "$O/interior"
python scripts/trc_hand_plot.py "$O"
python scripts/trc_hand_capture.py "${args[@]}" "$D" "$O" "$O/capture"
python scripts/trc_rod_bound.py "$O/capture" "$O"
MUJOCO_GL=egl python scripts/trc_hand_movie.py "$O/capture" "$O/CPU136.mp4"
```
