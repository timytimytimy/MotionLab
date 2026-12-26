# CPU 128 · 深蹲胸腰力矩的三个来源

[训练前总验收](pre-rl-review.md) · [逐模块回归](cpu-v128/regression.csv) · [总检查](cpu-v128/review.json)

![路径和独立伸肌核算](cpu-v128/diagnostic.svg)

沿用 [CPU 127](cpu-v127.md) 的同一人五次底部、零速度、无杠、438 路静态台架。光学数据来自 [Capital University of Physical Education and Sports](https://zenodo.org/records/18399031)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图左使用已拒绝的胸廓极端拟合，图右使用原始手臂方向重建。两者不混合。全部新方案只做离线对照。

## 1　圆柱绕行走了长弧

[逐路拆解](cpu-v128/split_arms.csv)按每个投影轴最小控制下绝对贡献列前八。通过两种差分步长检查全部 438 路，三个轴最大力臂误差小于 3e-9 m。第 240 帧 IL_L2_r 的端点距离 145.90 mm，路径长 924.77 mm，两个控制端点力均达 8234 N，投影到局部 L5 广义坐标约 5486 N·m。导数在错误路径分支上仍可局部正确。

已核验源模型 Cylinder 的 quadrant 为 all，宿主给六条 IL 路径指定了侧点。复用 [已有双向探针](../scripts/il_boundary.py)，仅在副本解除强制选侧。保留圆柱、端点、半径、力律与接触。第 240 帧恢复为 146.04 mm。[反事实静力](cpu-v128/auto_proof.csv)显示仍有巨大残差，[分项](cpu-v128/auto_split.csv)指向左侧腹外斜肌 EO1–4。此时腹部已经顶限，不能按该姿态调整肌力。

[插值检验](cpu-v128/branches.csv)在两组姿态之间只改变脊柱与从属腹部，5 条直线 × 129 位置 × 6 肌路。每条路径各自对最大跳变再二分 23 次。3862 个端点合法的组合与切线加圆柱展开面解析长度相符。其余 8 个发生在第 5 条插值，端点落在圆柱内部，不能用直线回退冒充修复。第 5 个极端底部本身也有两路无效，保留其数据仅供诊断。[原始 982 帧 × 6 路及五个手臂重建底部](cpu-v128/clearance.csv)切换前后长度完全相同。错误分支只解释极端拟合中的一部分异常。

## 2　同一个胸廓朝向可以对应多套脊柱姿态

固定骨盆与腿，用源主从映射和腹部逆像约束，在满足胸廓旋转的解中最小化 18 个物理铰链角平方和。仅解离线逆运动学，不给仿真加约束。重新估计两臂后做同一套静力审查。

| 目标 | 结果 | 不能据此签收的原因 |
| --- | --- | --- |
| [保持原极端拟合朝向](cpu-v128/share_same.csv) | [残差 16.44–24.99 N·m](cpu-v128/same_capacity.csv) | 朝向相同但胸廓位置移动超过 5 cm |
| [前胸标记独立定向](cpu-v128/share_front.csv) | [残差 17.01–33.14 N·m](cpu-v128/front_capacity.csv) | 留出背部方向误差约 0.54–3.05°，仍有位置漂移 |

两组均无前述圆柱端点侵入。全身力矩仍未平衡。最小转角是一种重建假设，不能当作实测节段运动。不得凭减小某项残差自动选择新教师。

## 3　原始手臂重建的伸肌力矩预算

[原数据](cpu-v128/strength.csv)按 T12_L1_FE 正力臂求和，端点合计 52.28–52.30 N·m，重力需求 61.99–63.36 N·m。若按每路名义最大等长力直接乘当前力臂，得到约 56.6 N·m。后者只是尺度对照，含被动力的实际总张力不受名义最大等长力硬性限制。[CPU 127 对偶证据](cpu-v127/arm_witness.csv)另计拮抗与被动贡献，净缺口 10.13–11.43 N·m。

选取 [40 条同时存在的 IL_R 与 LTpT 同名伸肌](cpu-v128/matched.csv)，M416 表名义力合计 1258 N，[举物研究相关的 OpenSim 模型](https://doi.org/10.1080/10255842.2018.1564819)本地供体表合计 4648.68 N。以宿主力臂作离线点积，名义贡献约 43 与 161 N·m。两个模型的分束数、体型和坐标结构不同，同名不保证等价。**未向运行时移植这些力值**。下一项先按节段、肌群总量、附着与生理横截面积归并，独立检验躯干质量、质心与多姿态最大伸展力矩。缺口不直接决定倍率。

## 复验

沿用 CPU 127 的 P、A 和私有供体。O 为新的统计目录，PREV 为上次统计目录，内含 torque.csv。以下从 model-training 执行。诊断目录不得移入训练数据。

```bash
set -eu
mkdir -p "$O"
Q="$P/constrained/arms"
python scripts/trc_split.py "$TSM_DIR" "$DN_PROBE" "$Q" "$O" arms
python scripts/trc_split.py "$TSM_DIR" "$DN_PROBE" "$P/upper" "$O" upper128
python scripts/trc_branch.py "$TSM_DIR" "$P/upper" "$Q" "$O"
python scripts/trc_cylinder.py "$TSM_DIR" "$DN_PROBE" "$Q" "$O"
python scripts/trc_strength.py "$TSM_DIR" "$DN_PROBE" "$P/upper" "$O"
for s in same front; do
  D="$P/share/$s"
  mkdir -p "$D/results"
  python scripts/trc_share.py "$TSM_DIR" "$A" "$Q" "$D/centers" "$O" "$s"
  python scripts/trc_arm_start.py "$TSM_DIR" "$A" "$D/centers" "$D/arms" "$D/results"
  python scripts/trc_capacity.py "$TSM_DIR" "$DN_PROBE" "$D/arms" "$D/results"
  for f in "$D/results"/*.csv; do cp "$f" "$O/${s}_$(basename "$f")"; done
done
python scripts/trc_clearance.py "$TSM_DIR" "$O" "$P/feet" "$P/upper" "$Q" "$P/share/same/arms" "$P/share/front/arms"
python scripts/trc_branch_plot.py "$O" "$PREV" > "$O/diagnostic.svg"
```
