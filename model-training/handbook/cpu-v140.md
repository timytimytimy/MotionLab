# CPU 140 · 自由杆、支架与双手分力

[先做徒手深蹲](squat-first.md) · [复算脚本](../scripts/transfer_audit.cjs) · [结果](cpu-v140/audit.json) · [测试](../tests/test_transfer_audit.cjs)

这是对 CPU 138、139 的归档复算。未新增人体仿真。结果归入专项，不能代替徒手环境、肌肉激活或正式人体的验收。

![双手竖直力、支撑和杆高](cpu-v140/transfer.svg)

## 先看支撑历史，再判离架

[Station.place](../scripts/lift_station.py) 在卧推时只移动卧推凳，两个支撑块留在远处。此前测的是自由杆与双手的接触。卧推凳支撑人体，不代表支架曾经托住杆。不能从双手峰值或支架力为零推断完成了离架。

对 [CPU 138 逐步记录](cpu-v138/refine_steps.csv) 的 678 行，剔除六个越界终步。从零初速开始，每步累加双手、背部、左右支撑和重力的有符号冲量，以更新后的速度积分杆高。六次末高与归档最大相差不到 5×10⁻⁹ mm。两个卧推组支撑冲量为零，末高变化 −0.334 和 −1.896 mm。

两种硬拉均为 20 kg 杆。按 20 kg 逆解未看到双侧间隙。将逆解需求加倍后，传统和相扑分别有 2.75 和 2.25 ms 人体向上力超过杆重而支撑仍有力。按双侧先承重、随后步首尾间隙均为正、双支撑竖直力为零、双手均向上、无背部竖直力及远距受力的条件，首段从 2.875 和 5.5 ms 开始，最长持续 4.5 和 9.125 ms。老表缺单侧法向力，不能据此签收三维接触或完整提起。

## 静力可解为何仍下落

[CPU 139](cpu-v139.md) 的 36 次卧推去除四个重复对照。5 kg 的 12 次里，6 次峰值超过 49.05 N，另 6 次跑满 50 ms，12 次末高均低于起点。20 kg 的 20 次最高仅 168.10 N，均低于 196.2 N。对于零初速、固定步长 h、时长 T 的自由杆，按先速度后位置的离散积分，从末位移反推等效竖直力为 mg + 2mΔz/[T(T+h)]。越早的力权重越大。它不能替代实测冲量。两档范围分别为 38.37–39.96 N 和 120.74–142.84 N。

[38 个静力接触](cpu-v139/contacts.csv)的分力如下。摩擦利用率取各接触切向力模长之和除以各点摩擦上限之和。

| 姿态 | 向上合计 N | 向下合计 N | 左手利用率 | 右手利用率 |
| --- | ---: | ---: | ---: | ---: |
| index0 | 336.93 | −140.73 | 88.25% | 98.32% |
| index−10 | 308.28 | −112.08 | 93.04% | 98.36% |

两组净值都为 196.2 N。拇指末节法向力合计都小于 10⁻⁸ N。保留全部接触列时，右食指掌指关节静力解要求 −1.457 和 −1.098 N·m 的约束矩，前向首步实为零。静力分配不能保证在初态建立，也不能据此推断拇指无力或已发生滑移。禁止调高摩擦或注入目标反力。

## 可选的专项验证，尚未实跑

[配对入口](../scripts/lift_rack.py)复用两个静止圆头支撑，沿杆轴 ±0.9 m，重置时相切。只模拟竖直支撑，不含真实 J 钩或水平移杠。2 姿态 × 2 种逆解接触列 × 2 步长 × 有架和无架，共 8 对 16 次。同对共用激活与初态，无架须复现历史结果。另记两侧法向力、手部约束矩、间隙、杆速与位移。即使检测到瞬时离开也不自动判成功。

在[本机指南](../LOCAL_CODEX.md)的 CPU 139 环境中，W 指向已通过复核的 wrist 结果目录，在仓库根目录运行以下命令。使用已激活的 Linux 环境和 Node.js。输出保留在私有目录。

~~~bash
(
set -eu
D="$MOTIONLAB_PRIVATE"
R="$(mktemp -d "$D/rack.XXXXXXXX")"
export TSM_DIR="$D/donors" DN_PROBE="$W/probe.so" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python model-training/scripts/local_check.py --physics
python model-training/scripts/lift_wrist_review.py "$W"
python model-training/scripts/lift_rack.py "$D/donors" "$DN_PROBE" "$D/upper" "$W" "$R/run"
node model-training/scripts/transfer_audit.cjs "$R/run/paired.csv" > "$R/review.json"
)
~~~

本次 Node.js 24 实跑 38 项脚本检查，JSON 和 SVG 重新生成后逐字节相同。配对格式用合成输入测试。Python 新入口仅通过编译检查，未计入以前的累计回归。
