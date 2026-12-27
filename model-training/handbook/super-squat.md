# 原版 354 路全身跟踪与五阶段深蹲

## 当前目标

在固定比例 MyoFullBody 上学会从站立开始、双脚原地、靠肌肉连续蹲起。先测 160～400 mm 的重心下降，再用髋膝相对高度和动作质量验收全蹲。后续顺序为撤去参考、探索动作技术、硬拉、跨体型泛化。[固定节拍 160 mm](squat-354.md) 和 [PPO 对照](squat-354-ppo.md) 保留为独立基线。本实验从完整 KIT 权重开始，未读旧反馈策略、BC 标签、PPO 或 438 路控制器。

### 起点配额

五阶段是默认训练配置。每 20 个世界重复以下分配，部分环境结束时只重置对应世界。阶段是**起点**，每个世界都可以继续完成之后的动作。五组共用同一网络、全身跟踪奖励和终止条件。

| 起点 | 环境占比 | 20 个世界 | 判定 | 练习目标 |
|---|---:|---:|---|---|
| 站立 | 20% | 4 | 片段第 0 帧 | 完整蹲起 |
| 下蹲途中 | 20% | 4 | 下降侧 10% 至不足 75% | 下降速度 |
| 接近底部 | 25% | 5 | 下降侧 75% 至不足 99% | 制动与平衡 |
| 深蹲底部 | 25% | 5 | 达到最低点降幅的 99% 以上，含停顿 | 主动起身 |
| 起身途中 | 10% | 2 | 上升侧 10% 至不足 99% | 恢复站立 |

分段用每条参考骨盆根节点相对下降量和方向，最终评分用全身重心。除第 0 帧外从前两个周期采样，留足后续回站时间。上游先按秒分箱，以 50% 均匀、40% 低回报、10% 历史平滑权重混合。B 在每个阶段保留有候选的箱，按原权重重新归一化，箱内均匀抽取合格帧。动作阶段不同，回合长短也不同，实际重置次数和经验回放中的样本占比会偏离环境配额。训练日志同时记录世界编号、起点类别、参考编号与真实帧号。

### 参考与物理边界

- 复用 Web 合成徒手参考（520 mm 站距，脚尖外展 30°），只读关节运动和几何。用原版模型的 31 个独立关节坐标做有界 IK，重新求耦合坐标，约束足部位姿、重心并检查原生碰撞对。按原节拍插值，重新计算原版身体的速度。最深初稿出现约 27 mm 自穿透，已剔除。
- 160、200、250、300、350、400 mm 各 3 个连续周期，单周期 2.61 s，采样 100 Hz。最终最深下降 399.87 mm，六档逐帧无检测到的非地面穿透，足部三维偏移不足 1 mm。独立关节未超限，耦合坐标相对原版软限位残差小于 0.041 mm 和 0.015°。400 mm 站距另作留出检查。运动学可达不证明有足够肌肉力矩和稳定支撑。
- 使用 [Muscle-SuperMimic d629c12](https://github.com/kaibohex/muscle-supermimic/tree/d629c12fa18fafaa53cce051408e44c922f56bd7) 的 MyoFullBody 任务和训练器，校验原档 SHA-256，严格恢复策略、世界模型、价值网络及其归一化统计。按上游旧档兼容方式补全增量归一化，重建优化器。没有冻结主干。原生激活动力学，354 路兴奋，500 Hz 物理，100 Hz 控制。只在重置时由新参考初始化位置和速度，采用上游零初始激活。底部空激活和真实下蹲到达的肌肉状态有差异。
- 先从真实 MuJoCo Warp 采样，用 8 步序列适配世界模型，再通过 32 步可微想象同时训练策略和价值网络，继续采集真实转移并更新世界模型。策略看当前和未来全身目标及相位。没有逐帧写入物理人体、外加力矩、手写控制或变更关节范围、肌肉强度、摩擦。
- 评估一用原版 Warp 评估器，记录跟踪回报和失败。评估二用独立原生 MuJoCo，策略直接读取物理观测，关掉探索噪声和世界模型。每个目标从站立只初始化一次，最多三次，调用既有 kit_student.score，要求达到目标、原地双脚承重、无其他支撑、回站并稳定停留。保留跌倒段，另报首次支撑或位移违规前的有效降幅。底部单测从参考最低点到本周期末，另查膝角、双脚支撑、水平漂移和末 0.5 s 高度速度。单独起身不计完整一蹲。

## 2026-12-27 本机实测

A 用上游困难阶段采样，B 用五阶段配额再做阶段内困难采样。保持同一初始权重、种子 7、24 条序列每批、每轮 3 次世界模型更新、学习率 2e-5、策略倍率 0.25。两组在同一台 CPU 并行启动，各 20 个世界、64 轮、4,480 个物理控制步，其中前 16 轮仅预热世界模型，后 48 轮联合更新。各用约 245 s 训练循环，不含启动、初始采集和复验。两组都无非有限更新。单种子小预算只能验证接线和定位失败，不能判定长期收敛。

| 度量 | A 原版 | B 五阶段 |
|---|---:|---:|
| 80 ms 末帧位置误差，初始 36.89 mm | 15.10 mm | 14.69 mm |
| 足部接触平均绝对误差，初始 141.07 N | 74.89 N | 59.57 N |
| 末次日志的真实采样奖励 | 0.543 | 0.573 |
| 从站立连续通过三次的目标数 | 0/6 | 0/6 |
| 从下蹲、制动、底部、起身各阶段稳定回站 | 各 0/6 | 各 0/6 |
| 400 mm 从站立开始、支撑失效前最大下降 | 0 mm | 0 mm |
| 400 mm 从底部开始、最大上升 | 300.06 mm | 302.13 mm |
| 同一底部单测最大脚部水平位移 | 379.37 mm | 489.08 mm |

B 组实际 43 次重置，依次为 7、5、13、14、4 次。20 个并行世界各执行 224 个物理控制步，按起点角色分配为 896、896、1,120、1,120、448 步。模型使用上游回放，批次不强制重排。位置和接触评估用两组共享的 20 个固定窗口，分别在第 92、49、145 帧各取六档，第 0 帧只取 160 和 200 mm。世界模型变准没有转化为合格动作。训练阶段混合不同，训练奖励不能横向当作成功率。

B 从 400 mm 目标站立起步，第 90 ms 所在控制步已失去单脚支撑且脚部水平位移达到 30 mm，前 100 ms 重心反而抬高约 4 mm。底部单测第 130 ms 所在控制步已失去单脚支撑，约 380 ms 双脚同时离地，0.44 s 失稳。下蹲、制动和起身中段单测都在 80 ms 以内先出现脚位偏差。该策略尚未学会在双足承重下制动和发力，局部上升混有蹬跳。下一步保持五阶段配额，先对比零初始激活与短时真实物理引入的状态，核对最初 0.2 s 的足部旋转、接触和垂向冲量，再决定是否扩大训练。暂不撤去参考。

[实际重置明细](super-squat-starts.csv) · [连续蹲起](super-squat-native.csv) · [四段局部单测](super-squat-segments.csv) · [底部独立起身](super-squat-recovery.csv)。下蹲途中、接近底部、起身途中单测取第一周期相应区间中间帧。局部计分只表示稳定回站，未证明跟踪成功。supported_steps 是首次失去任一脚支撑、出现其他部位支撑或脚与重心水平位移超标前的连续步数。

### 辅助对照

另做了 24 环境短测，每组 5,376 个真实控制步。原版困难采样与 50% 站立重置均未完成完整蹲起。24 环境原版采样在独立的 24 个固定起点、固定兴奋序列上，80 ms 末帧 17 个跟踪点平均误差从 32.15 降至 13.88 mm，四个足部接触信号平均绝对误差从 129.37 降至 60.76 N。测试窗口不写入回放，来自相同参考，不能证明跨动作泛化。原版评估器归一化回报从 0.092 升至 0.311，350 和 400 mm 未提前终止。400 mm 首周期实际最大下降只有约 4 mm，不能凭片段播完判成功。

400 mm 目标前 100 ms，24 环境原版采样训练后的脚部最大水平位移在 Warp 和原生 MuJoCo 分别约 31.9、32.0 mm。同姿势关掉兴奋的原生诊断约 1.7 mm，重心直接下坠约 13.5 mm。该负对照仅用于判断最初内转是否由被动运动造成。不能据此排除动作分布、激活初始化和接触预测误差。留出 400 mm 站距六档仍未通过。

## 复现

工作目录为 model-training。沿用本地私有资源的 env.sh，D 为私有根目录。W0_WEIGHTS 指向原版 KIT 的 model_016000.pt。Z 使用上游锁定环境，清除旧 CPU 导入路径。生成输出使用新目录。训练 CPU 实测，未测试此分支的 CUDA 性能。

```bash
source ../../MotionLab-CPU135-Private/env.sh
export VECLIB_MAXIMUM_THREADS=1
export WARP_CACHE_PATH="$D/warp-cache" WARP_KERNEL_CACHE_DIR="$D/warp-cache"
export MOTIONLAB_KNEE_2023="$D/whole/webid/atg/2023.osim"
export MOTIONLAB_GLUTE_WRAP=1 MOTIONLAB_ATHLETE_ROM=lifters
M="$D/whole/webid/atg/v2/balance/middle/atg/athlete/max"
Z="$D/w0/.venv/bin/python"
T="$D/super-squat-repro"
mkdir -p "$T"
python scripts/super_squat_refs.py "$M/open520/native/520-30-39-400.npz" "$T/set4"
python scripts/super_squat_refs.py "$M/open400/native/400-30-39-400.npz" "$T/narrow"
run_super_squat() {
    local name="$1"
    shift
    env -u PYTHONPATH "$Z" scripts/super_squat.py "$T/set4/train.txt" "$W0_WEIGHTS" "$T/$name" \
        --iters 64 --warmup 16 --batch 24 --wm-batches 3 --save-every 16 "$@"
}
run_super_squat control --envs 20 --no-phases
run_super_squat phases --envs 20 --phases
run_super_squat train --envs 24 --no-phases
run_super_squat mix --envs 24 --no-phases --start-share .5
for name in control phases train mix; do
    case "$name" in
        control) folder=controltest ;;
        phases) folder=phasetest ;;
        train) folder=validation ;;
        mix) folder=mixtest ;;
    esac
    for mode in standing bottom; do
        python scripts/super_squat_native.py "$T/set4/train.txt" "$T/$folder" "$W0_WEIGHTS" "$T/$name/model_000064.pt" --phase "$mode"
    done
    if [ "$name" = control ] || [ "$name" = phases ]; then
        for stage in descent braking ascent; do
            python scripts/super_squat_native.py "$T/set4/train.txt" "$T/$folder" "$W0_WEIGHTS" "$T/$name/model_000064.pt" --phase "$stage" --skip-kit
        done
    fi
done
python scripts/super_squat_native.py "$T/narrow/train.txt" "$T/holdout" "$W0_WEIGHTS" "$T/train/model_000064.pt"
env -u PYTHONPATH "$Z" scripts/super_squat_eval.py "$T/set4/train.txt" "$T/warp" "$W0_WEIGHTS" "$T/train/model_000064.pt"
python scripts/super_squat_report.py "$T"
python -m unittest test_super_squat test_kit_policy test_kit_ablation
```

训练输出含 transfer.json、train_log.csv 与上游权重。报告输出 native.csv、recovery.csv、segments.csv、starts.csv、curves.png、comparison.mp4。私有模型、整段状态及权重保留在本机。报告使用渲染器重放真实记录，取首轮失败和底部起身两个独立片段，失败后保留末帧。

## 扩大训练前的奖励与世界模型检查

在已有 64 轮的 A 和 B 权重上复验，未改训练、奖励或物理设置。在上面复现步骤完成后执行以下命令。

```bash
env -u PYTHONPATH "$Z" scripts/super_squat_bias.py "$T" "$T/bias"
```

**奖励反例。** 离线调用原版八项跟踪评分。六档完美参考均为 1。全程保持起始姿态并把速度设为零，依次得 0.793、0.750、0.705、0.666、0.635、0.602，400 mm 到达底部的目标帧仍给站姿 0.378。一次评分覆盖整个 261 帧周期，含回站停留。整体水平平移 100 mm 的参考得 0.997，体现全局定位项权重低，平移本身不能代表脚滑。以上仅是评分函数测试。最大一项为相对骨盆的部位位置，权重 0.6/1.21，未直接计入双脚承重、相对初始脚位的漂移和完成一轮蹲起。真实动作仍可通过贴近参考提高得分。

**配对检验。** 取 6 档 × 5 阶段起点，分别回放 A 和 B 在原生 MuJoCo 测试时产生的前 32 步 354 路兴奋。将同一初态和同一指令序列交给训练用 MuJoCo Warp、A 世界模型、B 世界模型。逐步核对真实环境与想象评分代码对同一物理状态的奖励，均通过。位置误差取 17 个跟踪点末帧的平均距离。两个提前终止的窗口不计入 320 ms 末帧误差，后续真实奖励记零。预测侧使用原版软终止生存概率，分数均为窗口平均归一化即时奖励，不含折扣与末端价值。这项检查不验证策略梯度，也不等于闭环成功率。

[结果表](super-squat-bias.csv) · B 的位置误差在 10、80、160、320 ms 分别为 2.08、13.71、25.83、53.39 mm。320 ms 从底部初始化的平均误差为 78.53 mm。B 对 60 条序列的平均奖励预测 0.591，真实值 0.608，平均绝对差 0.020。30 对中 20 对排序一致，事后按真实分差至少 0.02 筛出的 7 对全部一致。无法从这批样本断定世界模型普遍高估错误动作。

**定位。** 400 mm 从站立起步，B 的序列在 Warp 中 320 ms 后骨盆抬高 0.44 mm，左右脚尖中较大的水平偏移达 210.85 mm，平均分仍有 0.677，模型预测 0.681。从底部起步时，两者的脚尖偏移分别为 50.59 与 271.96 mm。应先让跟踪评分能区分原地有效下蹲、踏步和蹬跳，再在相同的物理回放上比较不同预测窗口。若新增接触和脚位奖励，须重新验算其预测偏差。保留五阶段配额和原版对照。

## 任务奖励与想象窗口对照

2026-12-27 在相同 354 路人体、KIT 初始策略与世界模型上做了 3 组新的本机训练。未更改关节、力量、摩擦、物理终止或验收判据。训练与想象使用同一个可微奖励项。原版可通过 `--reward mimic` 复现。

### 评分是否区分蹲起和失稳

`--reward task` 保留 12% 原跟踪奖励。其余 88% 由三个连续项组成，分别比较参考和实际骨盆的竖直位置与速度、下降和上升方向的速度匹配、接近目标深度时的制动。再按双足承重和距初始脚位的偏移缩放。用骨盆下降作训练代理，以原生 MuJoCo 全身重心和既有回站标准验收。奖励没有关节角指令。返回过程在上升时给分，单帧无法证明完成整个周期，连续成功仍单独统计。

对照使用早期 310 mm 站距、160 mm 参考，定长 261 个控制步，终止后余下记零。120 mm 成功轨迹也按 160 mm 目标打分。站立为静态反例，未起身为成功轨迹在底部截断。零兴奋下被动倒地为单独的原生仿真，头部低于 0.7 m。其余来自存档。两套奖励绝对值不可直接比较，重点看排序。

| 情况 | 原始分 | 新分 |
|---|---:|---:|
| 完成 160 mm | 0.967 | 0.479 |
| 完成 120 mm | 0.907 | 0.435 |
| 在底部截断 | 0.327 | 0.199 |
| 始终站立 | 0.818 | 0.140 |
| 迈步和漂移失败 | 0.331～0.347 | 0.050～0.064 |
| 被动摔倒 | 0.107 | 0.033 |

[逐条分数](squat-reward-rank.csv)。保留成功姿态但将接触信号置零的离线探针仍获 0.318，触地项保留了无接触时的姿态梯度。该合成反例没有物理可行性，说明奖励不能独立充当支撑判据。

### 预测排名与训练结果

第一项复用上节 A/B 两套策略的 60 条固定兴奋，保持真实物理起点和世界模型不变，仅替换评分。对五阶段世界模型，80、160、320 ms 对 30 对候选的排序分别正确 25、21、25 对。320 ms 的真实分差至少 0.02 的只有 3 对，三对全部排对。原版在 320 ms 为 20/30，改变评分也改变了真实排名标准，不能据此宣称世界模型本体变准。[固定指令复核](squat-reward-bias.csv)。

第二项做独立训练，均从完整 KIT 初始化，按五阶段 4/4/5/5/2 分配，真实物理步、训练轮数、批量与种子一致。每组 4,480 步，16 轮预热和 48 轮策略更新。窗口改变了想象转移数和算力用量。以下为从站立起步的 6 档均值。支撑时长截至首次支撑或位移不合格，脚部偏移取前 100 ms 最大值。训练循环耗时不含初始化，三组共享本机 CPU，不能外推 GPU 吞吐。

| 奖励和窗口 | 支撑时长 | 脚部偏移 | 有效下降 | 连续通过 | 训练循环 |
|---|---:|---:|---:|---:|---:|
| 历史原版 320 ms | 80 ms | 36.96 mm | 0 mm | 0/6 | 245 s |
| 新 80 ms | 61.7 ms | 42.55 mm | 0 mm | 0/6 | 103 s |
| 新 160 ms | 71.7 ms | 43.45 mm | 0 mm | 0/6 | 139 s |
| 新 320 ms | 85.0 ms | 37.67 mm | 0 mm | 0/6 | 213 s |

对照表中的 original 为上文五阶段 B，task8、task16、task32 为新奖励。各组四类局部起点也均未实现稳定返回。[站立起步](squat-window-native.csv) · [分段测试](squat-window-segments.csv)。当前证据支持保留 320 ms 做后续对照。新奖励改变了排序，尚无证据表明控制能力提升。5 ms 的均值差小于单个控制步，只有一个随机种子。

### 复现与扩大训练

沿用上文环境变量，S 指向旧基线目录。先生成独立的被动倒地样本，再做排序与窗口实验。输出存放在私有目录，避免用同一目录覆盖实验。

```bash
export S="$D/kit-squat-training" T
python - <<'PY'
import numpy as np
import os
from pathlib import Path
from kit_student import evaluate
p = Path(os.environ["S"])
trace = evaluate(dict(np.load(p/"final160/policy.npz")), 1, controller=lambda *_: np.zeros(354))
np.savez_compressed(Path(os.environ["T"])/"passive.npz", **trace)
PY
env -u PYTHONPATH "$Z" scripts/super_squat_rank.py "$S" "$T/rank.csv" --passive "$T/passive.npz"
env -u PYTHONPATH "$Z" scripts/super_squat_bias.py "$T" "$T/task-bias" --task-weights "$W0_WEIGHTS"
for h in 8 16 32; do
    run_super_squat "task$h" --envs 20 --phases --reward task --horizon "$h"
    for stage in standing bottom braking ascent descent; do
        python scripts/super_squat_native.py "$T/set4/train.txt" "$T/task${h}test" "$W0_WEIGHTS" "$T/task$h/model_000064.pt" --phase "$stage" --skip-kit
    done
done
KMP_USE_SHM=0 python scripts/super_squat_report.py "$T" --windows
python -m unittest test_super_squat_reward test_super_squat test_kit_policy test_kit_ablation
```

A800 尚未运行。待本轮费用获批后，使用数据盘和上游锁定环境，先核实 GPU 兼容性、训练速度和剩余预算。候选配置为 1,000 个并行环境、65 步预采集、374 轮、每 187 轮保存。上游每轮平均 2.5 控制步，合计 1,000,000 个训练控制步，不含外部验证。已在本机用 20 个环境、65 步预采集、2 轮验证采样计数为 1,400 步。大规模运行以实际 sim_steps 和物理验收为准。
