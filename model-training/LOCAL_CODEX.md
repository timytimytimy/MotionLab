# 在本机用 Codex 接手 MotionLab

[当前实验与复现](handbook/kit-depth-search.md)　私有 kit-squat-training/search160-v1 为已结束的本机四轮实验。新建目录复验，保留 final160 原始资产。A、B 的 round4 中心策略只保住了 160 档，170 留出和 180 均未达标。继续以真实三连蹲、底部制动及足部转动为验收依据。

[全身跟踪配置](handbook/super-squat.md#任务奖励与想象窗口对照)　super-squat/task8、task16、task32 是新奖励的本机训练结果。代码默认保留原奖励，复现实验显式指定 --reward task --horizon 32 --phases。A800 预算与启动状态单独核实。

此前对照见[全身跟踪与五阶段采样](handbook/super-squat.md)。私有 super-squat 目录中，set4 为六档参考，control 和 phases 为同预算实验，controltest 和 phasetest 为物理验收。用上游 w0/.venv 训练，清除 PYTHONPATH，原生评估仍用原本的私有环境。默认每 20 个环境按 4/4/5/5/2 分配，禁止用局部起身替代完整成功。保留所有旧基线。

此前实训见[354 路三组 PPO](handbook/squat-354-ppo.md)。kit-squat-training/abc 和 abc-long 存放短测与长测。复现实验另建目录。原有 160 mm 基线不覆盖，200 mm 不提供成功示范。

先读[354 路连续蹲起](handbook/squat-354.md)。固定原版人体先做深蹲、再做硬拉，随后扩展骨骼比例。本机 kit-squat-training/final160 为当前固定节拍基线。先重载验收，再比较更深幅度。kit-squat-audit 保留 Web 参考和原权重零更新诊断。不要混用 438 路 PPO 与这次的结果。

## 历史实验与原有工具

[Web 动作引导的原生 PPO](handbook/web-imitation.md)　个体化小规模对照用 lifters_design.py --reference-only 与 web_imitation.py。新参考无需先求出 438 路兴奋。用于 BC 的动作标签仍须通过[物理重放验收](handbook/squat-diversity.md)。

[新版人体 GPU 闭环与连续蹲起](handbook/squat-lifters-gpu.md)　新实验用 lifters_train.py。原生对照用 web_ppo.py。先用 lifters_rebase.py 从原双目标 BC 重新编码 534 个示范，保留原文件。下文旧 GPU 入口只用于历史实验。

[运动员版端到端 PPO](handbook/squat-lifters-ppo.md)。新版人体请用 web_ppo.py。默认训练完整主干与监督输出层。--ppo-device cuda 仅指定优化器和 PPO 反向传播设备。

[举重与力量举活动度实验](handbook/squat-lifters.md)新实验用 MOTIONLAB_ATHLETE_ROM=lifters，复现前版仍用 1。按模型版本隔离参考和已验证示范。

[运动员活动度实验版](handbook/squat-athlete.md)新实验在高屈膝和臀肌绕行环境上启用 `MOTIONLAB_ATHLETE_ROM=1`。旧版复现需取消该变量。

[ATG 髋屈估算与内旋修正](handbook/squat-rotation.md)旧实验复现使用 --legacy-hip-prior。离线角度外推禁止进入训练。

[当前复现入口](handbook/squat-pelvis.md)使用 400 mm 站距的原始 BC 做对照。保留成功权重，不以超时回合的累计回报替换它。

最新入口见[手臂平衡与监督冷启动](handbook/squat-start.md)。保留更新前策略，单独比较 PPO 更新前后的完整恢复率。已有合格示范即可启动 RL。

[宽站距实验](handbook/squat-balance.md)新增 MOTIONLAB_GLUTE_WRAP=1，仅配合高屈膝 CPU 分支使用。复现历史基线先取消两项模型开关。400、520 mm 是待验证站距，不能直接用 280 mm 策略替代。

[高屈膝 CPU 实验](handbook/high-knee.md)使用独立进程和缓存。旧人体或 GPU 实验先取消 MOTIONLAB_KNEE_2023。当前优先验证最低点制动和起身。以下为此前基线。

[目标深度控制](handbook/atg.md)可从同一站姿重放 270 / 420 mm 两次闭环。高屈膝模型只用于独立离线验证。

从[深蹲复现](handbook/web-deep.md)重建 400、520 mm 双站距的监督学习、独立物理重放和三视角视频。保留[足踝基线](handbook/foot-range.md)，仅离线重定向使用腰椎耦合，闭环只输出 438 路肌肉兴奋。

先读[Web 训练实验](handbook/web-training.md)和[独立基线](handbook/distill.md)。从 model-training 在 Bash 载入私有 env.sh，运行 `bash scripts/web_experiment.sh "$D/whole/web-repeat-01"`，输出目录需未使用。当前只用 CPU 原生接触。不要将旧 165-0 IK 站姿当作原生重置。脚本分别生成纯 Web 与旧示范辅助结果，未通过物理复验的分支跳过 BC。

[分阶段采样对照](handbook/sampling.md) 按复现命令运行 squat_sampling.py。使用 mesh-normal-v2 重新生成快照。旧 100 步重置入口只作历史复现。 [上一轮探索](handbook/exploration.md)

当前执行[全身肌肉策略计划](handbook/whole-body-policy-plan.md)。[肩胛接触和 PPO 课程](handbook/squat-contact-course.md)已接入单体原生环境。按接触有效性、制动反转、恢复、无参考自主控制分别验收。保留旧 60 mm 策略作为独立基线。

工作区选仓库根目录，开发范围为 `model-training/`。优先运行徒手开发实验。沿用 CPU 135 私有包的人体资源。第一次进入先看 [进度](PROGRESS.md) 顶部、[当前优先级](handbook/squat-first.md) 和 [正式验收](handbook/pre-rl-review.md)。以后以最新提交为准，不需要先读完历史实验。

## 当前交接任务

先按[课程复跑命令](handbook/squat-contact-course.md)核对 B 组存档及接触结果。跟踪参考只进入观测与误差，不写回人体。先看两站姿能否制动并起身，出现几何截断须单列，不当成任务失败更新。以下旧任务仅作复验索引。

## 历史任务和复验入口

性能任务默认执行[仿真加速的工作方法](handbook/physics-batch.md)。先在当前版本测各环节耗时，调研对应热点的官方实现，提出可证伪的原因，再做同种子同批量对照和存档复算。分开报告整轮有效速度、采样速度与单次更新延迟。不能仅据 GPU 利用率判断。

按[批量人体与 PPO](handbook/physics-batch.md)复跑。原生基准用 dip_train.py，张量仿真用 dip_batch_train.py。仿真选 --backend，PPO 更新选 --device。保留同一初始存档和扰动序列，先比较 18 路整轮时间，再看大批量吞吐与失败类型。

目标是一个可重放、可解释的 3D 徒手蹲起。以本机最新提交为准，已完成的对照直接复用。优先读[抗扰训练](handbook/ppo-pulse.md)和[复验命令](#完整回合抗扰训练)，先只读检查本机评估存档。执行目录为 model-training。

**先看现有回放。** 直接打开 handbook/cpu-v154.html，按 [CPU 154](handbook/cpu-v154.md) 复核原策略与踝反馈。按 [CPU 155](handbook/cpu-v155.md#验证顺序) 先跑四项无私有资产单测，再用原策略存档运行 dip_force_replay.py --joint-loads，一次采集三维帧和受力。两档分别检查。该私有入口尚待实际运行。不要将对照组的分肌数据移给原策略。

**先交付可看的结果。** 复用 40 mm 无参考搜索基线，输出一次完整小幅蹲起的 3D 动作、同步肌肉激活和张力、腰髋膝踝净矩与肌肉贡献、双足反力及误差，缺失的关节反力明确标出。不能把重建动作或小幅蹲起标作自主完整深蹲。保留已通过的 40 mm，下一档独立验收 80 mm。不要为此重开全身审计。

**抗扰归档对照已完成。** [奖励实验结果](handbook/ppo-reward.md)包含四组同阶段响应。复核时按以下步骤操作。 先读 [CPU 153](handbook/cpu-v153.md#复跑)。用原 perturb 目录执行 `python scripts/phase_response.py "$T/pulse-base" "$T/pulse-final"`。缺归档时记录缺项，继续做回放，不触发训练。新增 --paired-onsets 供后续获准的独立采样对照使用。不要用阶段差异解释方向差异。下述控制和学习实验均独立计分，不是首个回放的前置依赖。

1. 以[原搜索策略](handbook/ppo-paired.md)和首次有效超时策略分别作基线，固定条件评价最终策略。对有推力的 40 mm 蹲起、纯站立和新初态分别计分。先分方向检查被排除回合，再决定课程。不要用同一初态重复跑相同短批次。
2. 训练使用完整有效回合。前后方向都要覆盖可学习的有效失败，保留现有留出测试。按达深、起身、连续稳定 500 ms 计分，不挑选单个最好回合。没有学习增益时先检验动作对状态变化的响应，并限制重复加步数。不得修改活动度、肌力、摩擦或写入姿态来过关。
3. [CPU 150](handbook/cpu-v150.md)已复验自由倾角和提前制动的预测拒绝。直接用 `python scripts/rib_event_review.py handbook/cpu-v150` 核对。[CPU 151](handbook/cpu-v151.md)已按同状态同输入复核 80 mm 的 middle11，执行 `python scripts/bridge_review.py handbook/cpu-v151` 即可。[CPU 152](handbook/cpu-v152.md#复跑)已做上述原策略和手写平衡对照，40 mm 前推有恢复例，后推和 80 mm 仍失败。先执行 `python scripts/recovery_review.py handbook/cpu-v152`。优先复用两组已验证的后推超时条件和 balance-v1 输入。独立比较 9 / 11 维输入，分别保留成功与超时初值，在相同预算下报告策略响应、物理拒绝率、稳定窗和新留出表现。训练采样必须来自当前策略。450 ms 的 3 / 6 N 后推只在超时初值上验证有效。禁止用手写控制器替代学习。保留 438 路分配和双侧接触保护。除非出现新证据，不再重扫接触和肌肉参数。不得将拒绝前的重复观测或部分窗口用于更新。不要重做单轴扫描。
4. 按原判定验收达深后起身并连续稳定 0.50 s。输出同一时间轴的三维动作、主要肌群激活和张力、关节净矩与分肌贡献、足地反力及误差。关节反力若未独立求得则标为缺失。仿真估计与真人测量分栏。保持 40 mm 通过，再推进 120 mm 和完整徒手深蹲。独立报告站姿抗扰及多初态表现。
5. 更新进度、路线图及复跑命令，保留失败，私有数据和权重不入库。正式训练和付费资源另需确认。专项承重、握持、世界模型和全量签收各保留原条件，按需进入对应阶段。

## 从 Git 开始

新目录执行以下命令。已有工作副本先查 `git status -sb` 和 `git remote -v`。确认工作区干净、当前为 main 且远端正确时才用 `git pull --ff-only origin main`。保留本机未提交的工作。无需把聊天记录、密码或云环境复制到仓库。

```bash
git clone https://github.com/timytimytimy/MotionLab.git
cd MotionLab
git log -1 --oneline
python3 model-training/scripts/local_check.py
```

最后一条只用 Python 标准库，在仓库内按原顺序用左右手和背部竖直力复算两种负重共 2,000 步的杆高，再与两组 100 ms 记录核对。预期分别显示 5/5 和 1/5 达到 250 ms。此项检查不运行仿真，不能签收人体模型。

## 优先运行徒手深蹲

先看 [CPU 147 的成功复放、失败对照和等幅探索](handbook/cpu-v147.md)。运行 `python scripts/balance_review.py handbook/cpu-v147` 核对公开结果。[CPU 148](handbook/cpu-v148.md#复跑)可用 `python scripts/intent_review.py handbook/cpu-v148` 核对单指令对照与主线进展奖励。无节拍小幅蹲起在固定初态已通过，后续按四维策略开展抗扰和浅蹲，保持各任务原判定。仅在能复现物理错误时重开人体排查。

当前主线看[三种子与抗扰结果](handbook/ppo-paired.md)、[无节拍小幅蹲起](handbook/dip-policy.md)和[原全回合 PPO](handbook/standing-control.md)。按下方设置环境后运行本页的全回合命令。历史对照看 [CPU 146 小幅蹲起与恢复失败](handbook/cpu-v146.md)。在 model-training 下运行 `python scripts/dip_review.py handbook/cpu-v146` 复核公开摘要。要跟踪起身后 0.88 s 起的重心后移，按该页重放私有 438 路指令和受力曲线。不要将实验接触、默认环境或二次映射的快照混用。

[CPU 143](handbook/cpu-v143.md) 提供两条独立复现命令链。无私有包可先在 model-training 下执行 `python scripts/stand_review.py handbook/cpu-v143`。已有成例可直接复用 analysis.npz 核对总质量效应。继续站立看 [CPU 144](handbook/cpu-v144.md)。先运行 `python scripts/stand_plot.py handbook/cpu-v144`。[本机对照](handbook/squat-demo.md#站立控制对照)保留原始反例。下列命令分别重放失败、对照无参考反馈、冻结短采样、复现独立长回合拒绝。

继续站立看 [CPU 145](handbook/cpu-v145.md)。无私有资源可直接运行 `python scripts/rib_review.py handbook/cpu-v145`。复跑时严格区分默认、原生肩胸接触和弹性对照。原生接触具有正净功。控制器连续站稳与冻结策略短窗通过分开记录。

[成例和误差](handbook/squat-demo.md) · [路线图](ROADMAP.md) · [三层验收](handbook/pre-rl-review.md)

在仓库根目录运行，使用下文的 Python 3.12 环境与解压目录。已有基础环境只需补齐 requirements-squat。测力 C3D 另需获许可的 GroundLink 开发文件。正向控制不读取 C3D。回放渲染需要 C 编译器、FFmpeg 与中文字体。非 macOS 请设置 SQUAT_FONT 指向可用字体文件。不要在公共工作树内输出。

```bash
export MOTIONLAB_PRIVATE="${MOTIONLAB_PRIVATE:-$HOME/MotionLab-CPU135-Private}"
D="$MOTIONLAB_PRIVATE"
source "$D/venv/bin/activate"
python -m pip install -r model-training/requirements-replay.txt -r model-training/requirements-squat.txt
cd model-training
export TSM_DIR="$D/donors" PYTHONPATH="$PWD/scripts:$PWD/tests"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
O="$(mktemp -d "$D/squat.XXXXXXXX")"
export DN_PROBE="$O/dn_probe.so"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$D/core" -I"$D/core/include" scripts/dn_probe.cpp -o "$DN_PROBE"
python -m unittest test_squat_dev test_squat_batch test_squat_replay
python -m unittest test_stand_balance
python scripts/stand_sample.py "$O/frozen"
python scripts/stand_verify.py "$O/paired" --compare
python scripts/squat_ppo.py "$O/check" --posture girdle --action-map quadratic
python scripts/stand_sample.py "$O/long" --poses girdle --action-map quadratic --horizon 150
python scripts/stand_sample.py "$O/frozen-native" --native-rib
python scripts/stand_sample.py "$O/long-native" --poses girdle --action-map quadratic --horizon 150 --native-rib
python scripts/stand_regulate.py "$O/contact" --ms 0.5
python scripts/rib_work.py "$O/contact" --ms 0.5
```

### 当前全回合开发实验

使用上方已编译的环境和全新输出目录。膝对照需要前面被拒绝的 long 记录。不给接触试验混用其他分支的快照。每个新训练任务都会在首次更新前复核完整批次。把批数改为 0 并另指定目录可单独冻结复验。比较视频需要下方的 analysis.npz 提供肌路顺序。

```bash
python -m unittest test_rib_backward test_rib_native test_trc_reduced test_stand_balance
P="$O/control"
python scripts/stand_regulate.py "$P" --discrete
python scripts/dip_feedback.py "$P" --discrete
python scripts/dip_load.py "$P" --discrete
for h in 0.5 0.25; do
  python scripts/knee_explore.py "$O/long" "$P/knee-$h" --quadratic --ms "$h"
done
python scripts/squat_ppo.py "$P/stand-train" --residual-batches 4
python scripts/squat_ppo.py "$P/dip-train" --task dip --residual-batches 2
python - "$P/stand-train" <<'PYTHON'
from pathlib import Path
import sys
from stable_baselines3 import PPO
from stand_residual import ResidualStand
from squat_ppo import episode
p = Path(sys.argv[1])
env = ResidualStand(ms=0.25)
try:
    for key in ("policy-4", "initial"):
        print(key, episode(env, PPO.load(p/key, device="cpu"), p/(key+"-half.npz")))
finally:
    env.close()
PYTHON
```

结果见各训练目录 result.json。先查 blocked、updates、first_replay、reload_replay 和实际任务成绩。当前权重必须搭配同一任务的 ResidualStand。生成真人分析后运行 `python scripts/squat_view.py "$O/analysis.npz" "$O" --control "$P"`。左侧为站立 PPO 更新后，右侧为独立的给定节拍对照。

### 无节拍小幅蹲起

[实验方法、对照和边界](handbook/dip-policy.md)。使用上方同一套 438 路资源和 Python 环境。只复跑主线时，先指定私有目录 P，运行上面的 stand_regulate.py 和 dip_feedback.py 两条带 --discrete 的命令。只有 audit 需要原 dip-train 的批次和评估。新策略不依赖 CPU 147 给定节拍的成功轨迹。

```bash
R="$O/dip-policy"
python -m unittest test_dip_policy test_dip_balance
python scripts/dip_policy.py search "$R" --data "$P" --workers 4
python scripts/dip_policy.py cross "$R" --workers 3
C="$R/cross"
python scripts/dip_policy.py train "$C"
for h in 0.5 0.25; do
  python scripts/dip_policy.py evaluate "$C" --ms "$h" &&
  python scripts/dip_policy.py replay "$C" --ms "$h" || exit 1
done
```

search 要求新目录。cross 在两档步长下筛选同一组策略权重，任一档失败即淘汰该候选。train 只做 300 步本地小试，先验证初始化，物理无效则停训。评估需要同一目录的 policy.zip 和 decoder.npz。查看 before.json、training.json、after-*.json 与 replay-*.json。用下方分析案例提供肌肉顺序，运行 `python scripts/squat_view.py "$O/analysis.npz" "$O" --learned "$C/after-0.5.npz"` 生成 dip.mp4。视频结尾停帧不计入稳定时长。所有人体、动作、模型和视频留在私有目录。

以下为可选的原因对照。ablate 用筛选全身反馈前的策略。需要复现首轮细步长失败时，单独对 R 而非 C 运行 train 和 evaluate，禁止把其失败结果视作通过。

```bash
python scripts/dip_policy.py audit "$R" --data "$P"
python scripts/dip_policy.py ablate "$R"
for seed in 7 8 9; do
  python scripts/dip_direction.py "$R/dir-$seed" --fixed --seed "$seed"
done
```

### 奖励对照

[结果及定义](handbook/ppo-reward.md)。沿用下面的 A 组。使用同一个 C 目录中的原始 actor.npy 与 decoder.npz。B、C 组分别重新初始化并采样，不从 A 的最终策略续训。评估固定用原判定与 A 计分。仅对可信的本地训练目录运行 --verify。首轮 r00 对应的 obs、states、actions、metrics 应与 A 逐项一致，后续核对每轮每个回合的 seed、force_N、start_ms。

```bash
for mode in B C; do
  root="$O/reward/$mode"
  python scripts/dip_train.py "$C" "$root-pulse" --reward "$mode" --workers 6 --rounds 12 || exit 1
  python scripts/dip_train.py "$root-pulse" --verify || exit 1
  python scripts/dip_train.py "$root-pulse/policy-12.zip" "$root-pulse/eval" --workers 7 --evaluate || exit 1
  python scripts/dip_train.py "$C" "$root-clean" --reward "$mode" --workers 2 --rounds 7 --from-timeout || exit 1
  python scripts/dip_train.py "$root-clean" --verify || exit 1
  python scripts/dip_train.py "$root-clean/policy-7.zip" "$root-clean/eval" --workers 1 --evaluate --clean-only || exit 1
done
```

### 完整回合抗扰训练

[本轮训练记录](handbook/ppo-pulse.md)。使用上文 C 中的 decoder.npz 和 actor.npy。复用同一人体和动作层初值，每个实验重建优化器。以下是独立的有界开发实验，输出目录必须是新目录。基线、第 12 轮及失败初值对照相互独立。先使用本地存档复核，再决定是否重新采样。

```bash
T="$O/perturb"
python scripts/dip_train.py "$C" "$T/pulse7" --seed 7 --rounds 12 --workers 6
python scripts/dip_train.py "$T/pulse7" --verify
python scripts/dip_train.py "$T/pulse7/initial.zip" "$T/pulse-base" --evaluate --workers 2
python scripts/dip_train.py "$T/pulse7/policy-12.zip" "$T/pulse-final" --evaluate --workers 7
python scripts/dip_train.py "$C" "$T/relearn7" --from-timeout --seed 7 --workers 2 --rounds 7
python scripts/dip_train.py "$T/relearn7" --verify
for ck in initial policy-7; do
  python scripts/dip_train.py "$T/relearn7/$ck.zip" "$T/clean-$ck" --evaluate --clean-only --workers 1 || exit 1
done
```

以 updates.jsonl 记录每轮实际采样和进入优化的步数。训练目录中 rNN-I 对应零起算的轮次和回合，test-I 对应固定评估条件。NPZ 保存动作裁剪前的高斯请求、策略输入、环境观测和奖励。metrics 各列依次为下降 mm、重心相对双脚水平偏移 mm、水平速度 mm/s 和连续稳定窗数。发生物理拒绝时，最后一条是无效步，整个回合都不参与更新。--verify 从本机可信的初始权重、采样种子和轨迹重算每轮动作与优化，逐张量核对网络参数。它只验证训练计算，不代替物理复验。旧的 300 步命令只用于复现历史实验。

### 策略收益与抗扰

[配对验收和失败说明](handbook/ppo-paired.md)。先按上节得到 C 和 P。下列每个种子从同一搜索矩阵开始，重建优化器和价值网络。初始策略用 C/initial.zip，种子 7 用已训练的 C/policy.zip。外推力仅在独立评估时开启。确定性评估不添加探索噪声。

```bash
A="$O/paired"
mkdir -p "$A"
python scripts/dip_evaluate.py "$C/initial.zip" "$A/before"
python scripts/dip_evaluate.py "$C/policy.zip" "$A/7"
python scripts/dip_evaluate.py "$P/stand-train/policy-4.zip" "$A/stand" --stand
for seed in 8 9; do
  D2="$A/train-$seed"
  mkdir "$D2" || exit 1
  cp "$C/actor.npy" "$C/decoder.npz" "$D2/"
  python scripts/dip_policy.py train "$D2" --seed "$seed" &&
  python scripts/dip_evaluate.py "$D2/policy.zip" "$A/$seed" || exit 1
done
```

每组输出 0.5-0、0.5-20、0.5--20 三个 JSON，依次对应零推力、前推、后推。按训练种子与初始策略配对，先看物理有效性、完成和恢复，再比较同一任务的回报。无效回合不可按分数排序。每个控制窗 10 ms。

以下是离线候选筛选。初次复核不必跑全部比较，去掉 --compare 即可。默认只比较腿部独立方向与状态反馈，加此选项会额外复跑上身和反馈权重对照。用独立目录保存 80 mm 的结果。只允许同一策略在两档物理步长都恢复后生成下一步候选矩阵。未达标时不训练。

```bash
python scripts/shallow_search.py "$C" "$A/shallow" --compare
python scripts/shallow_search.py "$A/shallow" "$A/bridge" --bridge
python scripts/squat_view.py "$O/analysis.npz" "$A" --shallow "$A/shallow/exp2.npz"
```

视频只展示 120 mm 的一个失败回合。复算同一 120 mm 候选在 0.25 ms 的动作，以及 80 mm 的对照，可在 model-training 下运行以下命令。

```bash
python - "$A" <<'PYTHON'
import json, sys
from pathlib import Path
import numpy as np
from shallow_search import measure
for task, key in [('shallow','exp2'),('bridge','middle11')]:
    folder = Path(sys.argv[1]) / task
    with np.load(folder / 'decoder.npz') as z:
        w = np.asarray(json.loads((folder / (key+'.json')).read_text())['matrix'])
        measure((dict(z), w, folder / ('fine-'+key), .25))
PYTHON
```

### 历史输入重放

用已拒绝的原始输入复核步长和策略坐标。下列命令以两次拒绝均已复现为前提，五步输入重放到末尾仍显示 running 只表示五步有效。

```bash
python - "$O" <<'PYTHON'
import sys
from pathlib import Path
from stand_verify import replay_commands
for ms in (0.5, 0.25):
    for folder, horizon, mode in [('frozen', 8, 'linear'), ('frozen', 8, 'quadratic'), ('long', 150, 'quadratic')]:
        path = Path(sys.argv[1]) / folder / 'girdle.rejected.npz'
        print(ms, mode, replay_commands(path, horizon, mode, ms))
PYTHON
```

冻结站立检查会分别报告两种起点的拒绝或完整重放。进程成功退出也可能表示成功复现拒绝。禁止使用旧批次或失败前缀更新。只有短采样、重放、重载和双进程均通过时才单独复跑 `python scripts/squat_ppo.py "$O/short" --posture girdle --action-map quadratic --steps 16`。该命令从头取样并复查同一批后只做一次接口更新。原始 source / linear 用于失败对照。SB3 子进程需要本机共享内存，OpenMP 启动失败应先检查运行环境，不能把中断当成通过。以下命令独立生成本机受力分析。请在同一终端运行。

```bash
export D0_GROUND="${D0_GROUND:-$D/ground}"
python scripts/squat_analysis.py "$D0_GROUND/s001_20220513/s001_20220513_squat_2.c3d" "$O"
python scripts/squat_view.py "$O/analysis.npz" "$O"
python scripts/squat_view.py "$O/analysis.npz" "$O" --ppo "$O/paired"
```

打开 `$O/squat.html` 查看逐帧同步曲线，或播放 `squat.mp4`。播放 `standing.mp4` 对照原站姿、重算肩带和肌肉反馈。若已执行单次更新，运行 `python scripts/squat_view.py "$O/analysis.npz" "$O/policy" --ppo "$O/short"` 输出第二段策略对照。遇越界整批丢弃。

先在 model-training 目录执行 `python scripts/squat_review.py handbook/cpu-v142`。这是[CPU 142](handbook/cpu-v142.md)归档复核。本轮已完成 S001 第一次深蹲分析与同版人体短回合。无需重新遍历手部、卧推与硬拉。需要复跑真实物理时按下节准备环境，用 `bash scripts/local_squat.sh` 运行。请勿把对照手型用作正式重置。

[CPU 141](handbook/cpu-v141.md) 给出 25 项针对性检查和两种回放命令。汇总模式只需 NumPy 和 SciPy。要看真人动作，先确认本机 D0_GROUND 的两份原始 C3D，再运行私有模式。不要把原始记录放进 Git。没有 C3D 时继续检查无参考采样器和同版徒手环境。合成测试不能替代真实体表标定。

## 本机复跑仿真

已在 Linux x86-64、Python 3.12、C++17、CPU 验证。Windows 优先在 WSL2 的 Linux 文件系统中工作。macOS 若缺少对应架构的 OpenSim 或 FCL 轮子，可用 Linux x86-64 环境。本次已在 macOS arm64 复跑，跨平台严格比对仍有差异，见下文。当前实验无需 CUDA、图形桌面或模型权重。

1. 将私有交接包 `MotionLab-CPU135-Private.zip` 放在 Git 工作区外，解压一次。下面假定解压后目录位于用户主目录，目录下直接有 `donors`、`core`、`upper`、`sol`、`private_5`、`private_20`。仓库内 [清单](local-assets.json) 只记录 36 项输入的相对路径和 SHA-256。私有包保留原始许可及说明，限本项目个人研究使用。
2. 在仓库根目录创建独立环境。使用全新路径，已有同名环境先检查。安装依赖需要网络。首次回放后无需联网。

```bash
export MOTIONLAB_PRIVATE="$HOME/MotionLab-CPU135-Private"
python3.12 -m venv "$MOTIONLAB_PRIVATE/venv"
source "$MOTIONLAB_PRIVATE/venv/bin/activate"
python -m pip install -r model-training/requirements-replay.txt
python model-training/scripts/local_check.py --physics
bash model-training/scripts/local_replay.sh
```

`--physics` 校验输入及直接依赖版本。最后的脚本在私有目录中新建回放目录，编译本机探针，执行 13 项专项测试，在独立进程内按顺序启动两种负重，恢复 20 ms 断点，并核对十次轨迹的终止原因、时刻、支持力和杆高。若源数据或版本不一致会停止，保留差异。复现实验请先固定本版代码。后续修改改变了结果，应保留原基线，另建对照目录解释差异。

### macOS arm64 复验

本机 Apple Clang 14 与默认 SDK 的头文件不兼容。仅在这一组合下，改用已安装的匹配 SDK 后编译成功（本次为 MacOSX13.3.sdk）。无需修改系统工具链。保留原回放脚本的差异检查。CPU 135 的 5/20 kg 分别有 5/1 次完成 250 ms。20 kg 两次停止相差一个 0.5 ms 物理步，第 1911 帧还多报右手越界。杆高也有差异，脚本会在第一次不符时返回非零。不能据此签收跨平台一致性。

完整回归还会同时用到 OpenSim、ezc3d 和 CasADi。本机 OpenSim 修改动态库搜索路径，直接混用会导致进程退出。读取 GroundLink 时单独启动解码器，传回点位、残差、采样信息和测力台数组。两份开发 C3D 分别以带力台和不带力台两种模式核对，106 个字段与单独解码一致。Linux 保留原生读取。

私有包提供 CPU 135 输入，可以直接生成 CPU 136 的候选起点。完整 107 模块回归另需 W0 权重、获许可的动作、其他历史模型与归档，详见[总验收](handbook/pre-rl-review.md)。禁止把私有目录、缓存、模型、凭据或原始动作提交到 Git。

## 历史和专项复验（按需）

下列 CPU 136–140 是复现入口，无需按编号逐个运行才能开始徒手工作。直接跳到[本机任务](#可直接交给本机-codex-的任务)。

## CPU 136 本机复验

下面第一条只用标准库读已提交结果。第二条在已激活环境中用原私有包重新生成起点、编译探针并跑仿真，耗时较长，输出目录每次独立。详细的失败复现和视频生成见[实验说明](handbook/cpu-v136.md)。

```bash
python3 model-training/scripts/trc_hand_review.py
bash model-training/scripts/local_hands.sh
```

预计 5 kg 固定兴奋跑满五个窗口，20 kg 跑满四个。双侧 RI5 指令第一窗设为 1 的诊断组，在 20 kg 跑满五个窗口。两档步长应有相同的失败帧。若不同，保留文件并查明差异。上面的 `local_replay.sh` 保留 CPU 135 原始基线。

## CPU 137 五变体复验

刚克隆时直接运行第一行，只用标准库检查 Git 中的表格。第二行需要上面的私有目录、已激活的环境及编译器。可直接执行，无需先运行 CPU 135 或 136 的全套实验。

```bash
python3 model-training/scripts/lift_review.py
bash model-training/scripts/local_stations.sh
```

脚本把输出写在私有目录下新建的 stations 子目录。它重新生成手指起点，实跑器械和五个姿态的 40 次短窗对照，再比较公开统计。两次检查都应显示 boundary 4/20 和 interior 20/20。保留临界组的失败。10 ms 的结果只对应初始化。可选的渲染与验证条件见[五变体实验](handbook/cpu-v137.md)。

## CPU 138 传力复验

在仓库根目录运行 `python3 model-training/scripts/lift_verify.py`。无需私有包或第三方库。预期 36 + 16 + 6，含 4 次重复，RL locked。脚本检查试验组合、终止、分力、双支撑离架和五处同时支撑时长。它不启动训练或重新仿真。

如需重新仿真，在已激活的 Linux 环境中使用 CPU 137 的 `local_stations.sh` 打印的 Results 目录。已生成并通过核对的目录可直接复用。把下方 S 换成该目录的绝对路径。保留原来的 MOTIONLAB_PRIVATE 设置。

```bash
S="$MOTIONLAB_PRIVATE/stations.XXXXXXXX"
bash model-training/scripts/local_transfer.sh "$S"
```

新脚本会另建 transfer 目录，重新编译并核对 58 次实测，遇到差异保留现场。画图时 O 换成这一步打印的 Results 路径，需 EGL 和中文字体。

```bash
O="$MOTIONLAB_PRIVATE/transfer.XXXXXXXX"
MUJOCO_GL=egl python model-training/scripts/lift_dashboard.py "$S" "$O" "$O/transfer.png"
```

[原版 W0 本机跟踪](handbook/w0-local.md)有独立的环境、数据和版本要求，不能将其回报当作 428 路人体的结果。

## CPU 139 腕姿和肩带

刚克隆的仓库在根目录运行 `python3 model-training/scripts/lift_wrist_review.py`。仅需标准库。预期 168 组力臂、24 次卧推主试验、8 次食指和 4 次拇指复验、20 组硬拉静力。该检查不会开始训练。

有私有包和已激活的 Linux 环境时，沿用 CPU 137、138 的两个 Results 目录 S 和 O。重新运行会另建 wrist 目录。把下方 W 换成本次实际打印的 Results 路径。最后一行是可选的私有可视化，使用 EGL 和 Noto Sans CJK 字体。

```bash
bash model-training/scripts/local_wrist.sh "$S" "$O"
W="$MOTIONLAB_PRIVATE/wrist.XXXXXXXX"
MUJOCO_GL=egl python model-training/scripts/lift_wrist_plot.py "$S" "$W" "$W/wrist.png"
```

[复核记录](handbook/cpu-v139.md)中静力方程可解与前向承重失败同时成立。不得将静力反力施加给仿真器，也不能用所有指端都相切代替对握验收。

## CPU 140 归档复算

在仓库根目录运行，无需私有包。用 Node.js 24 验证过。[配对仿真](handbook/cpu-v140.md)留到卧推专项。

~~~bash
node model-training/tests/test_transfer_audit.cjs
node model-training/scripts/transfer_audit.cjs
~~~

## 可直接交给本机 Codex 的任务

> 核对本地及远端变更，读当前进度、路线图、徒手成例与分级验收。保持 438 路站立基线，优先比较多种子延长回合，记录首次失败和最长连续站稳。不要用缩短回合、改强度、改摩擦、加约束或额外控制掩盖失败。专项待办留在对应阶段。只在本机做开发实验，正式或付费训练须另行确认。

## 交接边界

Git 负责代码与可公开的派生统计。私有包只用于复现当前实验。聊天上下文、进程、登录状态和本机环境不随 Git 迁移。多人或多个 Codex 会话同时工作时，各用不同工作分支，推送前复核远端，不强推 main。
