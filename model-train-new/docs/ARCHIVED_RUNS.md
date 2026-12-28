# 历史结果与复现命令

下文保留旧实验的预算、条件与观察结果。命令均从 `model-train-new` 根目录运行。历史专用脚本需要完整源码和对应的私有数据。新一轮训练见[当前主线](../README.md)和[训练手册](TRAINING_ARCHITECTURE.md)。

## 早期基线

**实验 52 · 2026-12-28**　单张 RTX 5090 上训练 65 种体型、509 个组合。示范从 47 条补到 68 条，内层成功数从 63/256 增至 94/256。直接更新肌肉网络 64 轮后降至 84/256。学生和末轮 PPO 的原身体新站距均为 8/8，24 种新身体均为 8/144，成功的项目完全相同。保留学生，下一步验证新体型的平衡反馈和分阶段回报。[训练曲线与复验](results/family-scale-outcome.png) · [独立盲测](results/family-scale-blind.csv) · [实验记录](EXPERIMENT_TRACKER.md#实验-52--一次深蹲的体型泛化和底层-ppo) · [云端恢复](AUTODL.md)

### 上一轮对照

**2026-12-28 阶段结果**　A800 四组 PPO 已结束，已关机。正常蹲起时，学生在训练过的 16 项已全部通过。未见的 20 项中，学生通过 10 项，分类 PPO 通过 13 项。小批量和大批量分类 PPO 通过的项目相同。只换站距通过 9/10，只换体型 3/6，两者同时换 1/4。暂缓继续扩大批量，保留原学生和所有 PPO 权重。[按条件查看](results/family-a800-clean.csv) · [实验 51](EXPERIMENT_TRACKER.md#实验-51--2048-个并行人体的单次深蹲-ppo)

## 历史结果 · 固定体型和站姿

单精度网络从站立连续下蹲、起身两次，下降 403.53 和 404.91 mm，两次最低点双髋中心均低于对应膝中心，回站侧倾偏差小于 0.1°。关闭实时身体反应后失败。肌肉兴奋加入标准差 0.0015 的独立执行误差时，三个初始化各用同样八条新序列验证。单蹲均通过 8/8，两蹲均通过 4/8。身体、站姿和节奏固定。原版软耦合偏差单列报告。尚不能证明任意身材或 ATG 的控制能力。

[两蹲运动曲线](results/deep-clean-two.png) · [单蹲误差复验](results/deep-recovery-1.png) · [连续误差复验](results/deep-recovery-2.png) · [复现与回放](#复现-400-mm-的动作质量和实时反馈)

已验证的单精度权重位于 `runs/deep/chain2-full/signal7/robust/encoded/policy.pt`，同目录的 `float32.npz` 是独立复验，`movie/comparison.mp4` 对照早期与新网络的完整动作。网络接受实测仿真状态与自身记忆，输出 354 路肌肉兴奋。只在训练时读取物理示范。已有的深度口令、三次重心达标和新两次过膝使用不同权重。

**连续三次 400 mm**　原版 354 路人体，13.83 秒全程不重置。重心下降 404.26、404.25、404.93 mm 后都能起身。第三蹲躯干前倾更多，髋中心高于膝 31–34 mm，回站上身也有后仰。未达到三次过平行或 ATG。双精度网络直接通过，单精度网络补充一次真实偏差采样后也通过。MuJoCo 物理始终双精度。先用物理搜索和真实分叉响应学会动作，再检验 PPO 能否增强抗误差能力。

[三次连续曲线及几何差异](results/deep-triple.png) · [逐蹲指标](results/deep-triple.csv) · [重心分解](results/deep-triple-geometry.csv) · [两蹲预测对照](results/deep-forecast-held.csv) · [PPO 训练曲线](results/deep-ppo.png) · [同一网络的 300 和 400 mm 口令](results/deep-commands.csv)

**能力边界**　连续动作网络在同一身材和起始站姿上学习。用上一决策的身体编码预测下一步，单精度连续两蹲在每路兴奋误差标准差 0.001 的独立验证中，三个初始化分别从 0/6 提升到 6/6。更大的指令误差下，首轮单蹲 PPO 的提升在复核时大幅缩小。另一个共享权重模型能接收 300 或 400 mm 目标，中间口令未通过。下面的 120 至 200 mm 权重尚未与它合并。

[闭环曲线](results/deep-control.png) · [网络对照](results/deep-fitted.csv) · [物理搜索](results/deep-search.csv) · [噪声复验](results/deep-noise.csv) · [复现实验 23](#实验-23--400-mm-肌肉控制)

**深度口令基线**　原版 354 路人体，固定身材与站姿。一份网络从站立接收 120–200 mm 范围内任一整数口令，实测 81/81 首蹲通过，22/81 连续两次通过，9/81 连续三次通过。120、140、160、180、200 mm 五档都能不重置连续三次，最大下降 202.78 mm。200 mm 首蹲最低点髋中心仍比膝中心高约 21 厘米。210 mm 分支已单次通过，未达到全蹲。

[五档训练曲线](results/triple200-training.png) · [81 档连续测试矩阵](results/knots200-coverage.png) · [逐蹲结果](results/knots200-cycles.csv) · [所有口令](results/knots200-grid.csv)

[训练路线图](EXPERIMENT_PLAN.md) · [实验记录](EXPERIMENT_TRACKER.md) · [训练曲线](results/goal.png) · [200 mm 训练和复验图](results/course.png) · [81 档独立复验](results/goal-final.csv) · [半毫米口令](results/goal-fractional.csv) · [抗扰对照](results/goal-recovery.csv) · [监督基线](results/feedback.png)

**怎样学会加深**　把已有 120 mm 网络作为 Actor，全部解冻并加 Critic。普通逐步 PPO 维持了原有控制，但几乎没改变深度。通过真实物理回合搜索反馈权重的有效方向，清零响应幅度与曲率后，由整蹲 PPO 学习这两个系数。后续 200 mm 用额外的整蹲物理试验优化网络反馈层。推理从 533 个身体观测和一个深度口令直接输出 354 路肌肉兴奋，实时闭环，无需参考轨迹、相位或示范肌肉指令。120 至 200 mm 的这条路线没有生成新的监督肌肉序列。400 mm 单独使用了新生成的物理示范。

| 本机结果 | 同一份权重 | 可直接播放的三档对照 |
| --- | --- | --- |
| 整蹲 PPO，120 / 140 / 160 mm | `runs/depth-rl/refined/policy.pt` | `runs/depth-rl/refined/commands.mp4` |
| 初次 200 mm | `runs/depth-rl/sustained/policy.pt` | `runs/depth-rl/check200/commands.mp4` |
| 再次巩固回站，120 / 160 / 200 mm | `runs/depth-rl/center200/policy.pt` | `runs/depth-rl/grid200/commands.mp4` |
| 联合训练，81 档首蹲通过 | `runs/depth-rl/group-fixed/policy.pt` | `runs/depth-rl/group-fixed/grid/commands.mp4` |
| 120 / 140 / 160 mm 各连续三次 | `runs/depth-rl/triple160/policy.pt` | `runs/depth-rl/triple160/check/commands-x3.mp4` |
| 120 至 200 mm 每 20 mm 各连续三次 | `runs/depth-rl/triple200/policy.pt` | `runs/depth-rl/triple200/check/commands-x3.mp4` |
| 五档连续三次并保留 81 档首蹲 | `runs/depth-rl/knots200/policy.pt` | `runs/depth-rl/knots200/check/commands-x3.mp4` |

每个口令从同一物理状态独立起步，各口令内部测连续性时不重置。`commands-x3.mp4` 展示三蹲，`commands.mp4` 展示第一蹲。命令示例及预算见[复现深度训练](#复现深度训练)。

### 原 120 mm 监督基线

本机的单次与连续回放分别在 `runs/distill/verified/one/squat.mp4`、`runs/distill/verified/squat.mp4`。权重为同目录的 `student.pt`。本机使用 `../../MotionLab-CPU135-Private/venv/bin/python` 和单独安装的 MuJoCo 3.16.0。下列独立复验只从 Web 文件读取站立姿态和初始激活，完整安装方式见下文。复验不需要旧训练代码。

```bash
# 本机已有专用 3.16 包。新环境按 requirements.txt 安装后无需此目录。
export PYTHONPATH="$PWD/runs/accel-check/checked316:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c 'import mujoco as m; assert m.__version__ == "3.16.0", m.__version__'
python -m motionlab.experiments.studies feedback_eval runs/distill/verified/student.pt runs/verified/web.npz runs/recheck-120 --count 0
python -m motionlab.experiments.studies squat_replay runs/recheck-120/solo.npz runs/recheck-120/one
python -m motionlab.experiments.studies squat_replay runs/recheck-120/continuous.npz runs/recheck-120/three
```

## 工作范围

后续设计、数据处理、训练、验收和报告均在 `model-train-new/` 下开展。代码独立运行，保留原版 354 路人体资产接口、离线几何处理与物理复验方法。实验 01–12 的主网络未用旧肌肉控制标签。实验 13 单独验证能否从成功控制中学会反馈，只有离线制样入口读取原教师。原始 Web 几何用于运动学监督和训练初态。

| 位置 | 职责 |
| --- | --- |
| `motionlab/experiments/studies/_shared/conditional.py`、`motionlab/experiments/studies/commands/goal_ppo.py` | 在原监督网络上加深度口令，全网络 PPO 对照 |
| `motionlab/experiments/studies/commands/skill_policy.py`、`motionlab/experiments/studies/commands/skill_search.py`、`motionlab/experiments/studies/commands/command_ppo.py` | 整蹲反馈搜索与深度系数 PPO |
| `motionlab/experiments/studies/continuation/continuation.py` | 回站巩固、深度延伸与等步数对照 |
| `motionlab/experiments/studies/commands/command_eval.py`、`motionlab/experiments/studies/commands/command_replay.py` | 从站立独立重载、逐子步复核与同步回放 |
| `motionlab/experiments/studies/feedback/demonstrations.py`、`motionlab/experiments/studies/feedback/imitate.py` | 成对制样、学生偏差纠正、监督训练和检查点 |
| `motionlab/experiments/studies/feedback/feedback_eval.py`、`motionlab/experiments/studies/deep_squat/squat_replay.py` | 关噪声连续复验、开环对照、分项扰动和双视角回放 |
| `motionlab/body/physics.py`、`motionlab/body/omit.txt`、`motionlab/data/web.py` | 加载人体，离线 IK、几何检查、数据分组与初态 |
| `motionlab/experiments/studies/_shared/network.py`、`motionlab/experiments/studies/tracking/learn.py` | 多时距预测、神经策略、采样和预训练 |
| `motionlab/experiments/studies/_shared/environment.py`、`motionlab/experiments/studies/_shared/reward.py`、`motionlab/experiments/studies/tracking/ppo.py` | MuJoCo 闭环环境、分项奖励和在线训练 |
| `motionlab/experiments/studies/_shared/coach.py`、`motionlab/experiments/studies/_shared/exploration.py`、`motionlab/experiments/studies/coach/coach_eval.py` | 分阶段反馈、相关探索、关噪声复验与反向得分追踪 |
| `motionlab/experiments/studies/_shared/mix_plan.py`、`motionlab/experiments/studies/_shared/recipe.py`、`motionlab/experiments/studies/_shared/braking_credit.py`、`motionlab/experiments/studies/tracking/run_mix.py`、`motionlab/experiments/studies/ablation/mix_eval.py` | 组合开关、在线奖励及扰动、批量消融与独立复验 |
| `motionlab/evaluation/validation.py`、`motionlab/experiments/studies/tracking/compare.py`、`motionlab/experiments/studies/credit/intervention.py` | 无参考连续复验、同预算对照、同状态不同动作测试 |
| `motionlab/experiments/studies/tracking/report.py`、`motionlab/experiments/studies/_shared/graphics.py`、`motionlab/experiments/studies/_shared/raster.c` | 从保存的物理状态绘制 3D 回放和训练曲线 |
| `docs/results/` | 可公开的数值汇总 |
| `runs/` | 本地私有数据、模型、日志和视频，已排除出 Git |

## 本地复现

在本目录执行。新实验使用 MuJoCo 3.16.0，在独立环境安装。实验 01 至 04 及实验 05 首轮的精确复现使用 3.6.0。训练和复验的 MuJoCo 版本应一致，勿混用同一输出目录。首轮使用 Python 3.12.11 和 CPU，需有权访问 MyoFullBody 模型与三个 Web 运动学导出。已有项目环境可直接激活。新环境可用 `python -m pip install -r requirements.txt`。回放还需 C 编译器、FFmpeg 和中文字体，可用 `MOTIONLAB_FONT` 指定字体路径。

```bash
# 本机已有专用 3.16 包。新环境按 requirements.txt 安装后无需此目录。
export PYTHONPATH="$PWD/runs/accel-check/checked316:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c 'import mujoco as m; assert m.__version__ == "3.16.0", m.__version__'
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/mpl" XDG_CACHE_HOME="$PWD/runs/.cache"
mkdir -p runs/web-source
# 首次准备时从获授权的私有目录复制同名文件。本机已准备完成。
# cp "$PRIVATE/kit-squat-audit/"web-{40,60,320}.npz runs/web-source/
python -m motionlab.experiments.studies data runs/web-source runs/verified
python -m unittest discover -s tests -v
./motionlab/experiments/studies/tracking/repeat.sh 7 runs/new07
./motionlab/experiments/studies/tracking/repeat.sh 19 runs/new19
./motionlab/experiments/studies/tracking/repeat.sh 42 runs/new42
python -m motionlab.experiments.studies compare runs/new-summary runs/new07 runs/new19 runs/new42
python -m motionlab.experiments.studies intervention runs/new-summary/intervention.csv runs/new07 runs/new19 runs/new42
python -m motionlab.experiments.studies report runs/new07 runs/new07/results --goal 160
```

每个种子使用新目录。根目录是联合训练，`control/` 是随机初始化 PPO，`warm_only/` 是预训练后只做 PPO。复验默认取末次保存的策略。只读历史实验时，本轮三个种子依次在 `runs/02`、`runs/19`、`runs/42`。本机回放和曲线位于 `runs/02/results/`。

Web 文件必须含 100 Hz 的 `frequency`、与 354 路人体一致的 `joint_names`、周期闭合的 `qpos`、`jnt_type` 和首列为重心下降毫米数的 `checks`。本地生成的 `web.json` 记录来源摘要与几何验收结果。缺少数据时，纯算法测试仍可运行，物理重放测试会明确跳过。

## 可选的同帧角度奖励对照

使用包含 `reset_ref` 的新版 Web 数据。以下脚本复用前述三个种子的 `warm.pt`，两个训练分支分别保存在各自种子目录和其下的 `tracking/`。重复实验需另选空目录。默认分支保留无角度奖励的基线。混合节奏做 16 轮，单一节奏只比较六次训练共同保存的第 4 轮。在 3.6.0 上单一节奏改用 16 轮时，两个种子的角度奖励分支触发加速度异常，详见实验记录。

```bash
set -e
for group in mixed fixed; do
  option=()
  if [[ "$group" == fixed ]]; then option=(--duration 210 --updates 4); fi
  base="runs/compare-$group"
  mkdir "$base"
  for seed in 7 19 42; do
    folder="$base/$seed"
    mkdir "$folder"
    cp runs/verified/web.npz "runs/new$(printf '%02d' "$seed")/warm.pt" "$folder/"
    python -m motionlab.experiments.studies ppo "$folder" --seed "$seed" "${option[@]}"
    python -m motionlab.experiments.studies ppo "$folder" --seed "$seed" "${option[@]}" --tracking
  done
  python -m motionlab.experiments.studies compare_tracking "$base/eval" "$base"/{7,19,42} --plot
done
```

`tracking.csv` 的角度列为左右侧绝对误差均值，`hip_adduction` 和髋外展的绝对误差相同。`tracking.png` 对照 160 mm 指令下的真实角度与同一时间的参考角度。此图仅用所有种子和两组共同的有效前段。训练使用的其他深度或时长不参与这张图。

## 纯方向实验

`--direction-only` 每 10 ms 只按关节运动方向给模仿分。另有 `--direction` 同时比较方向、变化幅度和角度，`--broad-tracking` 使用较宽的角度相似度。以下命令沿用前述三个种子的 Web 初始状态和预测预训练权重，对两组使用相同的训练预算。单独做这个实验时，只需准备各组的 `web.npz` 和 `warm.pt`。

```bash
set -e
mkdir runs/direction
for seed in 7 19 42; do
  dest="runs/direction/$seed"
  mkdir "$dest"
  cp "runs/new$(printf '%02d' "$seed")/"{web.npz,warm.pt} "$dest/"
  python -m motionlab.experiments.studies ppo "$dest" --seed "$seed"
  python -m motionlab.experiments.studies ppo "$dest" --seed "$seed" --direction-only
done
python -m motionlab.experiments.studies compare_tracking runs/direction/eval runs/direction/{7,19,42} --sign-only --plot
```

五组对照另加 `--tracking`、`--broad-tracking` 和 `--direction` 三次独立训练，将比较命令中的 `--sign-only` 改为 `--all-profiles`。输出的 `tracking.csv` 为站立起步测试，`bottom.csv` 为单独从底部起步 100 和 200 ms 的测试。已保存的旧实验使用原本的物理引擎复验。私有回归测试可用 `MOTIONLAB_WRAP_CASES` 指向含原始异常状态及指令的目录。

## 训练设计与噪声诊断

[教练式反馈、四组训练对照与探索假设](EXPERIMENT_PLAN.md)已记录。对已完成的纯方向策略复验[底部肌肉短时扰动](results/bottom-pulses.csv)时，在与训练一致的 MuJoCo 环境下运行以下命令。只做局部诊断，不更新策略。输出逐条件记录与同名的 `-summary.csv` 汇总。

```bash
python -m motionlab.experiments.studies intervention runs/direction/bottom-pulses.csv runs/direction/{7,19,42} --bottom-pulses
```


## 实验 06 · 教练式反馈和探索对照

沿用同一批已验证的 3.16.0 Web 数据、预测预训练权重和纯方向组。用上节的命令生成基线，或复用已有的 `sign` 子目录。每个新组独立从对应种子的 `warm.pt` 开始。新一轮请用空目录，防止覆盖已完成的训练。

```bash
set -e
for seed in 7 19 42; do
  for arm in B C D persist matched dynamic combined joint; do
    python -m motionlab.experiments.studies ppo "runs/direction/$seed" --seed "$seed" --trial "$arm"
  done
done
python -m motionlab.experiments.studies coach_eval runs/direction/coach runs/direction/{7,19,42} \
  --arms sign B C D persist matched dynamic combined joint --replay sign D joint
```

`comparison.png` 显示各检查点的无噪声复验和最终结果。`braking.png` 对齐有效窗口内首次达到目标深度的时刻。`replay.mp4` 取首个种子、160 mm 口令下的三个真实闭环尝试，末帧停留仅供阅读。去掉 `--replay` 及后三个组名即可跳过视频生成。训练中的局部反向及 200 ms 后的结果另见 `turns.csv`。分组、量纲和判据见[实验 06 记录](EXPERIMENT_TRACKER.md)。

## 实验 07 · 提前制动与同状态分叉训练

使用与实验 06 相同的 354 路人体和三个种子的预测预训练初始权重。在本目录先执行本地复现一节的环境准备。以下只复制两个初始文件，不需要先训练实验 06 的任何对照组。

```bash
set -e
for seed in 7 19 42; do
  dest="runs/branch/$seed"
  mkdir -p "$dest"
  cp "runs/new$(printf '%02d' "$seed")/"{web.npz,warm.pt} "$dest/"
  for arm in A B C D; do
    python -m motionlab.experiments.studies ppo "$dest" --seed "$seed" --updates 32 --factorial "$arm"
  done
done
python -m motionlab.experiments.studies branch_eval runs/branch/eval runs/branch/{7,19,42}
python -m motionlab.experiments.studies branch_probe runs/branch/approach.csv runs/branch/{7,19,42}
```

`motionlab/experiments/studies/_shared/branches.py` 负责从站立实际到达的状态分叉、筛选短程样本和计算辅助模仿损失。四组在实验 07 各自的输出目录中独立运行，请勿与实验 06 同名组混用。训练后 `budget.csv` 核对在线采样和分叉步数，`forks.csv` 的 0 号是更新前的策略均值，1–8 号为探索候选，9 号为更新后的策略均值。最终复验输出 `comparison.png`、`replay.mp4` 和各项 CSV。最后一条命令只用 A 组最终权重检查探索幅度对起点和局部动作的影响，不更新网络。

## 实验 08 · 策略先下降，再分层探索

使用实验 07 中各个种子的 A 组最终权重作为共同起点。各组重新建立优化器。训练不读取留出动作。每 5 次更新核对物理预算。以下前两个命令块分别执行三组训练复验和冻结权重的独立搜索诊断。

```bash
set -e
for seed in 7 19 42; do
  dest="runs/depth/$seed"
  mkdir -p "$dest"
  cp "runs/branch/$seed/web.npz" "$dest/"
  cp "runs/branch/$seed/A/final.pt" "$dest/initial.pt"
  for arm in base first layer; do
    python -m motionlab.experiments.studies ppo "$dest" --seed "$seed" --depth "$arm" --updates 40
  done
done
python -m motionlab.experiments.studies branch_eval --depth runs/depth/eval runs/depth/{7,19,42}
```

```bash
for seed in 7 19 42; do
  python -m motionlab.experiments.studies depth "runs/depth/$seed" --seed "$seed"
done
python -m motionlab.experiments.studies search_replay runs/depth/search runs/depth/{7,19,42}
```

`eval/replay.mp4` 为最终网络独立控制，`eval/comparison.png` 为学习曲线，`levels.csv` 记录各层采样及收录结果。`search/replay.mp4` 是从站立重新积分得到的局部搜索慢放，停在首次失稳时。`search/followup.csv` 追踪每条入选反向片段结束后的结果。这些搜索没有更新网络。

## 实验 09 · 制动后的探索与恢复

沿用实验 07 的 A 组检查点与实验 08 的初始文件。实验 09 只跑本机 MuJoCo 物理搜索、独立复验和旧策略评分。无需重训 08 的三个对照组。

```bash
set -e
for seed in 7 19 42; do
  python -m motionlab.experiments.studies recovery "runs/depth/$seed" runs/recovery --seed "$seed"
done
python -m motionlab.experiments.studies recovery runs/depth/42 runs/recovery --seed 42 --timing
python -m motionlab.experiments.studies recovery_eval runs/branch runs/depth runs/recovery runs/recovery/eval
```

`--count N --shard I` 可将某个种子的起点拆成 N 份，I 从 0 到 N−1，每份运行一次。汇总前应完成全部分片和时机对照。汇总程序会检查每种方法在每个起点都完成了 8 × 16 个候选。分片会重复执行站立起点采集，不能增加分叉样本数。

`eval/recovery.png` 展示搜索预算与有效时长，`eval/recovery-motion.png` 对照重心和双脚合力。`eval/replay.mp4` 为种子 42 从站立重新执行搜索指令的 0.25 倍速慢放。三列在分叉之前完全相同，录制指令结束后由网络继续控制，首次违规后停帧。原始指令、物理状态和视频保存在本地。

## 实验 10 · 双腿共享权重与延迟结算

使用实验 07 每个种子的 `warm.pt`、`web.npz` 和 A 组最终权重进行复现校验。离线评分另需实验 09 的实际重放指令。要复跑请使用新输出目录。

```bash
set -e
dest=runs/skill
mkdir -p "$dest"
python -m motionlab.experiments.studies credit_check runs "$dest/credit.csv"
for seed in 7 19 42; do
  mkdir -p "$dest/$seed"
  cp "runs/branch/$seed/"{warm.pt,web.npz} "$dest/$seed/"
  for arm in A B C D; do
    python -m motionlab.experiments.studies ppo "$dest/$seed" --skill "$arm" --seed "$seed" --updates 32
  done
done
python -m motionlab.experiments.studies skill_eval "$dest" runs/branch "$dest/eval"
python -m motionlab.experiments.studies credit_check runs "$dest/eval/skill-credit.csv" --evaluation "$dest/eval"
```

A/B 使用原网络，C/D 使用共享腿部网络，B/D 使用延迟结算。评估时校验 A 与对应种子 07 A 的权重逐张量一致，需保持相同本机环境。训练中的 `partial_success` 可能来自中间阶段的起点。最终结果以 `skill-standing.csv` 和 `skill-pairs.csv` 为准。`skill.png` 展示训练各检查点关噪声后的 160 mm 试验，`replay.mp4` 为种子 7 的 60 mm 四组同屏慢放，首次违规即停帧。

## 实验 11 · 固定基线与逐项消融

实验 10 C 的预测预训练、全身网络、共享腿部控制、基础得分和训练数据保持不变。更新策略前先看[组合配置](../motionlab/experiments/studies/_shared/mix_plan.py)和[实验计划](EXPERIMENT_PLAN.md)。给候选加一个开关时，在 `Recipe` 和 `FEATURES` 中登记，接入实现并验证开关实际生效。系统据此生成 `full` 和每个 `no_*`。另有追加的 `pulse` 组，比较只给完整组合增加 50 ms 随机肌群脉冲后的变化。已发表实验的配置按版本保留。

在同一环境准备好实验 10 的 C 组及各个种子的预训练权重后执行以下命令。使用新目录。批处理只跳过已完成的训练，遇到未完成的同名目录会提醒检查。

```bash
set -e
python -m motionlab.experiments.studies run_mix runs/skill runs/mix --jobs 4
python -m motionlab.experiments.studies mix_eval runs/mix runs/skill runs/mix/eval
python -m motionlab.experiments.studies mix_probe runs/mix runs/skill runs/mix/eval/mix-probe.csv
```

单独诊断某一组的入口为 `python -m motionlab.experiments.studies ppo runs/mix/7 --seed 7 --mix full --updates 32`，使用已准备好 warm.pt 与 web.npz 的新输出路径。单组不能代替完整对照。每个训练目录保存 recipe.json、逐批日志、检查点和 summary.json。汇总要求预训练文件、步数、版本、起点槽位和奖励项符合设计，缺组不输出正式结论。

- `ablation.png` 展示检查点曲线和各组去掉单项后的变化。`mix-pairs.csv` 按相同种子和口令配对。
- `mix-audit.csv` 记录实际开关、各奖励总额、每批平均 KL、实际兴奋变化和按起点统计的局部反向。旧基线没有采集的字段留空。
- `mix-standing.csv` 是从站立出发的独立复验。`replay.mp4` 展示同一口令、同一种子的原 C、完整组合、去肌群配对和额外加入随机脉冲。
- `mix-probe.csv` 重放第一批在线采样并核对原始日志，统计裁剪后 50 ms 的肌肉兴奋变化。只用于确认探索实际发生，不进入训练。
- `mix-events.csv` 分开记录带噪声训练时从站立开始首次得到反向奖励的时刻，以及后续 200 ms 或更早结束时的身体状态。没有事件则不导出。新训练直接记录，早期仅有计数的日志须与同种子重放的逐次记录完全相符，耗时除外。

## 实验 12 · 分脚合力、动作进度与真实起点

所有组从对应种子的预测预训练重新开始。实验 11 的脉冲组作直接对照，实验 10 C 单列。三因素可各自开关，旧的训练入口仍可用。训练中没有新增关节限制，关噪声的独立复验不使用参考和存档。

| 开关 | 对策略学习的影响 | 训练以外的行为 |
| --- | --- | --- |
| `ground` | 用上一控制步的分脚合力替换 804 维输入中的两维局部触觉 | 复验从检查点读取同一配置，首帧按当前接触计算 |
| `progress` | 以身体实际进度决定方向与协调评分，临近目标停止提示继续下蹲 | 不提供给策略 |
| `archive` | 保存在线策略从站立真实到达的状态，用于部分环境重置后的新尝试 | 独立复验禁用分支，单独统计站立起点 |
| `--threads` | 0 使用原串行积分，正整数使用对应数量的原生工作线程 | 同一 MuJoCo 库，控制频率和子步检查不变 |

[组合表](../motionlab/experiments/studies/_shared/cycle_plan.py)中 `parent` 不启用三项修改，`ground_progress_archive` 全开。组合实验的权重带有输入配置。复用时以相同人体构建 `SharedAgent`，用 `cycle_plan.load_policy(net, path)` 加载，独立执行 `learn.assess`，交互式环境按 `Batch(..., ground=net.ground_feedback)` 配置。旧的裸权重走旧输入。

### 复现

使用前述环境和有权访问的本地数据。准备好 `runs/skill/{7,19,42}` 的 `web.npz`、`warm.pt` 及 `C` 组记录。运行原生并行需有与 MuJoCo wheel 对应的头文件、动态库和 C11 编译器。实测平台为 macOS、MuJoCo 3.16.0。显式选择并行时加载失败会报错，不会悄悄改用另一后端。

下例在新目录同一硬件上顺序测量一次完整 PPO，随后再并发跑其余组。耗时从训练函数入口算到最后一次检查点复验完成，含初始化、编译、采样、优化、写盘、权重重载和八次 160 mm 复验。另行执行的四档口令和视频渲染不计入训练时间。并发组耗时受其他任务影响。

```bash
set -e
mkdir -p runs/cycle-speed/19 runs/cycle/19 runs/cycle/eval
for target in runs/cycle-speed/19 runs/cycle/19; do
    cp runs/skill/19/web.npz runs/skill/19/warm.pt "$target/"
done
python -m motionlab.experiments.studies ppo runs/cycle-speed/19 --cycle parent --seed 19 --updates 32 --threads 0
python -m motionlab.experiments.studies ppo runs/cycle/19 --cycle parent --seed 19 --updates 32 --threads 10
python -m motionlab.experiments.studies cycle_benchmark runs/cycle-speed/19/parent runs/cycle/19/parent runs/cycle/eval/cycle-speed.csv
python -m motionlab.experiments.studies run_mix runs/skill runs/cycle --cycle --jobs 3 --threads 3
python -m motionlab.experiments.studies cycle_eval runs/cycle runs/skill runs/cycle/eval
```

批处理遇到该目录中已有的完成组时会复用并提示线程差异。要重新测速请使用新目录。`--jobs` 是同时训练的策略数，`--threads` 是每个策略的仿真线程数。想在另一进程边训练边复验，可在批处理准备好三个种子的预训练文件后，对复验命令增加 `--wait-seconds 1200`。缺少任何种子或开关、训练预算不一致、实际未使用分叉或检查点复验不一致都会阻止正式汇总。

追加的筛选组只在原路径随后仍有效 80 ms 时将存档开放给训练。单独运行并保留完整八组。

```bash
for seed in 7 19 42; do
    python -m motionlab.experiments.studies ppo "runs/cycle/$seed" --cycle screened --seed "$seed" --updates 32 --threads 3
done
python -m motionlab.experiments.studies cycle_eval runs/cycle runs/skill runs/cycle/screened-eval --screened
python -m motionlab.experiments.studies.tracking.test_tracking_native --benchmark runs/skill/7/web.npz
# 以下复核另需实验 11 在 runs/mix/eval 中的本地动作数据
python -m motionlab.experiments.studies._shared.test_phase_reference
```

`cycle-summary.csv` 是各组的站立复验，`cycle-pairs.csv` 按相同口令和种子配对。`cycle-audit.csv` 和 `cycle-archive.csv` 将训练时的站立、其他起点和分支记录分开。分支属于其他起点的子集。末批可能包含未结束分支，按总步数除以启动次数估算可用时长。可视化保存在输出目录的 `ablation.png` 和 `replay.mp4`。

## 实验 13 · 从成功制动示范训练独立肌肉网络

在本目录使用前述 MuJoCo 3.16.0 环境。需要有权使用本机原 120 mm 教师和同一人体的站姿文件。先用含推力的教师数据训练一个收集偏差用的学生，再与教师交替控制采集纠正数据。最终网络从对应随机种子重新训练。请使用空输出目录。下列命令复现视频中的种子 7，另两份网络只需用种子 19、42 重复最后一次训练及复验，三份共用相同纠正数据。

```bash
set -e
# 本机已有专用 3.16 包。新环境按 requirements.txt 安装后无需此目录。
export PYTHONPATH="$PWD/runs/accel-check/checked316:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c 'import mujoco as m; assert m.__version__ == "3.16.0", m.__version__'
root=runs/replicate-13
private=../../MotionLab-CPU135-Private
teacher="$private/kit-squat-training/verified/policy.npz"
web=runs/verified/web.npz
make_trials() {
  PYTHONPATH="$PYTHONPATH:../model-training/scripts:$private/ppo" \
    python -m motionlab.experiments.studies demonstrations "$teacher" "$web" "$@"
}
make_trials "$root/push" --push
python -m motionlab.experiments.studies imitate "$root/push" "$root/collector" --seed 7
make_trials "$root/repair" --student "$root/collector/18000.pt"
python -m motionlab.experiments.studies imitate "$root/repair" "$root/student" --mix pairs --seed 7
python -m motionlab.experiments.studies feedback_eval "$root/student/18000.pt" "$web" "$root/eval" \
  --count 96 --seed 884203 --contrast --stress 32
python -m motionlab.experiments.studies squat_replay "$root/eval/solo.npz" "$root/one"
python -m motionlab.experiments.studies squat_replay "$root/eval/continuous.npz" "$root/three"
```

- 教师制样只需 `make_trials "$root/teacher-only"`。对这批数据分别用 `--mix clean`、`--mix mixed`、`--mix pairs`、`--mix pairs --mode delta`。加推力的教师组即上面的 `push`，不同种子共用同一批数据。
- 带水平扰动的纠错组用 `make_trials "$root/repair-push" --push --student "$root/collector/18000.pt"`。两批纠错数据各用 `--mix mixed` 和 `--mix pairs`，只改变差分损失开关。核对 `config.json` 中的分组、源种子、样本数和训练步数。
- `feedback_eval.py` 默认复验连续三次和第一批 32 个随机肌肉扰动，`--count 0 --reps 10` 做连续十次挑战。每次用独立输出目录。首蹲复验在旁边有同名 NPZ 时逐项核验。无扰动、加兴奋误差、盲放肌肉指令与水平推力各自独立，首个失败后不再累计连续次数。所有回放均从已保存的仿真状态绘制，渲染不会再调用策略。


## 复现深度训练

使用相同的 MuJoCo 3.16.0、原版 354 路资源和实验 13 已验证的本地文件。训练入口拒绝覆盖现有输出目录。下面以新的本地目录复验种子 7。需要全量对照时再分别用 19、42 的同名种子权重重复。原始训练使用本地 CPU，未调用付费服务器。

```bash
web=runs/verified/web.npz
root=runs/reproduce-depth
seed=7
bc=runs/distill/paired/$seed-no-push/18000.pt
for arm in A B C; do
  python -m motionlab.experiments.studies goal_ppo "$web" "$bc" "$root/abc/$seed-$arm" --arm "$arm" --seed "$seed"
done
python -m motionlab.experiments.studies skill_search "$web" "$root/abc/$seed-C/24.pt" "$root/fit/$seed" --seed "$seed"
python -m motionlab.experiments.studies command_ppo "$web" "$root/fit/$seed/expand.pt" "$root/latent" --seed "$seed" --threads 4
python -m motionlab.experiments.studies command_ppo "$web" "$root/latent/policy.pt" "$root/refined" --seed 8 --threads 4 --steps 32 --resume
python -m motionlab.experiments.studies command_eval "$web" "$root/refined/policy.pt" "$root/verified" --goals 120 140 160 125 130 135 145 150 155 --count 32 --noise-goals 120 140 160 --blind
python -m motionlab.experiments.studies command_replay "$root/verified"
```

- 只复验现有成品时，将 `root` 换为 `runs/depth-rl`，只执行最后两条，把其中的 `$root/verified` 改为全新目录。
- `goal_ppo.py --arm C --recipe base` 复现未加组合的比较组。`--without` 可以单独移除 direction、coordination、descent、early、brake、rise、balance、muscle、expert、correction、pulse、pair、dynamic、memory 或 phase。其他开关保持不变，物理判定始终不变。
- `skill_search.py` 的 `expand.pt` 是整蹲 PPO 的训练起点。`policy.pt` 是另用 21 次回合校准曲率的对照。两种来源不能混用。模型搜索用 `--skip` 分别去掉 gate、arms、modes、trust、limit、return 或 balance。整蹲 PPO 可以通过 `--skip` 去掉曲率、回站、余量或命中奖励。
- `command_eval.py` 每个口令只从站立启动一次计分试验，首蹲失败时不把后续成功计入。另 32 次独立误差试验采用种子 81379。`--blind` 追加同一噪声下的盲放对照。每次测试保留权重 SHA-256、原始复验、连续计分及扰动结果。视频只读取复验状态。
- `python -m motionlab.experiments.studies command_report runs/depth-rl docs/results` 从实验目录重算数值表和图。曲线和汇总仅包含数值，不含肌肉兴奋序列。单一的训练片段不能代替整段闭环复验。


### 延伸至 200 mm

用前述 `root` 的整蹲 PPO 检查点。只播放或验证本机已经训练好的网络时，直接把最后两条命令的检查点换为 `runs/depth-rl/sustained/policy.pt`，测试结果写入新目录。复验会保留数值和原始状态，渲染拒绝首蹲不达标的轨迹。

```bash
python -m motionlab.experiments.studies continuation "$web" "$root/refined/policy.pt" "$root/hold-proof" 160 160 --mode hold --threads 5 --steps 14
python -m motionlab.experiments.studies continuation "$web" "$root/hold-proof/policy.pt" "$root/advance-proof" 160 200 --mode advance --threads 5 --steps 14
python -m motionlab.experiments.studies command_eval "$web" "$root/advance-proof/policy.pt" "$root/check200" --reps 3 --goals 120 125 130 135 140 145 150 155 160 165 170 175 180 185 190 195 200
python -m motionlab.experiments.studies command_replay "$root/check200" --goals 120 160 200
```

- 同预算回站消融从同一个 `refined/policy.pt` 重跑第一条，指定独立输出和 `--budget-from "$root/hold-proof/log.jsonl"`，分别追加 `--skip state`、`--skip posture`、`--skip symmetry` 或 `--no-repair`。重复高层 PPO 消融时前后两程必须使用相同的 `--skip` 选择。
- 分别给各检查点执行 `command_eval.py`，追加 `--goals 160 --reps 1 --count 64 --seed 111017` 复验留出的兴奋扰动。根目录现有的完整分支可由 `python -m motionlab.experiments.studies course_report runs/depth-rl docs/results` 重新汇总。独立训练日志保留每轮实际物理步数。

再做一次回站优化并检查插值。以下两套验证的检查点校验和必须完全一致。第一套每档运行三次，第二套只用于补齐未测的首蹲。

```bash
python -m motionlab.experiments.studies continuation "$web" "$root/advance-proof/policy.pt" "$root/center200" 200 200 --mode hold --threads 4 --steps 14
python -m motionlab.experiments.studies command_eval "$web" "$root/center200/policy.pt" "$root/grid200" --reps 3 --goals $(seq 120 5 200)
python -m motionlab.experiments.studies command_replay "$root/grid200" --goals 120 160 200
python -m motionlab.experiments.studies command_eval "$web" "$root/center200/policy.pt" "$root/extra200" --reps 1 --goals $(seq 120 200 | awk '$1 % 5 != 0')
```

共同更新最后一层的 96 个参数，再用同一份权重逐一复验。每条命令使用新输出目录。若已有权重，从第一条 `command_eval.py` 开始即可。

```bash
trial="$root/group-fixed"
python -m motionlab.experiments.studies robust_skill "$web" "$root/center200/policy.pt" "$trial" --steps 4 --fixed --seed 7 --threads 5
python -m motionlab.experiments.studies command_eval "$web" "$trial/policy.pt" "$trial/grid" --reps 3 --goals $(seq 120 5 200)
python -m motionlab.experiments.studies command_eval "$web" "$trial/policy.pt" "$trial/extra" --reps 1 --goals $(seq 120 200 | awk '$1 % 5 != 0')
python -m motionlab.experiments.studies command_eval "$web" "$trial/policy.pt" "$trial/decimal" --reps 1 --goals $(seq 180.5 1 199.5) 180 200 --noise-goals 180 200 --count 32 --seed 111017
python -m motionlab.experiments.studies command_replay "$trial/grid" --goals 120 160 200
```

联合训练的分层随机对照去掉 `--fixed`。仅更新两个系数时改用 `command_ppo.py`，相同的三个路径参数，另加 `--last --steps 16 --pairs 2 --seed 7 --threads 3`，固定口令再加 `--fixed-commands`。每组在独立的 `serial` 子目录复验 `--reps 1 --goals $(seq 180 200)`。抗误差试验以联合训练权重为起点，使用 `robust_skill.py --seed 11 --steps 8 --fixed --threads 5`，分别开关 `--upper` 和 `--errors`。详见实验 17。

本机完整对照的汇总命令如下。只重放单个试验无需补跑其他分支。

```bash
python -m motionlab.experiments.studies command_report runs/depth-rl docs/results
python -m motionlab.experiments.studies course_report runs/depth-rl docs/results --matrix check200 grid200
python -m motionlab.experiments.studies course_plot runs/depth-rl docs/results
```

### 连续蹲起训练与独立复验

下列命令从实验 17 的联合权重继续，使用新目录。每段只学一组根据实时身体状态激活的反馈权重。训练时用上一蹲成功过程给运动打分，推理时没有动作参考、计数器、时钟或示范查询。已有 `triple200/policy.pt` 时可以直接复验。

```bash
web=runs/verified/web.npz
root=runs/depth-rl
windows=(65 65 100 115 130 145 175 200 225 261 261 261)
start="$root/group-fixed/policy.pt"
for goal in 140 160 180 200; do
    python -m motionlab.experiments.studies successor "$web" "$start" "$root/recur$goal" "$goal" "${windows[@]}" --band 20
    python -m motionlab.experiments.studies successor "$web" "$root/recur$goal/policy.pt" "$root/triple$goal" "$goal" "${windows[@]}" --band 20 --periods 2
    start="$root/triple$goal/policy.pt"
done
```

每条命令最后都会重新加载权重，从站立开始运行三次。下一段训练前要确认上一段实际连续通过要求的次数。单次重放与整段验证使用同一物理模型。独立目录下的原始动作只保留在本机。

```bash
out=runs/depth-rl/triple200
python -m motionlab.experiments.studies command_eval runs/verified/web.npz "$out/policy.pt" "$out/check" --reps 3 --goals 120 140 160 180 200
python -m motionlab.experiments.studies command_eval runs/verified/web.npz "$out/policy.pt" "$out/other" --reps 3 --goals $(seq 120 200 | awk '$1 % 20 != 0')
python -m motionlab.experiments.studies command_replay "$out/check" --goals 120 160 200 --reps 3
python -m motionlab.experiments.studies successor_report runs/depth-rl docs/results --name triple200
python -m motionlab.experiments.studies successor_plot runs/depth-rl docs/results triple200
```

对照从同一份起始权重运行第一组 140 mm 训练，输出到 `runs/depth-rl/repeat-ablation/<组名>`。完整组为 `full`，其他组分别追加 `--omit position`、`velocity`、`joints`、`posture`、`loads`、`tracking`、`progress`、`repair` 中的一项。加深口令另用 `--advance-from 200`，此时从站立开始，关闭 `--band`，不从上一蹲的分支开始。

### 连续控制的口令间隔与加深对照

`skill_policy.py` 可以在保持中心训练口令及已有肌肉参数的情况下，比较相邻节点间的响应范围。也可以合并同一底层策略上分别学习的更深口令与衔接修正。程序逐张量核对共同权重、响应区间和端点。合并后只加载一个网络，必须重新独立评估中间口令。

```bash
D=runs/depth-rl
web=runs/verified/web.npz
python -m motionlab.experiments.studies skill_policy "$D/triple200/policy.pt" "$D/knots200" --spacing 200 10
python -m motionlab.experiments.studies command_eval "$web" "$D/knots200/policy.pt" "$D/knots200/check" --goals 120 140 160 180 200 --reps 3
python -m motionlab.experiments.studies command_eval "$web" "$D/knots200/policy.pt" "$D/knots200/other" --goals $(seq 120 200 | awk '$1 % 20 != 0') --reps 3
python -m motionlab.experiments.studies successor_report "$D" docs/results --name knots200
python -m motionlab.experiments.studies successor_plot "$D" docs/results knots200
long=(52 65 75 87 100 108 120 140 160 185 207 228 261 261 261)
python -m motionlab.experiments.studies successor "$web" "$D/group-fixed/policy.pt" "$D/growth220" 220 "${long[@]}" --advance-from 200 --probe .003 --units 8
python -m motionlab.experiments.studies skill_policy "$D/knots200/policy.pt" "$D/merged220" --extension "$D/growth220/policy.pt"
python -m motionlab.experiments.studies command_eval "$web" "$D/merged220/policy.pt" "$D/merged220/window" --goals $(seq 201 220) --reps 1
```

加深对照复用 `growth220` 的起始权重、预算及参数，新目录分别打开 `--web-coord runs/web-source`、`--toes` 和两者，另一组分别打开 `--anticipate`、`--center` 和两者。另测 `--rebase` 的影响。未启用参数的物理行为与基线一致。若终点未达到目标，但在双脚稳定承重下完整返回站立，允许在相同目标上继续优化。例 `--advance-from 220` 加 220 mm 口令。使用 5 个状态特征、步长探测 .0005、窗口 118 138 160 185 211 236 261 261 261，按 `--focus` 和 `--rebase` 做四组对照。只拟合状态特征和优化激活网络，不从失败片段提取兴奋标签。

### 邻近口令与 210 mm 之后的探索

复用上文 `D`、`web`、`long` 和 `windows`。运行四个中间档对照并汇总全部已完成的物理试验。

```bash
for arm in middle pooled varying all; do
    flags=()
    case "$arm" in pooled|all) flags+=(--pool) ;; esac
    case "$arm" in varying|all) flags+=(--vary) ;; esac
    out="$D/neighborhood/130-$arm"
    python -m motionlab.experiments.studies successor "$web" "$D/knots200/policy.pt" "$out" 130 "${windows[@]}" --band 10 --span 5 "${flags[@]}"
    python -m motionlab.experiments.studies command_eval "$web" "$out/policy.pt" "$out/check" --goals 130 125 135 122 138 127 133 129 131 --reps 3
done
python -m motionlab.experiments.studies successor "$web" "$D/group-fixed/policy.pt" "$D/increase/to210" 210 "${long[@]}" --advance-from 200 --probe .003 --units 8
python -m motionlab.experiments.studies successor_report "$D" docs/results --name knots200
```

从 `increase/to210` 开始，将口令改成 220，使用 `--advance-from 210` 和同一长窗口。上身平衡对照分别额外传入 `--reach-web runs/web-source --reach arms`、`torso`、`both` 或全关。使用短预算时以 6 个 261 步替代长窗口，设置 `--units 5 --probe .0005`，对比 `--focus` 和 `--responsive` 的四种组合。在 210 mm 原口令下先训练关节余量时，只对比是否加入 `--prepare-for 220`。上述实验均不得用投影或预测替换真实仿真。

## 实验 23 · 400 mm 肌肉控制

依赖前面安装的 MuJoCo 3.16.0、原版人体、Web 的 320 mm 数据和验证过的站立状态。所有命令都在 `model-train-new` 中执行。以下以新目录开始。不同平台的浮点与接触求解可能导致结果变化，每次生成的数据和每次载入的权重都需要独立复验。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=runs/reproduce400
w=runs/verified/web.npz
mkdir -p "$d/results"
python -m motionlab.experiments.studies deep_reference "$w" runs/web-source "$d/smooth.npz" --smooth --freq 1
python -m motionlab.experiments.studies deep_search "$w" "$d/smooth.npz" "$d/precise" --duration 400 --hold 61 --threads 6 \
  --inverse --refresh --shear --spatial --bounded --precision
python -m motionlab.experiments.studies deep_audit "$w" "$d/results/search.csv" "$d/precise" --save
python -m motionlab.experiments.studies deep_feedback "$w" collect "$d/precise/serial.npz" "$d/responses" --block 4 --history 5 --probe .001
python -m motionlab.experiments.studies deep_feedback "$w" train "$d/responses" "$d/training-1" --width 512 --modes nominal flat feedback
python -m motionlab.experiments.studies deep_feedback "$w" train "$d/responses" "$d/learner" --width 192 --modes responsive gated
python -m motionlab.experiments.studies deep_feedback "$w" train "$d/responses" "$d/encoder" --width 192 --modes encoded encoded_flat
python -m motionlab.experiments.studies deep_evaluate "$w" "$d/results/deep-fitted.csv" \
  "$d/training-1"/{nominal,flat,feedback} "$d/learner"/{gated,responsive} "$d/encoder"/{encoded_flat,encoded} --save
python -m motionlab.experiments.studies deep_evaluate "$w" "$d/results/deep-noise.csv" "$d/encoder/encoded" --precisions float32 --levels 1e-7 1e-6 1e-5 1e-4 1e-3
python -m motionlab.experiments.studies deep_report "$d/smooth.npz" "$d/encoder/encoded/float32.npz" "$d/results"
python -m motionlab.experiments.studies squat_replay "$d/encoder/encoded/float32.npz" "$d/movie" --goal 400 --source network
```

**复验已有权重。** 本机首个单精度版本在 `runs/deep/encoder/encoded/policy.pt`。独立复验只需要站姿、物理人体与网络，不读取搜索动作或扰动样本。早期权重的元数据在上层目录的 `config.json`。只回放离线物理搜索结果时，必须将 `--source` 设置为 `search`。中途退出或违反安全条件的轨迹不能剪成成功动作。

**复现实验对照。** 物理搜索各开关见 [对照表](results/deep-search.csv)。关闭 `--inverse` 时也关闭依赖它的 `--refresh` 和 `--shear`。初始激活提议组指定 `--cap 120`。把同一组结果目录交给 `deep_audit.py`，传 `--common 120` 统一比较前 120 个控制步花费的物理搜索量。更长共同窗口见 [200 步](results/deep-stance.csv) 和 [240 步](results/deep-centres.csv)。单独测试 2 秒运动用 `--duration 200`。物理步数为每 10 ms 一步，每步积分五次。独立评测和各分支消耗分开记录。

**部署边界。** 训练阶段从物理分叉学习短时状态响应，并离线拟合误差反馈。控制时只通过当前姿态、速度和激活推理，不读取理想姿势、相位、预存兴奋表或目标关节力矩。不把示范成功率视为网络的泛化率。每一份权重都需要关掉探索，从初始站姿自主完成全部 461 个控制步。

本机另存正确处理双向试探余量的权重 `runs/deep/interior/encoded/policy.pt` 和[数值复验](results/deep-interior.csv)。该版本的单精度回放为 `runs/deep/interior/encoded/movie/squat.mp4`。按以下命令训练与复验。

```bash
python -m motionlab.experiments.studies deep_feedback "$w" collect "$d/precise/serial.npz" "$d/two-sided" --interior
python -m motionlab.experiments.studies deep_feedback "$w" train "$d/two-sided" "$d/interior" --width 192 --modes encoded encoded_flat
python -m motionlab.experiments.studies deep_evaluate "$w" "$d/results/deep-interior.csv" "$d/interior/encoded" --precisions float32 --levels 0 1e-7 1e-6 1e-5 1e-4 1e-3 --save
python -m motionlab.experiments.studies squat_replay "$d/interior/encoded/float32.npz" "$d/interior/movie" --goal 400 --source network
```

复现频率对照时，不传 `--interior`，两组分别指定 `--block 2` 和 `--block 4`，其余采集参数都维持 `--history 10 --probe .001`。训练采用 `--width 320 --joint-code --modes encoded`，配对打开或关闭 `--locality`。每组另测 `encoded_flat` 的无纠偏版本。对照使用 `--seeds 88 --precisions float32 --levels 0 1e-6 1e-5 1e-4 .001`。

## 实验 24 至 30 · 400 mm 连续控制与强化学习

延续上节的 `$w`、`$d`、`$d/precise/serial.npz` 和 `$d/two-sided`，命令中输出目录须为新目录。每个阶段先用 `deep_audit.py` 从站立独立复演。任何不达标的动作均不能进入反馈训练。训练使用实际状态的分叉副本，计分一次跑完。回放只读取已复验的身体状态。

### 复现单次网络的两轮纠错数据

```bash
python -m motionlab.experiments.studies deep_visits "$w" "$d/two-sided" "$d/interior/encoded/policy.pt" "$d/v1" --seed 239
python -m motionlab.experiments.studies deep_feedback "$w" train "$d/two-sided" "$d/one1" --width 192 --modes encoded \
  --visits "$d/v1" --adapt-encoder --adapt-transition
python -m motionlab.experiments.studies deep_visits "$w" "$d/two-sided" "$d/one1/encoded/policy.pt" "$d/v2" --seed 541 --low .0001 --high .002
python -m motionlab.experiments.studies deep_feedback "$w" train "$d/two-sided" "$d/one2" --width 192 --modes encoded \
  --visits "$d/v1" "$d/v2" --adapt-encoder --adapt-transition
python -m motionlab.experiments.studies deep_evaluate "$w" "$d/results/one2.csv" "$d/one2/encoded" --precisions float32 \
  --levels 0 .0001 .001 --seeds 123 543 667 1009 1303 1571 3319 6931 8327 9601
```

四组消融共用相同采集文件，训练时分别保留两项、去掉 `--adapt-encoder`、去掉 `--adapt-transition` 或两者都去掉。两项分别学习抵抗身体特征误差和估计短程动力学，不拿失败操作当作正确肌肉兴奋。报告分开统计采样、独立复验和 PPO 步数。

### 复现连续蹲起

```bash
search=(--inverse --shear --refresh --spatial --bounded --precision)
python -m motionlab.experiments.studies deep_search "$w" "$d/smooth.npz" "$d/second" "${search[@]}" --prefix "$d/precise/serial.npz"
python -m motionlab.experiments.studies deep_audit "$w" "$d/results/second.csv" "$d/second" --save
python -m motionlab.experiments.studies deep_search "$w" "$d/smooth.npz" "$d/third" "${search[@]}" --balance --band-scale --prefix "$d/second/serial.npz"
python -m motionlab.experiments.studies deep_audit "$w" "$d/results/third.csv" "$d/third" --save
p="$d/second"
width=384
python -m motionlab.experiments.studies deep_feedback "$w" collect "$p/serial.npz" "$p/interior" --interior
python -m motionlab.experiments.studies deep_feedback "$w" train "$p/interior" "$p/actor" --width "$width" --joint-code --modes encoded encoded_flat
python -m motionlab.experiments.studies deep_evaluate "$w" "$d/results/initial.csv" "$p/actor/encoded" "$p/actor/encoded_flat" --save
python -m motionlab.experiments.studies deep_visits "$w" "$p/interior" "$p/actor/encoded/policy.pt" "$p/v1" --seed 239
python -m motionlab.experiments.studies deep_feedback "$w" train "$p/interior" "$p/round1" --width "$width" --joint-code \
  --modes encoded --visits "$p/v1" --adapt-encoder --adapt-transition
python -m motionlab.experiments.studies deep_visits "$w" "$p/interior" "$p/round1/encoded/policy.pt" "$p/v2" --seed 541 --low .0001 --high .002
python -m motionlab.experiments.studies deep_feedback "$w" train "$p/interior" "$p/final" --width "$width" --joint-code \
  --modes encoded encoded_flat --visits "$p/v1" "$p/v2" --adapt-encoder --adapt-transition --predictive
python -m motionlab.experiments.studies deep_evaluate "$w" "$d/results/continuous.csv" "$p/final/encoded" --precisions float32 \
  --levels 0 .0001 .001 --seeds 1117 2251 3229 4657 5807 6337 --save
python -m motionlab.experiments.studies deep_summary repeated "$p/final/encoded/float32.npz" "$d/results/continuous-curve"
python -m motionlab.experiments.studies squat_replay "$p/final/encoded/float32.npz" "$p/movie" --goal 400
```

复现三蹲时使用 `p="$d/third"` 与 `width=512`，另选独立结果文件名。第二次与第三次都重跑前面已经验证的肌肉指令，在到达的物理状态继续搜索。完整网络验收只在起步时初始化。训练的 `--predictive` 让上一决策时的身体编码预测当前编码，`--lagged` 额外读取上一决策的实际身体，`--whiten` 用实测偏差协方差改变编码特征。这些都是可单独移除的消融项。关闭实时纠偏用 `encoded_flat`。使用 `--save-noisy` 时保留误差强度和种子对应的完整仿真，以相同的 `--noise` 值渲染。

### 深度口令与 400 mm 单蹲 PPO

```bash
python -m motionlab.experiments.studies deep_reference "$w" runs/web-source "$d/portion300.npz" --goal 300 --source "$d/smooth.npz" --freq 1
python -m motionlab.experiments.studies deep_search "$w" "$d/portion300.npz" "$d/common300" "${search[@]}"
python -m motionlab.experiments.studies deep_audit "$w" "$d/results/common300.csv" "$d/common300" --save
python -m motionlab.experiments.studies deep_feedback "$w" collect "$d/common300/serial.npz" "$d/common300/interior" --goal 300 --interior
python -m motionlab.experiments.studies deep_commands train "$d/common300/interior" "$d/two-sided" "$d/shared"
python -m motionlab.experiments.studies deep_commands verify "$w" "$d/shared/policy.pt" "$d/results/shared.csv" --goals 400 300 301 325 350 375 399
rl="$d/rl"
seeds=(1117 2251 3229 4657 5807 6337)
for s in 7 19 42; do
  for interval in episode window; do
    for axis in scalar vector; do
      opts=()
      if [[ "$axis" == scalar ]]; then opts+=(--scalar); fi
      if [[ "$interval" == episode ]]; then opts+=(--episode); fi
      python -m motionlab.experiments.studies deep_ppo "$w" train "$d/one2/encoded/policy.pt" "$d/two-sided" "$rl/$s-$interval-$axis" \
        --updates 16 --pairs 8 --seed "$s" --threads 5 "${opts[@]}"
    done
  done
  python -m motionlab.experiments.studies deep_ppo "$w" verify "$rl/test-$s.csv" "$rl/$s-"{episode,window}-{scalar,vector}/policy.pt --seeds "${seeds[@]}"
done
python -m motionlab.experiments.studies deep_ppo "$w" verify "$rl/starting.csv" "$rl/7-episode-scalar/policy.pt" --baseline --seeds "${seeds[@]}"
python -m motionlab.experiments.studies deep_summary ppo "$rl" "$d/results"
```

以上命令用 Bash 数组。PPO 对数概率在兴奋解码之前计算。策略学的是整蹲或每 160 ms 的反馈调节，使用真实 MuJoCo 控制步和整蹲回报。基础反馈网络保持不变。每次载入先验证零更新时发力和所有身体状态逐元素一致。独立结果只查最后权重，原策略单列。表中有效步截到首次物理违例前，训练预算包含之后的填充步。训练批次通过率用于观察趋势，最终成绩以独立高频验收为准。

独立复核使用原来的 4 × 3 份最终权重。生成新增误差复核后重新运行上一节的制图命令，右下角面板将显示更换误差流的效果。

```bash
extra=(17183 18181 18419 19213 20233 22307 23911 25391 27017 28057 29101 31013)
python -m motionlab.experiments.studies deep_ppo "$w" verify "$rl/extra-baseline.csv" "$rl/7-episode-scalar/policy.pt" --baseline --levels .0015 --seeds "${extra[@]}"
for s in 7 19 42; do
  python -m motionlab.experiments.studies deep_ppo "$w" verify "$rl/extra-$s.csv" "$rl/$s-"{episode,window}-{scalar,vector}/policy.pt --levels .0015 --seeds "${extra[@]}"
done
python -m motionlab.experiments.studies deep_summary ppo "$rl" "$d/results"
```

本机三次连续回放在 `runs/deep/third-band/actor/encoded/movie/squat.mp4`，权重为上一级的 `policy.pt`。同路径下的 `serial.npz` 来自网络重载后的仿真。独立复验的两种精度分别保存在 `float64.npz` 和 `float32.npz`。初始单精度失败的情况与再次训练后的 `runs/deep/third-band/round1/encoded/float32.npz` 分开保存。只提交训练程序、公开统计和图表，私有模型、分叉数据、权重和视频保留在本机。

### 复现实验 31 的预测网络和 PPO 对照

先完成上面的两轮偏差采集和原始 PPO。校验时各组都读取最后一份权重。以下命令中的三个数组分别为初次、第二次和最后一次复核的肌肉指令误差种子。初次和第二次用实验 27 的原序列。

```bash
f="$d/rlforecast"
initial=(1117 2251 3229 4657 5807 6337)
extra=(17183 18181 18419 19213 20233 22307 23911 25391 27017 28057 29101 31013)
held=(32359 33403 34487 35617 36901 37799 39019 41113 42227 43867 45083 46901)
python -m motionlab.experiments.studies deep_feedback "$w" train "$d/two-sided" "$f/actor" --width 192 --modes encoded \
  --visits "$d/v1" "$d/v2" --adapt-encoder --adapt-transition --predictive
python -m motionlab.experiments.studies deep_evaluate "$w" "$f/original.csv" "$f/actor/encoded" --precisions float32 \
  --levels 0 .001 .00125 .0015 --seeds "${initial[@]}" --save
python -m motionlab.experiments.studies deep_evaluate "$w" "$f/extended.csv" "$f/actor/encoded" --precisions float32 --levels .0015 --seeds "${extra[@]}"
for s in 7 19 42; do
  python -m motionlab.experiments.studies deep_ppo "$w" train "$f/actor/encoded/policy.pt" "$d/two-sided" "$f/$s-window-scalar" \
    --seed "$s" --threads 5 --updates 16 --pairs 8 --scalar
done
python -m motionlab.experiments.studies deep_ppo "$w" verify "$f/matched.csv" "$f"/{7,19,42}-window-scalar/policy.pt --seeds "${initial[@]}"
python -m motionlab.experiments.studies deep_ppo "$w" verify "$f/extra.csv" "$f"/{7,19,42}-window-scalar/policy.pt --levels .0015 --seeds "${extra[@]}"
for a in rl rlforecast; do
  python -m motionlab.experiments.studies deep_ppo "$w" verify "$f/$a-control.csv" "$d/$a/7-window-scalar/policy.pt" --baseline --levels .0015 --seeds "${held[@]}"
  python -m motionlab.experiments.studies deep_ppo "$w" verify "$f/$a-new.csv" "$d/$a"/{7,19,42}-window-scalar/policy.pt --levels .0015 --seeds "${held[@]}"
done
```

[曲线及复验结果](results/deep-paired.png)将单蹲的 PPO 和三蹲的独立预测消融分开。复现三蹲消融时，沿用上面第三蹲的分叉、两轮纠错数据、宽度 512 和 `--joint-code`，分别在种子 7、19、42 下打开和关闭 `--predictive`。单精度的验收使用 `--levels 0 .001 --seeds 7919 8461 9847 11279 13591 16127`。每条序列只计一次，未完成第三蹲的回合计失败。用本机实验目录重新生成对照图的命令为 `python -m motionlab.experiments.studies deep_compare runs/deep docs/results`。

## 复现 400 mm 的动作质量和实时反馈

复用实验 23 的环境、`d`、`w` 和已生成的 `smooth.npz`。以下在新目录生成前两蹲，每次计算都从同一原始站立状态出发，沿用上一蹲的真实发力和连续物理状态。

```bash
flags=(--inverse --shear --refresh --spatial --bounded --precision --balance --band-scale --geometry --upper --threads 4)
prefix=()
for run in body1-full chain2-full chain3-full; do
  python -m motionlab.experiments.studies deep_search "$w" "$d/smooth.npz" "$d/$run" "${flags[@]}" "${prefix[@]}"
  python -m motionlab.experiments.studies deep_audit "$w" "$d/results/$run.csv" "$d/$run" --save
  prefix=(--prefix "$d/$run/serial.npz")
done
for run in body1-full chain2-full; do
  python -m motionlab.experiments.studies deep_recovery "$w" "$d/$run/serial.npz" "$d/$run/recovery" --threads 4
done
p="$d/chain2-full/recovery/signal7/robust/encoded"
python -m motionlab.experiments.studies deep_summary repeated "$p/float32.npz" "$d/results/two"
python -m motionlab.experiments.studies squat_replay "$p/float32.npz" "$p/movie" --goal 400 --source network
```

`deep_recovery.py` 要求每次都已独立通过 400–405 mm、回站与双髋过膝。它整合原有的双向响应采集、两轮偏差观测、三种拟合与三个初始化、单精度闭环和实时反馈消融。单次、两次和三次的宽度分别为 192、384、512。组间共享全部物理训练数据。每轮按整条误差序列留出。运行 `python -m motionlab.experiments.studies deep_compare "$d/chain2-full/recovery" "$d/results" --recovery` 可仅重算报表。查看本机早先逐组执行的实验时，直接使用 `runs/deep/body1-full` 或 `runs/deep/chain2-full` 作输入。

第三次属于精度失败对照。以下只用于复现搜索，没有通过独立验收的候选禁止进入反馈训练。

```bash
prefix=(--prefix "$d/chain2-full/serial.npz")
original="$d/chain3-full"
for axis in none depth hips both; do
  dst="$d/refit-$axis"
  python -m motionlab.experiments.studies deep_search "$w" "$d/smooth.npz" "$dst" "${flags[@]}" "${prefix[@]}" --calibration "$original" --correction "$axis"
  python -m motionlab.experiments.studies deep_audit "$w" "$d/results/refit-$axis.csv" "$dst" --save
done
python -m motionlab.experiments.studies deep_refine measure "$w" "$original" "$d/whole3"
python -m motionlab.experiments.studies deep_refine solve "$w" "$original" "$d/whole3" "$d/smooth.npz" "$d/optimized3"
python -m motionlab.experiments.studies deep_refine solve "$w" "$original" "$d/whole3" "$d/smooth.npz" "$d/anchored3" --stability
for axis in none depth hips both; do
  python -m motionlab.experiments.studies deep_search "$w" "$d/smooth.npz" "$d/learn3-$axis" "${flags[@]}" "${prefix[@]}" --calibration "$original" --correction "$axis" --responses "$d"/refit-{depth,hips,both}
done
python -m motionlab.experiments.studies deep_audit "$w" "$d/results/response.csv" "$d"/learn3-{none,depth,hips,both} --common 240 --save
```

实验 37 的两个开关是使用 `--previous-proposal` 取代 `--inverse --shear`，以及加上 `--relative`。实验 38 的参考由 `python -m motionlab.experiments.studies deep_reference "$w" runs/web-source "$d/after2.npz" --smooth --freq 1 --after "$d/chain2-full/serial.npz"` 得到。保留原 `smooth.npz` 做逆动力学初值，分别增加 `--stance-origin` 与 `--stance-shape "$d/after2.npz"`。实验 39 恢复原始参考，增加 `--task depth`、`--task hips` 或 `--task both`。实验 37 至 39 的对照分别从原始参数开始，不继承前一项失败的外推。

实验 40 复用两蹲网络，保留完整低层控制并用 PPO 学习对其反馈的调节。单次 / 连续的控制时钟和神经网络历史在采样与复验时都一致。验证两种精度时只改变神经网络精度，仿真始终使用双精度。

```bash
r="$d/chain2-full/recovery"
for seed in 7 19 42; do
  for arm in scalar vector; do
    kind=()
    if [[ "$arm" == scalar ]]; then kind=(--scalar); fi
    python -m motionlab.experiments.studies deep_ppo "$w" train "$r/signal7/robust/encoded/policy.pt" "$r/interior" "$d/recovery-ppo/$seed-$arm" --seed "$seed" --updates 8 --pairs 8 --threads 4 "${kind[@]}"
  done
done
```

## 复现单次动作训练

以下是实验 44–47 的训练入口，使用 Bash、前述 Python 环境、同版 Web 数据和原版 354 路人体。所有本地工作文件均在 `runs/` 下。每个新实验使用独立输出目录。单蹲供体是实验 35a 的 `body1-full` 结果。若按前文命令新建在 `recovery` 子目录，按实际位置修改 `donor`。

```bash
set -e
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
web=runs/web-source
stand=runs/verified/web.npz
donor=runs/deep/body1-full/signal7/robust/encoded/policy.pt
r=runs/reproduce-family
p="$r/subjects"
python -m motionlab.experiments.studies family_study generate "$web" "$p" --widths 230 250 270 290 330 370 390 410 430
python -m motionlab.experiments.studies family_study generate "$web" "$p" --widths 350 --return-state
seven=()
for w in 270 250 390 290 330 350; do seven+=("$p/$w-1-1-1"); done
python -m motionlab.experiments.studies family_study learn "$donor" "$stand" "$r/seven.pt" "${seven[@]}"
probes=("$p/390-1-1-1" "$p/250-1-1-1")
python -m motionlab.experiments.studies family_study visits "$r/seven.pt" "${probes[@]}"
subjects=()
for w in 230 250 270 290 330 350 370 390 410 430; do subjects+=("$p/$w-1-1-1"); done
python -m motionlab.experiments.studies family_study learn "$donor" "$stand" "$r/many.pt" "${subjects[@]}" \
  --probes "${probes[@]}" --adapt-memory --adapt-response
python -m motionlab.experiments.studies family_study evaluate "$r/many.pt" "$web" "$r/known.csv" --widths 230 250 270 290 310 330 350 370 390 410 430
```

学习器先复验供体并把它计为第一个条件。其余条件的肌肉指令必须通过物理复演和双髋过膝检查。已通过的参考条件禁止重复添加。输入为跟骨间距、实测股骨和小腿长度、腰段跨度、实时关节和肌肉状态以及循环记忆。站距调整只作初始条件。更换体型时根据骨段纵向伸缩重新编译质量、惯量、附着点和中立路径长度。改变体型不改肌肉最大力。合成比例只描述模拟假设，不能代表人体标定。

```bash
python -m motionlab.experiments.studies family_study visits "$r/many.pt" "$p/350-1-1-1" "$p/430-1-1-1" --inward
python -m motionlab.experiments.studies family_study visits "$r/many.pt" "$p/230-1-1-1" "$p/410-1-1-1" --inward
python -m motionlab.experiments.studies family_study generate "$web" "$r/short" --widths 270 310 350 --shape .96 1.02 1.10 --return-state
python -m motionlab.experiments.studies family_study generate "$web" "$r/long" --widths 350 --shape 1.04 .98 .9 --return-state
python -m motionlab.experiments.studies family_study generate "$web" "$r/long" --widths 310 --shape 1.04 .98 .9 --return-state --task depth
```

`--hinges` 和 `--response-hinges` 可分别打开连续分段特征。上述体型条件由不同人体独立积分，统一训练时向 `learn` 的示范路径中加入各个通过的目录。只将已采过分叉的路径传给 `--probes`。教师生成和分叉可由多进程按条件拆分，同一条件只写入一个目录。

### 单次动作的 PPO 对照

```bash
widths=(250 310 350 390)
for mode in gain active strength response; do
  options=()
  case "$mode" in strength|response) options=(--sigma .5);; esac
  for pair in raw paired; do
    opt=()
    if [ "$pair" = paired ]; then opt=(--paired); fi
    run="$r/ppo-$mode-$pair"
    python -m motionlab.experiments.studies family_ppo "$r/many.pt" "$web" "$run" --mode "$mode" --widths "${widths[@]}" \
      --device native --pairs 8 --updates 16 --seed 7 "${options[@]}" "${opt[@]}"
    python -m motionlab.experiments.studies family_study evaluate "$run/policy.pt" "$web" "$run/dev.csv" \
      --widths "${widths[@]}" --seeds 51061 52711 53593 54217
  done
done
```

- `gain` 和 `active` 每 160 ms 采样一次 31 维向量，分别相乘或直接改变学到的肌肉发力分量。使用剪切 PPO、独立价值网络和 Adam。
- `strength` 和 `response` 在起始时刻采一次高层向量，分别调整体反馈大小、调节网络内从实测转移学到的反馈分量。以身体条件的正负 ReLU 及平方为特征，训练高层读出。策略使用高斯概率、剪切 PPO 和经验 Fisher 预处理。每个完整回合只有一条高层动作样本。标准体型 310 mm 在该读出上的条件特征是零，作为未改变的供体对照。两种方法都保留同一闭环学生，PPO 未全量更新整个低层网络。
- 物理仿真为每 2 ms 一步，每 10 ms 交付一次兴奋和测量执行误差，每 40 ms 根据身体重新计算 354 路肌肉兴奋。每个动作有 461 个控制步、2,305 个物理步和 116 次低层决策。各批记录实际数量。早期失效从奖励中移除失败后数据，保留触发失效的决策。不能把仿真步数当作 PPO 更新数。
- 全程无逐帧参考、重置、关节控制器或外部助力。执行误差是加在肌肉上的独立随机偏差，不代表外部推力。干净、训练条件受扰、陌生条件分别复验。用 `evaluate --held` 拒绝与训练集相同的条件。更换体型时向 `evaluate` 明确传入 `--shape`。

### 可切换的并行仿真

用 `--device native` 在原生双精度 MuJoCo 训练。可选后端采用 [MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html)。需要与 MuJoCo 对齐的 [mujoco-warp 3.16.0](https://pypi.org/project/mujoco-warp/3.16.0/) 和 warp-lang 1.18.0，GPU 环境另需具备 CUDA 支持的 PyTorch。训练前用同一份学生或 PPO 权重复核。缺少 CUDA 时显式报错。以下是复验入口，不能用 CPU 的 Warp 耗时来估计 GPU 速度。

```bash
python -m motionlab.experiments.studies warp_batch "$r/ppo-response-paired/policy.pt" "$web" "$r/alignment" --device cuda:0 --widths 250 310 350 390
```

`--device cpu` 在 CPU 上跑 Warp 的功能对照。`family_ppo.py --device cuda:0` 让仿真状态、碰撞、接触力、肌肉、网络和批量记分留在同一 GPU，在每轮末汇总日志。通过 `--pairs` 调整并行宽度，环境数为两倍的对数。计时要同时报告一次性准备、仿真控制、采样和 PPO 更新。保持总样本量时，成倍增加并行度也会改变更新次数，不能仅按每秒步数判断学习能力。每种实施环境均需保留原生 MuJoCo 从站立独立复验。[CPU 上的后端核对](results/family-warp-cpu.csv)

### 实验 48 · 在全部合格条件上接续 PPO

沿用上面的 Web、Teacher 和实测转移命令。用相同的 16 个条件初始化各组。在同一台机器上依次执行以下命令，先确保每个目录的 `admission.json` 已通过。更改训练条件后 `--pairs` 应为合格条件总数的整数倍。每轮按体型编译的模型各自完成一批物理积分，再把同一策略收集到的有效样本合并，做一次 PPO 更新。

```bash
subjects+=("$r/long/310-1.04-0.98-0.9" "$r/long/350-1.04-0.98-0.9")
for w in 270 310 350; do subjects+=("$r/short/$w-0.96-1.02-1.1"); done
for w in 350 430 230 410; do probes+=("$p/$w-1-1-1"); done
python -m motionlab.experiments.studies family_study learn "$donor" "$stand" "$r/mix16.pt" "${subjects[@]}" \
  --probes "${probes[@]}" --adapt-memory --adapt-response --hinges --response-hinges
for name in strength response blend response-local blend-local; do
  args=()
  if [[ "$name" == *-local ]]; then args=(--local); fi
  python -m motionlab.experiments.studies family_ppo "$r/mix16.pt" "$web" "$r/$name" \
    --mode "${name%-local}" --all-subjects --seed 7 --sigma .5 --paired \
    --pairs 16 --updates 16 --threads 3 --device native "${args[@]}" \
    --verify-seeds 51061 52711 53593 54217
done
```

`--verify-seeds` 会自动在训练后关闭探索，从站立做独立复验。只写选项、不跟种子时只测无扰动。每个目录保留零更新、中间和末轮权重、训练参数、逐轮记录、`review.csv` 和 `review.json`。逐例比较前会检查 PPO 内的学生权重确实与传入的学生逐值一致。原生复验和训练积分分别计时。模型推理时只需对应的 `policy.pt` 和物理环境，无需加载训练样本或 Web 目标序列。

`blend` 将学生在特定身体条件下学习到的反馈变化作为整体进行缩放。共享的感觉反馈保留。`--local` 让 PPO 继续使用学生已学到的连续身体特征，避免只靠少量全局多项式表达不同站距。用 `--redraw` 在实验 47b 把持续高层探索改为每 160 ms 重抽，其余高层实验均默认整次维持。

对于已训练的权重，以下命令只做未见条件复验。去掉 `--widths` 和 `--held` 则遍历所有已接纳的体型与跟距。配对表中 `delta=1` 表示同一误差下原学生失败、PPO 成功，`-1` 表示原来能通过、微调后失败。

```bash
python -m motionlab.experiments.studies family_study compare "$r/mix16.pt" "$web" "$r/test.csv" \
  "$r/strength/policy.pt" "$r/response/policy.pt" \
  --widths 245 265 285 305 325 345 365 385 405 425 --held
```

### 实验 49–51 · 一份 PPO 处理三种身材和 11 档跟距

`options` 在原学生的反馈、共享反馈和已学到的六种反馈表示间选择。`transfer` 允许在选择后连续修正。`blend` 只调节条件反馈相对共享反馈的比例。`--local` 为高层加入学生已有的连续条件编码。它们都保留学生的在线肌肉控制和真实的状态记忆。分类训练每次开始时抽样，独立复验选择最高分。训练和复验均无逐帧运动参考。低层权重相同，高层 PPO 只训练反馈决策。

正式批次包含 11 个标准身材站距和另外两种合成身材的 5 档站距。每轮 2,048 次尝试，16 种条件各 128 人。先核对已有完整回合的权重，再开始训练。以下示例从上节的 16 个合格起点及本地 `blend-local` 权重开始。每个训练输出目录应为新目录。

```bash
python -m motionlab.experiments.studies warp_batch "$r/blend-local/policy.pt" "$web" "$r/cuda-check" \
  --device cuda:0 --all-subjects --start-cache "$r/resets"
python -m motionlab.experiments.studies family_ppo "$r/mix16.pt" "$web" "$r/options2048" \
  --mode options --paired --sigma 0.5 --device cuda:0 --all-subjects \
  --pack --pairs 1024 --updates 16 --seed 7 --start-cache "$r/resets"
python -m motionlab.experiments.studies family_study compare "$r/mix16.pt" "$web" "$r/dev2048.csv" \
  "$r/options2048/policy.pt" --seeds 51061 52711 53593 54217
```

- `--pack` 按每个人体的物理字段合批。每个小人仍有自己的关节、速度、肌肉激活、神经网络记忆和接触。禁用时每种身材分别运行。无法安全合批时显式报错。训练的正式后端不启用可选的 `--dynamics-only`。
- `--start-cache` 只保存由 Web 求解出的站立状态。缓存键含编译模型、输入文件、站距顺序、身材、相关源文件和数值库版本。正式动作开始后不会从中取值。GPU 库默认的收敛容差在转换后重设为原模型的值。每步核对状态、时间和溢出。
- `python -m motionlab.experiments.studies rollout_speed "$r/blend-local/policy.pt" "$web" "$r/cuda-time" --device cuda:0 --lanes 512 2048 --repeat 1 --start-cache "$r/resets" --trace-solver` 只在需要重新验证环境时使用。运行完整回合时临时更新后恢复权重。可加 `--split` 比较按身材分开仿真。仅按完整回合计算每分钟尝试和成功数，数据见[实测](results/family-a800-speed.csv)。
- CPU 训练用 `--device native` 并去掉 `--pack`。训练后独立复验始终采用原生 MuJoCo。固定末轮，不按未见条件选择权重。无执行误差的结果单列，另加的肌肉兴奋误差不代表外力抗推能力。
- 实验 51 的四个目录依次为 `options2048`、`optionsBody2048`、`blendBody2048`、`blend2048`。前两组使用 `--mode options`，后两组使用 `--mode blend`，名称含 Body 的两组增加 `--local`。使用同一份学生和同一个训练种子。原始权重在本机 `runs/family/cloud/checkpoints/<目录名>/`，初始、第 8 轮、第 16 轮分别为 `zero.pt`、`half.pt`、`policy.pt`。可用 `family_study.load_policy` 载入。保留模型参数，未保存优化器和随机数状态。
