# MotionLab · 肌肉驱动运动控制

目标是用同一个神经网络，根据身体状态和动作要求，直接控制肌肉完成连续、稳定的健身动作。先验证徒手深蹲，再扩展到身体比例、站距、负重、硬拉、卧推和引体向上。

**当前结果**　实验 11 完成 10 组、每组三种子的 PPO 对照。完整组合达到目标深度 5/12，去掉肌群配对或动态协同均为 0/12。加随机脉冲后训练时出现两次从站立开始的短时反向。关掉探索后，所有组合在达深前仍在加速下降，120 次复验没有一次完整蹲起。保留实验 10 C 作为基线。见[消融结果](docs/EXPERIMENT_TRACKER.md#实验-11--奖励与探索组合)、[曲线](docs/results/ablation.png)与[训练计划](docs/EXPERIMENT_PLAN.md)。

## 工作范围

后续设计、数据处理、训练、验收和报告均在 `model-train-new/` 下开展。代码独立运行，保留原版 354 路人体资产接口、离线几何处理与物理复验方法。新网络不读取历史策略权重、教师、成功动作的肌肉标签或旧训练模块。原始 Web 几何仅用于生成运动学监督和训练初态。

| 位置 | 职责 |
| --- | --- |
| `src/physics.py`、`src/omit.txt`、`src/data.py` | 加载人体，离线 IK、几何检查、数据分组与初态 |
| `src/network.py`、`src/learn.py` | 多时距预测、神经策略、采样和预训练 |
| `src/environment.py`、`src/reward.py`、`src/ppo.py` | MuJoCo 闭环环境、分项奖励和在线训练 |
| `src/coach.py`、`src/exploration.py`、`src/coach_eval.py` | 分阶段反馈、相关探索、关噪声复验与反向得分追踪 |
| `src/mix_plan.py`、`src/recipe.py`、`src/braking_credit.py`、`src/run_mix.py`、`src/mix_eval.py` | 组合开关、在线奖励及扰动、批量消融与独立复验 |
| `src/validation.py`、`src/compare.py`、`src/intervention.py` | 无参考连续复验、同预算对照、同状态不同动作测试 |
| `src/report.py`、`src/graphics.py`、`src/raster.c` | 从保存的物理状态绘制 3D 回放和训练曲线 |
| `docs/results/` | 可公开的数值汇总 |
| `runs/` | 本地私有数据、模型、日志和视频，已排除出 Git |

## 本地复现

在本目录执行。新实验使用 MuJoCo 3.16.0，在独立环境安装。实验 01 至 04 及实验 05 首轮的精确复现使用 3.6.0。训练和复验的 MuJoCo 版本应一致，勿混用同一输出目录。首轮使用 Python 3.12.11 和 CPU，需有权访问 MyoFullBody 模型与三个 Web 运动学导出。已有项目环境可直接激活。新环境可用 `python -m pip install -r requirements.txt`。回放还需 C 编译器、FFmpeg 和中文字体，可用 `MOTIONLAB_FONT` 指定字体路径。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/mpl" XDG_CACHE_HOME="$PWD/runs/.cache"
mkdir -p runs/web-source
# 首次准备时从获授权的私有目录复制同名文件。本机已准备完成。
# cp "$PRIVATE/kit-squat-audit/"web-{40,60,320}.npz runs/web-source/
python src/data.py runs/web-source runs/verified
python -m unittest discover -s tests -v
./repeat.sh 7 runs/new07
./repeat.sh 19 runs/new19
./repeat.sh 42 runs/new42
python src/compare.py runs/new-summary runs/new07 runs/new19 runs/new42
python src/intervention.py runs/new-summary/intervention.csv runs/new07 runs/new19 runs/new42
python src/report.py runs/new07 runs/new07/results --goal 160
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
    python src/ppo.py "$folder" --seed "$seed" "${option[@]}"
    python src/ppo.py "$folder" --seed "$seed" "${option[@]}" --tracking
  done
  python src/compare_tracking.py "$base/eval" "$base"/{7,19,42} --plot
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
  python src/ppo.py "$dest" --seed "$seed"
  python src/ppo.py "$dest" --seed "$seed" --direction-only
done
python src/compare_tracking.py runs/direction/eval runs/direction/{7,19,42} --sign-only --plot
```

五组对照另加 `--tracking`、`--broad-tracking` 和 `--direction` 三次独立训练，将比较命令中的 `--sign-only` 改为 `--all-profiles`。输出的 `tracking.csv` 为站立起步测试，`bottom.csv` 为单独从底部起步 100 和 200 ms 的测试。已保存的旧实验使用原本的物理引擎复验。私有回归测试可用 `MOTIONLAB_WRAP_CASES` 指向含原始异常状态及指令的目录。

## 训练设计与噪声诊断

[教练式反馈、四组训练对照与探索假设](docs/EXPERIMENT_PLAN.md)已记录。对已完成的纯方向策略复验[底部肌肉短时扰动](docs/results/bottom-pulses.csv)时，在与训练一致的 MuJoCo 环境下运行以下命令。只做局部诊断，不更新策略。输出逐条件记录与同名的 `-summary.csv` 汇总。

```bash
python src/intervention.py runs/direction/bottom-pulses.csv runs/direction/{7,19,42} --bottom-pulses
```


## 实验 06 · 教练式反馈和探索对照

沿用同一批已验证的 3.16.0 Web 数据、预测预训练权重和纯方向组。用上节的命令生成基线，或复用已有的 `sign` 子目录。每个新组独立从对应种子的 `warm.pt` 开始。新一轮请用空目录，防止覆盖已完成的训练。

```bash
set -e
for seed in 7 19 42; do
  for arm in B C D persist matched dynamic combined joint; do
    python src/ppo.py "runs/direction/$seed" --seed "$seed" --trial "$arm"
  done
done
python src/coach_eval.py runs/direction/coach runs/direction/{7,19,42} \
  --arms sign B C D persist matched dynamic combined joint --replay sign D joint
```

`comparison.png` 显示各检查点的无噪声复验和最终结果。`braking.png` 对齐有效窗口内首次达到目标深度的时刻。`replay.mp4` 取首个种子、160 mm 口令下的三个真实闭环尝试，末帧停留仅供阅读。去掉 `--replay` 及后三个组名即可跳过视频生成。训练中的局部反向及 200 ms 后的结果另见 `turns.csv`。分组、量纲和判据见[实验 06 记录](docs/EXPERIMENT_TRACKER.md)。

## 实验 07 · 提前制动与同状态分叉训练

使用与实验 06 相同的 354 路人体和三个种子的预测预训练初始权重。在本目录先执行本地复现一节的环境准备。以下只复制两个初始文件，不需要先训练实验 06 的任何对照组。

```bash
set -e
for seed in 7 19 42; do
  dest="runs/branch/$seed"
  mkdir -p "$dest"
  cp "runs/new$(printf '%02d' "$seed")/"{web.npz,warm.pt} "$dest/"
  for arm in A B C D; do
    python src/ppo.py "$dest" --seed "$seed" --updates 32 --factorial "$arm"
  done
done
python src/branch_eval.py runs/branch/eval runs/branch/{7,19,42}
python src/branch_probe.py runs/branch/approach.csv runs/branch/{7,19,42}
```

`src/branches.py` 负责从站立实际到达的状态分叉、筛选短程样本和计算辅助模仿损失。四组在实验 07 各自的输出目录中独立运行，请勿与实验 06 同名组混用。训练后 `budget.csv` 核对在线采样和分叉步数，`forks.csv` 的 0 号是更新前的策略均值，1–8 号为探索候选，9 号为更新后的策略均值。最终复验输出 `comparison.png`、`replay.mp4` 和各项 CSV。最后一条命令只用 A 组最终权重检查探索幅度对起点和局部动作的影响，不更新网络。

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
    python src/ppo.py "$dest" --seed "$seed" --depth "$arm" --updates 40
  done
done
python src/branch_eval.py --depth runs/depth/eval runs/depth/{7,19,42}
```

```bash
for seed in 7 19 42; do
  python src/depth.py "runs/depth/$seed" --seed "$seed"
done
python src/search_replay.py runs/depth/search runs/depth/{7,19,42}
```

`eval/replay.mp4` 为最终网络独立控制，`eval/comparison.png` 为学习曲线，`levels.csv` 记录各层采样及收录结果。`search/replay.mp4` 是从站立重新积分得到的局部搜索慢放，停在首次失稳时。`search/followup.csv` 追踪每条入选反向片段结束后的结果。这些搜索没有更新网络。

## 实验 09 · 制动后的探索与恢复

沿用实验 07 的 A 组检查点与实验 08 的初始文件。实验 09 只跑本机 MuJoCo 物理搜索、独立复验和旧策略评分。无需重训 08 的三个对照组。

```bash
set -e
for seed in 7 19 42; do
  python src/recovery.py "runs/depth/$seed" runs/recovery --seed "$seed"
done
python src/recovery.py runs/depth/42 runs/recovery --seed 42 --timing
python src/recovery_eval.py runs/branch runs/depth runs/recovery runs/recovery/eval
```

`--count N --shard I` 可将某个种子的起点拆成 N 份，I 从 0 到 N−1，每份运行一次。汇总前应完成全部分片和时机对照。汇总程序会检查每种方法在每个起点都完成了 8 × 16 个候选。分片会重复执行站立起点采集，不能增加分叉样本数。

`eval/recovery.png` 展示搜索预算与有效时长，`eval/recovery-motion.png` 对照重心和双脚合力。`eval/replay.mp4` 为种子 42 从站立重新执行搜索指令的 0.25 倍速慢放。三列在分叉之前完全相同，录制指令结束后由网络继续控制，首次违规后停帧。原始指令、物理状态和视频保存在本地。

## 实验 10 · 双腿共享权重与延迟结算

使用实验 07 每个种子的 `warm.pt`、`web.npz` 和 A 组最终权重进行复现校验。离线评分另需实验 09 的实际重放指令。要复跑请使用新输出目录。

```bash
set -e
dest=runs/skill
mkdir -p "$dest"
python src/credit_check.py runs "$dest/credit.csv"
for seed in 7 19 42; do
  mkdir -p "$dest/$seed"
  cp "runs/branch/$seed/"{warm.pt,web.npz} "$dest/$seed/"
  for arm in A B C D; do
    python src/ppo.py "$dest/$seed" --skill "$arm" --seed "$seed" --updates 32
  done
done
python src/skill_eval.py "$dest" runs/branch "$dest/eval"
python src/credit_check.py runs "$dest/eval/skill-credit.csv" --evaluation "$dest/eval"
```

A/B 使用原网络，C/D 使用共享腿部网络，B/D 使用延迟结算。评估时校验 A 与对应种子 07 A 的权重逐张量一致，需保持相同本机环境。训练中的 `partial_success` 可能来自中间阶段的起点。最终结果以 `skill-standing.csv` 和 `skill-pairs.csv` 为准。`skill.png` 展示训练各检查点关噪声后的 160 mm 试验，`replay.mp4` 为种子 7 的 60 mm 四组同屏慢放，首次违规即停帧。

## 实验 11 · 固定基线与逐项消融

实验 10 C 的预测预训练、全身网络、共享腿部控制、基础得分和训练数据保持不变。更新策略前先看[组合配置](src/mix_plan.py)和[实验计划](docs/EXPERIMENT_PLAN.md)。给候选加一个开关时，在 `Recipe` 和 `FEATURES` 中登记，接入实现并验证开关实际生效。系统据此生成 `full` 和每个 `no_*`。另有追加的 `pulse` 组，比较只给完整组合增加 50 ms 随机肌群脉冲后的变化。已发表实验的配置按版本保留。

在同一环境准备好实验 10 的 C 组及各个种子的预训练权重后执行以下命令。使用新目录。批处理只跳过已完成的训练，遇到未完成的同名目录会提醒检查。

```bash
set -e
python src/run_mix.py runs/skill runs/mix --jobs 4
python src/mix_eval.py runs/mix runs/skill runs/mix/eval
python src/mix_probe.py runs/mix runs/skill runs/mix/eval/mix-probe.csv
```

单独诊断某一组的入口为 `python src/ppo.py runs/mix/7 --seed 7 --mix full --updates 32`，使用已准备好 warm.pt 与 web.npz 的新输出路径。单组不能代替完整对照。每个训练目录保存 recipe.json、逐批日志、检查点和 summary.json。汇总要求预训练文件、步数、版本、起点槽位和奖励项符合设计，缺组不输出正式结论。

- `ablation.png` 展示检查点曲线和各组去掉单项后的变化。`mix-pairs.csv` 按相同种子和口令配对。
- `mix-audit.csv` 记录实际开关、各奖励总额、每批平均 KL、实际兴奋变化和按起点统计的局部反向。旧基线没有采集的字段留空。
- `mix-standing.csv` 是从站立出发的独立复验。`replay.mp4` 展示同一口令、同一种子的原 C、完整组合、去肌群配对和额外加入随机脉冲。
- `mix-probe.csv` 重放第一批在线采样并核对原始日志，统计裁剪后 50 ms 的肌肉兴奋变化。只用于确认探索实际发生，不进入训练。
- `mix-events.csv` 分开记录带噪声训练时从站立开始首次得到反向奖励的时刻，以及后续 200 ms 或更早结束时的身体状态。没有事件则不导出。新训练直接记录，早期仅有计数的日志须与同种子重放的逐次记录完全相符，耗时除外。
