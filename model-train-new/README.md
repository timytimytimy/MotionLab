# MotionLab · 肌肉驱动运动控制

目标是用同一个神经网络，根据身体状态和动作要求，直接控制肌肉完成连续、稳定的健身动作。先验证徒手深蹲，再扩展到身体比例、站距、负重、硬拉、卧推和引体向上。

**当前结果**　预测未来重心的误差有下降。新增同帧角度奖励的对照实验仍未完成蹲起，单一节奏长程对照出现模拟器警告，已保留异常记录。当前模型只供研究。详见[训练设计](docs/EXPERIMENT_PLAN.md)和[实验记录与下一步](docs/EXPERIMENT_TRACKER.md)。

## 工作范围

后续设计、数据处理、训练、验收和报告均在 `model-train-new/` 下开展。代码独立运行，保留原版 354 路人体资产接口、离线几何处理与物理复验方法。新网络不读取历史策略权重、教师、成功动作的肌肉标签或旧训练模块。原始 Web 几何仅用于生成运动学监督和训练初态。

| 位置 | 职责 |
| --- | --- |
| `src/physics.py`、`src/omit.txt`、`src/data.py` | 加载人体，离线 IK、几何检查、数据分组与初态 |
| `src/network.py`、`src/learn.py` | 多时距预测、神经策略、采样和预训练 |
| `src/environment.py`、`src/reward.py`、`src/ppo.py` | MuJoCo 闭环环境、分项奖励和在线训练 |
| `src/validation.py`、`src/compare.py`、`src/intervention.py` | 无参考连续复验、同预算对照、同状态不同动作测试 |
| `src/report.py`、`src/graphics.py`、`src/raster.c` | 从保存的物理状态绘制 3D 回放和训练曲线 |
| `docs/results/` | 可公开的数值汇总 |
| `runs/` | 本地私有数据、模型、日志和视频，已排除出 Git |

## 本地复现

在本目录执行。首轮使用 Python 3.12.11 和 CPU，需有权访问 MyoFullBody 模型与三个 Web 运动学导出。已有项目环境可直接激活。新环境可用 `python -m pip install -r requirements.txt`。回放还需 C 编译器、FFmpeg 和中文字体，可用 `MOTIONLAB_FONT` 指定字体路径。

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

使用包含 `reset_ref` 的新版 Web 数据。以下脚本复用前述三个种子的 `warm.pt`，两个训练分支分别保存在各自种子目录和其下的 `tracking/`。重复实验需另选空目录。默认分支保留无角度奖励的基线。混合节奏做 16 轮，单一节奏只比较六次训练共同保存的第 4 轮。单一节奏改用 16 轮时，两个种子的角度奖励分支触发加速度异常，详见实验记录。

```bash
set -eu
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
