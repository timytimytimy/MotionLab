# 58–63 · 早期支撑、单次蹲起与纠错

[结果和边界](../../../../docs/results/study62.md) · [训练手册](../../../../docs/TRAINING_ARCHITECTURE.md)

以下命令从 `model-train-new` 执行。使用完整的 354 路人体资源、MuJoCo 3.16.0、PyTorch 2.6.0、NumPy 2.3.5 和新输出目录。Web 源只在站姿和准备搜索时使用。`serial.npz` 是标准身体 350 mm 的已核对运动记录。不要读取历史网络。生成目录名是本轮日志的索引，已有结果时换新工作副本。运行中不要清理相关权重与中间数据。

## 边界输出与终止诊断

`limits` 只按同一条仿真记录重算两种训练掩码，未更改人体或验收。两种映射使用相同站姿指令和种子。早期日志的 `logit` 尚无边缘噪声字段，因此两组比较均使用 `limits.csv` 的测量。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
D=runs/experiments
W=runs/web-source
R=runs/family/return350/serial.npz
E=motionlab.experiments.studies.early_support
mkdir -p "$D/58"
python -m "$E.limits" "$W" "$D/58/limits.csv"
for map in logit tangent; do
    python train.py scratch "$W" --out "$D/58-$map" --reference "$R" --mapping "$map" \
        --updates 24 --lanes 64 --intervals 24 --threads 5 --seed 7
done
```

## 从新搜索结果训练网络

`plan` 为确定性搜索。比较 `static`、`carry` 和 `web` 的不同初始提议。`probe` 只接受真实肌肉驱动、从头到尾独立重放达标的记录。`fit` 每次重新拟合，无历史权重参数。`visits` 仅用本轮网络产生实际偏差和反事实仿真数据。`--visits` 可多次指定以累积数据。

```bash
P="$D/59"
python train.py guided plan "$W" "$R" --proposal web --out "$P/web"
python train.py guided probe "$P/web" --out "$P/branches"
python train.py guided fit "$P/branches" --mode predictive --scale 4 --out "$D/59-predict4"
python train.py guided visits "$P/branches" "$D/59-predict4/policy.pt" --out "$P/visits"
python train.py guided fit "$P/branches" --mode predictive --scale 4 \
    --visits "$P/visits" --out "$D/59-v1"
python train.py guided visits "$P/branches" "$D/59-v1/policy.pt" --seed 252 \
    --lanes 96 --threads 5 --low .0005 --high .0025 --policy-precision \
    --hold-error --out "$D/62/hold"
python train.py guided fit "$P/branches" --mode predictive --scale 4 \
    --visits "$P/visits" --visits "$D/62/hold" --out "$D/62-hold"
python train.py guided check "$W" "$D/62-hold/policy.pt" --out "$D/63/panel-62-hold" \
    --continuous --seed 12501 --checks 32 --sigma .0015
```

- 网络对照见 [拟合表](../../../../docs/results/study59-ablations.csv)。`nominal` 仅拟合基本指令，`reactive` 去掉隐状态预测，`predictive` 使用预测。后两者可加 `--no-feedback` 关闭纠偏分支。`--use sensory` 或 `--use dynamics` 只让偏差样本参与相应拟合。不同网络种子在 `fit` 传 `--seed 19` 或 `--seed 42`，重复使用同一批训练数据。`62-tick` 只在第二批采样时移除 `--hold-error`，保持相同随机数抽取顺序。
- `check` 不传 `--checks` 时只做正常蹲起。加入 `--checks N` 后每个误差种子给网络与固定指令各跑一次。默认仅扰动首个 40 ms，`--continuous` 则每个决策更新。样本在不同实验的对应关系见[逐批表](../../../../docs/results/study60-checks.csv)。误差序列始终独立于训练，10301 这批在诊断后转作开发对照。11501 和 12501 均未用于调整参数。
- 并行训练用的每一条物理分支都计入预算。只有站姿开始、独立原生仿真通过的完整一条才能计为正常成功。

## 微调与配对复验

```bash
for arm in task mimic; do
    set --
    if [ "$arm" = mimic ]; then set -- --reference "$R"; fi
    python train.py guided refine "$W" "$D/62-hold/policy.pt" --seed 7 \
        --sigma .0015 --out "$D/63-$arm" "$@"
    python train.py guided check "$W" "$D/63-$arm/policy.pt" --continuous \
        --seed 12501 --checks 32 --sigma .0015 --out "$D/63/panel-63-$arm"
done
```

第 60 组用第一批纠错后对应种子的网络，训练幅度 0.0005，独立检查幅度 0.001。第 61 组用第一批纠错后种子 7 的网络，训练和独立检查幅度均为 0.0015。两者均按[对照表](../../../../docs/results/study60-ppo.csv)的起点、种子和预算成对运行。

`report` 从完整实验记录读取各臂，用配置、起点、权重指纹、重放 KL、实际步数和复验种子核对同预算。只跑保留路径时，直接查看 `evaluation.csv` 和 `summary.json`。全组数据齐备后才能汇总图表，绘图需要本地中文字体。

```bash
python -m "$E.report" "$D" docs/results --plot
python -m unittest "$E.test_report" tests.test_muscle_search
```
