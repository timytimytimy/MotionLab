# 在 AutoDL 继续一次深蹲实验

北京 B 区的 `/root/autodl-fs/MotionLab` 保存私有训练环境、学生网络、完整 PPO 断点和实验记录。开机后把环境恢复到当前实例的数据盘，在数据盘上训练。换同区机器也从这个目录恢复。无需从 Mac 搬运数据或重装 Python 包。

## 工作目录

新版离线包把 `train.py`、`configs/`、`motionlab/`、原生 C、CUDA 算子和数据清单一起恢复到工作目录。激活后运行 `"$PY" train.py --help`。新发布保留原有数据盘和文件存储约定。旧发布包是冻结快照，不会随 Git 更新。换版本时使用新目录，避免覆盖现有作业与权重。发布分组实验断点前按[训练手册](TRAINING_ARCHITECTURE.md)提供原几何表和基线表。

正式包只收录根入口、通用层和所需资源。历史脚本、绘图和测试留在完整仓库中。云盘上名为 `studies/` 的结果备份与仓库实验源码分开。切换到此版后站姿缓存首次可能重建。旧断点恢复前核对原 Student、数据清单和物理选项。

## 进入环境

选择挂有同一份文件存储的 Linux x86-64 GPU 实例。需要可运行 CUDA 12.8 的 NVIDIA 驱动、Bash、GNU 工具和 C 编译器。已在 RTX 5090 上验证。使用新实验名以免覆盖现有训练。

```bash
bash /root/autodl-fs/MotionLab/restore.sh squat-next
source /root/autodl-tmp/motionlab/squat-next/env.sh
"$PY" check.py
```

首次恢复自动校验 SHA-256，验证 Python 和依赖加载路径、训练集、权重来源、GPU 上的 354 路输出、MuJoCo 原生步进和断点状态。同一数据盘不同实验共用已验证的运行环境。同名同版本重复执行复用原目录。若版本不一致，改用新的目录名。同一实例再开机可以直接 `source`，不要覆盖尚未备份的运行目录。

默认版本由 `/root/autodl-fs/MotionLab/current` 指定。可用 `ls /root/autodl-fs/MotionLab/releases` 查看版本，将版本名作为恢复命令的第二个参数。运行环境含 CPython 3.12、PyTorch 2.8.0+cu128、MuJoCo 和 MuJoCo Warp 3.16.0、Warp 1.18.0 及人体依赖。运行环境与项目分别保存，换权重无需重新打包运行环境。跨驱动、跨 GPU 首次运行需要重新编译内核。

## 续训和验收

实验 52 完成后，默认版本为 `family52-long64`，对应 27 条示范、起始观测校正和 64 轮 Adam 的可续训对照。新监督基线可用 `bash /root/autodl-fs/MotionLab/restore.sh squat-68 family52-student68` 恢复。后者是未做 PPO 的学生，使用 `train` 启动训练。`extend` 仅适用于含优化器的断点。版本说明与从原学生重建的命令在 `/root/autodl-fs/MotionLab/studies/52/INDEX52.md`。

以下命令会使用 GPU，只有在费用授权范围内运行。先估算训练时间并预留备份时间。`extend` 沿用原来的条件表、优化器、探索随机数、误差随机数、策略和已完成的轮数。指定新输出目录。单独的 `student.pt` 用于重做监督基线，`resume.pt` 是上次已保存的训练状态。

```bash
"$PY" -u train.py extend exp/next --more 16 >logs/next.log 2>&1
"$PY" train.py validate web dev-next.csv dev --workers 4 \
  --model before resume.pt --model after exp/next/policy.pt
```

重点检查 `success`、严格成功的体型数和首次失败原因。每个测试从站立重新开始，禁止用测试样本调参。调试请使用 `dev`。已公开的盲测只能作为历史复测，下一轮需要留出新体型。

## 从示范到 PPO

使用 `family52-original` 里的原学生，或用恢复出的新学生直接进行 PPO。以下为可独立运行的起点。命令中的 `"$PY"` 由上面的激活脚本指定。原始实验配置保存在各自的 `config.json`，缩短的命令不代表已完成全部预算。

```bash
"$PY" train.py prepare web reset --count 256
"$PY" -u train.py train student.pt web exp/trial \
    --device cuda:0 --count 256 --pairs 256 --updates 16 --recenter \
    --cache reset --optimizer --save-every 4
"$PY" train.py validate web trial.csv dev --workers 4 \
    --model student student.pt --model trial exp/trial/policy.pt
```

每对从同一实际站姿出发，执行相反的探索随机量。上例的 256 对共 512 个并行人体。只在训练前和训练中改变模型，不用任何外推力或额外执行误差。把训练的 `--device cuda:0` 换为 `--device native --threads 6` 可以在原生 CPU 引擎重做。跨设备重做用相同学生，完整优化器续训沿用原后端。独立复验统一用原生引擎。

从 `family52-long64` 恢复后，`student.pt` 是 27 条示范的版本，`resume.pt` 是对应第 64 轮网络。以下两组继承同一策略并新建优化器。扩展组使用 `studies/52/parallel52.tar.gz` 中的 `geometric-only.csv`，只有条件编号与离线几何结果两列。使用前在归档目录执行 `sha256sum -c parallel52.tar.gz.sha256` 并解压到数据盘。参数 `--count` 表示预先声明的组合数，实际入组以配置内的 `cases` 和 `excluded` 为准。

```bash
common=(--device cuda:0 --warm resume.pt --seed 31 --pairs 256 --updates 16
        --cache reset --optimizer --save-every 4 --recenter)
"$PY" -u train.py train student.pt web exp/inner80 "${common[@]}" --count 256
"$PY" -u train.py train student.pt web exp/broad80 "${common[@]}" \
    --count 512 --geometry geometric-only.csv
```

重新生成新示范需从原学生开始。脚跟间距 270 和 350 mm 分目录运行 `teach`。每个身体先由 Web 参考完成重定向、逆动力学和募集，再用真实仿真搜索发力。训练和复演分开。检查各目录的 `admission.json`，将全部通过的示范目录作为 `expand` 的位置参数。原始示范与拟合参数通过存储的源哈希追溯。以下命令展示一个站距的独立小批次，已有数据不需要重复生成。

```bash
"$PY" train.py teach web batch350 --after 64 --count 80 --width 350
mapfile -t valid < <("$PY" - <<'PY'
from pathlib import Path
import json
for path in sorted(Path('batch350').glob('*/admission.json')):
    if json.loads(path.read_text())['admitted']:
        print(path.parent)
PY
)
if (( ${#valid[@]} )); then
    "$PY" train.py expand student.pt web students/new.pt "${valid[@]}" --cache reset
fi
```

## 备份与实例交接

**RTX 5090 由用户亲自关机。** 开机后保留实例，训练完成、失败、空闲或备份完成都不执行关机、释放或设置定时关机。开机不等于授权追加训练或扩大预算。提前报告计费、剩余额度、已设置的关机时间及空闲风险，预留保存时间，在训练预算耗尽前停作业并完成备份。用户接手前明确说明实例仍在运行，按量费用会继续产生。其他机型按当轮授权执行。

先完成训练并确认 `summary.json` 与最终断点。例中版本名、验证目录名均须未使用过。每次使用实际运行的学生和匹配的断点。发布不会自动变更默认版本。

```bash
"$PY" cloud/autodl/publish.py squat-next-v1 --checkpoint exp/next/policy.pt
bash /root/autodl-fs/MotionLab/restore.sh check-next squat-next-v1
"$PY" cloud/autodl/publish.py squat-next-v1 --current
```

发布只收录白名单内的源文件、模型、Web 参考、重置、运行脚本及断点。实验曲线、监督示范和比较表须另外按实验编号备份到 `studies/` 并核对哈希。运行目录及系统总目录均不要直接打包。核对新版本可恢复、文件存储中的结果齐全后执行 `sync`，汇报备份位置和实例状态。5090 保持开机，交给用户处理。[AutoDL 关机说明](https://www.autodl.com/docs/save_money/)

## 哪些内容能跨实例保留

| 功能 | 使用方式 |
| --- | --- |
| 文件存储 | 同区实例共享，独立于实例释放。适合保存离线环境、训练集和断点。高频读写先复制到本机数据盘。[文件存储](https://www.autodl.com/docs/fs/) |
| 数据盘 | `/root/autodl-tmp` 放训练工作目录、缓存和临时文件。关机后保留，连续关机 15 天实例释放时会清空。[数据保留](https://www.autodl.com/docs/instance_data/) |
| 私有镜像 | 关机后可从「更多」保存系统盘。无法包含本项目放在数据盘的训练目录。本轮使用私有离线包，无需另存整机镜像。[保存镜像](https://www.autodl.com/docs/image/) |
| SSH 免密 | 账户持有人可以在「容器实例 → 设置 SSH 免密登录」登记本机公钥。重启或新建实例后使用。只登记 `.pub` 文件内容，私钥留在本机。此项目不更改账户公钥，也不存密码。[SSH 配置](https://www.autodl.com/docs/ssh/) |

文件存储的挂载总量与免费额度不同。按官方计费说明，文件存储免费 20 GB，超出部分按每天峰值每 GB 0.01 元计费。发布脚本在 16 GB 处留出余量，仍应检查同区其他任务写入和控制台用量。长期不登录或欠费时平台可能清理数据。[计费与保留规则](https://www.autodl.com/docs/price/)
