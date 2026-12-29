# MotionLab · 肌肉驱动运动控制

目标是用同一个神经网络，根据实际身体状态和任务要求，控制肌肉完成一次健身动作并稳定回到起始位置。目前基于 354 路肌肉人体训练徒手深蹲，分别改变股骨、小腿、腰段长度和站距。优先看正常条件下对新站距和新体型的适应能力。肌肉执行误差仅作辅助测试。后续再扩展到负重、硬拉、卧推和引体向上。

## 从这里开始

在本目录运行 `python train.py --help`。正式训练、同条件对照和独立复验都从 [train.py](train.py) 进入。参数及恢复流程见[训练手册](docs/TRAINING_ARCHITECTURE.md)。

| 目录 | 修改什么 |
|---|---|
| [configs/](configs/defaults.toml) | 新实验的默认参数 |
| [motionlab/body/](motionlab/body/) | 人体比例、肌肉、关节、站姿和重置缓存 |
| [motionlab/infra/](motionlab/infra/) | 原生 MuJoCo、Warp、并行调度、C 和 CUDA 算子 |
| [motionlab/data/](motionlab/data/) | Web 参考、Teacher 搜索、纠错示范、训练划分和来源清单 |
| [motionlab/models/](motionlab/models/) | 神经网络、历史策略格式和权重加载 |
| [motionlab/tasks/](motionlab/tasks/) | 动作完成标准、奖励和终止 |
| [motionlab/training/](motionlab/training/) | Student 拟合、采样探索和 PPO 更新 |
| [motionlab/evaluation/](motionlab/evaluation/) | 原生双精度复验、逐项对照和评价 |
| [motionlab/experiments/](motionlab/experiments/) | 实验配置、调度、日志、断点和计时 |
| [tests/](tests/)、[cloud/](cloud/autodl/)、[docs/](docs/) | 回归测试、AutoDL 发布恢复和实验记录 |
| `runs/` | 本地私有数据、缓存、权重和输出，不提交 |

[历史实验](motionlab/experiments/studies/)按研究问题分开保存，旧脚本使用 `python -m motionlab.experiments.studies 脚本名 ...`。新实验直接使用正式子命令。删除外层源码目录后，旧命令行需要替换启动前缀。

## 当前训练设计 · 从零学习跟踪一次深蹲

先看[五层架构与八个模块](docs/TRAINING_ARCHITECTURE.md#五层架构与八个模块)，其中包括每个模块的输入、输出、代码位置和一次 40 ms 决策的完整流程。

[`library` 生产示范](docs/REFERENCE_LIBRARY.md)，[`track` 训练跟踪专家](docs/TRACKING_EXPERT.md)。BodyTransformer 根据身体状态、历史和下一帧目标直接控制 354 路肌肉，Actor-Critic PPO 从随机初始化开始全网更新。先验证带目标的完整蹲起，再验证未见身体和站姿，最后独立验证撤去参考后的自主控制。

## 历史单条件实验 · guided 与 scratch

标准人体在 350 mm 跟距完成了重心下降 403.79 mm、双髋过膝、起身和回站。`python train.py guided --help` 提供新轨迹搜索、网络拟合、纠错数据累积、PPO 和独立复验。模型没有继承历史权重，使用本轮物理搜索产生的监督信号。微调前后的独立成功数相同。泛化待验证。[单条件实测](docs/results/study62.md) · [运行说明](docs/TRAINING_ARCHITECTURE.md#从零启动标准人体)

随机初始化后直接跑 PPO 的对照保留在 `python train.py scratch`。两种奖励均未学会完整蹲起。[第 57 组对照结果](docs/results/study57.md)

[首版训练方案](docs/SQUAT_FROM_SCRATCH.md) · [肌肉控制调研与 Arnold 对照](docs/MUSCLE_CONTROL_RESEARCH.md) · [计划](docs/EXPERIMENT_PLAN.md) · [进度](docs/EXPERIMENT_TRACKER.md)

## 已验证的历史基线 · Web → Teacher → Student → RL

[实验 53](docs/results/study53.md) 的 102 条示范 B 版学生在原 256 项中通过 105 项，未直接示范的 46 个扩展组合中通过 0 项。[实验 56](docs/results/study56.md) 的 68 条学生集中训练后新增 1 项，最多保留旧 94 项中的 92 项。保留历史示范和结果，新训练不继承这些权重。

Web 提供运动学参考。Teacher 通过逆动力学、肌肉募集和真实 MuJoCo 物理搜索生成发力示范。Student 学习完整动作和在偏离名义动作之后的肌肉反应。最后用 PPO 在真实仿真里按完整动作的结果更新策略。每批保留未微调的学生作对照。只有独立复验的差异才能说明 RL 是否带来提升。

**验收。** 从各自的自然站姿开始，下蹲、制动、起身，最后 0.5 秒站稳。目标是全身重心下降 400–405 mm，最低点双髋中心低于同侧膝中心。逐子步检查独立关节和支撑，检查脚部移动、平衡、回位和起身时序。保留耦合关节软约束的实测偏差。以上定义不等于解剖学上的 ATG，亦不证明实测人体的力值。

[设计与路线图](docs/EXPERIMENT_PLAN.md) · [进度与实验记录](docs/EXPERIMENT_TRACKER.md) · [合成体型和站距](docs/results/family-teachers.csv) · [共享学生](docs/results/family-students.csv) · [PPO 训练](docs/results/family-ppo.csv) · [复现单次动作训练](docs/ARCHIVED_RUNS.md#复现单次动作训练)


## 修改和验证

运行 `python train.py --help` 查看正式命令。初次使用按 [训练手册](docs/TRAINING_ARCHITECTURE.md) 准备私有资源。新实验沿用同一套训练、原生复验和断点接口。

- [新增一个可独立移除的实验](motionlab/experiments/studies/README.md)
- [AutoDL 发布与恢复](docs/AUTODL.md)
- [历史结果和复现命令](docs/ARCHIVED_RUNS.md)

```bash
python -m unittest discover -s tests
```
