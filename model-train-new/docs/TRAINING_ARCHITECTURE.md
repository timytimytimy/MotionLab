# 354 路肌肉控制的训练工程

## 五层架构与八个模块

**第一项任务是让一个策略从站立开始，完成一次徒手深蹲并稳定回站。** 先学习跟踪示范，再检验未见身材、站距和脚尖角度，最后单独验证撤去参考后的自主控制。当前方案借鉴 KINESIS 的下一帧目标跟踪思路，使用 MotionLab 的 MyoFullBody 和 BodyTransformer，从随机权重开始训练专家。首阶段不加载旧策略或 KIT 权重，不做行为克隆、纠偏学习或学生蒸馏。

工程由四个业务层和一个贯穿全程的调度层组成。下表按职责分层。运行时，示范生产、策略采样和独立评估都调用第一层。

| 层级 | 模块及代码目录 | 负责的问题 | 交给下一环节的内容 |
|---|---|---|---|
| 第一层 · 人体与物理 | ① [人体建模](../motionlab/body/) | 这个人有怎样的骨骼、关节、肌肉和站姿？ | 参数化人体、肌肉通道顺序、站姿和身体条件 |
| 第一层 · 人体与物理 | ② [仿真引擎](../motionlab/infra/) | 执行肌肉指令后，身体实际怎样运动？ | 新状态、支撑力、关节余量和接触读数 |
| 第二层 · 示范数据 | ③ [示范生产](../motionlab/data/) | 当前体型可以参考怎样的动作？ | 分区后的完整轨迹、起点信息和质量记录 |
| 第三层 · 模型与学习 | ④ [神经网络](../motionlab/models/) | 此刻怎样发力，未来回报如何？ | Actor 的肌肉兴奋分布和 Critic 的状态价值 |
| 第三层 · 模型与学习 | ⑤ [任务与奖励](../motionlab/tasks/) | 下一步要去哪，实际做得怎样，何时结束？ | 目标特征、逐步奖励、终止和有效时长 |
| 第三层 · 模型与学习 | ⑥ [强化学习](../motionlab/training/) | 从哪些阶段练，怎样从成败中更新网络？ | 有效轨迹、优势估计和更新后的参数 |
| 第四层 · 独立评估 | ⑦ [原生复验](../motionlab/evaluation/) | 从站立出发能否完整做一次，换条件还能否完成？ | 逐条件结果、失败时刻、实际深度和回站表现 |
| 第五层 · 实验管理 | ⑧ [实验编排](../motionlab/experiments/) | 如何启动、记录、复现和恢复一次实验？ | 配置、数据指纹、日志、断点和复验表 |

### 第一层 · 同一个人体，两种物理后端

① [人体构建](../motionlab/body/high_flexion.py)使用 354 路肌肉，统一骨段长度、质量和惯量、关节坐标和限位、肌腱路径、足地及大腿小腿接触。生产与训练按人体指纹和解剖通道顺序校验。改变身体比例时，示范人体和受控人体必须匹配。

② [原生 MuJoCo](../motionlab/infra/native.py)负责双精度独立复验，[MuJoCo Warp](../motionlab/infra/warp.py)提供批量仿真。每次决策最长 40 ms，包含 20 个 2 ms 物理步。兴奋指令经过激活动力学产生肌肉张力和关节力矩，物理引擎求解运动与接触。禁止隐藏关节力矩、手写控制器、逐帧覆盖姿态或放宽物理限位。后端优化须保持相同物理精度、终止语义和有效样本口径。

### 第二层 · 生成动作目标

③ [示范生产流程](REFERENCE_LIBRARY.md)复用 Web 的深蹲几何，在与训练匹配的 MyoFullBody 上重建动作。[当前配方](../configs/squat-library.json)的股骨、小腿、腰段比例范围为 0.90～1.10，跟距为 250～550 mm，脚尖外开为 5～45°。同一身体可尝试多种站姿、手臂姿势、节奏和蹲深。依次检查姿态、腰段变化、足部、关节、接触和逆动力学残差，按实际达到的深度记账。

按完整身体和站姿网格划分训练、开发与测试集。同一轨迹的相邻帧始终同组。库中保存运动轨迹、关键点、速度、重心、腰段和站姿募集等信息。重置时可用逆动力学和肌肉募集求初始激活。**示范只告诉策略身体要往哪里运动，库中没有整段 354 路发力答案。** 每次重置后，策略独立生成全部肌肉指令。

### 第三层 · 一个 40 ms 决策怎样产生学习信号

```mermaid
flowchart TD
    ref["③ 示范的下一帧"] --> goal["⑤ 构造跟踪目标"]
    obs["① 身体条件、当前状态和历史"] --> goal
    obs --> net["④ BodyTransformer 共享编码器"]
    goal --> net
    net --> actor["Actor 预测兴奋分布"]
    net --> critic["Critic 估计状态价值"]
    actor --> sample["⑥ 探索采样"]
    sample --> sim["② 物理仿真执行 354 路肌肉指令"]
    sim --> state["实际新状态"]
    state --> score["⑤ 跟踪奖励和终止"]
    goal -->|同一目标| score
    state -->|下一次决策| obs
    critic --> learn["⑥ 批量计算 GAE 并执行 PPO"]
    score --> learn
    learn -.->|更新整个网络| net
```

例如，示范要求骨盆在下一次决策时更低。Actor 只看到当前实测状态、过去记录和示范目标。它先选择肌肉指令，物理引擎再算出实际动作。奖励比较这一次真实位移与目标位移。实际新状态成为下一次决策的输入，未来的真实状态不会提前进入网络。

**④ [BodyTransformer](../motionlab/models/body_transformer.py)** 将关节、躯干、肌肉和身体属性分别编码。跟踪版使用 429 维紧凑状态、最近 5 次采样、实际上一条指令及有效标记。六个条件为跟距、股骨长、小腿长、腰段长和左右脚尖角。另有 10 个 12 维输入，涵盖 8 个解剖点的下一帧目标、重心和腰段目标及当前足部反馈。

| 网络部分 | 结构与职责 |
|---|---|
| 共享编码器 | 6 层，宽度 128，4 个注意力头，整合身体、历史和目标 |
| Actor | 6 层解码器，354 个肌肉查询，共享线性层接 Sigmoid 得到兴奋均值。当前肌肉激活经编码器参与决策，输出层没有激活直连 |
| Critic | 3 层价值解码器，估计未来回报。独立复验只加载 Actor |

**⑤ [任务与奖励](../motionlab/tasks/tracking.py)** 使用同一个下一帧目标指导动作并评分。质量分中，关键点位置、速度、重心和腰段姿态的归一化误差权重分别为 40%、20%、25%、15%。再用实际与示范的位移方向和幅度评分。示范移动时原地不动拿不到正分，示范停留时还检查已达到的峰值深度，防止一直站立等到最后。严格物理失效记 −1。公式和消融开关见[跟踪专家手册](TRACKING_EXPERT.md)。

**⑥ [强化学习](../motionlab/training/)** 分五步执行。

1. [起点筛查](../motionlab/evaluation/phase_starts.py)只使用训练分区的合格状态，按站立、下降、制动前、底部、起身分别以 20%、20%、25%、25%、10% 起步。
2. [自动课程](../motionlab/training/phase_mix.py)保留一半基础采样概率，另一半按各阶段的跟踪困难程度分配。
3. [探索与采样](../motionlab/training/tracking_rollout.py)按逐肌肉对角高斯采样，初始标准差 0.02。历史保存实际执行的有界指令，PPO 用裁剪前的采样值计算概率。
4. [优势估计](../motionlab/training/online.py)使用 GAE，γ 为 0.995，λ 为 0.95。保留致败动作，屏蔽终止后的无效样本。尚未结束但被批次截断的轨迹用下一步价值估计剩余回报。
5. [PPO 更新](../motionlab/training/actor_critic.py)联合优化策略裁剪损失和 0.5 倍的平滑 L1 价值损失。裁剪幅度 0.2，平均联合 KL 上限 0.025。全网可训练，独立评估关闭探索噪声。

### 第四层 · 分开回答四个问题

⑦ [独立复验](../motionlab/evaluation/tracking.py)重载 Actor，在原生双精度 MuJoCo 中从站立开始，关闭噪声，途中不重置。每条结果要说明是否给了下一帧目标。

| 问题 | 判断依据 |
|---|---|
| 能否跟踪并回站？ | 对照实际与参考深度、全程完成标记、双髋位置、腰段变化、失败原因和末段回站。阶段起步单列 |
| 是否达到历史 ATG 标准？ | 独立核查 480～485 mm、双髋低于膝、双侧软组织接触代理、支撑、关节及稳定回站。示范库的接触等级只描述参考姿态 |
| 换身体和站姿还能做吗？ | 分列原条件、未见体型、未见站姿及组合的成功数和总数。训练分区复验只反映训练条件 |
| 能否自主完成？ | 默认跟踪复验仍提供下一帧目标。撤除参考后的独立成功率另行验证，关闭探索噪声本身不能证明自主控制 |

### 第五层 · 从哪里进入，如何复现

⑧ 在 `model-train-new` 使用 [train.py](../train.py) 统一调度。[配置](../configs/defaults.toml)和[示范参数](../configs/squat-library.json)随代码管理，私有数据、权重与运行日志放在 `runs/`。以下帮助命令只查看接口。

| 入口 | 范围 |
|---|---|
| [`python train.py library --help`](../motionlab/experiments/reference_library.py) | 生成、校验和恢复示范库，记录样本来源及淘汰原因 |
| [`python train.py track --help`](../motionlab/experiments/tracking.py) | 从训练分区采样，训练跟踪专家，保存网络、优化器、采样难度、随机状态，重载后独立复验 |
| [`python train.py benchmark --help`](../motionlab/experiments/pipeline.py) | 历史冻结任务的吞吐基准，单独报告计时。新跟踪任务的 GPU 吞吐需在 `track` 实测 |

**当前进度**见[计划](EXPERIMENT_PLAN.md)、[实验记录](EXPERIMENT_TRACKER.md)和[500 条示范扩量审查](results/tracking-scale-review.md)。已有示范库和跟踪接口。恢复原输出层后的正式训练、CUDA 端到端核验、跨条件泛化和无参考自主蹲起仍待验证。后续扩展到硬拉、卧推和引体向上时，优先复用网络、PPO、仿真及调度，逐项补齐动作示范、必要接触、任务规则和独立验收。

以下章节保留旧实验的复现命令和工程约定。`guided`、`scratch`、`train` 与 `phase` 的历史权重和成绩不计入上述跟踪专家。

## 从零启动标准人体

当前通过单条件复验的入口是 `python train.py guided`，实测见 [58–63](results/study62.md)。[完整复现](../motionlab/experiments/studies/early_support/)按 `plan → probe → fit → visits → fit` 运行。`plan` 仅搜索候选，`probe` 核查物理连续性并测量肌肉响应。`fit` 不接受初始权重，多次指定 `--visits` 可累积纠错数据。`refine` 使用刚拟合的网络和独立价值网络运行 PPO，可选 `--reference` 计分。模型、动作数据、训练分支、评估目录分别保存。

```bash
python train.py guided check runs/web-source runs/experiments/62-hold/policy.pt \
    --out runs/experiments/62-local-check
```

`check` 只在初始化用 Web 几何和静态肌肉募集。随后只给网络当前身体状态，执行权重中的递归预测及反馈。独立验收不用示范。`--checks 32 --seed 12501 --sigma .0015 --continuous` 追加配对执行误差测试，固定指令回放仅供诊断。每次使用新输出目录。`guided` 与 `scratch` 使用原生双精度 CPU 后端和现有物理合同，当前仅提供部署权重，不提供跨进程 PPO 续训或 GPU 路径。

### 直接 PPO 对照

`scratch` 接受 Web 初始站姿源和一个新输出目录，使用原生双精度 MuJoCo。按下列顺序启动两个独立进程。需要本地安装原版 354 路人体和已核对的标准体型示范。`--reference` 只用于奖励，省略时仅按任务进度计分。

```bash
python train.py scratch runs/web-source --out runs/experiments/57-task
python train.py scratch runs/web-source --out runs/experiments/57-mimic \
    --reference runs/family/return350/serial.npz
```

默认单体型，跟距 350 mm，目标重心下降 400–405 mm 后稳定回站。两组的 `--init static` 由自然站姿的肌肉激活初始化一次输出偏置，其他网络参数随机初始化。`--init uniform` 仅提供统一初始兴奋对照。没有历史权重参数。该命令不复用旧学生的动作查找、记忆、归一化或优化器。输出 354 维联合高斯经 sigmoid 映射的兴奋，部署时用分布中心。

| 位置 | 责任 |
|---|---|
| [short_history.py](../motionlab/models/short_history.py) | 随机初始化的短历史策略和独立价值网络 |
| [squat_observation.py](../motionlab/tasks/squat_observation.py) | 当下观测、6 个已结束的决策区间，以及独立复验的传感器读数 |
| [squat_progress.py](../motionlab/tasks/squat_progress.py) | 下蹲、低速、回升与稳定的计分，示范质量开关和终止 |
| [squat_rollout.py](../motionlab/training/squat_rollout.py) | 调用已有原生批量仿真，独立重置、物理预算和跨批引导 |
| [online.py](../motionlab/training/online.py) | 变长决策的 GAE、联合似然和 KL、带回退的 PPO 与价值优化 |
| [scratch.py](../motionlab/experiments/scratch.py) | 根入口编排、记录、保存复读和关闭探索的独立复验 |

每次更新推进约 327,680 个 2 ms 积分步。每回合最多 461 个 10 ms 记录，每 4 个记录发一次新指令。触发物理终止的动作计入训练并停止引导，后续空槽不计入预算。仍有效的跨批状态连同传感器历史一起保留，末批补齐物理预算。每次发布重新读入刚保存的 Actor 核对指纹，另用标量 MuJoCo 从站立开始，关闭噪声，不看参考也不中途重置。`evaluation.csv` 中 `uninterrupted_ticks` 才是首次失败前的有效长度。

`scratch` 保存的是独立复验用的策略。现有 `train`、`phase`、`extend` 仍处理原训练格式。新入口暂未提供跨进程中断续训或 Warp 后端。速度与旧 GPU 基准分开报告。第 57 组专属的取数、补样、比较和制图见[实验目录](../motionlab/experiments/studies/scratch_squat/)。

## 可独立移除的实验扩展

[第 56 组](../motionlab/experiments/studies/learning_signal/README.md) 通过 Python 调用根入口，具体网络、特征、采样名单与对照只存在该目录。正式默认任务未改。`train.main(..., training_options=...)` 可注入预建环境、训练集子集和目标对象，不能把开发或盲测条件放进训练集。固定条件索引同时定位物理模型和初态。每条曲线保留实际采到的条件编号，可核算不同训练方法的曝光次数。

额外探索过程要与回放的条件似然配套，且与队列补位或外部执行误差互斥。优化前后钩子可记录优势、预测误差和动作似然。额外训练状态通过 `state_dict` 单独存入可续训检查点，与推理无关。特殊实验用同一实验入口、原设置与 `--resume` 恢复。若训练目标、条件或辅助状态不匹配即拒绝恢复。保留普通 `train`、`extend`、`phase` 及独立原生复验的原有路径。

## 命令迁移

| 原脚本 | 新命令，后接原参数 |
|---|---|
| `train.py` 或 `family_scale.py` | `python train.py` |
| `phase_ppo.py` | `python train.py phase` |
| `family_panels.py` | `python train.py panel` |
| `native_eval.py`、`native_eval_check.py` | `python train.py native-eval`、`python train.py native-check` |
| `native_eval_pipeline.py` | `python train.py benchmark` |
| `pipeline_benchmark.py` 等单组历史程序 | `python -m motionlab.experiments.studies pipeline_benchmark` |

演示及脚本使用 Python 3.12。在工程根目录执行，无需为仓库源码设置 PYTHONPATH。原文件路径已移除，复制旧命令时请替换前缀。兼容入口接受文件名或不带扩展名的模块名，不执行任意路径。旧的已冻结发布包可继续使用其自带启动脚本。

[默认参数](../configs/defaults.toml)按普通训练、分组实验和已核验的 CPU 配置分开。命令行可覆盖已有参数。断点恢复和固定计时对照仍按保存的条件检查。正式训练不会继承计时任务的奖励或预设学生。

## 如何隔离实验

`train.py` 只注册通用工作流。`configs/defaults.toml` 提供新任务默认值。`train`、`phase` 和固定预算的 `benchmark` 仍使用同一个物理后端。独立复验从 `panel`、`native-eval` 和 `native-check` 进入。延长旧训练用 `extend`，沿用断点记录的物理选项。

专用配置、消融、启动脚本、分析、绘图、回放和专用测试放进 [studies 下的同一子目录](../motionlab/experiments/studies/README.md)。实验之间用已有文件格式交换数据。正式模块、入口注册、包初始化、缓存键和发布脚本均不得读取实验源码。跨实验的通用能力提到对应业务层，仅历史实验复用的部分放在 `studies/_shared/`。正式发布时只带通用工作流和运行资产。旧命令更换启动前缀后仍接受原参数。

```bash
python -m unittest discover -s tests
python -m unittest discover -s motionlab/experiments/studies -t .
```

[边界检查](../tests/test_layout.py)覆盖延迟导入、相对导入和源码路径。删除某个实验应不影响主线及其余实验，任何排查均在独立临时副本完成。站姿缓存按当前构造函数、模型、依赖、人体代码和 Web 输入计算。旧缓存首次可能重建，已有文件留在原处。更早的 Adam 断点仅在参数组、顺序和两份动量形状可核对时补齐缺少的配置，原文件只读。

## 历史 Student 和 PPO 实验经过哪些模块

| 边界 | 负责内容 | 主要代码 |
| --- | --- | --- |
| 仿真和并行调度 | 原生双精度 MuJoCo、Warp、异构人体排布、物理槽位和有效前缀。返还状态与测量量。 | [infra](../motionlab/infra/)、[native_batch](../motionlab/infra/native_batch.py)、[肌腱与力臂](../motionlab/infra/warp_paths.py) |
| 人体 | 编译肌骨、接触与坐标，按比例生成身体，求自然站姿并测量实际跟距和骨段长度。 | [physics](../motionlab/body/physics.py)、[subjects](../motionlab/body/subjects.py)、[anatomy](../motionlab/body/anatomy.py)、[resets](../motionlab/body/resets.py) |
| 数据 | Web 参考、Teacher 搜索、闭环重放、示范准入、累计来源与反馈数据。 | [teacher](../motionlab/data/teacher.py)、[examples](../motionlab/data/examples.py)、[visits](../motionlab/data/visits.py)、[student_data](../motionlab/data/student_data.py) |
| 神经网络 | 身体编码、循环记忆、预测和主动反馈，输出 354 路兴奋。推理只需模型、身体条件与当前状态。 | [models](../motionlab/models/network.py)、[policies](../motionlab/models/policies.py) |
| 任务与学习 | 动作成功、失败、奖励和恢复规则在任务中定义。监督拟合、探索、采样、配对优势与 PPO 分开实现。 | [squat](../motionlab/tasks/squat.py)、[training](../motionlab/training/)、[单轮更新](../motionlab/training/loop.py) |
| 独立评估 | 原生 MuJoCo 从站立复验、同条件配对、按完整面板测新增和遗忘。 | [validation](../motionlab/evaluation/validation.py)、[evaluation](../motionlab/evaluation/metrics.py)、[panels](../motionlab/evaluation/panels.py)、[evidence](../motionlab/evaluation/evidence.py) |
| 实验管理 | 解析参数、组装环境、保存配置、日志、断点和评估通知，分离私有云端资产。 | [experiments](../motionlab/experiments/)、[artifacts](../motionlab/data/artifacts.py)、[AutoDL](../cloud/autodl/publish.py) |

原来的 `family_scale.py` 在同一处处理环境创建、优化、恢复、评估和命令行。原来的 `motor_ppo` 与 `rollout_pool` 双向引用，`family_ppo`、`family_study` 和 `warp_batch` 也有反向引用。现保留兼容入口，由上表的模块执行主线代码。推理加载旧版潜变量策略时只引入兼容网络。仿真层无需导入训练算法，复验也无需加载 Teacher。

## 怎样改动一层而保住其他层

- **调整奖励**时改 `tasks/squat.py` 和训练专用的 `training/objective.py`，保留独立原生验收。对每一项新机制保留单独开关、原基线、完整候选和逐项去除的同预算比较。
- **调整探索**时改 `training/exploration.py`。采样必须保留真实抽样值、均值、标准差和有效决策掩码，动作截断与执行误差分开处理。PPO 概率和存档中的随机流必须与实际采样一致。
- **更换后端**时通过 `experiments.runner.run(..., setup=...)` 提供上下文管理器，返回 `(env, initial, conditions, schedule)`。默认由 `runtime.worlds` 创建。任务提供终止判断。相同初态的正负探索对、致败指令、时间步、有效前缀和回报均需对齐。允许恢复的关节事件不能提前释放槽位。
- **更换动作**时先定义任务、可用的测量量和独立验收，再从实验入口传递同一个任务给环境和采样器。当前默认深蹲的深度、时长、双髋与回站规则不适用于硬拉等动作。复用网络、PPO 和调度不代表新动作已具备物理条件。
- **增加体型和站距**时从 [cohort](../motionlab/data/cohort.py) 声明训练、开发和盲测名单。新数据按整条动作和条件归类，避免相邻帧跨集合。已披露的历史测试不能当作全新盲测。

## 如何运行

以下命令说明各阶段之间的数据接口。权重、人体、Web 文件和原始示范是私有输入。输出均写到空目录或新文件。实际训练前先恢复相应版本的输入，并核对数据盘与预算。

### 示范和 Student

1. `prepare` 根据实际身体生成站姿缓存。`teach` 用 Web 参考和真实物理搜索产生候选。当前这一批 Teacher 入口沿用原 270 和 350 mm 站距配置。
2. `harvest` 从训练条件里的成功记录提名。默认只查原 256 项，`--count 304` 加入前 48 个扩展条件，`--count 512` 覆盖更宽的训练范围。完整表中的开发记录不进入候选。先用 `--preview` 可只看候选。正式收录时重新从站立跑闭环，再独立重放全部肌肉命令，逐帧核对状态。
3. `expand` 从初始 16 条学生及全部累计原始数据重建扩充版。传入 `--previous` 核对上版来源，`--data-root` 指向按台账恢复的数据目录。`audit` 检查全部来源、状态和实测反馈。新增来源通过 `--register` 写新清单，历史清单仍保留。
4. `transfer` 可选 `--smooth` 或 `--feedback`，用于同示范集的独立对照。拟合完成后须做独立复验。校验运行只能说明代码可用，正式模型按完整面板选择。

```bash
python train.py audit inputs53/originals/record16 . inputs53/expanded.json audit102.json
python train.py harvest web inputs53/expanded.json visits-next --count 304 --preview \
  --source grownB exp/53-grown-B/policy.pt analysis53/grown.csv \
  --source grownA inputs53/expanded.pt analysis53/grown.csv \
  --source B exp/53-transfer-B/policy.pt analysis53/BD-transfer.csv
```

### PPO 与复验

`train` 运行单个配置。`--device native` 使用 CPU 原生仿真，`--device cuda:0` 使用 Warp 及 CUDA。新训练可以切换设备，中断续训需沿用原设备与配置。启用可选后端优化前要重做对应环境的一致性检查。

```bash
python train.py train student.pt web exp/check --cache reset --count 256 \
  --device native --pairs 33 --updates 2 --epochs 2 --threads 3 \
  --seed 7 --sigma 0.0006 --error 0 --layerwise --lr 1e-6 --optimizer --keep 1
python train.py extend exp/continued --checkpoint exp/check/policy.pt \
  --student student.pt --web web --cache reset --more 1
python train.py validate web analysis/check.csv train256 \
  --model student student.pt --model policy exp/continued/policy.pt
```

上例假定使用只含原 256 个条件内示范的学生。102 条学生含两个更宽范围的条件，训练时应让范围覆盖全部来源。第 53 组的固定任务使用 `phase`，必须有同一个初始 Student 对应的 256 条无扰动原生复验。组名由 `--arms` 明确选择。每个组各用一份初始化和随机流。新实验需重新生成与所用学生匹配的保护表。

```bash
python train.py phase student.pt exp/paired analysis53/baseline256.csv \
  --arms legacy full raw terminal free --device cuda:0 --pairs 256 --updates 16
python train.py panel web development analysis/full.csv --workers 4 \
  --model full-4 exp/paired-full/step4.pt --model full-8 exp/paired-full/step8.pt \
  --model full-16 exp/paired-full/policy.pt
python train.py compare analysis53/baseline256.csv analysis/full.csv development \
  --policy full-4 --policy full-8 --policy full-16
```

`panel` 对每组权重要求相同训练历史，`compare` 跨表逐个比较同一身材和站距，分开统计保留、丢失、新增。普通数据拆分用 `validate`。编译批量推理只适用于核过的 PPO 网络，原生 Student 使用通用入口。

### 选择已验证的加速路径

新任务从 `train.py` 进入。`train`、`phase` 和 `benchmark` 共用 [runtime](../motionlab/experiments/runtime.py) 的物理配置、同一套世界创建和训练循环。只有测速固定第 53 组的学生、目标和样本预算。旧单组测速入口和 `family_panels.py` 转发到同一执行逻辑。

- 对使用 `--device cuda:0 --pairs 256` 的原版 354 路深蹲，已核验平台自动使用紧凑批次和五项 CUDA 优化。核验范围为 Linux x86-64、RTX PRO 6000 Blackwell Server Edition、Torch 2.8.0+cu128、MuJoCo 和 MuJoCo Warp 3.16.0、Warp 1.18.0、可用 nvcc。CPU、其他批量、可恢复终止和槽位队列不会自动开启。手动指定部分算子时按原组合执行。
- `--no-fast-physics` 关闭自动优化，`--fast-physics` 显式选择完整方案。两个开关均保留物理兼容性检查。训练配置记录展开后的具体算子。续训从断点恢复原配置，冲突时停止。不能用新默认值升级旧断点。
- 同一 Linux 软件环境有 cc 时，`panel` 对纯 `muscle-ppo-v1` 权重自动选择 22 个线程、批宽 7。原始 Student、混合权重和未核验环境使用逐人复验。用 `--no-fast-native` 强制独立标量复验。显式 `--fast-native` 可用于新平台核对。自动模式的推理一致性检查失败时重做标量整表，物理计算错误仍直接上报。

以下命令展示新实验的用法。先备齐本次 Student、它自己的原生保护表、几何表、Web 文件和重置缓存。使用全新输出目录。

```bash
python train.py phase student.pt exp/new baseline256.csv \
  --arms full --device cuda:0 --pairs 256 --updates 16
python train.py panel web development analysis/new.csv \
  --model full-4 exp/new-full/step4.pt --model full-8 exp/new-full/step8.pt \
  --model full-16 exp/new-full/policy.pt
```

`panel --fast-native` 用同一个原生 CPU 进程复验多份配套 PPO 权重。可用 `--history` 传同一面板的单份历史 CSV，只读条件名和时长。线程数和批宽来自本次机器实测。原始 Student 仍用通用评估。更换计算平台后先用同权重、同条件标量结果运行 `python train.py native-check 原表.csv 新表.csv`，除用时外必须相同。

上面两个命令串行运行。[连续测速](GPU_SIMULATION.md)用 `benchmark` 把冻结任务的训练和复验重叠，复用资源并独立重置各组。不同模型的正式研究请用 `train` 或 `phase`，避免沿用测速任务固定的学生和目标。

### 断点和发布

- `stepN.pt` 是用于独立复验的权重。`policy.pt` 只有在启用 `--optimizer` 并包含优化器、迭代号和两套随机状态时才可续训。评估回调在完整断点落盘后发出。普通续训使用 `extend`，有分组目标的续训使用 `phase --resume` 和原组名。热启动单独记账。
- 配置需匹配来源、体型名单、任务、动作表示、探索、学习率、物理后端和学习目标。不同输出目录和运行时间允许变化。每次新训练使用独立目录。独立复验和结论齐备后再处理输出，保护上游示范、已发布权重和仍需恢复的断点。
- AutoDL 发布包检查原生和 CUDA 源码。发布带学习目标的断点时传入 `--geometry geometric-only.csv --certificates analysis53/baseline256.csv`，文件须匹配断点的哈希。恢复包内对应为 `geometric-only.csv`、`certificates.csv`。运行和临时缓存落实例数据盘，保留的私有资产和结果归档到同区文件存储。Git 只收代码、文档和允许公开的数值结果。

## 早期分层验证

使用旧版 `25bb17e`、同一份 16 条 Student 和种子 7 做本机回归，原生 MuJoCo 3.16.0、PyTorch 2.6.0、3 对并行条件、两轮各两次优化。另一路从旧版第一轮断点恢复，最后从空目录解包再做一次恢复。

| 检查 | 结果 |
| --- | --- |
| 连续训练与旧断点恢复 | 51 个张量、66,615,132 个值完全相等，覆盖网络、优化器和两个随机流。逐轮非计时指标一致。 |
| 原生复验 | Student 与 PPO 各 16 项。新旧、恢复和空目录恢复的 32 行各 41 个非计时字段完全相同。 |
| 物理后端 | 本地 Warp 的 CPU 路径用 6 路人体、12 个测量时刻和并行肌腱计算。命令、状态和测量的 45,468 个数完全相同。 |
| 打包 | 从 Git 提交独立导出，包内 35 个模块齐全。旧入口和新入口能加载 16 条模型、读取 102 条台账并复算新版学生的对照结果。 |

本次云端补跑按暂停记录使用冻结的实验 53 源码。此次工程迁移尚未在 CUDA 上重新做数值对照。再次用云机开展新训练时，先在同一设备重放相同输入，核对权重加载、肌肉指令、物理前缀、成功判定和一次更新，再使用新入口。

## 目录迁移核对

以 `2da9c82` 为基线。移除全部历史实验的临时副本通过 77 项主线检查。第 64 轮旧断点在首次更新前恢复 23 份模型状态、13 组 Adam 状态和两个随机流。两种体型共四个站距的八类逐步数组及判定与原版逐项相同。对照既有原生表 1,584 行，非计时字段全部一致。另移除 `tracking` 后其余 151 项中 147 项通过，4 项缺少历史私有录制文件。此轮只验证工程迁移，没有新增训练或 GPU 测速。
