# 研究对照 · 论文、权重与备选实验

[总设计与路线图](../README.md)

**目标**　解释首选路线的依据，保留可复现的备选实验。

**路线**　核实证据口径 → 同配置复现 → 单因素对照 → 独立模拟器评估

主线使用 [W0 的 PyTorch 100 Hz 配置](01-reproduce.md)。本页区分论文结果、开源实现与备选实验。下列数字均不能直接当成自主负重深蹲的预算或验收结果。

## 论文对照

| 来源 | 任务与对照 | 可借鉴的结果与限制 |
| --- | --- | --- |
| [SuperMimic v3](https://arxiv.org/pdf/2610.28480) §3、图 4–5、附录 B–D | Unitree G1，LAFAN1 40 段。尽量匹配网络、观测、奖励等 | 1 张 H100 在 1.2 h 内达到评估回报 0.82，模拟器 PPO 在 18 h 内未达到。另一个对 SONIC 的千倍卡时比较跨硬件、数据量及训练系统，不能用于深蹲估价。原作者明确未覆盖物体交互 |
| [肌肉版论文摘要](https://arxiv.org/abs/2611.33460) 与 [开源实现](https://github.com/kaibohex/muscle-supermimic/tree/d629c12fa18fafaa53cce051408e44c922f56bd7) | KIT 972 训、108 测。MyoFullBody 354 个执行器和 MS-Human-700 两种身体 | 1 张 RTX 5090、编译缓存已热，锁手 MS-Human-700 达到留出归一化回报 0.83 平均 6.3 分钟，原配方 3.9 h。MyoFullBody 报告约 34 倍提速。比较的是两套世界模型配方，0.83 是回报，不能解释成深蹲成功率 |
| [MuscleMimic v2](https://arxiv.org/html/2603.25544v2) 图 3、Methods | MM-Motions-95h，99.7M 参数世界模型方案对 PPO | 达到 90% 训练跟踪成功率估计分别用 1×H100 约 1.1 h、4×H100 约 24 h。约 22 倍墙钟、87 倍卡时差。大模型世界模型组每种数据比例跑一个种子，完整预算 6170 万模拟器步。最终测试跟踪成功率约 89.5%，不保证肌力精度 |

**提速的两个独立来源。** G1 原文图 5 在 2048–16384 并行规模下，模型单步比 MuJoCo Warp 快 10 倍以上。另在走跑子集上让 PPO 也使用世界模型，直接反传到达同等回报约少用 64 倍想象步。前者减少单步开销，后者减少采样需求。两项实验不能相乘当端到端提速。短视野加 Critic 还避免整次深蹲反传的显存和误差累积。局限在于梯度来自近似模型，低预测误差不保证动作导数正确。

## 可选的 50 Hz 快速配置

以 [训练说明](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/docs/training.md)、[任务定义](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/docs/mdp.md)、[网络](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/rl/supermimic/networks.py)、[训练循环](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/rl/supermimic/runner.py) 和 [快速配置](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/scripts/train_blink.sh) 为准。快速配置与默认配置分开复现。

| 模块 | 快速配置与工程含义 |
| --- | --- |
| 动力学 | 3×1024 MLP 输入朝向不变的骨骼特征及步前、步后激活。按 MuJoCo 规则解析推进激活，预测速度增量、位姿小修正及足底接触。用新旧速度半隐式积分，状态误差按分量尺度归一化并设下限 |
| 时序 | 50 Hz 控制，每步 10×2 ms。k=4 覆盖 80 ms，H=16 覆盖 320 ms。默认 100 Hz 下为 k=8、H=32。改频率时按秒重算折扣、窗口、缓冲和探索强度 |
| 优化 | 1024 环境，缓冲每环境 500 步，模型每轮 5 批×2048 个窗口，策略 2048 条想象轨迹。前 200 轮只训模型，学习率 4e-4，γ=0.98、λ=0.9，策略 EMA 0.995。Muon 用于策略和模型隐藏矩阵，配合 CUDA Graph、异步采样及 Beta 探索 |
| 观测 | 快速变体省去肌肉长度、速度、力的显式观测，保留兴奋与激活。省掉的是想象步骤中计算肌腱几何的开销，MuJoCo 仍有肌肉动力学。深蹲另测去掉力反馈是否损害未知扰动恢复 |
| 边界 | 原肌肉版没有物理条件随机化，不能默认识别负重和肌力变化。镜像增强只用于身体与任务对称的试次，单侧干预时关闭或同步交换所有左右条件 |

- 50 Hz 下 H=16 只覆盖 0.32 s。原 γ=0.98 对 4 s 后的奖励权重约 0.018。对照 γ=0.994（约 0.30），重点比较底部的 Critic 估值与物理回放实际回报。任何改变奖励上下界的实验都需重算价值裁剪范围。

## MuscleMimic 的数据、算力与权重

以 [论文 v2](https://arxiv.org/html/2603.25544v2) 的 Methods、图 3、表 1 和图 6 为主。以下步数均按所有并行环境合计的控制步计。示范时长、模拟步数和 GPU 小时分别计量。

| 实验 | 数据 | 训练和评估 |
| --- | --- | --- |
| KINESIS | KIT 步行、转身和跑步，972 训、108 测，合计约 1.9 h | v2 对比 1 或 2 张 H100、8192 或 16384 环境，约 12 亿步/种子，另有 40 亿步条件。这些对比不代表发布权重的训练记录 |
| MM-Motions-95h | AMASS–PHC 11261 段、BONES 24000 段，共 94.80 h。31778 训（约 86 h）、871 验、2612 测。筛选了不依赖外部物体或场景的动作 | MM-100 PPO 用 4 张 H100，达到训练成功率 90% 估计约 24 h，即约 96 卡时。表 1 单策略测试成功率 89.52±0.04%，覆盖率 91.31%，关节角 RMSE 7.72°。阈值为平均标志点偏差 0.5 m，三次评估种子。此时间不等于最终权重总成本 |
| 其他对照 | 同一大数据集 | 1 张 H100 约 1.1 h 达标的是 SuperMimic 大网络世界模型实验。96.20% 来自六策略事后选优。二者均不能当作单 PPO 的结果 |
| [v1 附录 D 表 8](https://arxiv.org/html/2603.25544v1) | 旧版全身模仿 | 158.7 亿步，8192×50，32 个小批。H100 80 GB 基准约 1.3 万步/s。单片段挥手等少于 1 亿步，转体踢约 10 亿步。这些是有参考的历史量级，无负重自主深蹲实测 |

上述成功是给定参考动作后跟踪至结束。原论文没有证明自主负重深蹲或个体肌肉张力准确。全研究的总卡时、两个权重各自的完整账单均未核实。

### 两个可下载的 PPO 权重

| 项目 | [mm-fullbody-base](https://huggingface.co/amathislab/mm-fullbody-base/tree/main) | [mm-motion-100](https://huggingface.co/amathislab/mm-motion-100/tree/main) |
| --- | --- | --- |
| 快照 | 0e308c8，747 MB，[配置](https://huggingface.co/amathislab/mm-fullbody-base/blob/main/config/metadata) · [计数](https://huggingface.co/amathislab/mm-fullbody-base/blob/main/metadata/metadata) | 618ba47，746 MB，[配置](https://huggingface.co/amathislab/mm-motion-100/blob/main/config/metadata) · [计数](https://huggingface.co/amathislab/mm-motion-100/blob/main/metadata/metadata) |
| 数据与目标 | KINESIS，GoalTrajMimic，显式相位，偏移 0/20/40/60/80 | MM-Motions，GoalFullBodyTracking，自身朝向坐标，偏移 1/20/40/60/80 |
| 已采样步数 | 19500 × 8192 × 20 = 3,194,880,000 | 14900 × 32768 × 20 = 9,764,864,000 |
| 每次更新 | 163840 样本，128 批，每批 1280 | 655360 样本，256 批，每批 2560 |
| 注意事项 | 旧 schema 2.1，按[官方工作流](https://github.com/amathislab/musclemimic/blob/47b653db2bce25de834360d2ee6b2dd88142bd78/docs/workflows.md)走通后再换任务 | schema 2.2。配置记录 31974/875 条训练/验证轨迹，与[发布数据划分](https://huggingface.co/datasets/amathislab/MM-Motions-95h)不同，需对照清单和过滤日志，不能认定逐条一致 |

步数取 global_timestep 并用更新数反算，不能用计划 total_timesteps、target_global_timestep 或优化器 step 代替。100 Hz 下最大前瞻 0.8 s。大模型快照每控制步 5 个 2 ms 物理子步。两者都关闭手指，复现时逐个核实 XML 与时间基准。

### 如何学会控制肌肉

1. GMR-Fit 对齐人体比例，以两遍逆运动学满足关节耦合和范围，按实际接触几何修正地面高度，重采样并重算速度。示范提供运动目标，不提供逐肌肉控制标签。
2. v2 全身主实验采用自由根、32 个独立自由度和 354 个肌肉执行器。开启手指版本为 72/416。约 2400 维输入含关节、肌肉、足底、上一动作、下一帧相对误差和远期目标。以实际导出的字段为准。
3. 独立 Actor/Critic 约 49.9M/49.8M 参数。运行均值方差归一化，四组门控残差块加输出头，隐藏宽度 1408、5×2688、1408、768、384，LayerNorm 和 SiLU。对角高斯采样后经控制映射缩放、裁剪到执行器范围。原始动作与兴奋、激活、张力分开记录。PPO 用原始采样动作计算概率比。
4. JAX 将 MJX-Warp 积分、推理和更新编译在一起。每步兴奋经激活动力学及力长、力速关系产生力。跟踪奖励对误差做指数衰减后加权，叠加裁剪后的惩罚，下限为零。MM-100 相对位置权重 0.6，根位置、根速度、相对速度各 0.1，方向 0.01，关节角和角速度项为零。参考偏差、末帧等会终止试次。
5. 两份配置均用 Muon、学习率配置 4e-4、每批数据只过一轮、γ=0.99、GAE λ=0.95、策略和值裁剪 0.2、梯度范数上限 1、熵系数 0。v1 发现重复多轮更新会出现 KL 尖峰。v2 显示高探索噪声可造成持续共同激活，低噪声组步态肌电相关性约为高噪声组两倍。深蹲需独立验证。

## 备选路线的实施顺序

### 独立复现 JAX PPO

仅在单独的 MuscleMimic 仓库和实验目录执行。先试 mm-fullbody-base，再对比 mm-motion-100。只迁移已明确对齐的动作或教师标签，不能跨框架直接载入网络。

代码核查点为 [47b653d](https://github.com/amathislab/musclemimic/tree/47b653db2bce25de834360d2ee6b2dd88142bd78)。下列路径相对上游仓库。保留版本、数据授权、实际加载路径、解析后的配置、模型 XML、执行器名称序列、归一化统计和随机种子。模仿数据和权重分别核对使用条件。

- 官方入口为 `fullbody/experiment.py` 和 `fullbody/eval.py`。用独立输出目录，显式指定权重并关闭 auto_resume，避免 [engine.py](https://github.com/amathislab/musclemimic/blob/47b653db2bce25de834360d2ee6b2dd88142bd78/musclemimic/runner/engine.py) 优先加载本地旧档。先用获授权的 KIT 样本测固定初态的均值动作及固定种子采样动作，记录首步输出、短时漂移与整段成功率，再比较 CPU MuJoCo 和 GPU Warp。
- [公开目标注册表](https://github.com/amathislab/musclemimic/blob/47b653db2bce25de834360d2ee6b2dd88142bd78/musclemimic/core/goals/__init__.py) 中找到了 GoalTrajMimic，未找到 GoalFullBodyTracking。后者需要对应实现及坐标、排列、尺度的逐项对齐。不能仅靠更改类名或填零加载。若缺少匹配版本，先用 base 推进。实际恢复仍待验证。
- [轨迹目标源码](https://github.com/amathislab/musclemimic/blob/47b653db2bce25de834360d2ee6b2dd88142bd78/musclemimic/core/goals/trajectory.py) 要求 n_step_lookahead ≥ 1，取 1 仍包含参考。公开 [PPO runner](https://github.com/amathislab/musclemimic/blob/47b653db2bce25de834360d2ee6b2dd88142bd78/musclemimic/algorithms/ppo/runner.py) 显式恢复通常将 total_timesteps 当追加预算，自动恢复可能保留旧目标。检查 remaining_updates、实际学习率和 log_std 后再长跑。
- 下面是按官方工作流改写的 base 冒烟测试模板。路径为官方示例中的步行片段，需要本地已有对应的 GMR 缓存和验证数据。先用 Hydra 的 `--cfg job` 验证解析。切换为深蹲要改数据、验证集和环境，不能直接拿此命令训练自主任务。

~~~bash
uv run fullbody/experiment.py --config-name=conf_fullbody_gmr_resnet \
  wandb.mode=disabled experiment.auto_resume=false \
  experiment.resume_from=hf://amathislab/mm-fullbody-base \
  experiment.total_timesteps=1638400 \
  experiment.task_factory.params.amass_dataset_conf.dataset_group=null \
  'experiment.task_factory.params.amass_dataset_conf.rel_dataset_path=["KIT/314/walking_medium09_poses"]'
~~~

### 带负荷教师与蒸馏对照

**数据。** 先选 3–5 段高质量完整重复做过拟合测试，再扩到约 20–40 人、每人 5–10 次的试验规模。人数是采集预算，需画样本量曲线。按人划分训练/验证/测试，再做切片和镜像。记录体段、站距、杠位、总重、时间戳、视角标定和遮挡。优先同步三维标志点和杠轴两端，备选 [BigThree100](https://digital-media-lab.uni-bremen.de/BigThree100/) 双机位与右腕 IMU。先验明同步、尺度和重量字段，缺少校准时只作投影对照。腕部信号不能替代杠铃或测力台。

采用可见示范的教师和只见身体反馈的学生。另设直接 PPO 微调组，检验蒸馏有无增益。

1. **迁移权重。** 保存字段到列索引的映射。学生复制教师 Actor 的共享身体输入权重、后续残差块、动作头和对应归一化统计。第一块主分支及投影捷径同时移除参考输入，增加任务列，另算新字段统计。检查多帧拼接是否残留参考。不能映射时保留后层并重训输入层。重置价值头、回报归一化和优化器，先用学生回报拟合 Critic。改变输入后不直接整包 resume。
2. **离线蒸馏。** 冻结教师。先在成功轨迹上用学生可见字段预测教师裁剪前的均值，按执行器平均平方误差，固定探索方差。相同姿态可能对应下蹲和回升，用实际速度、已达深度事件和最近 100–200 ms 历史消歧，禁止时间查表。监测每个肌群的误差和执行器饱和率。
3. **学生自己采样。** 参考 [DAgger](https://proceedings.mlr.press/v15/ross11a.html)，在学生访问的状态上查询教师。只给教师按下行/上行及当前深度做单调配准，匹配同重量和站距。教师无法恢复、超出示范覆盖或配准不可信时跳过监督，保留失败给 PPO。不把教师执行的动作记作学生 on-policy 样本。
4. **纯任务 PPO。** 学生独立 rollout，最小化 PPO 损失加 λ 倍蒸馏误差。先把各损失按维度和批量归一，再按验证集无参考完成率将 λ 下降到零。最终阶段移除整个参考加载器和教师，Actor 与 Critic 均只用任务信息，单独训练和评估。另跑同初始化、无蒸馏的 PPO 与从零训练对照。
5. **改造范围。** 在独立 Python 目录实现任务工厂、站姿初始化、任务观测、奖励、终止和评估。逐项替换 ImitationFactory、TrajInitialStateHandler、GoalTrajMimic、MimicReward、参考偏差终止器。关闭自适应跟踪阈值、轨迹采样、参考结束处理和验证视频对轨迹的依赖。保留上游训练器和独立 V92 回放。

### 独立预算估算

**超参起点。** 单 H100 先用 1024–2048 环境×20 步，保持每批约 1280 样本，1 epoch。实测显存、接触溢出和吞吐后再扩。新层学习率 1e-4，迁移层 1e-5，必要时分阶段解冻。对照保留已学方差与低噪声初始化，记录裁剪前标准差、逐维 KL、饱和率和共同激活。官方示例重置标准差为 3 仅作对照。100 Hz 下 γ=0.99 的 4 秒末端回报权重仅约 0.018，比较 γ=0.997（约 0.30）及更长 rollout，保持批量可比。GAE λ 从 0.95 起，检查起始阶段价值误差。

| 独立阶段 | 单条实验路线新增环境步上限 | 退出或诊断 |
| --- | ---: | --- |
| 复现及接触测速 | 200 万 | 版本可复现，确认步数和控制映射。CPU/GPU 异常先排查 |
| 深蹲教师 | 5000 万 | 先过拟合少量示范，再测留出。站立即失败先查初态、姿态可达性和载荷 |
| 去参考 | 1 亿 | 无教师、无辅助能从独立站姿完成徒手及等效轻载。若只会跟踪，检查奖励、初态、阶段歧义和学生访问状态 |
| 自由杠 | 1.5 亿 | 先轻训练杆，再 20 kg，按 5–10 kg 递增。按实际能力停止，禁止为达重量改变肌力 |
| 泛化与扰动 | 另立预算 | 先随机化体段、负重和摩擦。干预首轮只评估，策略和归一化全部冻结，不发生梯度更新 |

该备选算例合计上限 3.02 亿步/路线。按端到端 3000/6000/12000 步每秒分别约 28/14/7 小时。假设只有一张卡，三种子完整重复约 84/42/21 卡时。以上为情景换算，不含编译、数据准备、离线蒸馏、评估和其他对照。每次改变接触、网络或并行数后，预热并同步设备，分段测量实际吞吐，用新增步数除以实测吞吐重新排期。达到预算仍未过关就保留失败并诊断。

## 可复用工具

- [MyoSuite](https://github.com/MyoHub/myosuite) 提供训练环境与肌肉模型。[MuscleMimic](https://github.com/amathislab/musclemimic) 提供运动重定向、全身策略与检查点。先核对代码、人体资产、权重和数据集各自的授权。
- [MS-Emulator](https://arxiv.org/abs/2603.29332) 讨论相似外部运动对应多种肌肉控制解。[OpenSim Moco](https://doi.org/10.1371/journal.pcbi.1008493) 可做简化起身的最优控制对照。

- [评估工具](https://github.com/amathislab/mm-evalkit) 可参考运动学、外力与神经肌肉分层评估方法。现有步态验证不能外推为重负荷深蹲验证。

## 交付与停止条件

每条替代路线单独记录版本、预算与可迁移字段。只有在相同物理验收条件下改善成本或能力，才考虑更换主线。

[总设计与路线图](../README.md)
