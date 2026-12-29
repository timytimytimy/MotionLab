# 第 80 组 · 从十条示范学习下一帧跟踪

本机单次试验，比较同一网络在训练前和训练后的表现。核心问题是从站立出发，原始网络能否学会在关节、接触和平衡都合格的情况下完成第一步，进而蹲到对应示范的深度并回站。所有 10 条都属于训练分区，没有用未见身材检验泛化。只验证用户指定的组合，不把收益归给某一项，也不改变默认训练入口。

## 改动和边界

| 机制 | 第 79 组 | 本次 | 验证方式 |
|---|---|---|---|
| 起点 | 每个阶段一个代表时刻 | 按站立、下降、制动、底部、上升分层，再随机抽合格帧 | 每次保存示范编号、阶段和 40 ms 帧号 |
| 初始激活 | 逆动力学估计 | 每次训练重置清零 354 路激活 | 关噪后分别用零激活、原始募集复验 |
| 训练终止 | 每 10 ms 按严格判定停止 | 每次决策结束时任一跟踪点误差超过 150 mm 即停。头过低、非足部落地仍提前停，数值异常报错 | 相同轨迹同时记录首次严格失败。独立原生复验沿用全部严格标准 |
| 失败计分 | 基线失败统一 −1，另有提前反馈对照 | 保留产生失败的动作和该时刻的实际跟踪分，失败以后停止累计 | 复算每轮有效决策数、末步分数和物理步数 |
| 批次 | 每批 400 个 2 ms 物理步 | 收满 2,048 个真实决策，连续 20 轮 | 每轮冻结采样策略，批次结束才更新，合计 40,960 次决策 |

起点离线筛查单独保持估计激活并推进 40 ms，1,037 个时刻中 1,007 个合格。包括站立 10/10、下降 354/354、制动 108/121、底部 65/72、起身 470/480。筛查产生的指令不会提供给策略。每次训练重新建立与该示范一致的姿态和速度，随后仅使用网络给出的肌肉兴奋。起点配比为 20%、20%、25%、25%、10%，最后不足 40 个起点的一组按剩余预算取用。动作中途起步的最大深度、跟完后半段的次数均不得算作从站立完成蹲起。

## 借鉴 KINESIS 的范围

依据官方 [Legs+Back 配置](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/cfg/env/env_im.yaml#L11-L24)、[随机起点](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_im.py#L541-L587)、[终止规则](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_im.py#L1159-L1176)与[跟踪奖励](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_im.py#L793-L889)，对齐以下计算。

- 对骨盆、头、左右小腿、左右脚踝、左右脚趾的世界坐标和线速度分别计算 24 个标量的均方误差。位置用米，速度用米每秒。终止使用八个三维位置误差的最大模长。
- 得分为 `0.6 exp(-200 MSE位置) + 0.2 exp(-5 MSE速度) + 0.1 exp(-3 (roll² + pitch²)) + 0.1 exp(-0.05 (||u||₁ + ||u||₂))`。姿态读取根部四元数，角度用弧度。能耗项用实际发给肌肉的有界指令。若发生提前硬停止，对准停止时刻的示范。
- 跟踪分只度量当前与参考的接近程度。首步目标离站姿很近时，几乎不动也可能得高分。严格复验另看首次越界时间、达到目标深度、完成全程和末半秒站稳。

保留本项目的人体与速度、分层起点、40 ms 控制和 2 ms 物理积分。KINESIS 使用约 33.33 ms 指令周期，其[初始化](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_im.py#L373-L424)对关节速度和根速度分开处理，新建环境的激活为零，不能据此断言它每次重置都会清空激活。此处明确清零，便于跨回合隔离。官方[学习配置](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/cfg/learning/im_mlp.yaml#L7-L17)为每批至少 51,200 次决策，优化 10 遍。我们每批为其 4%，优化 2 遍。这是一组适配试验，不能用来评价原论文的最终性能。

## 网络和优化器

从随机种子 7 新建原始 BodyTransformer，连同价值分支及可学习噪声共 3,723,109 个参数。不读取旧权重，不做监督校准，不增加激活直连。每次用实际身体状态、5 个时序采样、体型及站姿、下一帧目标作决策。关噪复验仍有下一帧目标。保留双路 Lattice，初始标准差 0.02，两路方差初始各半，每次决策重采。没有手写反馈、隐藏关节力矩或运行时姿态修正。

- 40 路原生双精度 MuJoCo，按活跃人体计算，结束后补充新起点。按各片段单独算 GAE，γ=0.995、λ=0.95。失败和示范结束无自举，预算截断使用下一状态价值。先构造各自的真实历史再打包，不跨回合连接。
- 每轮 2,048 个决策共同标准化优势。M4 Metal 每次算 16 个窗口，累积整批梯度，CPU 用双精度计算 354 路联合概率、KL 和裁剪前样本的概率比。历史只写入实际执行的有界指令。两类 Lattice 尺度与整个主干都参与反传。
- 延用 PPO 裁剪 0.2、价值平滑 L1 权重 0.5、梯度范数上限 1、Adam 学习率 0.000002、联合 KL 上限 0.025。每个提议按 1、1/2 至 1/128 依次检查。被接受的候选须通过整个批次，全部失败则还原参数和优化器。
- 每轮写入、重载并核验策略、优化器和随机流，滚动保留最近两版及通过起步标准的受保护版本。每五轮从磁盘重载做独立关噪复验。无严格起步通过时按清单回收本次失败权重。保留输入、源码、实际决策和复验记录。

## 原版专家网络的对照价值

KINESIS 的[单专家命令](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/README.md#training-single-experts-through-negative-mining)会覆盖 YAML 中的 `moe` 默认值，实际选择 `lattice`。参见[分支和独立价值网络](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/agents/agent_humanoid.py)、[网络层宽](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/cfg/learning/im_mlp.yaml)、[直接控制的输入配置](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/cfg/run/train_run_legs_back.yaml)和[原版探索](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/learning/policy_lattice.py)。

| 接口 | KINESIS 腿背单专家 | 第 80 组 |
|---|---|---|
| 输入 | 根部、身体各段运动、足接触与局部目标误差，运行时统计归一化 | 当前和过去共五次身体测量、上一条指令、体型和站姿、下一帧目标 |
| 策略 | 六层 SiLU 全连接，宽度 2048、1536、1024、1024、512、512 | 六层编码、六层解码，宽度 128，每条肌肉有查询向量 |
| 肌肉与相关探索 | 290 路线性输出，均值的输出矩阵同时决定相关扰动方向 | 354 路，共享兴奋读出层，按每条肌肉的 128 维解码特征构建相关扰动 |
| 价值估计 | 独立网络、独立优化 | 共用编码器，价值查询单独解码，共用优化器 |

若后续获准比较，先让两边读取等价信息、作用于同一 354 路人体，匹配起点、探索强度、奖励、PPO 预算和严格复验。全连接网络可以直接混合全身信息，也免去逐肌肉注意力的计算。它是否更快、是否更容易学会起步，需要同时看相同决策数和相同时间内的结果。如果同时引入独立价值网络、原版协方差和另一套优化设置，只能判断整套方案。第 80 组没有运行该对照。

## 复现

需提供本机私有资源，完整哈希见 [run.py](run.py)。在 `model-train-new` 下执行，使用新目录。正式入口 `python train.py track` 由试验脚本传入相同参数。若本机有实验收尾工具，可用 `python -m motionlab.experiments.finish_experiment runs/experiments/80-repeat -- python -m motionlab.experiments.studies.tracking_population.run` 代替下面第一行，按清单自动收尾。

```sh
python -m motionlab.experiments.studies.tracking_population.run --out runs/experiments/80-repeat
python -m motionlab.experiments.studies.tracking_population.collect runs/experiments/80-repeat
```

独立导出表格时给第二条命令加 `--export <已有的新目录>`。三张表分别记录每轮训练、逐样本站立复验和起点覆盖。只读原始日志，禁止混入其他训练分区。

## 固定起点复核

使用本次训练的随机初始网络及同一次训练的第 10、20 轮权重。按训练清单恢复 1,007 个合格起点，关掉噪声，每个起点单独使用一个原生双精度人体，沿用实际的剩余参考长度、中途起点之前的最大深度、零激活和原严格判定。只计首次失败前的完整 10 ms。比较时按示范编号、阶段和帧号逐一配对。关节限位每 2 ms 读取一次，其他原因按 10 ms 窗口记录。若同一窗口有多种失败原因，先列关节超限，再列足底支撑、其他接触和其余平衡判据，不能由此认定某个关节就是根因。

第 0 帧起步同时对照原有的十条站立复验表。一个从中途开始的测试即使严格跟到末尾，也只说明跟完剩余片段。不同起点可能来自同一条示范的相邻帧，不能当成独立的身材、训练种子或泛化样本。训练时是否曾抽到过某帧单列统计。

复现实验时，在滚动断点发布前使用下面的只读入口。它只在本次进程内等待已验证的断点，按哈希校验后读入内存，不固定权重文件、不修改训练目录。第 10 轮断点在第 12 轮会轮换，末轮按收尾清单处理，需在相应轮次发布之前启动读取。以下命令均在 `model-train-new` 下执行。

```sh
python -m motionlab.experiments.studies.tracking_population.stages runs/experiments/80-repeat runs/experiments/80-check 0 10 --wait 3600
python -m motionlab.experiments.studies.tracking_population.stages runs/experiments/80-repeat runs/experiments/80-check 20 --wait 3600
python -m motionlab.experiments.studies.tracking_population.diagnostics runs/experiments/80-repeat runs/experiments/80-check runs/experiments/80-check
```

`diagnostics` 同时读取原始示范，计算假想静止状态与各时刻参考之间的位置分和速度分。这里始终使用初始跟踪点的坐标和零速度，未向物理仿真施加静止约束，不包含直立分和能耗分。两项上限为 0.8。该计算只衡量目标的区分度，不能证明随机网络能够站稳，也无法替代有无示范的训练对照。

另按同一轮、同一条示范、同一帧、同一阶段分组。只比较同一组内带噪的第一条指令，检查前 40 ms 内严格通过的完整 10 ms 窗口数是否改变。只给窗数不同的指令对排序，统计较高的首步跟踪分是否对应更多有效窗口。相同窗口数内的 2 ms 变化不可辨识。成对比较会复用样本，须同时看出自多少组。首步得分仅是一项局部指标，PPO 使用多步回报和价值估计。

运行中可用 `diagnostics --partial` 暂看已完成的批次。发布结果需去掉该选项，核对全部 20 轮及 3 批起点。将两条汇总命令的输出路径都指向当前研究目录后，可运行 `python -m motionlab.experiments.studies.tracking_population.plot` 从数值表生成图。
