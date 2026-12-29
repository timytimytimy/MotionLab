# 第 78 组 · KINESIS 官方腿背环境起步复现

**新建环境的 290 路肌肉从全零激活开始。官方第一条指令均值约 0.50。** 公开实现中没有给首帧安排特殊肌肉募集。它靠示范姿势和目标开始跟踪，保留失败当步的逐项得分。即使第一步就超过跟踪阈值，策略仍能比较动作结果。复用环境确实会留下上个回合的激活，这批配对里复用后的首步通过次数反而减少。没有证据表明跨回合残留是作者设计的启动技巧。

本地测试只覆盖冻结的随机初始策略。没有训练、加载旧权重、改动 MotionLab 模型或改动判据。本文给出实际首步数据。[源码和论文对照](KINESIS_AUDIT.md)与[本项目 354 路独立实验](ACTIVATION.md)另列。

## 复现了哪些环节

- **官方环境和网络。** [脚本](kinesis_runtime.py)先核对 KINESIS [bfee51d](https://github.com/amathislab/Kinesis/commit/bfee51db8207c6f494a278acc04094b59f3d4fad) 的 12 个 Python 文件、4 份 YAML、[主 XML](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/data/xml/legs_back/leg_soccer/myolegs_soccer.xml#L15-L25)、8 份引用 XML 和 38 份 STL。按[首个专家命令](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/README.md#L157-L177)选择腿背版直接控制和 Lattice。通过 Python AST 执行校验过的类、函数和常量声明，跳过启动器、多进程管理、日志及训练。保留官方环境类继承链，使用原始 [reset](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_env.py#L371-L394)、[初态构造](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_im.py#L375-L423)、[策略与采样](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/learning/policy_lattice.py#L14-L57)、[动作预处理](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/agents/agent.py#L508-L526)、[仿真推进](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_env.py#L293-L320)、[计分与终止](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_im.py#L970-L1028)。同一个 `290×512` 输出矩阵 W 参与均值和协方差计算，网络状态为评估模式，标准化统计量没有更新。
- **真实姿势，估算目标。** 用[官方腿背训练起点缓存](https://huggingface.co/datasets/amathislab/kinesis-assets/blob/4acf5eb18072c14d59e4c093d23c400a51dc1fd3/initial_pose/legs_back/initial_pose_train.pkl)的 946 个动作、30,219 个姿势。缓存只有每 0.2 秒的 53 维姿势，没有完整 SMPL 运动、肌肉激活或指令。未拼接外部动作。用同一动作的相邻帧做根速度差分，根坐标往返变换，核对重置位置误差小于 1e−10。8 个标记点用原模型在独立数据对象上做正运动学，位置与差分速度线性插值，供下一帧和打分使用。重置时除根外的速度按原逻辑置零。替换环境只有 `setup_motionlib` 和 `load_initial_pose_data` 两个数据入口。锁定动作和时刻，没有随机旋转朝向。检测到的激活残留、指令映射和奖励路径来自原代码。得分、跟踪误差和存活率受估算参考影响，不能当作论文成绩，也没有测试完整深蹲。
- **时钟与抽样。** MuJoCo 3.1.2，Gymnasium 0.29.1，CPU 单线程，随机种子 7、19、31。动作编号从 0 到 945 每隔 135 选一个，各取 0 秒和中间的缓存时刻。每个起点与种子组合抽 4 组独立探索流，另取一次无噪声均值。每次新建环境，直到官方终止，再对同一个对象、同一个动作、同一个起点和同一个随机流重新启动一次。共 192 对带噪、48 对关噪，480 回合、1,645 次决策、8,225 次积分，运行 18.06 秒，不含依赖准备。全部由跟踪阈值终止，未触发时长截断或 30 步观测上限。

## 结果

通过表示相应时点更新后仍可继续下一步。每个决策 5 次积分，每次 1/150 秒，第一、第三、第五个决策结束分别为 33.33、100、166.67 毫秒。表中激活为进入第一条指令前的通道均值。

| 模式 | 起点 | 环境 | 次数 | 初始激活 | 首步指令 | 首步得分 | 通过第 1 / 3 / 5 步 | 平均决策数含终止步 |
|---|---|---|---:|---:|---:|---:|---|---:|
| 探索 | 0 秒 | 新建 | 96 | 0 | 0.5013 | 0.6398 | 96 / 90 / 0 | 4.72 |
| 探索 | 0 秒 | 复用 | 96 | 0.5598 | 0.5011 | 0.6209 | 96 / 91 / 0 | 4.79 |
| 探索 | 中段 | 新建 | 96 | 0 | 0.5006 | 0.5499 | 69 / 14 / 0 | 2.16 |
| 探索 | 中段 | 复用 | 96 | 0.5425 | 0.5006 | 0.5119 | 51 / 13 / 0 | 1.94 |
| 探索 | 合计 | 新建 | 192 | 0 | 0.5010 | 0.5949 | 165 / 104 / 0 | 3.44 |
| 探索 | 合计 | 复用 | 192 | 0.5511 | 0.5008 | 0.5664 | 147 / 104 / 0 | 3.36 |
| 关噪 | 合计 | 新建 | 48 | 0 | 0.5000 | 0.5982 | 36 / 30 / 0 | 3.56 |
| 关噪 | 合计 | 复用 | 48 | 0.5028 | 0.4998 | 0.5778 | 36 / 27 / 0 | 3.50 |

**初始控制。** 新建实例首次重置后 290 路 `act` 和 `ctrl` 为零。带探索首步策略原尺度均值 −0.000058，平均边际标准差 1.00166，31.91% 落在裁剪界外。实测指令与 `(clip(raw,−1,1)+1)/2` 逐通道一致。第一步结束激活均值 0.5028。没有尝试让首条指令等于初始激活。

**复用。** 192 对带噪复验，复用时 `cur_t` 归零，关节姿态速度按参考重设，`act`、`ctrl`、物理时钟逐值等于上一回合末尾，`qacc_warmstart` 发生变化。132 对的足接触输入改变，其他 449 维保持不变。相同噪声流下，复用首步得分提高 27 对、降低 165 对，存活决策数增加 20 对、减少 37 对、相同 135 对。没有单独干预激活，不能把差异全归因于激活残留。

**奖励差异。** 新建实例的 192 份带噪首步奖励均不同。48 个相同起点和种子内，4 流得分极差最小 0.00954、中位 0.03906。按[原权重](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/cfg/env/env_im.yaml#L4-L24)加权后，位置项极差中位 0.03112，直立项 0.01344，速度项约 4.3×10⁻⁹，能耗项约 2.7×10⁻⁵。27 个首步即终止的回合仍获得 0.3902 至 0.5163 分。公开[采样代码](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/agents/agent.py#L289-L321)保留当步得分，终止掩码切断 [GAE](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/learning/learning_utils.py#L104-L124) 的未来价值。这里实际执行到环境打分，未训练 PPO。

**关节限位。** 严格按 `qpos` 减去原 XML 边界读数，负值只表示低于下界或高于上界。仅在重置和第 5 个积分完成后等决策边界读取，没有插入 `forward`。官方继续使用 [8 个标记点中任何一个超过 150 mm 就终止](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/env/myolegs_im.py#L490-L516)，逐步复核位置、得分加权和与时钟。下表分组重叠，滑移和耦合坐标不能当成独立关节过伸。

| 探索组 | 重置时任一超界 | 首步任一受限滑移坐标 | 首步任一转角 | 17 个独立关节任一 | 独立膝 |
|---|---:|---:|---:|---:|---:|
| 新建 192 次 | 0 | 192 | 102 | 43，其中 26 次继续 | 3，全部继续 |
| 复用 192 次 | 0 | 192 | 114 | 44，其中 19 次继续 | 5，全部继续 |

新建组 3 次独立膝超出名义范围约 0.394°、3.101°、1.021°，相应首步奖励 0.6425、0.6374、0.6476。这个判据没有直接按膝角截断。本文不据此放宽 MotionLab 的物理或验收。

## 对 MotionLab 的判断

[高屈曲跟踪人体](../../../body/high_flexion.py#L60-L74)使用 donor，双膝名义范围 0～140°，官方腿背版约 0～120°。两者的伸直端都是 0°。以左右膝中较小的伸直余量为准，本项目 18 个训练站姿中位 6.52°，范围 4.38～9.21°。本次官方缓存的 8 个动作开头中位 15.09°，范围 8.05～20.18°，8 个中段中位 27.70°。官方动作含其他运动，0 秒也未必在站立，不能直接拿命中率评价两套人体优劣。

本项目 354 路起点已有逐肌肉募集，随机首条指令改变了膝部屈伸肌力矩分配，全部 54 次无噪声尝试在 18～30 毫秒首次越界。带噪对照中，即使按官方初始幅度采样也有 216/216 首步得 −1。官方路径则在终止步保留跟踪得分。两边还有人体、姿态、参考与时钟差异。**目前可以定位为起步时可探索余量有限、致败动作缺乏分数差异，并无证据表明缺少一组特殊激活标签。** 若后续验证因果，要固定同一人体、姿态和指令，单独检查评分信号。未做新的控制策略、跨回合激活复用或校准。

## 本地复现

在隔离环境使用 MuJoCo 3.1.2、Gymnasium 0.29.1、PyTorch 2.6.0、NumPy 2.3.5、SciPy 1.17.0、EasyDict 1.13、PyYAML、joblib 1.4.2。只有仿真和 Gym 版本严格对应依赖表，其他库以本次记录为准。源码和 XML 保留在仓库外的只读副本，设置 `KINESIS_SOURCE` 指向上述提交。下载[同一公开训练缓存](https://huggingface.co/datasets/amathislab/kinesis-assets/resolve/4acf5eb18072c14d59e4c093d23c400a51dc1fd3/initial_pose/legs_back/initial_pose_train.pkl)至 `KINESIS_TRAIN_PKL` 所指文件。本次转换独立使用 joblib 1.3.2 和 NumPy 2.4.3，读取前校验完整文件 SHA-256。若已有通过校验的数组，可跳过转换。以下从 `model-train-new` 运行。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export KINESIS_SOURCE KINESIS_TRAIN_PKL
S=motionlab.experiments.studies.transformer_lattice
R=runs/experiments/transformer-lattice
mkdir -p "$R/upstream"
python -m "$S.initial_poses" "$KINESIS_TRAIN_PKL" "$R/upstream/legs_back_train.npz"
python -m unittest -v "$S.test_kinesis_runtime"
python -m "$S.kinesis_runtime" "$KINESIS_SOURCE" --name kinesis-official
```

同名输出目录不覆盖。源码包组合摘要为 `263137aee8a97b5035f108aa4cbc91905a1d07980cf34ce2296274d1610b4932`。训练缓存数组单独逐项校验。目录下 `episodes.csv` 包含首步与回合结局，`steps.csv` 包含所有决策及终止步，`summary.json` 记录分组、软件版本和计时。配对键为 `motion,frame,seed,draw`，`draw=-1` 表示关噪。核查样例为动作 0、0 秒、种子 7、抽样 0。新建首步指令 0.47728、激活 0.47903、得分 0.64461，第 5 步终止。复用时起始激活 0.54016、初始指令寄存值 0.47096、物理时钟 1/6 秒，首步得分 0.60178，第 5 步终止。
