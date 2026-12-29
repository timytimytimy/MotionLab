# 第 81 组 · 原 Transformer 与 KINESIS 式单专家

这次只比较两个完整方案。第 80 组历史记录只用于比较同一网络的耗时。主要指标是从站立出发、关闭探索、严格通过第一条 40 ms 指令，以及跟到该条示范的真实深度并稳定回站。另报历史 ATG，示范末尾附近启动不算完整蹲起。

## 两组各自学什么

| 项目 | A | B+C |
|---|---|---|
| 表征 | 原 BodyTransformer，6 层编码、6 层动作解码 | 6 层全连接，2048、1536、1024、1024、512、512，SiLU |
| 价值网络 | 共用编码器，独立价值查询 | 与策略等宽的独立六层 MLP |
| 输入 | 最近五帧实际状态和已执行指令，体型、站姿、下一帧示范 | 相同可见信息，在分词前展平为 4,061 维 |
| 探索 | 解码特征相关噪声，初始激活指令标准差均值约 0.02 | 动作输出矩阵投影 512 维噪声，另加 354 维独立噪声，两个分支的初始对数标准差均为 0 |
| PPO | 每批 2 遍，联合 Adam 2e−6，联合 KL 上限 0.025 | 每批 10 遍，独立 Adam 5e−5 与 3e−4，记录 KL，不做回溯 |
| 优势与价值 | γ 0.995，λ 0.95，平滑 L1，梯度范数上限 1 | γ 0.99，λ 0.95，均方误差，策略梯度范数上限 25 |
| 计算 | Metal FP32 分块注意力，临时副本每批 16 | Metal FP32 全连接，采集块 40，PPO 按最多 4096 个样本累积梯度 |

采用 [KINESIS 单专家命令](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/README.md) 中的 Lattice 选择，结合[专家配置](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/cfg/learning/im_mlp.yaml)、[独立价值网络](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/agents/agent_humanoid.py)、[动作分布](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/learning/policy_lattice.py)与 [PPO](https://github.com/amathislab/Kinesis/blob/bfee51db8207c6f494a278acc04094b59f3d4fad/src/agents/agent_ppo.py)实现对应的训练方式。只评估整套方法，不能单独归因于其中一项。

B+C 的策略输入统计在优化时更新，采集、重放核对、复验时固定，价值网络直接接收展平输入。若线性输出矩阵为 W，未裁剪兴奋的协方差为 `(W diag(σ_latent²) Wᵀ + diag(σ_action²)) / 4`。用两个独立标准正态向量直接采样，似然用等价的完整多元高斯。仿真和历史都接收限于 [0, 1] 的实际指令，PPO 用裁剪前的样本。相对于原动作坐标，变换的常数雅可比在概率比中抵消。每个样本都保留致败指令，预算截断时用下一状态价值续算，终止时清零，丢弃失效后缀。

两组均使用 MotionLab 354 路人体与十条已选示范、随机种子 7、五阶段起点分布 20/20/25/25/10、零初始激活、相同下一帧目标、八标记点跟踪奖励和训练停止规则。严格复验仍按原关节范围、接触、支撑和回站判据执行。两组共享训练环境和复验代码。每组 20 轮，每轮 2,048 个真实决策，每个决策最多 20 个 2 ms 积分步。提前终止和预算截断分别记账，记录实际积分步。策略导致片段长度不同，各次采集访问的状态不完全相同。评价使用固定起点逐一配对。两组的环境交互预算相同，参数规模和梯度更新次数不同。

官方首个腿背专家的输入、人体、场景和每批 51,200 个决策与本试验不同。这里检验这套方法移植到小样本深蹲任务的结果。训练和关噪复验均保留下一帧目标，不评估撤除参考或未知体型。不加载旧策略，不额外校准，不修改人体或验收规则。

## 本机复现

在 `model-train-new` 运行，需原十条试产示范、人体资产和支持着色器编译的 PyTorch MPS。输入摘要在 [run.py](run.py)。[两组启动参数](paired.py)走统一 `train.py track` 入口。每组需要独立新目录。已安装项目的实验收尾工具时，按以下命令完成复验与清理。

```bash
for arm in A BC
do
  python -m motionlab.experiments.finish_experiment "runs/experiments/repeat81-$arm" -- \
    python -u -m motionlab.experiments.studies.tracking_population.paired "$arm" || break
done
```

可直接运行 `python -m motionlab.experiments.studies.tracking_population.paired A --out runs/experiments/repeat81-A`，这只生成清理决策清单。若训练中断，核对原配置和最新滚动断点后给同一入口加 `--resume`。保留最后两代和已通过首步的候选，结束时按清单收尾。首步候选只供复核。

### 运行前核验

- [本机算子对照](verify_metal.py)使用同一批 146 条有效决策更新两个一次性副本，权重不进入训练。原路径采样与 PPO 用时 1.75 和 11.60 秒，分块路径 1.05 和 7.08 秒。两者的持续时间与终止掩码完全相同，两次接受步长均为 0.25 和 0.5，肌肉指令最大绝对差 4.47e−7，奖励最大差 5.96e−8。浮点归约次序不同，后续闭环训练不保证逐位一致。
- [官方代码对照](verify_official.py)需要把对应版本的 KINESIS 根目录加入 PYTHONPATH。用真实人体通道数和三批合成输入，官方和本地的初始线性层、动作均值、运行均值与标准差相等。换回原始动作坐标后，协方差最大绝对差约 6.1e−8，对数似然最大差约 1.14e−4，输出权重与噪声梯度相对误差均在 7.4e−6 以内。本地概率用双精度。这是分布核验，不代表已复现官方任务成绩。
- [站立首动作分析](start_law.py)按高斯边际算出每路指令被截到 0 或 1 的概率，再对十个站姿和 354 路肌肉取均值。与实际全程带噪指令触边比例分列。
