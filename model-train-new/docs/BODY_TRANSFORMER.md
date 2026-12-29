# 身体感知 Transformer

`motionlab.models.body_transformer.BodyTransformer` 是独立的端到端策略。默认随机初始化，模型不接收目标蹲深、参考帧、动作阶段、时间或条件编号。任务目标和判定仍由实验指定。

## 输入和输出

- `BodyLayout.from_model(m)` 按 MuJoCo 原始顺序读取关节、肌肉、左右侧、肌腱两端及所属骨段。身份向量由网络学习，无需手工提供编码。旧权重只能与匹配的人体通道配合使用。
- 完整模式每次读取 531 维物理状态，提取 429 维基础观测并重算肌肉长度、速度、张力及平衡信号，共 1,515 维。47 维静态条件来自起始站姿、脚尖朝向、骨段尺寸、质量和惯量。力和足底支撑为仿真估计。独立的 MuJoCo 数据对象只做前向计算，不改变当前世界。
- 每个身体 Token 使用最近 5 次观测，间隔 40 ms，首末相距 160 ms。缺失的历史有掩码。输入含上一条实际执行的兴奋、相对初始位置的下降量和已达到的最大下降量。每次重置重新计算条件，并将历史设为 `None`。
- 完整模式共有 406 个输入 Token，分别来自 354 条肌肉、31 个独立关节自由度、根节点、下降进度、6 个条件、4 个平衡信号、8 个骨段和总质量。编码器 6 层，宽度 128，4 个注意力头。354 个肌肉查询经过 6 层解码和 sigmoid，直接输出兴奋。Actor 有 2,949,505 个参数。
- `BodyActorCritic(actor)` 使用同一 Actor，增加可学习的探索尺度及 3 层价值解码器，共 3,743,875 个参数。采样时保存裁剪前的高斯变量用于概率比，只把实际执行的有界指令写入历史。

## 仅推理

```python
import torch
from motionlab.body.token_sensors import BodySensors
from motionlab.models.body_transformer import BodyTransformer

# m 为 354 路 MuJoCo 模型，x0 和 x 为顺序拼接的 qpos、qvel、act。
sensors = BodySensors(m)
actor = BodyTransformer(sensors.layout).eval()
with torch.no_grad():
    first = torch.as_tensor(sensors.observe(x0))[None]
    conditions = torch.as_tensor(sensors.condition(x0))[None]
    ctx = actor.context(conditions, first)
    command, memory = actor(first, ctx)
    # 仿真中执行 command 后读取 x，再传入更新后的身体状态。
    command, memory = actor(torch.as_tensor(sensors.observe(x))[None], ctx, memory)
```

## 现有实验的接线

`motionlab.experiments.studies.deep_flexion.direct_fit` 的可选参数有 `--kind body-full`、`--kind body` 和 `--kind body-no-action`。缺省仍是原 GRU。紧凑模式使用 429 维观测和 6 维站姿体型条件，以骨盆高度代替质心高度。最后一种另去掉历史肌肉指令。完整模式需要每个体型对应的物理模型，当前感知适配器在 CPU 上重算，GPU 采样时会有主机同步开销。

`direct_search`、`direct_correct`、`direct_rl` 和 `direct_panel` 根据权重元数据恢复 Actor。监督学习沿用按轨迹加权的指令均方误差。纠偏使用已核验目标作标签，历史只包含学生当时执行的指令。已有 `direct_rl` 使用同一 Actor 及原有固定尺度高斯探索和独立 Critic。新 `BodyActorCritic` 供使用可学习方差与共享编码器的训练器调用，两类概率模型不可混用。

接口检查只验证观测、前向计算、梯度链路和序列因果性。实际蹲起、泛化和 GPU 吞吐量需在单独实验中验证。
