# MotionLab 肌肉控制实验

本目录内修改训练方案前先读 README、docs/EXPERIMENT_PLAN.md 和 docs/EXPERIMENT_TRACKER.md。以当前明确保留的基线为起点，检查实际执行配置和日志。用户后续指定的方向优先。

- 新增奖励、探索或采样策略必须做消融。记录继承项、变更项、未启用项和原因。保留可独立开关的实现。比较原基线、完整候选和从候选逐项移除的版本。按相同预训练权重、人体、种子、物理步数和复验条件配对。分叉搜索所用物理步数也计入预算。
- 核对实际奖励项、探索分布与 PPO 概率、执行指令及重置。以从站立开始、关闭探索的独立 MuJoCo 复验为准。中途重置、训练得分、局部脉冲和完整成功分别报告。不能用手写控制器、覆盖姿态、隐藏力矩或放宽物理约束补成绩。
- 结果明确后更新训练计划与实验记录，写清采用、继续验证或暂不采用。保留旧基线和可复现的负结果。不要凭一次成功或局部指标把新机制设为默认，也不要让此前已经验证的机制在下一轮无记录地消失。
- 代码、数值汇总和图表可进入版本库。私有人体资产、权重、动作序列和回放保存在本地 runs/。


## 工程目录

- 从工程根目录执行 `python train.py`。新实验默认值在 `configs/defaults.toml`，正式子命令由 `motionlab/experiments/cli.py` 统一注册。续训必须服从原断点配置。
- 人体在 `body`，仿真和加速在 `infra`，Web 与 Teacher 在 `data`，网络在 `models`，动作判定与奖励在 `tasks`，学习算法在 `training`，独立复验在 `evaluation`，编排在 `experiments`。模块使用包内导入。历史入口留在 `motionlab/experiments/studies`。
- 只在 `runs/` 保存本地实验输入、产物和缓存。临时源码及干净解包检查使用独立临时目录。调整资源位置时同步核对原生库、CUDA、数据清单、站姿缓存和 AutoDL 恢复。

- 每个实验在 `motionlab/experiments/studies/<名称>/` 保存专属实现、配置、报告与测试。禁止依赖兄弟实验。已有共享实现放回对应层，历史专用公共工具只放在 `studies/_shared/`。主线、导入注册、打包及缓存不能读取实验目录。
- 运行 `python -m unittest discover -s tests` 验证主线，完整源码再运行 `python -m unittest discover -s motionlab/experiments/studies -t .`。隔离测试只在独立临时副本操作。
