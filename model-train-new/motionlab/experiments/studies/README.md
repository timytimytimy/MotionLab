# 可独立移除的实验

[正式训练](../../../train.py)只使用主线公共层。这里按研究问题分为独立目录。运行产物、权重和旧表保存在工程的 `runs/` 或云端结果目录里。移除代码不会清理实验数据。

## 添加实验

1. 新建一个可导入的子目录，放入 `__init__.py`、实验入口、专用配置和 `test_*.py`。报告和复现脚本随实验放在一起。直接以 `python -m motionlab.experiments.studies.目录名.模块名` 启动。
2. 直接调用主线公共接口，不复制训练循环。实验只导入自己的模块、主线和 [_shared](_shared/)。不要从另一个实验借用函数、读取源码或执行另一个实验的脚本。复用结果时显式传入数据路径和约定格式。
3. 运行主线和本实验测试。跨实验使用的函数移到对应公共层。只供旧研究使用的工具放在 `_shared/`。旧 CLI 的少量兼容转发在 [compat](compat/)。
4. 在临时副本拿掉新增目录，确认其他研究仍可导入和运行。完整验收见[工程手册](../../../docs/TRAINING_ARCHITECTURE.md)。

## 复现旧实验

使用完整检出和对应私有资源，工作目录为 `model-train-new`。历史命令按脚本名查找，不向主入口注册。旧包中的命令仍可用旧包自带的运行环境。

```bash
python -m motionlab.experiments.studies family_scale --help
python -m motionlab.experiments.studies cycle_eval --help
python -m unittest discover -s motionlab/experiments/studies -t .
```

| 独立目录 | 主要内容 |
| --- | --- |
| [early_support](early_support/) | 58–63 组早期支撑、物理搜索、预测与纠错数据、PPO 配对复验 |
| [scratch_squat](scratch_squat/) | 从零 PPO 的示范核对、补样、同预算对照与输出范围分析 |
| [tracking](tracking/) | 早期跟踪、预测与 PPO 对照 |
| [coach](coach/) | 教练式反馈对照 |
| [branch_search](branch_search/) | 分叉搜索探针 |
| [credit](credit/) | 制动贡献与干预 |
| [depth](depth/) | 下降搜索 |
| [recovery](recovery/) | 失衡恢复与回放 |
| [skill](skill/) | 双侧共享与制动评价 |
| [ablation](ablation/) | 混合策略消融 |
| [cycle](cycle/) | 多轮对照与耗时 |
| [feedback](feedback/) | 初代示范和反馈蒸馏 |
| [commands](commands/) | 深度指令与肌肉控制 |
| [continuation](continuation/) | 深度延伸和课程报告 |
| [successor](successor/) | 后继策略与动作分段 |
| [deep_squat](deep_squat/) | 深蹲策略对照、报告和回放 |
| [deep_commands](deep_commands/) | 深蹲条件指令 |
| [deep_recovery](deep_recovery/) | 深蹲纠错恢复 |
| [deep_refine](deep_refine/) | 深蹲轨迹细化 |
| [body_transfer](body_transfer/) | 旧体型迁移实验 |
| [joint_limits](joint_limits/) | 关节限位探针 |
| [reachability](reachability/) | 蹲姿可达性诊断 |
| [rollout_cost](rollout_cost/) | 早期采样与压缩耗时 |
| [warp_parity](warp_parity/) | Warp 物理对照 |
