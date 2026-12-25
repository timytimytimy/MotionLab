# MotionLab 模型训练

这里维护人体运动策略、动力学模型、训练数据接口及验证。当前任务是无参考深蹲。首个里程碑是同一人体收到开始指令，自主蹲到目标深度并站稳，随后验证 20 kg 等效负重、自由杠和股四头肌扰动。

| 入口 | 用途 |
| --- | --- |
| [八项审查与决策](AUDIT.md) | 先看已确认的限制、待验证假设及停止条件 |
| [训练手册](SQUAT-TRAINING.md) | 按 W0–W5 执行，含环境命令和各阶段交付物 |
| [控制系统设计](MUSCLE-CONTROL.md) | 人体、器械、数据、世界模型、奖励和文献对照 |
| [首次复现检查](scripts/w0_check.py) · [离线回归](tests/test_w0.py) | 检查 KIT 清单、资产、回放和训练日志 |

**实际进度。** 已核对上游源码、公开清单并完成合成回归。W0 的预训练权重加载、GPU 物理回放和训练尚未实测。W1–W5 仍是开发计划。首轮只跑 PyTorch 100 Hz 路线，JAX PPO 另作对照。正式执行优先使用手册及审查中的放行条件，论文吞吐与上游成绩不计为本项目成绩。

在 MotionLab 根目录，使用 Python 3.12 和 NumPy 运行离线测试，无需训练数据或显卡。

~~~bash
python -m unittest discover -s model-training/tests -v
~~~

### 后续开发边界

- 训练源码、任务注册、数据转换和评测放在本目录下的 src/，命令行入口放 scripts/，配置放 configs/，上游补丁放 patches/，回归放 tests/。按需建子目录。文档及实验结论随实现一起更新。
- 上游检出与运行产物按手册保存在仓库外。不要提交原始动捕、凭据、检查点、临时缓存或受限回放。训练修改不得影响打开 index.html、产品构建或已有 V92 求解。
- 产品侧 [杠铃尺寸](../src/biomechanics/barbell.js)、[试次求解](../src/simulation/trial.js) 和 [深蹲分析](../src/motions/squat/forward/solve.js) 保持原位，仅作对照。跨目录变更须记录接口单位、输入模型版本和兼容测试。
