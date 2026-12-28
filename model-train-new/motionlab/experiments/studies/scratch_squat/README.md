# 实验 57 · 固定站距，从零学一次完整蹲起

从 `model-train-new` 根目录运行。训练使用 [根入口](../../../../train.py) 和 [默认值](../../../../configs/defaults.toml)。本目录仅处理本实验的数据核对、补样和比较，删除该目录不影响 `train.py scratch`。先备好私有人体、Web 源和示范文件。不要把已用过的输出目录作为新目标。

## 1. 区分回放、示范与策略

- 保留 [旧台账](../../../data/student_data.json) 的原顺序和所有已有数据。只需恢复缺失的示范文件，不解包旧权重。每个条件目录保留 `serial.npz`、`subject.json`、`initial.npz` 和 `admission.json`。历史供体的状态指纹另见 [进度](../../../../docs/EXPERIMENT_TRACKER.md)。
- `catalog` 按状态和指令指纹匹配，检查已有轨迹，独立重放肌肉指令，再从各帧存档状态重算重心、滑移和下肢角度。后者是对运动数据的离线读数，不能代替从站立开始的连续物理复验。
- `score_check` 只在已验证的一条参考上核对计分。合成的失败、反复浅蹲和静止数据只用于检查，不参与 PPO。B 组的评分只读取身体状态、运动测量和双足力。复验不用示范。
- `supplement` 从事先划分的训练条件补缺。每条独立经过 Web 重定向、逆动力学、募集与激活动力学反解、候选肌肉指令搜索、独立物理重放。参数见 [Teacher](../../../data/teacher.py)。原始 102 条和新增样本不合并成旧学生的训练履历。各自的成本另列。

```bash
S=motionlab.experiments.studies.scratch_squat
D=runs/experiments/57
python -m "$S.catalog" "$D/inputs/restored" "$D"
python -m "$S.score_check" runs/family/return350/serial.npz
python -m "$S.supplement" runs/web-source "$D/supplement" --threads 2 --successes 3
python -m "$S.supplement" runs/web-source "$D/supplement" --threads 2 --tempo
python -m "$S.inventory" "$D"
```

本地 `inputs/trajectories.json` 是累计运动台账，`inputs/merged_paths.json` 定位每条回放。只有严格复验通过的新动作可追加。不能用这些记录宣称已经复制了全部历史纠错数据或旧策略。`demonstrations.csv` 保留归档验收与本机开环重放两列。另有一列供将来多条件实验使用的抽样概率。一半机会先均匀抽体型，再均匀抽该体型的跟距，另一半先均匀抽跟距，再均匀抽有这个跟距的体型。所有数据来自训练划分。本次单条件两组都不使用这种重加权。

## 2. 从相同随机起点运行两个独立实验

```bash
python train.py scratch runs/web-source --out runs/experiments/57-task
python train.py scratch runs/web-source --out runs/experiments/57-mimic \
    --reference runs/family/return350/serial.npz
python -m motionlab.experiments.studies.scratch_squat.report \
    runs/experiments/57-task runs/experiments/57-mimic runs/experiments/57/report --plot
python -m motionlab.experiments.studies.scratch_squat.authority \
    runs/family/return350/serial.npz runs/experiments/57/authority.csv \
    runs/experiments/57-task runs/experiments/57-mimic
```

如本机有收尾模块，可由其传入输出目录。此次实测在以上两条训练命令外用了本地收尾包装器。它只读取该组写完的判定与权重清单。绘图需支持中文的字体。计时在训练入口内完成，环境和 Python 进程首次导入、补样、独立数据核对及报告编制另计。

两组先核对初始模型、站姿、环境、除路径与参考之外的参数、首批更新前物理统计以及零更新标量复验。保留每个决策的联合分布，4、8、16 轮只加载本轮刚保存的策略副本进行独立去噪复验。按有效物理时间对齐，保留失败动作，切批时最多结转三个 10 ms 记录，最后一轮补齐。不能将累计尝试数、正在训练的探索最高下降和独立成功率混用。
