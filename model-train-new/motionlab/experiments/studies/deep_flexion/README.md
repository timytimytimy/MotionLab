# 高屈膝研究人体

[高屈膝人体构建与被动接触](../../../body/high_flexion.py)已移至公共人体层，原 anatomy 导入保留兼容。本目录包含训练条件表、运动搜索、闭环纠偏、复验和历史对照。共享的状态、原生积分、学习器和数据协议在公共层。标准 354 路人体的默认物理与任务不变。研究用的深度、被动接触及其局限见[第 65 组](../../../../docs/results/study65.md)。后续见[第 66 组](../../../../docs/results/study66.md)和[第 67 至 69 组](../../../../docs/results/study67-69.md)。

在工程根目录运行。以下命令需要对应的私有输入。每个输出路径必须是新目录。数据源为供体测量表、三个跟距的探针、完整成功示范、既有真实分支和网络，不能用模型文件替代输入数据。先用 `python -m "$J.模块名" --help` 查看各自的参数。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
J=motionlab.experiments.studies.deep_flexion
X=runs/experiments/65
W=runs/web-source
A=$X/donor/knee.npz
E=runs/experiments
python -m "$J.family" "$W" "$A" "$E/66b-pooled/policy.pt" "$E/new-shared" \
  --data "$X/axes" "$X/local" "$X/lower" "$X/upper" "$X/mixed-425" "$X/mixed-450" "$X/mixed-475" \
  --robust --matched-forecast --features factorial --cutoff 1e-8 --splits one blend dev far train
python -m "$J.evaluation" "$W" "$A" "$E/new-shared/policy.pt" "$E/new-wings" --splits wings
python -m "$J.lesson" "$W" "$A" "$E/68-transfer/policy.pt" "$X/probes-425" "$E/new-low" --threads 4 --horizon 4
```

复现 68-transfer 时，首条命令换新目录，追加 `--response-models runs/experiments/68-lowfit/policy.pt runs/experiments/68-highfit/policy.pt`。三种探针以同一供体和传动布局独立验证。`cohort.protocol` 检查三个分区。开发面板可重复查看，最终独立面板需在候选及判据固定之后才打开。纠偏输出中的 mask 为逐时刻接受标记，不能把整份建议矩阵当作标签。

在相同 MuJoCo 版本的另一架构加载已有网络时，先在原机器执行一次 `python -m "$J.calibration" "$A"`，将得到的原始字段表随私有测量表传输。如果运行时指纹不同，必须由该文件和运行时求解设置精确还原原指纹，再比较每个物理输入。离散拓扑逐位一致，浮点组装只容许机器舍入量级。不会复制字段到模型或修改验收阈值。独立闭环仍需另测。

## 性能验收

下列脚本只使用校准和已公开的开发条件。原生复验继续使用同一份模型和 2 ms 积分。GPU 筛选需要独立对照，不作为最终成绩。建议同机、同环境内比较。

```bash
I=/root/autodl-tmp/motionlab/deep70/inputs
A=$I/donor/knee.npz
W=$I/web-source
K=$I/68-transfer/policy.pt
C=cache/reset
J=motionlab.experiments.studies.deep_flexion
python -m "$J.hardware" "$A" "$I/return-a/movement.npz" "$I/probes/responses.npz" exp/hardware --lanes 768 --repeats 16
python -m "$J.closure" "$W" "$A" "$K" "$C" exp/closure --split one --modes scalar gpu gpu-cache cpu-cache
python -m "$J.lesson" "$W" "$A" "$K" "$I/probes-425" exp/baseline --threads 20 --horizon 4 --cache "$C"
python -m "$J.lesson" "$W" "$A" "$K" "$I/probes-425" exp/window --threads 20 --horizon 4 --cache "$C" --window --setup-workers 8
```

[配对结果与数值限制](../../../../docs/results/study70.md)。`closure` 中的 gpu 表示网络推理设备，所有物理步骤使用原生双精度。

### 从示范重新拟合

```bash
python -m "$J.fresh" "$I" "$A" exp/fit-profile --bench cpu cuda:0 cuda:0
python -m "$J.fresh" "$I" "$A" exp/gain-profile --profile-gains
python -m "$J.fresh" "$I" "$A" exp/start
```

`bc.pt` 和 `response.pt` 对应相同初始化和数据分区下的纯示范拟合与实测反馈。历史反馈观测由先前策略采集，训练起点无旧网络权重。仅有已通过完整原生评定的示范可以作为完整动作标签。

### 多候选、硬件一致性与 PPO

```bash
B=exp/start/response.pt
python -m "$J.warm" "$W" "$A" "$C" exp/warm --workers 12 --splits rollin
python -m "$J.population" "$W" "$A" "$C" exp/build
python -m "$J.branch_grid" "$W" "$A" "$B" "$I/probes-425" "$C" exp/grid --ticks 116 --candidates 16 --audit-every 6
python -m "$J.hardware" "$A" "$I/return-a/movement.npz" "$I/probes/responses.npz" exp/physics --lanes 384 --overlap
python -m "$J.rollout" "$W" "$A" "$B" "$C" exp/stream --subjects 8 --replicas 4
python -m "$J.policy_step" "$W" "$A" "$B" "$C" exp/update --subjects 8 --replicas 4
python -m "$J.harvest" "$W" "$A" "$B" "$I" "$C" exp/rows25 --angles 25
```

`branch_grid` 重演训练期在线更新以核查代价和候选质量，CPU 全比较耗时单列。`harvest` 固定当前行为策略在站立初态自主前进，备份独立短窗中真实改善的动作和偏差特征。前者用于性能核查，后者用于实际训练。

### 纠偏与 PPO 配对

```bash
python -m "$J.aggregate" "$A" "$B" "$I/return-a/movement.npz" exp/size --rows exp/rows25 --sizes 6 12 24
python -m "$J.protect" "$W" "$A" "$B" exp/size/b24.pt "$C" exp/step
python -m "$J.trust" "$W" "$A" "$B" exp/size/b24.pt exp/step "$C" exp/gated
python -m "$J.tune" "$W" "$A" exp/start/bc.pt "$C" exp/C --also "$B" exp/D0 --steps 16 --seed 7101 --subjects 24 --replicas 4
python -m "$J.panels" "$W" "$A" "$C" exp/dev --policy A exp/start/bc.pt --policy B0 "$B" --policy C exp/C/policy-16.pt --policy D0 exp/D0/policy-16.pt
```

主线可用的加速放在通用基础设施和训练模块，这些入口只描述研究假设。每次使用新输出目录，复验只读。中断续训保持种子、人体、模拟器和批次不变，单独在原训练目录运行 `tune` 并带 `--resume`，`--steps` 是总轮数。中间保存最新两次轻量断点，恢复时还需同一份基座。完成时另存自包含的推理权重。开发条件与 `--final` 盲测分开，禁止将结果表、注册表或测试轨迹作为输入网络。

### 第 72 组 · 训练域的脚尖角度与全程指令

先准备多个站姿，然后用相同的响应测量和 4 个决策窗口优化 354 路兴奋。只在临时物理分支使用未来目标，每一轮主状态从自然前一步积分。最终从站立重新运行整条兴奋序列，只有完全通过原生复验的整段才写成监督样本。不要把这个数量计入自主成功。

```bash
python -m "$J.warm" "$W" "$A" "$C" exp/stance --splits rollin --angles 20 23 24 25 26 27 30 --workers 12
python -m "$J.turnout" "$W" "$A" "$I" "$C" exp/turnout --angles 25 24 26 20 30
python -m "$J.turnout" "$W" "$A" "$I" "$C" exp/turnout-near --angles 23 27
```

原生 CPU 搜索对照增加 `--device cpu`。重试使用新目录，按完整的 `summary.json` 确认一批已结束。角度 22.5°、27.5° 禁止用于训练。若出现断线，保留原有通过的轨迹，禁止把同一条件的重试重复计数。

### 联合拟合与独立复验

固定 S 的三类技术分配、原 70 个监督输入和神经网络反馈，学习新体型、站位与足轴对应的感觉和兴奋残差。计算只使用本批受训身体从站立完成并通过的整段序列。输入取初始足轴实测方向，部署不读取动作表。零度半径只选 25° 数据，5 度半径纳入该范围内所有可用训练角度。保留的数据池不删减。

```bash
python -m "$J.refit" "$W" "$A" "$I" "$C" exp/gated/policy.pt exp/cap --batches exp/turnout exp/turnout-near --angles 0 5 --rank 220
python -m "$J.panels" "$W" "$A" "$C" exp/static --policy H25 exp/cap/radius0.pt --policy Hall exp/cap/radius5.pt
```

`--rank 40` 作为紧凑表达对照。额外的 `--mode geometry` 去掉初始姿态传感器，保留站距、三项体型和脚尖实测角。输入子空间中原示范不变不保证闭环成功，必须重解初态并分别复验。原网络不带新增输入，旧权重继续走原路径。

### 第 73 组 · 批量测量偏差传播

原监督起点和历史反馈保留，追加以下来自学生实访偏差的配对物理信号。由合格整段指令重算带求解器历史的分支起点。学生继续探索，另开两个分支在原状态和偏离状态施加完全相同的兴奋，比较下一状态。出现物理失效时停止该分支，重新采样的第一步不进入拟合。学习目标是状态转移差值，不用失败策略的兴奋作标签。基座网络在完整无噪声复验中不访问分支或指令序列。

```bash
python -m "$J.visits" "$W" "$A" "$I" "$C" "$B" exp/pairs --batches exp/turnout exp/turnout-near --radius 0 --replicas 6 --seed 7201
python -m "$J.relearn" "$A" "$I" "$B" exp/pairs exp/feedback --sizes 2 6
python -m "$J.panels" "$W" "$A" "$C" exp/physical --policy F2 exp/feedback/visits-2.pt --policy F6 exp/feedback/visits-6.pt
```

单角度主对照的两份重复使用种子 7202 和 7203。跨角度的单独试验增加至 `--radius 5`，`--replicas 2`，`--sizes 2`。相同条件比较保持旧脉冲数据、拟合正则、费用项及状态尺度不变。每臂联合使用所有历史反馈与该臂标明的新增样本。对照之间不串用新标签。

### 第 74 组 · 分开验证新增样本和新增身体的作用

保留上节的 `$B` 与 `exp/pairs`。先将四档额外训练身体与既有条件核对，独立生成三种跟距、两种角度。每档 16 人，各档同时改变三个骨段的采样范围。整个人划分，独立测试在冻结权重后通过 `--final` 单独调用。命令中的 `$C` 为初态缓存目录。

```bash
python -m "$J.warm" "$W" "$A" "$C" exp/warm-expanded --splits extended --angles 25 26 --workers 12
python -m "$J.turnout" "$W" "$A" "$I" "$C" exp/expanded --group extended --subjects 64 --angles 25 26
python -m "$J.visits" "$W" "$A" "$I" "$C" "$B" exp/pair-extra --batches exp/expanded --radius 1 --replicas 2 --seed 7401 --max-worlds 1550
python -m "$J.relearn" "$A" "$I" "$B" exp/pairs exp/with-bodies --sizes 6 --extra exp/pair-extra
python -m "$J.panels" "$W" "$A" "$C" exp/compare --policy F6 exp/feedback/visits-6.pt --policy Size exp/with-bodies/visits-6.pt
```

`--extra` 接受一个或多个来自同一基座的训练分片。保留首批所有轨迹和原反馈数据。追加时按身体与站距标识、足轴、种子、噪声标准差保守去重，每条分支整段纳入或跳过。不同批宽可能导致同键使用不同随机流，故计数按纳入的实际分支报告。全部重复的文件报错。各项相同的评估条件保证可比较，追加分片的总样本量不相同，不能据此分离所有因果因素。

### 第 75 组 · 同预算追加实验

见[独立面板和候选列表](../../../../docs/results/study75-protocol.md)。`PAIR` 为原 48 例的六路配对分支。批量生成分片前先验证搜索通过的身体、足轴、初态及动作。只从四格共同满足的训练分层中抽取，每个追加分片再次合并原始数据和首批分支。四格之间不串标签。

```bash
for cell in rollin-25 rollin-26 extended-25 extended-26
do
    python -m "$J.visits" "$W" "$A" "$I" "$C" "$B" "exp/new-$cell" --batches exp/turnout exp/expanded --cell "$cell" --replicas 6 --seed 7501
    python -m "$J.relearn" "$A" "$I" "$B" "$PAIR" "exp/match-$cell" --sizes 6 --extra "exp/new-$cell"
done
```

`exp/turnout` 需要同时包含 25° 和 26° 的原训练示范。调试限于公开训练和开发集，最终面板只在名单及摘要锁定后用 `panels --final` 调用。

## 第 76 组

[结果与限制](../../../../docs/results/study76.md) · [实验约定](../../../../docs/results/study76-protocol.md)。这批命令只复现本专项，不改变根目录训练默认值。以第 70–75 组同一套输入、Web 资源、关节供体、三套肌肉脉冲和 F6 权重为前提。将以下 `I`、`F`、`C` 和新建输出根 `H` 指向私有运行目录。对照使用独立初态缓存目录，初始状态摘要应一致。先完成 F6 复验，正式权重锁定后再看新体型结果。

```bash
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
J=motionlab.experiments.studies.deep_flexion
W="$I/web-source"
A="$I/donor/knee.npz"
mkdir -p "$H" "$C/reset"
python -m "$J.standing_audit" "$W" "$A" "$F" "$C/reset" "$H/76-start"
python -m "$J.first_command" "$W" "$A" "$F" "$C/reset" "$H/76-first"
python -m "$J.amplitude" "$W" "$A" "$F" "$C/reset" "$I" "$H/76-amplitude2"
python -m "$J.panels" "$W" "$A" "$C/reset" "$H/76-baseline" --policy F6 "$F" --device cpu --splits train rollin extended one blend dev far wings --chunk 96 --threads 17 --shards 4
python -m "$J.factorial" "$W" "$A" "$F" "$C/reset" "$I" "$H" --prefix 76q --steps 1 --seeds 7604 --arms A B C D
python -m "$J.factorial" "$W" "$A" "$F" "$C/reset" "$I" "$H" --seeds 7101 7102 7103 --arms A B C D
python -m "$J.factorial" "$W" "$A" "$F" "$C/reset" "$I" "$H" --prefix 76ref --seeds 7101 --arms A --sigma 0.0001
python -m "$J.factorial" "$W" "$A" "$F" "$C/reset" "$I" "$H" --seeds 7101 --arms S T
python -m "$J.sensor_origin" "$W" "$A" "$F" "$C/reset" "$H/76-origin"
python -m "$J.sensor_origin" "$W" "$A" "$F" "$C/reset" "$H/76-split" --separate --workers 7
first=(76-{A,B,C,D}7101)
later=(76-{A,B,C,D}7102 76-{A,B,C,D}7103)
extra=(76ref-A7101 76-S7101 76-T7101)
common=("$W" "$A" "$F" "$C/reset" "$H")
python -m "$J.paired_eval" "${common[@]}" "$H/76-dev1" --arms "${first[@]}" --threads 15
python -m "$J.paired_eval" "${common[@]}" "$H/76-dev2" --arms "${later[@]}" --threads 13
python -m "$J.paired_eval" "${common[@]}" "$H/76-isolated" --arms "${extra[@]}" --threads 12
python -m "$J.paired_eval" "${common[@]}" "$H/76-blind" --arms base "${first[@]}" "${later[@]}" --blind --threads 9
python -m "$J.verify_factorial" "${common[@]}" "$H/76-restore1" --arms 76q-{A,B,C,D}7604 "${first[@]}" 76-{A,B,C}7102
python -m "$J.verify_factorial" "${common[@]}" "$H/76-restore2" --arms 76-D7102 76-{A,B,C,D}7103
python -m "$J.verify_factorial" "${common[@]}" "$H/76-restore3" --arms "${extra[@]}"
python -m "$J.scalar_check" "${common[@]}" "$H/76-scalar" --panels 76-dev1 76-dev2 76-blind
python -m "$J.scalar_check" "${common[@]}" "$H/76-extra-check" --panels 76-isolated
python -m "$J.factorial_report" "$H" "$H/summary76"
```

命令按逻辑依赖排列。实际可让 `paired_eval` 与 GPU 采样重叠，先约定所有待验策略名，只有完成写盘、摘要吻合且解除活动标志才复验。单卡宜只开一个训练进程。使用 `factorial_report --partial` 只汇总公开数据。若任务意外中断，保留原始组名、种子、参数和同一输出目录，仅对未完成的一组单独调用 `factorial --resume`，它会核验配置和最近滚动断点。已完成任务不可用相同路径重跑。
