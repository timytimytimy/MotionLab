# M0 可复现实验

基准为 feature/c8-c10-motions 的 0e6c0eba21cdee56ed5a1ab17d3152b5fe7fe265，线上 V68。审计提交只增补文档和离线脚本。原始输出随审计一起保存，复跑用临时目录避免覆盖。参见 [结论](../../docs/M0-AUDIT.md)、[处置清单](../../docs/M0-FINDINGS.md)、[设计](../../docs/MOTIONLAB-M1-M8.md)。

## 复跑

从仓库根执行。使用 Node 24、仓库锁定依赖、Python 3、NumPy、SciPy 和 OpenSim 4.6。RLU 指向与 D12 同一份 RajagopalLaiUhlrich2023.osim，载入时校验哈希。MuJoCo 交叉校验需 Python 与 JS 的 4.2.0。无需部署。

```sh
npm ci
D=$(mktemp -d)
python experiments/m0/inventory.py
node experiments/m0/sweep.mjs > "$D/sweep.jsonl"
python experiments/m0/verify.py "$D/sweep.jsonl"
node experiments/m0/probes.mjs > "$D/probes.jsonl"
python experiments/m0/native.py "$RLU" "$D/probes.jsonl" > "$D/native.txt"
node experiments/m0/ablation.mjs > "$D/ablation.jsonl"
diff -u experiments/m0/sweep.jsonl "$D/sweep.jsonl"
diff -u experiments/m0/probes.jsonl "$D/probes.jsonl"
diff -u experiments/m0/ablation.jsonl "$D/ablation.jsonl"
```

- [scope.tsv](scope.tsv) 包含审计基线的文件和行号区间。inventory.py 默认读指定 Git 对象并重写该索引。route 匹配动作或路由符号，policy 匹配求解策略，domain 匹配边界与降级，numeric 匹配数值字面量。排除部分整行注释，保留字符串及显示代码，允许重叠。正则用于筛选，不能计为错误数或证明不存在特调。需有基准提交的完整历史。
- [sweep.jsonl](sweep.jsonl) 逐预设给出 1 起算的异常帧号 flags、轴和峰值。枚举 presets 中除 custom 外的所有键，包括历史与未出现在常用菜单的预设。无自定义保存值的 custom 不构成独立场景。杠铃 100 kg，屈肘 5 kg，力量 1×。单次试验 61 帧，时长沿用各动作。先 recordTrial 再 analyzeTrial，在 Node 加载现有 WASM。此处未逐帧经过 DOM。
- base 使用默认体型。long 为 1.80 m、97 kg，大腿 1.05、躯干 0.96、上臂 1.03、前臂 0.98、髋宽 1.02、肩宽 1.03。stress 为 1.68 m、80 kg，大腿 1.10、小腿 0.95、躯干 0.93、上臂 0.94、前臂 0.93、髋宽 1.08、肩宽 1.05。其余为 1，进入引擎后再按身高归一。后两种是合成压力测试，不能用作真实人体测量。
- balance 表示无 motor 的帧。gap 为已求解帧的最大绝对轴残差大于 0.1 N·m。domain 为任侧下肢 limited 计数，不涵盖上肢、躯干、扩展采样或体型外推。hand 为手掌至目标点距离大于 50 mm。above550 为任一手合力超过 550 N，仅用于核对硬拉默认阈值。offAxisNm 为各脊柱截面的非矢状力矩模长峰值，未进入该截面的募集方程。指标可能重叠。失败帧不以零张力填补。verify.py 检查计数与记录匹配，传入复跑路径时同时打印发生变化的分组。标记变化需复核，不要求复现旧缺陷才算通过。
- [ablation.jsonl](ablation.jsonl) 只复查冻结基线中有平衡失败或募集缺口的分组。staticBalanced 将原姿态和接触先验保留，改用纯重力需求重新求平衡。noHistoryFeasible 在保持原逆动力学和接触分配的前提下去掉上一帧激活与疲劳。doubleStrengthFeasible 在无历史基础上把力量设为 2× 作诊断。只做反事实，不写回原模型。零缺口仅表示给定条件下满足阈值。
- [probes.jsonl](probes.jsonl) 使用三帧等姿态的中帧隔离惯性，默认取原轨迹第 31 帧。悬空、手杠分离、悬空测力、非法旋转、偏心载荷都是人工构造的反例。strength 使用一个非零力臂的合成静力问题。snapshot 以同 ID、不同姿势函数和自定义非空历史检测恢复边界。benchControls 固定左右分担后改变横向力和胸肌容量，比较完整导出。mass 对比姿势阶段和二次回放的总重。
- [native.txt](native.txt) 为独立 OpenSim 路径检查。这里的 long 仅改大腿 1.05、躯干 0.96，其他使用参考体型。固定髋内收 −19°、膝屈 109°、踝角 15°，髋屈 91.25° 至 143.75°，间隔 2.5°。逐点比较有符号力臂与负的长度中心差分，步长 0.01°，差分分母用弧度。每体型 22 × 25 个样本。沿用 D13 内存扩展，120° 以上为实验范围。输出独立模型自洽性和浏览器最差点对应原生值。此指标与 V67 同位置插值对原生力臂的误差不同。

## 回归命令

以下检查在审计时分别通过。默认测试共 223 项，历史回放 1,212 帧。E2 与 E2.2 需要能 import mujoco 的 Python 解释器。已构建 V68 完整版的工作树可以跳过 build:full。

```sh
npm test
npm run test:engine
npm run test:replay
npm run build:full
npm run test:e2
npm run test:e22
npm run test:worker:mujoco
node scripts/audit-simulation.mjs
node scripts/audit-deadlift.mjs
node scripts/check-opensim.mjs
node scripts/check-squat.mjs
```

这组回归检查接口、历史输出、原生与 Web 后端的一致性。没有新增真人测量、个体辨识、临床阈值验证或手机性能结论。
