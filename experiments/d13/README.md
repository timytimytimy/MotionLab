# V67 个体回放的募集与深屈髋验证

范围为「个体与轨迹」生成和导入的 D1–D2 轨迹。传统动作包的独立预览继续用于历史对照。Python OpenSim 4.6 用于路径、力臂和激活边界校核，SciPy 检验静态可行性，浏览器由 JS 组装约束、WASM 计算惯性及 Clarabel 优化。这里没有受试者肌力或测力台真值。

## 逐帧回归

V66 基准 0aa207f。每组 61 帧，动作初始预设，1 倍力量，杠铃 100 kg，屈肘 5 kg。体型顺序为参考、长股骨短躯干、较矮短股骨、长前臂、宽髋宽肩短臂。具体联合参数见 frames.mjs。旧版超界按左侧计，当前版两侧均检查。缺口判据仍为任一轴残差超过 0.1 N·m。

| 动作 | V66 各体型缺口帧 | V67 合计 | 路径超界 V66 → V67 |
| --- | --- | ---: | ---: |
| 深蹲 | 15 / 14 / 16 / 15 / 15 | 0 | 77 → 0 |
| 卧推 | 0 / 9 / 28 / 4 / 0 | 0 | 0 → 0 |
| 传统硬拉 | 0 / 0 / 0 / 0 / 0 | 0 | 112 → 0 |
| 相扑硬拉 | 1 / 0 / 1 / 1 / 1 | 0 | 96 → 0 |
| 屈肘 | 0 / 0 / 0 / 0 / 0 | 0 | 0 → 0 |

共 1,525 帧。最终最大轴残差小于 0.000001 N·m，三维平衡失败 0。独立负例覆盖力量 0.5 倍、220 kg 深蹲的真实缺口，髋 150° 超界，输入实测杠片支撑时保留测量值。历史回放另检验 1,212 帧。

## 机制与校核

1. 参考深蹲第 1–7、54–61 帧在 T1 至 T5 缺少屈曲方向力矩，峰值 3.73 N·m。旧模型按跨节段集合合并，T3/T4 中立位的 +37.69 和 −22.79 N·m 两组原始容量被绑定到同一激活。按中立位有符号力臂拆分肋间束，保持原有总最大等长力、相同激活时的合力和合矩。逐束用 OpenSim 广义力臂与叉乘互验。独立 LP 检查负向需求，动态解同时检查其他所有轴。[胸腰椎与肋骨模型](https://pubmed.ncbi.nlm.nih.gov/25901907/)和[肋间肌区域差异](https://pubmed.ncbi.nlm.nih.gov/15788709/)提供结构依据。独立募集程度仍需实验标定。
2. 另有第 24–38 帧深屈髋超界。大腿方向转入骨盆局部坐标，去除躯干自身屈曲。参考峰值 128.87° → 123.64°，长股骨组 133.09° → 127.85°。保留原始动作。将 RLU 模型内存副本的髋屈曲上限从 120° 扩至 145°，重采样长度和有符号力臂，在 110–120° 过渡。120° 以上标注实验范围，超过 145° 或深屈髋伴屈膝超过 135° 提示边界估算。股直肌绕行翻转时用最后一个同分支样本。参见[专门针对深蹲的肌骨模型研究](https://pubmed.ncbi.nlm.nih.gov/30398067/)。扩展区仅检验几何一致性，个体极限活动度与骨性碰撞仍未知。
3. 用参考姿态缩放肌腱松弛长和最优肌纤维长，保留羽状角几何与 Millard 曲线。最终 1,220 帧杠铃动作取左侧四轴需求，映射到 OpenSim 同侧约定的右腿模型，40 条路径逐帧计算，重复姿态缓存。扣除被动力矩后以原有力量系数及肌腱修正做有界静态 LP，均可行。深屈髋 230 帧，25 条跨髋路径，11,500 个双轴力臂绝对误差 P95 / 最大为 0.2243 / 4.7383 mm，最大值在宽髋组传统硬拉末帧的阔筋膜张肌。路径长 0.254 / 0.861 mm，被动张力 2.98 / 10.33 N。屈肘 305 帧的三条原生路径力臂最大误差 0.050 mm。其余两条肘部等效力臂仍按比例缩放。
4. 卧推以肩关节相对凳面定位，双手横向力在竖向握力的 25% 以内分配。硬拉允许双足成对反向剪力，保留摩擦金字塔 |Fx|+|Fz| ≤ 0.5 Fy。只有共线接触对可调整，重新计算全身截面与杠铃平衡。依据[卧推横向杠力测量](https://pubmed.ncbi.nlm.nih.gov/33555823/)和[硬拉三维分析](https://pubmed.ncbi.nlm.nih.gov/10912892/)检验建模方向。具体边界与分配代价为假设，肩腕可行性使用现有等效路径。
5. 激活动力学以 OpenSim 一阶方程核验 10 / 40 ms、归一化下限 0，20 组时间与激活组合误差小于 1e-9。相扑末帧推定的杠片支撑只作为上界，参考组双手较原分配多接手 83.54 N，终帧仍处于卸载过程。实测可设置每帧 plateMeasured 为 true 并提供 plateN。这一分配无法由姿态唯一确定。

## 复现

在仓库根执行，Python 需 opensim、numpy、scipy。TL 为 MaleFullBodyModel_v2.0_OS4.osim，RLU 为 RajagopalLaiUhlrich2023.osim。先在装好依赖的 V66 工作树里复制本目录的 frames.mjs、loads.mjs 到相同位置，用同一绝对临时目录 D 执行前两条 node 命令。后续切回当前版本。

```sh
D=$(mktemp -d)
mkdir -p "$D"/{v66,loads,native,v67,check}
node experiments/d13/frames.mjs "$D/v66"
node experiments/d13/loads.mjs "$D/loads"
# 回到当前版本
python experiments/d13/thorax.py "$TL" "$D/v66" "$D"
python experiments/d13/frames.py "$RLU" "$D/v66" "$D/native"
python experiments/d13/feasible.py "$D/loads" "$D/native"
python experiments/d13/unload.py "$D/native" "$D/v66"
python experiments/d13/activation.py
for t in hip gradient fiber; do python "experiments/d13/$t.py" "$RLU" "$D/$t.json"; done
# 当前版本已内置上述表。hip 对应 high.json，gradient 对应 grad.json。
VERIFY=1 node experiments/d13/frames.mjs "$D/v67"
python experiments/d13/frames.py "$RLU" "$D/v67" "$D/check" --pelvis
node experiments/d13/errors.mjs "$D/v67" "$D/check"
python experiments/d13/elbow.py "$RLU" "$D/v67"
npm test
npm run test:replay
npm run build:full
node experiments/d12/worker.mjs
```
