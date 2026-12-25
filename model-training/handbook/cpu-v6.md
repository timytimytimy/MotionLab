# CPU 第六轮 · 全身被动力长审计

[进度](../PROGRESS.md) · [第五轮](cpu-v5.md) · [逐束清单](cpu-v6/inventory.csv)

## 160 路的来源

给定路径区间 [a,b] 和归一化工作范围 [u,v]，等效纤维长 F=(b−a)/(v−u)，截距 T=(av−bu)/(v−u)。当 bu>av 时，截距就会为负。它是线性变换的外推量。实际归一化长度 (L−T)/F 和被动力曲线共同决定张力。把 T 改成零会平移整条曲线。

[审计程序](../scripts/passive_audit.py)逐路比较 myo-sim 0.3.0 的独立 XML、musclemimic-models 1.0.6 编译结果和本项目装配版（未启用第五轮腹壁迁移）。左臂按去掉 _left 的右侧同名束匹配。被动使用 biasprm 前两项，主动另查 gainprm。416 路中 414 路被动区间四元组完全相同。例外只有前期按 MoBL 重建的双侧 LAT1，均不在这 160 路中。这里的相同仅指区间，不代表路径或所有参数相同。

|区域|总路数|负截距|负截距且中立被动力 > 1e-6 N|中立超出路径区间 10 μm 以上|
|---|---:|---:|---:|---:|
|躯干|210|146|58|0|
|上肢|126|12|4|22|
|下肢|80|2|2|6|

- 154 路来自显式 general 参数。另 6 路为 PQ、OP、RI3 双侧，源 muscle 标签未给 range，沿用 [MuJoCo 默认工作区间](https://mujoco.readthedocs.io/en/3.6.0/XMLreference.html#actuator-muscle) [0.75,1.05]。因此不能全部归因于同一个优化器。SUPSP 双侧主动与被动区间不相等，旧代码混用了两者，修复后负截距名单不变。
- 96 路负截距在中立位没有可测被动力。中立位被动力超过各自被动标度的只有第五轮腹直肌与 EO1 四路。不要把 Fmax 当作被动力的物理上限。路径超出声明区间单独记录，不代表关节超限。
- [MyoConverter 第三步说明](https://myoconverter.readthedocs.io/en/latest/step3.html)与[固定代码](https://github.com/MyoHub/myoconverter/blob/cadf38059367a51239e6dc28c9fbe8b8fbd5149f/myoconverter/conversion_steps/O2MStep3.py)表明，初始化由 OpenSim 最优纤维长、松弛长和路径反算工作范围，并可能截断。优化分支可改用 MuJoCo 路径范围，单独优化两个工作端点与力幅值。该版本端点边界为 [0.01,1]、[1,1.99]，没有联立要求 av≥bu。文档与该提交的具体边界不同。不能把力曲线拟合后的截距直接当成原始解剖参数。
- [配对见证](cpu-v6/gait.jsonl)读取官方 Gait2354 的四份发布文件，没有重新运行随机优化。54 路 OpenSim 松弛长最小 24 mm。cvt1/2 是占位工作区间，不作最终生理判断。cvt3 仍有 grac_l、quad_fem_l、ercspn_r/l 四路为负，例如右侧竖脊肌从解剖松弛长 +30 mm 对应到等效截距 −12.26 mm。这证明流程存在系统性风险。未获得 MyoFullBody 各束原始转换日志，不能确定每路由哪次拟合或人工编辑产生。glmax3 的 u=1.36664 甚至超出上述版本优化分支的上界。

## 跨模拟器同姿态核查

清单中的 paired_points=0 表示未配对。106 路躯干与第五轮 CEINMS-RT 腰椎模型同名，T12–L1 −9° 至 +9° 每度一次。80 路腿与 [Rajagopal2016](https://github.com/opensim-org/opensim-models/blob/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal/Rajagopal2016.osim) 配对，膝伸直，双侧屈髋 0–90° 每 5° 一次。OpenSim 请求零激活后求平衡，只取被动纤维力。MuJoCo 清空激活。按各自标度归一化，比较平均绝对差。纤维力与传到肌腱的力有羽状角差异，本轮未重建完整肌腱动力学。

|区域|负截距组|非负组|
|---|---:|---:|
|躯干|74 路，0.1731|32 路，0.0125|
|下肢|2 路，0.1520|78 路，0.0381|

腰椎来源与宿主分束、体型不完全一致，同名配对只用于筛查。除腹壁四束外，EO5 和 Ps_L1_TP 差异突出。下肢右 glmax3 在屈髋 90° 时两边路径均约 320.58 mm，但归一化被动力为 0.5773 对 0.0782。右半膜肌截距为正，路径约 489.36 mm，被动力为 1.2413 对 0.1547。髋单轴对照说明，即使路径接近，也可能漏掉大量被动张力。

## 下肢候选与独立胸腰

[迁移程序](../scripts/leg_transfer.py)只替换双侧 glmax3、bfsh、bflh、semimem、semiten 的被动项。按 OpenSim 平衡后路径长度插值归一化被动力，保留原宿主力标度、主动映射、几何、关节、控制器及原验收线。沿用第五轮进程级回调，单进程独占，结束恢复。短端仅在边界力接近零时按零延伸，其他越界拒绝。候选不能作为训练默认。

屈髋 −10° 至 110° 每 5°。拟合膝角 0/30/60/90/120°，留出 15/45/75/105°。每束双侧共 200 个留出点，无越界。记录格式为名称、髋角、膝角、来源路径 m、来源归一化力、宿主路径 m、原力比、候选力比。[左侧](cpu-v6/holdout-l.jsonl) · [右侧](cpu-v6/holdout-r.jsonl)

|肌束|原始 MAE|候选 MAE|
|---|---:|---:|
|臀大肌第 3 束|0.21791|0.00003|
|股二头肌长头|0.09726|0.02625|
|股二头肌短头|0.02584|0.00062|
|半膜肌|0.13867|0.02769|
|半腱肌|0.05983|0.01195|
|整体|0.10790|0.01331|

同一供体插值误差下降约 87.7%。跨膝路径最大差约 13.15 mm，须复核膝平移、绕点与力臂。该试验没有验证其他个体、主动输出、动态肌腱顺应性或人体真实力值。

[逐步检查](cpu-v6/steps.jsonl)采用第五轮在线肌肉控制，双腕向下合计等效 0/5/40 kg × 2/1/0.5/0.25 ms，每次 2 秒。默认肩带节律，独立胸腰。不是双手举杠。原采样门槛下腹壁版 11/12、叠加下肢候选 12/12。逐步峰值与法向力峰值的记录为时间 s、根部速度 m/s、双脚法向力和 N、T12–L1 角 rad。

- 腹壁版 2 ms 空载每 10 ms 采样仅 0.09710 m/s，逐步为 0.1059。5 kg 从 0.10046 到 0.10551。逐步再按 0.10 筛查，腹壁版 10/12，候选 12/12。
- 5 kg 逐步峰值随步长减半，腹壁版 0.10551、0.08010、0.06910、0.06543，候选 0.09921、0.07533、0.07367、0.06476。腹壁版法向冲量为 1751.1–1752.1 N·s。总冲量接近不保证峰值收敛，不能把超线全部归因于某束肌肉。下轮对齐足底事件、控制相位与力矩瞬态。

## 抓握和全身起拉

[主动腕肌试验](cpu-v6/wrist.jsonl)每 10 ms 依据当前力矩映射、重力和其他肌肉指令，用有界分配控制 ECRB/ECRL/ECU/FCR/FCU。没有锁腕或增加握力。当前未显式补偿手杆接触反力和激活动力学。前臂仍按规定轨迹抬升 10 cm。

- 左右手 × 1/2 ms。5 kg 持握末段最低净空 77.75–79.24 mm，1.2 s 主动松手后末段手力四组归零。存在正间隙承力与落地冲击穿透。10 kg 手力约 26–33 N，仍一端着地。下一步分解接触力矩、滑移、手指屈肌容量及腕肌饱和。
- [三个高度的起拉几何](cpu-v6/reach.jsonl)采用 SLSQP，开放站宽、脚趾朝向和杆在足部纵向的位置，半站宽不小于初始足跟半距，不大于半握距。小腿与杆的间隙进入不等式，最终独立调用 mj_geomDistance。后 3 行进一步检查四束腹肌在第五轮路径支持域内，没有添加动力学关节约束。225/275/325 mm 全部收敛，地面握点误差 0.57 mm，胫杆近相切。但腹肌贴边、足地重叠最高 0.040 mm、存在约 1.4e−5 的关节范围微小越限。三行独立选取杆位和站姿，不构成连续轨迹。仍需统一足位、全身碰撞、力矩可行性及扰动余量。

## 复跑与来源

沿用[第五轮](cpu-v5.md)环境和 donors/lumbar.osim。按上述链接保存 donors/raj.osim。另从 MyoConverter 提交 cadf38059367a51239e6dc28c9fbe8b8fbd5149f 的 [osim](https://github.com/MyoHub/myoconverter/tree/cadf38059367a51239e6dc28c9fbe8b8fbd5149f/models/osim/Gait2354Simbody) 与 [mjc](https://github.com/MyoHub/myoconverter/tree/cadf38059367a51239e6dc28c9fbe8b8fbd5149f/models/mjc/Gait2354Simbody) 目录复制 gait2354.osim 和 gait2354_cvt1/2/3.xml 三份 XML 到 donors，保留原始文件名。myo-sim wheel SHA256 为 5838fbf1926c5bae7784934cd3c8609e5d6b65f2e688a9fb01a1573927372bc8。脚本在仓库根执行，输出放独立临时目录。

```bash
D=model-training/scripts
W=$(mktemp -d)
export PYTHONPATH="$D" OPENBLAS_NUM_THREADS=1
export SNU_DIR=donors TSM_DIR=donors GAIT_DIR=donors LUMBAR_OSIM=donors/lumbar.osim RAJ_OSIM=donors/raj.osim
python -m pip install --no-deps --target "$W/pkg" myo-sim==0.3.0
export MYOSIM_MODELS="$W/pkg/myo_sim/models"
python "$D/passive_audit.py" "$MYOSIM_MODELS" > "$W/audit6"
python "$D/passive_audit.py" "$LUMBAR_OSIM" torso > "$W/torso6"
python "$D/passive_audit.py" "$RAJ_OSIM" leg > "$W/leg6"
python "$D/conversion_witness.py" donors > "$W/witness6"
python "$D/step_audit.py" "$LUMBAR_OSIM" > "$W/step6"
python "$D/leg_transfer.py" "$RAJ_OSIM" "$LUMBAR_OSIM" > "$W/new6"
python "$D/stance_reach.py" "$LUMBAR_OSIM" > "$W/domain6b"
for side in r l; do python "$D/wrist_control.py" "$side" > "$W/wrist6$side"; done
python "$D/audit_report.py" "$W" "$W/evidence"
python -m unittest discover -s model-training/tests -v
MUJOCO_GL=egl python "$D/render_audit.py" "$W/new6" "$W/replay.mp4"
```
