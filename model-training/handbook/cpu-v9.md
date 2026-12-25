# CPU 第九轮 · DiffNeuSim 的实际计算路径和腰椎坐标

[路线](../README.md) · [进度](../PROGRESS.md) · [上一轮](cpu-v8.md) · [完整检查记录](cpu-v9/checks.json)

**决定**　保留 MuJoCo 接触与完整路径参照。直接复用 DiffNeuSim 的 C++ 路径、力臂和 Millard 计算函数做第二套 CPU 对照。暂不替换全身人体、参数和权重。全部处理为可撤销的实验分支，未改安装文件、Fmax、摩擦、质量、控制增益和放行阈值，未添加用于稳住人体的关节约束。

## P0 一　模型文件与运行时分开核对

固定 [DiffNeuSim 1.1.1](https://pypi.org/project/diffneusim/1.1.1/)。核对 wheel 中 core/soft/muscle.h、core/soft/gpu/k_mus.cuh、模型的 _conversion、M416C-SRC 的 case.json 和 case.bin。[桥接](../scripts/dn_probe.cpp)以发布包原始头文件编译。按层级组合相对位姿，调用原版 joint_transform、muscle_path、muscle_path_grad、muscle_row 和 millard_fiber。[加载器](../scripts/dn_case.py)校验三份资产哈希、每束点数、力和层级顺序。实测仅覆盖这些 CPU 计算模块，不含原生完整接触步进、GPU 或反向传播。

|对象|实测与含义|
|---|---|
|dnmodel 描述|416 路中 176 路声明 262 个绕行引用。不能从这些字段推断运行时做了曲面相切求解。|
|实际路径表|1,616 个点，1,598 个固定、18 个移动。移动点全在双侧股直、股中间、股外侧、股内侧，仅依赖两膝。上肢没有移动点或条件开关表。|
|路径算法|取固定局部偏移或按单角四次多项式求偏移，变换后累加段长。按局部稀疏自由度算负梯度，包含移动点导数和从属轴链式法则。代码中无逐步球柱绕行。|
|转换记录|stage0 标记 400 路移动松弛长、16 路原值。另有 30 条路径偏移重估记录和 16 条结构参数修订记录。记录包含不同构建阶段，不能相加或视作本轮确认的逐束真值。长度常量偏移不能恢复随角变化的力臂。|

**来源缺口**　找到 [RajagopalLaiUhlrich2023](https://github.com/opensim-org/opensim-models/blob/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal/RajagopalLaiUhlrich2023.osim) 和 [Christophy 修订骨架](https://github.com/mjhmilla/kinematicPassengerModel/blob/b0eb96127ca07dea0266764e837faeaa397092b5/models/reference/Christophy2012_axialRotationUpd_skeletonOnly.osim)。后者没有 210 束，不能补作肌肉证据。继续从 [腰椎源项目](https://simtk.org/projects/lumbarspine)、[手腕模型](https://simtk.org/projects/arms_hand_model) 与 HandMuscle_2nd 追溯。46 路躯干和 26 路手内肌保持未配对。DiffNeuSim 的发布说明承认部分手内肌起点和侧束路径仍有问题，M416C-SRC 的参数修订不等同于修复路径。使用前分别审查源码和各模型条款，仓库不分发原资产或动态库。

## P0 二　原生绕行、直接去绕行、DiffNeuSim 和移植对照

[逐束结果](cpu-v9/paired.csv) · [比较实现](../scripts/dn_compare.py)。344 路 × 5 姿势。沿对应轴 ±1e−5 rad 扰动并重新装配。每个姿势取匹配轴的最大力臂绝对差，再按姿势和肌束平均。L 为平均绝对长度差。均为 mm。host 是修膝、腹部、侧别及腰段后的几何基准，肩部保留旧路径。straight 只连宿主固定点。dn 用发布的二进制和自己的骨架。transplant 仅将其腿部路径按骨段转到宿主，包括移动点，不做参数补偿。

|参照组|host|straight|dn|transplant|
|---|---:|---:|---:|---:|
|腿 80 路|2.806|3.185|3.992|4.275|
|上肢 100 路|13.439|13.614|13.614|—|
|其中三角肌中束|32.639|33.318|33.318|—|

- 下肢使用新取得的 2023 版本。之前宿主膝修复依据 2016 版本，跨版本比较不可当作同一基准的历史趋势。髋三轴按实际局部轴顺序转成球关节四元数。股直肌 dn 为 1.215，host 为 1.692，但只移植点后为 1.831。不能把整个骨架的收益归给路径点。
- 上肢使用上一轮 MoBL Millard 右臂参照并镜像。刚性手不验证手指轴。宿主肩抬举经原节律换算到 dn 胸锁主坐标。201 点多轴联动中，三角肌中束长度 MAE 分别为原生 13.42、dn 13.19、恢复锁骨移动点 0.000062 mm。保留第八轮移动点候选。其他 35 条特殊路径（含对侧中束）见检查记录。对 BRA、PT 在声明边界两侧分别取 1e−3、1e−5、1e−7 rad，保存原始差。开关可能有容差，局部连续不能证明整段正确。
- 躯干 164 路仅对异体 BackModel 定位问题。取三轴物理 L5 分量的五个小姿态，固定 T12，分别把各自节段传给参照，按实际 L5 输入求导。两套脊柱分配不同，不能按数值直接排名。尤其腹直肌 dn 仍左右相反。不同于第八轮以原始主角计算的结果。
- [组合扫描](../scripts/dn_sweeps.py)另外在姿势 0 到 2 的上下肢插值叠加小幅躯干运动，201 帧复核所有绕行引用。原生路径仍有 16 路邻点进入绕行体，包括双侧 DELT2、INFSP 与 12 条手部通道。最大相邻长度变化 0.812 mm 以内。第八轮的 26 路是全限位单轴压力测试，本轮没有证明其余十路已修复。无绕行的折线也可能穿骨，不能用零跳变替代解剖验证。

## P0 三　L5 输入、转心和动态控制

[骨架还原](../scripts/lumbar_chart.py) · [来源关于轴向坐标的说明](https://github.com/mjhmilla/kinematicPassengerModel/tree/b0eb96127ca07dea0266764e837faeaa397092b5)。原宿主以物理 L5 铰链直接接收整体角，上四段却用整体比例。屈伸时 1+0.185+0.204+0.231+0.255=1.875。来源 L5 仅占 0.125，故整体屈伸应为 1。侧弯和轴旋也必须各自换算。修订骨架的轴旋已归一化，和原版角度含义不同。

- 保留物理 L5 坐标。令 q_local = S q_source，S 的对角元素由 TransformAxis 读取，为 0.125、0.1356、约 0.207792。上四段的约束比例用来源斜率除以对应 S。DiffNeuSim 屈伸 1.48、1.632、1.848、2.04 由此得到。四个椎间关节的父子平移差已经进了 body.pos，但子偏置未进入转心，现按原文件恢复。
- 在骶骨局部系比较五个腰段。每轴 21 点，另加固定种子的 100 个三轴姿态，共 815 次节段对照。原始同输入最大位置和旋转差 44.76 mm、20.09°；只换坐标为 1.031 mm、低于 1e−6°；再还原转心后两者分别低于 1e−6 mm 和 1e−6°。这里以同一来源验证实现，未证明个体生理正确性。
- 腹部仍单列。dn 抵消 L5 的侧弯和旋转，保留屈伸，再加约 4.142856 倍 L5 旋转。宿主候选已从骶骨分出，在同一转心按 1+4.142856 合成。没有直接拷贝不同父链的系数。原始肌肉模型未取得，此处仅候选。
- [控制分配](../scripts/standing_cpu.py)原先将局部角误差当作整体误差。现在角度和速度除以 S，力矩按虚功关系 τ_source = Sᵀ τ_local 变换，主动矩阵和被动项同时投影。相同控制增益、阈值与加载方法。初始化和反馈仍用原有募集策略。

|独立 T12，双腕合计 0/5/40 kg × 1/2 ms|完成 2 秒|40 kg 结果|
|---|---:|---|
|重建腰段，腹部沿用 v8|2/6|均越过 50 mm 根漂移门槛|
|再转换腹部传动|3/6|同样失败，1 ms 在 1.239 s 终止|
|再转换控制分配|6/6|1/2 ms 最大根漂移 12.48/12.47 mm|

最终组逐步记录 13 个从属角对理想映射的偏差，峰值约 0.063°。无新增锁定，实际动力学约束仍有残差。旧版虽然能短站，也不能据此接受错误运动学。后续必须按来源与宿主的共同活动域校验每个动作，不能沿用旧全限位探索。

## P0 四　肌腱状态与独立肩带

[416 路纤维结果](cpu-v9/fibers.csv) · [回放实现](../scripts/dn_fibers.py)。五姿势，71 个非根速度方向，四元数在局部切空间差分，原版 muscle_row 与路径差分最大残差 1.80e−10 m/rad 以内。该结果只检验内部导数。脊柱 164 路和全身 416 路不应混为同一覆盖范围。

激活固定 0.3，预热一秒，再让双膝 5–105°、双肩 10–110° 往返一秒。每次更新使用上次的纤维长度。404 路顺应、12 路刚性。顺应方程最大残差约 1e−12，两个步长同时刻的最大力差约为各自 Fmax 的 0.0791%。双侧 ANC 在此轨迹为零，追加肘屈曲 50° 后右侧为 16.14 N，不能标为全程无力。此为单向规定运动。使用随包参数，未将新力写入宿主，也未完成同参数 OpenSim 动态验证。下一步先对齐曲线、肌腱和阻尼，再对相同激活、初值与速度比较各分量。

释放双侧肩带的五个轴并去除反向虚拟抵消后，三组非零肩带姿态下中束移动路径导数最大差 1.90e−10 m/rad 以内。五姿势另查功率。仍须补肩胛贴胸、实际负载、完整绕行和自由肩带的外部参照。

## P1　真实接触前的两类失败

- [抓握](cpu-v9/grip.csv)。从地面抓自由短杆，沿用手腕台架与相同控制输入。对照组只让每手八条 RI、UI_UB 跟随原 FDP2 的指令。按每个接触的实际法向力，取椭圆摩擦锥在竖直方向的最大投影并相加，不要求同时平衡力矩。这个上界偏乐观，只适用于当帧的法向力和接触姿态。末 500 ms 右手 10 kg、1 ms，手承担 32.32 → 53.65 N，理论上限 37.50 → 68.78 N，均小于 98.1 N。两手分别测试、两种步长和两种募集下 10 kg 末段每步都不足，5 kg 均离地。下一步追踪初滑前各指法向力损失，不能直接把末段结果当作初滑原因。
- [起拉](cpu-v9/reach.csv)。新增 8 个前臂体与 4 个大腿体的 32 对距离检查。保留同站距、足向和杆水平位置，允许在新方案中重新求解其共享值。225–325 mm 每厘米一帧，单加侧别修复与避碰收敛 9/11，腰椎重建后 11/11。直接线性插值会出现约 0.227 mm 杆胫重叠。每 0.5 mm 重新投影到关节、腹壁长度、杆胫与前臂距离条件，共 201/201 收敛，前臂与大腿净距 ≥6.64 mm，杆胫最小距离为数值零。最大握点差 0.756 mm，足位差 0.733 mm 以内。足地重叠仍约 0.017 mm，腹壁贴边且屈肘 17.55–20.16°。未验证连续时间、骨表面、指杆接触和真实负载。禁止当作训练初态。
- 视频上方是前后两套逆运动学的独立几何回放，前臂着色，杆仅为定位参照。下方是独立的 40 kg、1 ms 站立速度记录，橙色在原失败处停止。两套实验不共享时间轴。

## 复跑

先按[第八轮](cpu-v8.md)准备环境、donors 和 M416.dnmodel，以及同一版本的 wheel。将上面两个固定链接的原始文件保存为 donors/rl9.osim 与 donors/ch9.osim，程序校验哈希。使用可信来源的包和本地编译库。另需 C++17、unzip，视频另需 EGL、中文字体、Pillow 和 ffmpeg。

```bash
set -e
D=model-training/scripts
export PYTHONPATH="$D" MECHANICS_DIR=donors OPENBLAS_NUM_THREADS=1
W=$(mktemp -d)
python -m pip download --no-deps diffneusim==1.1.1 -d "$W"
wheel="$W/diffneusim-1.1.1-py3-none-any.whl"
echo "bf71ec23dcf97b46befc99647a5905dc0ee4e312e0e1f3e6a8facd26ed1a2e1c  $wheel" | sha256sum -c
unzip -q "$wheel" 'diffneusim/core/*' 'diffneusim/models/cases/M416C-SRC/*' -d "$W"
mkdir -p donors/M416C-SRC
cp "$W"/diffneusim/models/cases/M416C-SRC/case.* donors/M416C-SRC/
C="$W/diffneusim/core"
export DN_PROBE="$W/probe.so"
g++ -O2 -std=c++17 -shared -fPIC -I"$C" -I"$C/include" "$D/dn_probe.cpp" -o "$DN_PROBE"
python "$D/dn_compare.py" donors "$DN_PROBE" > "$W/compare9b"
python "$D/dn_fibers.py" donors "$DN_PROBE" > "$W/fiber9"
python "$D/dn_sweeps.py" donors "$DN_PROBE" > "$W/sweep9"
python "$D/lumbar_chart.py" donors > "$W/chart9"
for m in chart chart_abs chart_work; do python "$D/route_stance.py" donors "$m" > "$W/$m.s9"; done
for s in l r; do python "$D/grip_capacity.py" "$s" > "$W/$s.g9"; done
python "$D/reach_path.py" donors > "$W/reach8"
python "$D/clear_reach.py" donors > "$W/clear9"
python "$D/clear_reach.py" donors chart > "$W/newclear9"
python "$D/reach_replay.py" donors "$W" > "$W/replay9"
python "$D/reach_replay.py" donors "$W" refine > "$W/refine9"
python "$D/dn_report.py" "$W" "$W/evidence"
python -m unittest discover -s model-training/tests -v
MUJOCO_GL=egl python "$D/render_dn.py" donors "$W" "$W/replay.mp4"
```
