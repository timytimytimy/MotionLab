# CPU 第八轮 · 416 路肌肉路径、骨段和绕行

[路线](../README.md) · [进度](../PROGRESS.md) · [上轮与参照来源](cpu-v7.md)

**第一阶段仍阻断。** 本轮识别出原资产左右重复、侧别相反、父链不同、移动点简化和绕行分支突变等不同机制。即使走同一个转换流程，也不能据此认定每一处偏差都来自转换器。所有改动限临时 CPU 台架，未改安装包、强度、摩擦、关节限位、默认人体或权重。

## P0 一　来源和全身清单

- [路径](cpu-v8/paths.csv)按肌肉列出宿主、参照、第二份导出的骨段序列，M 为移动点，C 为条件点，等号只代表同骨段序列。[祖先图](cpu-v8/frames.csv)从每个宿主点和绕行体、参照点追到根，保留虚拟骨段，416 路均到达 Full Body。覆盖按名称，左臂参照是右臂镜像。
- [数值](cpu-v8/audit.csv)含 1,586 个固定点引用中的 530 个首尾和 350 个中间点的同名框架局部位置差，路径首末顺序按文件。中间点限等点数同序同骨段，左臂反射 z。空白代表不能按此规则比较。体型、坐标原点、偏置及分束不同，局部差不是世界空间误差。另列中立位所有点相对骶骨的侧向距离范围，正为命名侧。主清单用第七轮膝修复前的独立胸腰宿主，侧别检查用修膝和腹部转心后的中立姿势。
- [绕行](cpu-v8/wraps.csv)列 262 个宿主引用、前一个点的零基索引、绕行体所属骨段、引导点、半径、最小净距及来源声明范围。74 根独立轴各取全限位 21 点，其余保持姿势 1，重算从属轴，共 646,464 个肌束姿态样本。统计实际节点数变化、最大相邻长度差及轴。单轴压力扫描不代表联合姿态或可行运动。
- 344 路配对中，158 路至少一个端点骨段名不同，其中躯干 110 路包含固定于同一根的 pelvis 和 sacrum 映射，另 48 路上肢涉及刚性手。62 路中间骨段序列不同，46 路点数不同，76 路绕行数量不同。标记重叠。60 路有绕行声明但这次未观察到额外节点。26 路至少一个相邻固定点进入球或无限圆柱，含躯干 10、上肢 16。多绕行情况下固定邻点只是筛查，不能代替实际切点。
- 使用 [DiffNeuSim 1.1.1](https://pypi.org/project/diffneusim/1.1.1/) 的第二份公开导出，416 名称完全匹配。38 路下肢骨段序列不同。其余 378 路相比，超过 0.01 mm 的局部点差集中在 14 路腹部和左 LTpT_T12。元数据指向 Lumbar_C_210 和 HandMuscle_2nd 系列，未取得对应原始快照。这份导出仍保留固定的 DELT2 点及相反的腹直肌侧别，不能充当独立金标准。46 路躯干、26 路手内肌保持未配对。上游手和臂的许可需单独审查，不打包第三方资产。

## P0 二　躯干因果拆解

[分束实验](cpu-v8/ablation.csv)使用第七轮五姿势和相同投影。力臂误差按每姿势各匹配轴绝对差的最大值再平均，单位 mm。对照是不同个体的 OpenSim 模型。

|实验|基线|仅改父段|加转心|修正侧别|
|---|---:|---:|---:|---:|
|EO1–4 双侧力臂|95.72|66.54|33.92|未另测|
|EO1–4 双侧长度 MAE|7.29|11.49|8.67|未另测|
|腹直肌双侧力臂|79.46|79.46|79.46|22.22|
|左 LTpT_T12 力臂|99.37|—|—|5.44|

1. [父链试验](../scripts/trunk_frames.py)发现 EO1–4 和 IO1–3 双侧共 14 路直接挂在 Abdomen。参照 Abdomen 从骶骨分出，宿主还继承 L5 运动。保持中立位，将它挂回骶骨，再将 Abs_r3 旋转中心从腹部原点移到宿主 L5 原点。无新增约束，保留原有驱动关系。另一个导出用反向旋转抵消部分继承，主坐标定义不同，不能照搬系数。EO1 单独 113.80 → 44.36 mm，长度退化。EO5、腰大肌和多裂肌的力臂均值仍为 17.76、7.76、5.46 mm。腰大肌长度差仍达 42.70 mm。下一步配准各腰段的父子偏置与个体尺度，按真实起止点和跨节段范围复查，不能整体平移所有束。
2. [侧别试验](../scripts/side_check.py)中立位以右肱骨验证横轴。两条腹直肌端点全在对侧，交换左右专用路径坐标。左 LTpT_T12 的五点和右侧逐点相同，[MyoSim](https://github.com/MyoHub/myo_sim/tree/main/myo_sim/models/torso/assets) 的 myo-sim 0.3.0 包内 chain 和 tendon 也可追到这条链。第二导出和 OpenSim 均支持左侧，按右侧精确镜像，右侧对照误差 5.38 mm 不变。三条全部落错侧的见证消失。左右通道语义已变，不能直接热换旧策略。
3. [绕行极限](../scripts/route_limits.py)对照 [MuJoCo 3.6.0 wrap_circle](https://github.com/google-deepmind/mujoco/blob/3.6.0/src/engine/engine_util_misc.c)。姿势 1 扫 flex_extension，粗网格约 221 mm 的跳变混合了两件事。二分后在 −0.720815 rad，端点越出半径 90 mm 的圆柱，2 → 4 节点增加 8.00 mm。在 −0.719233 rad，端点已在柱外 0.406 mm，仍为 4 节点，长度 242.71 → 454.46 mm，在 −0.718304 rad 切回。两侧极限间直线距离变化不到 1 nm。符合两条切线绕行解切换，未对引擎内部评分插桩。去圆柱只用作反事实。此处在宿主限位内，超出参照 L5 范围。五姿势各 401 点、−0.195477 至 0.063530 rad 内，映射轴在界内，左右均为两节点，最大相邻差 0.113 mm。不能据此归因日常站立失稳，也不能允许策略探索未验证区间。

## P0 三　移动点与传动力矩

每侧 23 个移动点分布于 DELT2、PECM1–3、LAT1–3、BIClong、BICshort、FCU、PT、EDC2–5、FPL、APL。3 个条件点涉及 BRA 和 PT。双侧共 34 路移动、4 路条件，去重 36 路。宿主 site 在各自骨段上固定，部分路径另有绕行替代。没有证据表明全部失效。

[移动点实现](../scripts/moving_routes.py)读取 OpenSim 原函数和导数。对每段长度求导，点速度包含骨段刚体项和局部坐标变化项，力臂为负梯度。仅在 CPU 正向控制回调更新 actuator 的长度、稀疏雅可比和速度，无外加补偿矩。原生 tendon、相关传感器、反解、MJX 和独立肩带尚不支持。单进程独占回调，用完恢复。

- 中束 P2 从肱骨固定点还原为锁骨移动点。双侧五姿势平均力臂误差 32.64 → <0.001 mm。三轴差分最大残差 1.72e−10 m/rad 以内，全身功率差 ≤1.43e−13 W。[右肩抬举](cpu-v8/elevation.csv)取 10–110° 每度一点，其他肩轴为零。最大误差 37.137 → 0.072 mm。只验证路径与导数，肌力尺度仍有差异。
- 另测胸大、背阔、肱二头共九束每侧（含中束），直接折线未完整复现来源绕行。PECM1 17.91 → 1.34 mm、BICshort 8.94 → 0.13 mm，LAT1 9.11 → 11.55 mm 反而恶化。只有中束进入站立。下一步以完整 OpenSim 轨迹为参照，单独复核条件点开关两侧与绕行几何，再释放肩带。
- [MyoConverter](https://myoconverter.readthedocs.io/en/latest/autoapi/myoconverter/xml/path_points/MovingPathPoint/) 可复用解析、依赖关系和辅助关节方法，四次近似需要留出姿态复核。[转换验证](https://myoconverter.readthedocs.io/en/latest/step2.html) 可借鉴逐轴力臂比较。不用参数优化覆盖错侧、错父段和不连续。

## P0 四　主被动一致性与动态回归

[站立](../scripts/route_stance.py)保留宿主最大肌力，80 路下肢按同一套刚性肌腱、固定纤维高度、羽状角和最短纤维条件计算主动和被动分量。分别调用相同几何公式，不含肌腱顺应和阻尼。五个右膝角度 × 80 路被动输出与 OpenSim 沿腱投影核对。腹壁仍用四路旧映射。禁止扩称全身统一。

[验证记录](cpu-v8/checks.json)包含 40 kg、2 ms 下单改肩、单改腹部和两者联合，均完成。再换下肢被动公式的 unified 和继续纠正侧别的 sides 分别完成 0/5/40 kg × 1/2 ms。sides 40 kg 根节点最大漂移 44.34/44.31 mm。仅双腕等效向下载荷、2 秒站立，不能支持真实握杠验收。视频左图为骨骼和点投影连线，省略切点之间的弧线，右上为独立压力扫描，右下为 unified 的 1 ms 实验，每 10 ms 取样。三图时间独立。

## 两条 P1

- [逐指接触](cpu-v8/slip.csv)按 0–300、300–900、900–2000 ms 分段。法向力超过 0.01 N 才计入，滑速和切向摩擦利用率按法向冲量加权，near_edge_share 取利用率 ≥0.99 的冲量占比。右手保持段 1 ms 中指 5 → 10 kg 滑速 0.033 → 37.41 mm/s，10 kg 触边占比 100%，末段手承担 32.32 N，左手 33.08 N。后续联查指节姿态、法向力、腕矩和杆端离地，不能用增摩擦替代。
- [同站距起拉](../scripts/reach_path.py)用 pivot 与修膝候选，225–325 mm 每 10 mm 一点，沿前解热启动，共用站宽、足向与水平杆位。首点未收敛，余十点收敛。所有点最深碰撞均为 radius_r_coll 与 r_femur2_col，重叠 45.41–63.31 mm。报告逐点写入 blockers。需核对碰撞体和骨表面、将上肢与腿的非穿透纳入求解、重验起始点余量，再做双手真杆和连续动力学。未检验帧间碰撞。

## 复跑

沿用[上轮](cpu-v7.md)环境和已授权的 donors。第二导出仅取数据文件并校验哈希，不安装引擎。原始大表留在临时目录。图表需 EGL、中文字体、Pillow 和 ffmpeg。

```bash
set -e
export MECHANICS_DIR=donors OPENBLAS_NUM_THREADS=1
D=model-training/scripts
export PYTHONPATH="$D"
W=$(mktemp -d)
python -m pip download --no-deps diffneusim==1.1.1 -d "$W"
unzip -p "$W"/diffneusim-*.whl 'diffneusim/models/fullbody_contact_spinecoupled_ball_lspine_girdle_millard_stickspin_wrapvia_mtp60k25_trunkfix_toepair_n1_src.dnmodel' > donors/M416.dnmodel
python "$D/path_inventory.py" donors > "$W/inv8"
python "$D/paired_mechanics.py" donors torso > "$W/torso.r7"
python "$D/trunk_frames.py" donors > "$W/frames8"
python "$D/moving_routes.py" donors > "$W/moving8"
python "$D/route_limits.py" donors > "$W/limits8"
python "$D/side_check.py" donors > "$W/side8"
for m in shoulder abdomen both unified sides; do python "$D/route_stance.py" donors "$m" > "$W/$m.s8"; done
for s in l r; do python "$D/finger_slip.py" "$s" > "$W/$s.f8"; done
python "$D/reach_path.py" donors > "$W/reach8"
python "$D/routes_report.py" "$W" "$W/evidence"
python "$D/frame_graph.py" donors "$W/inv8" > "$W/evidence/frames.csv"
python -m unittest discover -s model-training/tests -v
MUJOCO_GL=egl python "$D/render_paths.py" donors "$W/unified.s8" "$W/paths.mp4"
```
