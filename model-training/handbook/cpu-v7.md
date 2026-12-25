# CPU 第七轮 · 主动输出、力速、力臂与关节矩

[进度](../PROGRESS.md) · [第六轮](cpu-v6.md) · [416 路清单](cpu-v7/channels.csv) · [统计](cpu-v7/stats.json)

## 证据边界

结论是多种差异叠加，不能归结为同一转换错误。对照起点为本项目独立 T12–L1、既有 LAT1 迁移、原肩带节律的 416 路人体。几何与单束主动输出审计不启用第五、六轮被动回调。站立另行开启腹壁和下肢被动候选。

|区域|宿主|有来源候选|未配对|
|---|---:|---:|---:|
|躯干|210|164|46|
|上肢|126|100|26|
|腿|80|80|0|

- 躯干按 [BackModel](cpu-v5.md) 同名及标点别名一对一匹配。较第六轮多 58 路。来源为不同个体和分束，未获得 [MyoTorso 原始 210 路](https://myosuite.readthedocs.io/en/stable/suite.html) 完整转换快照。关节按宿主腰椎各段实际角度及 Abs_r3 传给来源，T12_L1 对应 L1_T12。躯干结果只用于发现可疑项。
- 上肢使用 [MoBL Millard 归档](https://github.com/BruceGoodGuy/anatomy_studio/blob/41febf03bb39cf3986609cdffd4be93a5f71e6f1/assets/model/MoBL_ARMS_millard.osim)。50 条右臂参照复用于双侧，左侧标为 mirror。FDP、FDS、EDC 的 2–5 指映射到 I/M/R/L。含手外肌的 36 路标为 rigidHand，来源没有可独立屈伸的手指，不能验证手指关节力矩。[MyoHand 上游](https://github.com/MyoHub/myo_sim/blob/main/myo_sim/models/arm/README_hand.md)还依赖另一个手部来源。OP 和 4 指各三束手内肌共 13 路每侧待补。
- 下肢按 [Rajagopal2016](cpu-v6.md) 双侧精确同名匹配。来源锁定的距下及跖趾轴只在宿主内检。对照不是人体实测、伤害阈值或力量上限。所有新候选限 CPU 台架，未改安装包、预训练权重或默认人体。

## P0 · 四类测试怎样互相校验

1. [宿主内检](../scripts/mechanics.py)使用 5 个预设姿势，共 2,080 个肌束姿势样本。沿全部独立轴用 ±1e−4 与 ±1e−5 rad 差分，每次重新投影从属轴。拉力为正，R=−∂L/∂q，力矩 R×F。稀疏传动雅可比乘约束投影后与差分最大差 2.90e−9 m/rad 以内。再以混合轴速度复核功率符号、主动增量与总广义力矩，投影总矩残差低于 2e−13 N·m。内部一致不能验证解剖正确性。
2. [跨模型](../scripts/paired_mechanics.py)按同一组关节姿势，来源重新 assemble 并核对角度，按路径长度做双步长差分。比较躯干 6 轴、单臂 7 轴、双腿合计 10 轴。主动肌力按满激活、零路径速度计算，去除被动项。归一化比较各自 Fmax。单束关节力矩为单束主动拉力对某轴的贡献，不能把各束同时最大激活解释为某动作真实净关节矩。
3. 同一姿势取路径缩短、静止、拉长 −0.1/0/+0.1 m/s。来源坐标切向量由数值差分得到，先核验路径速度与导数，偏差大于等于 1e−5 或速度过小时放弃直接速度注入。缩短、拉长在可用时分别除以静止值，取两端最大比值差。速度探针不代表可自然达到的整身联合运动。
4. Millard 采用 OpenSim 4.6 刚性肌腱状态直接读沿肌腱主动分量。Thelen 不支持同一开关，使用其不可伸长肌腱接口。上游 [#4390](https://github.com/opensim-org/opensim-core/issues/4390) 提醒两个接口的羽状角处理可能不同，未把两个输出混用。用 [OpenSim 原生羽状角、力长、力速函数](../scripts/active_transfer.py)独立分解 Millard，按实际路径长、松弛长、定纤维高度、速度投影及羽状角余弦计算。在来源长度处与直接读取交叉核验，已配对直接点最大差 < 1e−8 N。1,720 个姿势配对中 1,472 个有直接双向速度探针，其余 248 个用分解法在来源长度处评估。18 个姿势至少一边零主动力，力速比留空，不以零代填。
5. 对全部 416 路另做通用 Millard 曲线形状对照，归一化长度 0.75/1/1.25，速度 −0.25/0/+0.25 倍各自最大缩短速度。3,744 个组合中 72 个反算路径非正，不纳入汇总。最优长度、缩短速度 0.25 时宿主倍率 0.5625，通用参照 0.3873。该对照只说明两条曲线形状不同，不能补齐缺失的解剖参照。

### 五姿势差异的第 90 百分位

|范围|主动等长力比差|力速倍率差|最大轴力臂差 mm|最大轴主动矩差 N·m|
|---|---:|---:|---:|---:|
|躯干|0.361|0.525|34.94|12.70|
|上肢含刚性手|0.612|0.363|32.81|9.68|
|腿原模型|0.347|0.276|8.50|25.23|
|腿恢复旋转中心|0.354|0.276|1.10|17.86|

stats 各组数组依次为上表四项、绝对力差 N 和路径差 mm，先按每个肌束姿势计算，再跨样本统计。channels.csv 的 mean 列按该肌束五姿势平均，峰值列按最大绝对力矩选姿势并保留符号。direct_speed_n 为直接速度探针姿势数。host-only 的跨模型列留空。generic_peak 为通用曲线最大倍率差。全部差异用于排序，未新增合格阈值。

## 三项根因消融

### 躯干和肩部

[路径记录](cpu-v7/paths.jsonl)每行四项依次为来源、宿主、宿主直线分段、单项替换后的分段。记录 L 为米，R 为米每弧度。[程序](../scripts/path_ablation.py)只做离线几何反事实。

- 右 EO1 在宿主随 lumbar5 下的 Abdomen 运动，来源 Abdomen 连接 sacrum。第一姿势侧屈力臂 −5.78 mm，来源 −102.92 mm。保持中立附着不变，只移除额外的 L5 随动，得到 −61.58 mm。仍有残差。第二至第五姿势的路径长度也有偏差。不能直接搬用该变换，须重建腹部坐标与附着并复核 EO5、Ps_L1_TP 以及节段伸肌。第五轮验证的局部屈伸不能外推到侧屈。
- 右 DELT2 的第二路径点在宿主固定于肱骨，MoBL 在锁骨局部随抬臂移动。第一姿势抬臂力臂原为 −1.19 mm，移除绕点仍为 −1.19 mm。把移动点在宿主锁骨上重放后为 +35.95 mm，与来源一致。五姿势移动点分段与来源力臂差均 < 0.01 mm。动态实现必须包含移动点对角度的导数和功率回传，不能仅按帧改位置。冈上肌仍保留原主动、被动映射差异，需同源验证才替换。

### 膝关节几何

[修复](../scripts/knee_frames.py)读取 walker_knee 双侧胫骨子坐标系的平移 c。宿主已在零角位置减去 c，却把三个旋转轴放在零点。恢复共同局部旋转中心后补回 (I−R)c，保留原滑移、多项式、肌肉、质量及关节自由度。

[双膝扫描](cpu-v7/frames.jsonl)为 0–120° 每 5° 一点，字段数组依次为原版、修复版。50 组胫骨位置最大误差 15.532 → 0.00055 mm 以内。右膝 90° 时 12.75093 → 0.000115 mm。股二头肌长头路径最大误差 11.60 → 0.00058 mm 以内。股直肌仍有 0.285 mm 左右的差异，臀大肌第 1 束在髋部仍见约 24 mm 力臂差。沿用第六轮完全相同的[千点留出](cpu-v7/holdout.csv)，被动力归一化 MAE 从 0.01331 降到 0.000632。股二头肌短头单项从 0.00062 升至 0.00298，绕行仍需复核。

### 主动力曲线与仿真

右股内侧肌第一姿势屈膝 5°。宿主路径约 274 mm，低于声明下限 311 mm，落入主动曲线低值区。原模型主动等长力 304 N，单改几何 350 N，保留宿主 Fmax 并使用来源力学 2,011 N，OpenSim 刚性肌腱参照 2,276 N。力臂接近后力矩仍差约 86 N·m，说明只修几何不够。

[下肢候选](../scripts/active_stance.py)只替换 80 路主动增益函数，使用供体最优纤维长、松弛长、羽状角、最大缩短速度和原生曲线。保持宿主 Fmax、激活动力学及第六轮被动项。未搜索站立成绩。stats 的 leg_port 和 arm_port 每个速度下依次为原增益、迁移保留宿主标度、迁移采用供体标度，绝对差统一除以供体 Fmax。最后一种只离线分析。腿在恢复膝几何后静态 MAE 0.12507 → 0.07263，缩短 0.19865 → 0.03819，拉长 0.14570 → 0.09067。每姿势取两模型力臂绝对值较大的主轴，静态主动矩平均绝对差 6.43 → 3.69 N·m。上肢迁移后的静态误差仍达 0.203，未接入动力学。

[站立](cpu-v7/stance.jsonl)保留独立 T12–L1、原肩带节律、相同静态初始化算法和在线肌肉分配。每次 2 秒，双腕等效总负载 0/5/40 kg × 1/2 ms。只修膝为 5/6，40 kg、2 ms 逐步峰速 0.10612 m/s。再加主动曲线为 6/6，同组 0.09044。不是实杆验收。回调为进程级，不支持并发共享或直接导出到 MJX。所有候选需跨步长、跨受试者和扰动验证，检查被动与主动的共同长度定义，再决定是否改训练默认。

## 另外两项台架

- [抓握](cpu-v7/grip.jsonl)沿用规定前臂轨迹和主动腕肌。trace 从左至右为毫秒、杆倾角度、腕相对杆心轴向投影 mm、手与地面对杆的竖直力 N、绕杆心世界 y 轴的手和地面力矩 N·m、合力矩模。5 kg 末段双片离地。10 kg 腕相对杆心投影约 107–109 mm，杆倾约 46–48°，地面分担 65–72 N 并平衡约 0.86–1.08 N·m 的手部力矩。投影包含腕转动，不能直接当成皮肤滑移。下一步记录逐指切向速度与摩擦锥余量。
- [共同站姿](cpu-v7/reach.jsonl)从地面解固定半站宽、足向及杆的水平位置。修复前后各 3 个高度均收敛，修复后握点误差 < 0.57 mm。腹部仍贴边且有微小越限和足地重叠。尚未证明连续动态可达，不能作为训练初态。

## 复跑

沿用[第六轮](cpu-v6.md)安装和环境变量。上文 MoBL 文件原样保存为 donors/mob7.osim，程序校验 SHA256。仅引用来源，不再分发其模型。在项目根执行，视频需 EGL、ffmpeg、Pillow 和中文字体。全量回归 41 项通过。

```bash
export MECHANICS_DIR=donors OPENBLAS_NUM_THREADS=1
D=model-training/scripts
export PYTHONPATH="$D"
W=$(mktemp -d)
python "$D/mechanics.py" > "$W/internal7"
for g in arm leg torso; do python "$D/paired_mechanics.py" donors "$g" > "$W/$g.r7"; done
python "$D/knee_frames.py" donors > "$W/knee7"
python "$D/knee_frames.py" donors paired > "$W/fix.r7"
python "$D/active_transfer.py" > "$W/generic7"
python "$D/active_transfer.py" donors/raj.osim "$W/fix.r7" > "$W/leg.port"
python "$D/active_transfer.py" donors/mob7.osim "$W/arm.r7" arm > "$W/arm.port"
python "$D/knee_regression.py" donors > "$W/reg7"
python "$D/active_stance.py" donors > "$W/active7"
python "$D/path_ablation.py" donors > "$W/ab7"
python "$D/common_reach.py" donors > "$W/common7"
for side in l r; do python "$D/grip_wrench.py" "$side" > "$W/$side.w7"; done
python "$D/mechanics_report.py" "$W" "$W/evidence"
python -m unittest discover -s model-training/tests -v
MUJOCO_GL=egl python "$D/render_mechanics.py" donors "$W" "$W/replay.mp4"
```
