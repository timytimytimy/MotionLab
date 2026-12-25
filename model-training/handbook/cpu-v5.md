# CPU 第五轮 · 独立胸腰、自由腕与地面起拉

[进度](../PROGRESS.md) · [第四轮基线](cpu-v4.md) · [躯干验证顺序](trunk.md)

## 1　为什么没有主动收缩也会被拉倒

固定同一个中立姿势，清空激活，逐束读取长度和被动力，按力臂投影到 T12–L1 屈伸轴。对 0、±1、±5、±9° 的四束肌肉，实际路径与两端直线相差不到 1e-12 m。该局部异常没有绕点跳变证据。

按 [MuJoCo 3.6 肌肉定义](https://mujoco.readthedocs.io/en/3.6.0/modeling.html#muscle-actuators)，用物理长度区间跨度除以归一化区间跨度得到最优纤维长 F，截距 T = 最短路径 − 归一化下限 × F。被动曲线接收 (路径长 − T) / F。T 是等效偏移，不能解释成真人有负长度的肌腱。

|右侧肌束|路径 mm|F mm|T mm|归一化长|原被动力 N|原最大等长力 Fmax N|迁移后被动力 N|
|---|---:|---:|---:|---:|---:|---:|---:|
|腹直肌|382.8|325.6|−69.5|1.389|308.41|296.81|0.30|
|腹外斜肌 EO1|108.7|78.4|−8.3|1.493|123.52|54.70|9.66|

中立位已经处于被动曲线的高张力段，原被动曲线幅值系数又分别为 3.427、4.650。左右四束合并其他肌肉后，净被动矩 −82.16 N·m。重力需求 7.84，伸肌主动上界 57.94，缺口 7.84 + 82.16 − 57.94 ≈ 32.07 N·m（按未舍入值计算）。即便把伸肌全部激活，也无法在这一轴静态平衡。此上界还没扣除其他轴的需求。能定位到当前映射，无法由发布资产反推原作者的拟合历史。

## 2　复用与边界

[MyoTorso](https://github.com/MyoHub/myo_sim/blob/main/myo_sim/models/torso/README.md) 的 [被动动力学问题](https://github.com/MyoHub/myo_sim/issues/51) 和 [肌肉方向问题](https://github.com/MyoHub/myo_sim/issues/52) 提供排查线索，没找到能直接替换这四束的已验证修复。采用 [CEINMS-RT BackModel 的固定版本](https://github.com/CEINMS-RT/BackModel/blob/ca4cbcb9736dbcfc05e9b75ed17a2c3a4c9f0562/OpenSim%20model/lumbarModel_scaled.osim)，只复用 OpenSim 肌肉模型。其[项目说明](https://github.com/CEINMS-RT/BackModel)指出标定任务以外的站立段有力矩低估。来源个体与本人体不同，不能当作实验真值。

1. [迁移程序](../scripts/abdomen.py) 校验原文件 SHA256。用 OpenSim 4.6 扫 L1_T12_Flex_Ext 从 −24 到 +24°，每度求一次平衡。腹直肌为 Thelen2003，EO1 为 Millard2012。请求激活 0 后实际下限为 0.01，仅读被动纤维力。右侧来源中立路径 397.73、109.61 mm，肌腱松弛长 84.45、58.91 mm。
2. 按宿主与来源中立路径比同步缩放最优纤维长及松弛长，反算有效归一化区间。保留宿主路径、物理长度范围和 Fmax。用来源偶数角度的被动力除以来源 Fmax，再乘宿主 Fmax，按路径长度线性插值。没有按站立成绩搜索参数。仅短端已近零时容许向短侧延伸为零，其他越界报错。回调为进程级，在独立进程使用，退出时清除。
3. 留出 ±1、±5、±9° 共 24 个点。按各自 Fmax 归一化的被动力平均绝对差，原版 1.534、仅长度 0.843、含曲线 0.032。这只检查向同一来源迁移的误差。迁移后左右腹直肌 0.30/0.26 N，EO1 9.66/14.20 N，净被动矩 −1.82 N·m。保留左右差异，仍需独立验证肌腱顺应性、羽状角和跨姿势力臂。
4. 416 路中 160 路有负截距，其中 64 路中立位有被动力。修复候选只覆盖四路，其余 156/60 逐束排查，不能仅按截距符号批改。

[路径扫描](cpu-v5/paths.jsonl) · [消融](cpu-v5/ablation.jsonl) · [全量筛查与肩带](cpu-v5/integration.jsonl)

## 3　静力可行后还要主动控制

空载、2 ms 下，沿用旧控制，原版 0.454 s 漂移，单改腹直肌长度 0.882 s，单改 EO1 长度 0.438 s。两者都改长度能空载站满 2 s，但 5–40 kg 两步长全失败。完整曲线在旧控制下 0.698 s 漂移，仅扩展胸腰反馈仍在 1.444 s 失败。不能按站得最久挑被动曲线。

[控制器](../scripts/standing_cpu.py) 将 T12–L1 三轴纳入反馈，每 10 ms 按实时姿态、速度重算力矩映射，用 [Clarabel](../scripts/muscle_qp.py) 求解最小化 ‖Au−b‖² + 0.01‖u−初始激活‖²，0 ≤ u ≤ 1。只下发肌肉兴奋。无新增胸腰联动、关节支撑力矩或额外刚度。保留原人体其他约束及默认肩带节律。

[在线对照](cpu-v5/online.jsonl)中，相同控制器配原肌肉在 1/2 ms 下分别于 1.233/1.242 s 漂移。配完整迁移后，初始静力最大残差 0.00211 N·m，10 组均持续 2 s，根部最大漂移 9.18 mm 以内，按控制周期采样的胸腰屈伸约束矩峰值为零。trace 依次为秒、根部漂移 mm、屈伸角度、约束矩 N·m，归档每 100 ms 一个点。初始静力指标在施加双腕负载前计算。

|双腕合计等效 kg|1 ms 峰速 m/s|2 ms 峰速 m/s|
|---|---:|---:|
|0|0.09064|0.09710|
|5|0.07805|**0.10046，超 0.10**|
|10|0.06854|0.09759|
|20|0.07996|0.09237|
|40|0.08584|0.08925|

原验收 9/10。5 kg 补测 0.5 ms 为 0.06502，不替换失败。下一轮对齐足底接触、峰值时刻与控制周期，复核积分收敛。独立肩带附加试验 0/20 kg 虽站满，初始肩带残差 8.77 N·m 仍阻断签收。双腕各承受一半向下恒力，没有杠的惯量、转动和手指传力。

## 4　短杆与真实起拉的差距

[右手](cpu-v5/right.jsonl) · [左手](cpu-v5/left.jsonl) · [全身几何](cpu-v5/reach.json)

- 左右手各 14 组，前臂规定抬升 10 cm，腕屈伸与偏移可动，尚无专门稳腕策略。自由腕 5 kg 持握 4/4 离地，末段最低净空 50.59–67.59 mm。10 kg 一端着地，固定腕约分担 48 N，自由腕约 17–20 N。20/40 kg 固定腕末段手力归零。不能据此推断人的握力上限。
- 5 kg 在 1.2 s 主动伸指，固定腕末段手力归零，自由腕仍有约 0.86–2.50 N。片落地冲击穿透可达 2.29 mm。继续核验提前承力、滑移、脱离和撞击，分开记录手杆与片地接触。
- [全身 IK](../scripts/pull_reach.py) 为几何筛查。虚拟杆长 2.2 m、直径 29 mm，握距 54 cm，杆心在足中上方 225/275/325 mm。地面高度固定腰姿握点误差 27.23 mm，放开后约 0.097 mm，但小腿重叠 17.36 mm。加防撞残差后重叠约 0.002 mm，三个高度均耗尽 350 次评估，脊柱接近极限且超出局部迁移域。先联合处理站距、膝杆间隙、手腕朝向及节段可行域，收敛且无穿透后再进入双手实杆动力学。

## 复跑

沿用[第四轮](cpu-v4.md)的资产准备，在仓库根执行。上述固定版本原文件存为 donors/lumbar.osim，不改换行。视频需 EGL、Pillow、ffmpeg 和 Noto Sans CJK。

```bash
python -m pip install -r model-training/requirements-abdomen.txt
export OPENBLAS_NUM_THREADS=1 SNU_DIR=donors TSM_DIR=donors LUMBAR_OSIM=donors/lumbar.osim
D=model-training/scripts
export PYTHONPATH="$D"
for mode in stock rect eo length curve; do python "$D/abdomen.py" "$LUMBAR_OSIM" "$mode"; done
for ms in 1 2; do python "$D/stance_online.py" "$LUMBAR_OSIM" "$ms"; done
python -c 'from stance_online import suite,Path; print(next(r for r in suite(Path("donors/lumbar.osim"),0.5) if r["kg"]==5))'
python "$D/integration_checks.py" "$LUMBAR_OSIM"
for side in r l; do python "$D/grip_load.py" "$side"; done
python "$D/pull_reach.py"
python -m unittest discover -s model-training/tests -v
MUJOCO_GL=egl python "$D/render_abdomen.py" "$LUMBAR_OSIM" out.mp4
```
