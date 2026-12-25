# 人体集成第二轮 · cpu-v2 · 2026-12-25

[首轮](cpu-pilot.md) · [验收](body-acceptance.md) · [进度](../PROGRESS.md) · [背部及肩带](cpu-v2/variant.json) · [膝](cpu-v2/knee.csv) · [抓握](cpu-v2/grip.json)

**未签收。** 本轮用 CPU 分开测力长、拓扑、路径和接触。原始 354/416 路模型与首轮证据保留。实验分支由 [body_variant.py](../scripts/body_variant.py) 在内存生成，不能直接续用原动作策略的观测、约束地址和站立结论。膝与握杆为独立台架，未合入全身动力学。

## 复跑与判读

在仓库根目录用 Python 3.12。按[首次准备](cpu-pilot.md)取固定版 snu-body.xml 与 snu-muscles.xml，放在 donors，脚本会核验哈希。选择不存在的输出目录。

~~~bash
python -m pip install -r model-training/requirements-body.txt
SNU_DIR=donors python -m unittest discover -s model-training/tests -v
OPENBLAS_NUM_THREADS=1 python model-training/scripts/verify_variant.py out-v2 --donor donors
~~~

MuJoCo 3.6.0，18 项回归通过。未设 SNU_DIR 会跳过真实膝路径测试。无 GPU 或训练权重。回归验证数值行为，包含预期失败。生物力学放行仍按原验收协议。回退时直接用 body_cpu.compile_body()，无需恢复资产文件。

## 1　LAT1 两侧无主动增力

[MuscleMimic 模型](https://github.com/amathislab/musclemimic_models/blob/001b723e1be89a055a4cf79d23e2e7aaf968fb40/musclemimic_models/model/arm/assets/myoarm_bimanual_assets.xml)仍带同一配置，[MyoSim](https://github.com/MyoHub/myo_sim/blob/47a8413aa583fa4e2b2555b99acfa0e6d110f4c2/docs/wiki/postures.md)也记录了中立位工作区问题。未查到可直接替换的同版修复。

按 MuJoCo 的两点映射，令 lengthrange 为 a、b，gainprm 前两项为 u、v。有效最优纤维长 F = (b−a)/(v−u)，等效松弛长 T = a−uF。反推 F 为 77.89 mm，T 为 336.57 mm。原网格最大长度仅 335.49 mm，因此 (L−T)/F 最大仍为 −0.01384。即使力臂达 47.28 mm，主动增量也为零。尚无转换日志证明历史上是哪一步写入该映射。

参照 [MoBL NoTremor v1 的 LAT1](https://github.com/mitkof6/OpenSimDatabase/blob/091168791bf007adb792c0c62488b57fff91de1a/upper_limb/complex/MoBL_NoTremor/MoBL_ARMS_Upper_Limb_NoTremor_v1.osim)独立重建。采用固定羽状角 25° 的刚性肌腱近似，T 取 120 mm，F 取 254 mm 乘 cos(25°)，分别从 a、b 解出 u、v，同步主动和被动映射。对照组保持原 335.3 N，供体组使用 290.5 N 乘 cos(25°)。未用姿态极值拟合，未改 lengthrange、路径、激活或求解器。

| 同一肩带约束，左右每侧 | 有主动矩姿态 | 峰值主动增力 |
| --- | --- | --- |
| 原始 | 0/180 | 0 N |
| 只转换长度，原最大力 | 180/180 | 332.56 N |
| 供体长度与力投影 | 180/180 | 261.13 N |

三组路径极值和力臂不变。MoBL 有随抬臂移动的路径点，宿主使用固定点和绕行，供体也并非已证明的原始标定版本。当前只修复工作区。解耦肩带后，同一角度输入对应不同骨姿，峰值力臂达到 120.29 mm，需逐姿态核对绕行切换与等骨姿对照，暂不据此计算训练强度。

## 2　LTpT_T1 有张力却没有力矩

原 P1 在 lumbar1，绕行与 P2 在 torso，两者共享 weld ID。任意共同刚体运动都保持长度。采用 [MS-Human-700 的 T12–L1 三轴拓扑](https://github.com/google-deepmind/mujoco_menagerie/blob/0b8773ab17a2472e819ac366cd9f73d4df352435/ms_human_700/assets/body_primary/Body_Torso_Simple.xml)，以宿主 T12 网格局部原点为关节中心近似，保留原肌束和胸廓质量。屈伸、侧弯、旋转范围沿用供体，仅解开该接口。没有添加维持站姿的虚拟弹簧。

在 −5°、0°、+5° 下，每侧屈伸力臂 35.06、37.32、39.49 mm。满激活相对零激活增量 0.068、0.281、0.372 N·m。解析与中心差分最大差低于 2e−10 m。该实验不验证椎间盘中心、胸椎逐节运动或负重稳定性。节段被动刚度、载荷分配和重新站立仍待测。

## 3　腘肌的两次过零定位

[路径实现](../scripts/knee_paths.py)读取 [InstantMimic 供体](https://github.com/Scripter36/InstantMimic/tree/d53762ce1854dd388a3c33bf18bc6d8bc56bc731/data/snu_humanoid/mjcf/include)。导出的四点各自刚性附着。对照 MASS 的 [端点分支](https://github.com/lsw9021/MASS/blob/e44c2ef184cb55d45afd16b000414c84092ae18e/core/Character.cpp)和[中间点实现](https://github.com/lsw9021/MASS/blob/e44c2ef184cb55d45afd16b000414c84092ae18e/core/Muscle.cpp)，复现膝部局部混合。两中间点离膝小于 8 cm，按到膝和髋距离的负二分之一次幂归一化，分别随胫骨和股骨运动。端点不混合。此处比较两种路径语义，未运行 DART 全身仿真。

双侧各 1–120°，屈膝为正，力臂取 −dL/dq。供体用原铰链，宿主保留胫股多项式耦合。下表为首次过零区间和有符号力臂。

| 骨架与路径 | 过零 | 60° mm | 115° mm |
| --- | --- | --- | --- |
| 供体刚性 | 22–23° | −20.37 | −21.23 |
| 供体混合 | 110–111° | +8.44 | −0.82 |
| 宿主刚性 | 31–32° | −16.66 | −23.61 |
| 宿主混合 | 88–89° | +7.44 | −7.83 |

宿主混合路径按点雅可比及约束链式法则求导，并用 4e−6 和 1e−6 rad 中心差分检查。240 行两种误差均小于 1.2e−10 m。89° 三段贡献依次为 +3.74、+2.18、−6.10 mm。末段延长抵消近端缩短。供体单轴也能反向，不能归咎于宿主插值或数值噪声。宿主和供体之间还同时存在骨段比例与关节运动差异。下一轮分开消融配准、平移和旋转，并对照真实膝后绕行与轴向力矩。没有可靠依据要求全程同号。当前保留零载荷测量，不取绝对值、不裁剪、不接入奖励。

## 4　固定肱骨的独立肩胛

移除双侧 20 条随抬臂联动的等式和 10 个反向抵消关节，保留肩肱内部约束。联合胸腰变体有 116 关节、31 等式、416 驱动。起点为胸锁两轴与肩锁三轴各自范围中点，肩抬高 1 rad。逐轴 +3°，用有界逆运动学保持肱骨朝向，10/10 可解，但肱骨头可移动约 8 mm。再固定肱骨头位置与朝向，肩锁 r2 轴 ±3°，其余七轴补偿，4/4 可解，肩胛实际旋转 2.52–2.54°。两项残差均低于 1e−7（m、rad）。

额外检查单向肌肉出力。起点八轴增量矩阵秩为 8，但令其余七轴增量矩为零，激活限制在 [0,1]，线性规划求得五轴各自正反向可用纯矩均小于 1e−10 N·m。固定肱骨解的割线方向投影有正负余量，允许外部约束反力。它只表示起点沿该方向的潜在做功，未计入重力平衡、被动负荷或胸廓接触。下一步接入肩胛稳定肌并做纯肌肉闭环、压凳和低杠可达性测试。

## 5　负重握持与脱离

[台架](../scripts/grip_jig.py)固定近端，仅保留单手 20 个关节。直径 29 mm、长 180 mm 圆柱有六个自由度，重力沿腕局部 −Y。初始无杆接触，非拇指屈曲 0.6 rad，拇指腕掌屈曲 0.7 rad。使用原手部碰撞几何，仅启用手与杆接触，无焊接、重置、附加支撑或手指间自碰撞。以杆心离初位超过 100 mm 定义脱离。左右手 × 1/2 ms，各条件四次确定性检查。

| 条件 | 观测 |
| --- | --- |
| 1 kg 无主动兴奋 | 4/4 在 254–256 ms 脱离 |
| 1 kg FDP、FDS、FPL、OP 兴奋 0.15 | 4/4 持续 1.5 s。750–1000 ms 平均竖直支撑约 9.81 N，拇指持续接触，杆心偏移约 18 mm |
| 1 s 时改 EDC、EPL 兴奋 0.15 | 0/4 在余下 500 ms 脱离 |
| 1 s 时改 EDC、EPL、EPB、EIP、EDM 满兴奋 | 4/4 在指令后 288–292 ms 脱离。肌群和兴奋量同时变化，不能单独归因 |
| 5 kg 无主动 / 同一握持指令 | 4/4 在 184 ms / 418–424 ms 脱离 |

1 kg 持握峰值穿透约 4 mm，软限位超限约 2.5°，强伸指时分别可达 6.52 mm、6.23°。结果不足以签收。先逐接触排查手指间穿越、重复碰撞体与滚杆，再验证接触收敛、腕矩、自由腕、双手长杆和全身负重。禁止靠加摩擦、硬锁手指或固定杆通过。
