# W1b · 三项人体选型与模块集成

[总路线](../README.md) · [动作与肌群清单](lift-coverage.md) · [台架](03-body.md) · [权重迁移](transfer.md) · [进度](../PROGRESS.md)

[首项验收标准](body-acceptance.md) · [六模块供体核查和台架](body-modules.md) · [站点与骨段清单](donor-paths.csv)。本章负责集成流程，后续实测按首项标准签收。

**工程决定**　W0 固定原 354 路复现。三项人体由同一版 MyoFullBody 完整手模型派生，416 路仅是恢复手指后的中间版本。肩带、躯干和足部修改后重新统计。优先解决决定任务可达性的缺陷，每次只改一个模块。在已核对的项目中，没有一套能同时直接提供主动双手、独立肩胛、可分辨的胸腰运动、高屈膝、负重接触及现成三项策略。

## 为什么不直接换人体

| 候选与证据 | 能直接做什么 | 不能直接解决什么 |
| --- | --- | --- |
| [MuscleMimic v1.0.6](https://github.com/amathislab/musclemimic_models/tree/001b723e1be89a055a4cf79d23e2e7aaf968fb40)、[MyoSuite 同族模型](https://github.com/MyoHub/myo_sim/tree/47a8413aa583fa4e2b2555b99acfa0e6d110f4c2) | 首选从锁定版原 XML 恢复手。MyoSuite 有独立手和全身组装示例 | 同族的 416 路计数不能证明版本相同。现有肩带耦合、刚性胸段和膝范围仍在 |
| [MS-Human-700 全身模型](https://github.com/LNSGroup/MS-Human-700/tree/2d686957aefd5739cf4d2859a6acfd94c8f84400)、[SuperMimic 的适配说明](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/docs/models.md) | 另起环境做躯干、肩带肌路径和训练吞吐对照。普通版 37 个独立内部坐标、700 路，锁腕版 33 个、694 路 | 普通版腕可动，手指无独立关节。详细右手在另一个 Manipulation 文件。上臂模型缺碰撞几何，肩带仍受耦合。锁腕版又少了腕部运动。两个版本均须重做握杠 |
| [RajagopalLaiUhlrich2023](https://github.com/opensim-org/opensim-models/blob/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal/README.txt) | 高屈曲髋膝、被动力与髋外展肌路径的离线对照 | 上肢不提供本项目所需的整套肌肉握杠控制。OpenSim 文件须改建成 MJCF 后才能走现有训练器 |
| [详细腰椎全身搬举研究](https://pubmed.ncbi.nlm.nih.gov/30714401/)及 [Spine Ribcage](https://simtk.org/projects/spine_ribcage) | 搬举验证思路与分节胸腰几何分别作参考 | 未核实具备双手持杠、肩胛主动控制与 Warp 前向训练支持。不能把搬举验证外推到力量举极限负重 |

**核查口径**　查看 XML 时剔除注释。MS-Human-700 的 [Body_Torso_Simple](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Body_Primary/Body_Torso_Simple.xml) 实际启用 L5_S1、T12_L1、T1_head_neck 三组各三轴，不能逐椎控制。右侧 [关节树](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Body_Primary/Body_Arm_r.xml) 到腕手耦合坐标为止。[等式文件](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Equality/Equality_Upperbody.xml) 仍把每肩两条胸锁、三条肩锁运动绑定到 shoulder_elv。独立核查的 MS 版本与训练器子模块需比对 SHA，不能假设相等。

## 接入顺序和每一步的退路

以下为待实现工单。先在 CPU MuJoCo 检查单模块，再跑 Warp 短回放。手、腿、肩的单独台架可并行。所有动作最后都要通过[分项流程](lift-coverage.md)，包括左右侧、失败和主动释放。

### 1　手、腕、前臂和肘

从 [全身模型](https://github.com/amathislab/musclemimic_models/blob/001b723e1be89a055a4cf79d23e2e7aaf968fb40/musclemimic_models/model/body/myofullbody.xml) 原样新增版本，分支绕过 [删指处理](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/assets/robots/myofullbody/myofullbody_cfg.py)，同步保留关节、指肌、肌腱和状态。原手不再叠加第二套 [MyoHand](https://github.com/MyoHub/myo_sim/blob/47a8413aa583fa4e2b2555b99acfa0e6d110f4c2/myo_sim/models/arm/README_hand.md)。共享跨腕屈肌只能算一次。按编译地址检查腕、旋前后、肘角、跨肘长头力臂和被动矩，恢复的指肌也要测跨腕作用。

显式建杆对掌根、拇指、各指节的接触对和碰撞过滤。先固定前臂做抓放，再解腕肘、双臂，最后全身。分离杆对掌的支撑与指间挤压力，不能将净接触力当握力。扫杆径、载荷和摩擦，检查滑脱阈值、主动释放、低摩擦反例和力矩平衡。卧推用腕角 × 掌内杠位台架，硬拉用握法 × 握力上限。拇指夹持、腕局部韧带及掌垫形变没有相应证据时不发布锁握或组织负荷结论。

### 2　深蹲髋膝与相扑外旋

先用同一体段、足底支撑、负重姿态和关节坐标系求逆运动学，区分骨碰撞、限位、力不足和控制失败。若原版能达深且无异常限位反力，保留原腿。若卡在膝屈曲，优先做以下替换。

- 实读 [2023 模型 XML](https://github.com/opensim-org/opensim-models/blob/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal/RajagopalLaiUhlrich2023.osim)，膝上限 2.44346 rad（140°），髋屈曲仍为 120°。该模型改动膝肌路径、11 条肌肉的产力参数和被动力等。按同一骨段标志点对齐角度和正负号，导出胫股次级运动、髌骨轨迹、股四与腘绳肌长度、力臂及被动矩。先复现 0–120° 公共区，再拟合新增区，绝不直接把原等式多项式外推到 140°。髋先到限位时单独处理，不能靠扩大膝范围补救。
- 相扑先做多姿态髋三轴静力可行域。必要时参考 [Gait2392 示例](https://github.com/opensim-org/opensim-core/blob/7e60ab548bd77562a78d1fdac1447a7bec64c17f/Bindings/Java/Matlab/examples/testData/Subject01/subject01_gait2392_scaled.osim) 中 quad_fem 和 gem 的股方肌、孖肌路径。此文件经过个体缩放，仅查路径语义。SNU 已查到闭孔内外肌、耻骨肌及上下孖肌候选，接入时另核几何、许可和力臂，未验证前按缺失处理。重新分配外旋能力，避免额外肌束导致总能力虚增。测宽站位、外旋和屈髋组合下三轴力矩与内收肌各束作用。
- [OpenSim JAM](https://github.com/clnsmith/opensim-jam/tree/fb777056217ec60e8eb2eedc93fefa5a6e4885e0) 支持六自由度、韧带和关节接触。深屈膝与膝侧偏分开解决。先在离线模型用相同运动和外力解次级运动，留出不同载荷验证。需要实时化时把已验证的恢复力及力矩拟合成被动元件，检验刚度、滞回和周期净功。若仍采用按膝角指定的等式，不能报告独立外翻或间室压力。

### 3　肩胛、锁骨、肩袖及背部

运动基准用 [Seth 等肌肉模型](https://simtk.org/projects/thoracoscapular)及[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6856649/)，关节实现直接查 [OpenSim 核心 ScapulothoracicJoint](https://github.com/opensim-org/opensim-core/blob/7e60ab548bd77562a78d1fdac1447a7bec64c17f/OpenSim/Simulation/SimbodyEngine/ScapulothoracicJoint.cpp)。关节类不含肌肉。MS 的 [肌肉](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Muscle/Muscle_Torso.xml) 和 [肌腱](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Tendon/Tendon_Torso.xml) 提供同引擎参考。已追到 SerrAnt1_1_R 从 rib1_R 到 scapula_r、trap_cl 从 clavicle_r 到 head_neck、levator_scap 从 scapula_r 到 head_neck。上中下斜方按实际附着分组。已核实 TSM 示例中菱形肌上下束和胸小肌的父坐标系，大小菱形肌的具体分束仍须核对附着，未查验的路径不得以胸大或背阔代替。

1. 固定胸廓搭单侧台架，保留肱骨相对肩胛的三轴运动，成组移除旧 SC/AC 耦合和反向辅助变换。以胸廓椭球面上的两维位置、面内旋转及翘起为参考，锁骨内端定位，外端与肩峰闭合。优先在 CPU 解闭合与受限范围。训练版先试显式低维关节链拟合该运动，监测锁骨长度、闭合间隙和胸廓穿透。若只能拟合抬臂节律，该版本失败。
2. 从供体中立位经胸骨、锁骨两端、肩峰、肩胛下角和盂中心配准，将路径点转入宿主所属骨的局部系。原前锯肌多点路径需沿新胸廓重建。重测三角肌、肩袖、胸大、背阔、肱二头和三头长头的力臂与静息长度。颈部未解锁时标明固定起点的简化。
3. 同一胸廓和肱骨姿态下分别发力做前伸后缩、上提下压和回旋，检查跨姿态的主动矩、肩肱联动及扰动初始响应，恢复成绩另交 RL。再建可承载的肩背、胸前和凳面接触，比较离凳与压凳，记录凳反力是否错误地直接锁定肩胛。左右侧独立通过再加杆。不能用参考轨迹强行设置肩胛完成此测试。

### 4　胸腰、颈椎与腹压

- 先按 MS 的分组方式做胸廓相对腰段、头颈相对胸廓的独立运动对照。保留宿主腰段者须先移除重复的整体旋转，按片段分摊质量和惯量。复用 MS 的胸锁乳突、斜角、头夹肌等路径作候选，核对所有跨颈、胸、肩胛路径。逐轴施正负力偶。验收卧推相同拱高下胸腰贡献可变、同一躯干姿态下颈位可变，头凳反力与被动稳定性合理。需要节段负荷再用 Spine Ribcage 离线逐节验证。
- [搬举与压力模型](trunk.md)已有辨识方案。尚未核实可直接合入的腹横肌、膈肌、盆底与腹内压联合驱动包。保留原腹肌，先用外测压力比较压力面等效力矩和刚度增量，随后再做呼吸与共同收缩控制。闭合内力与能量账，分开校准被动刚度、肌肉与压力。只有角度数据时仅报告等效刚度，禁止给策略独立、无代价的压力输入。局部组织负荷和单肌激活保持未验证。

### 5　足、踝、足弓及脚趾

优先 [D’Hondt 等四段足代码](https://github.com/Lars-DHondt-KUL/3dpredictsim/tree/e963f4a5e3224e9e176942579629f89e02245422)与[论文](https://doi.org/10.1371/journal.pcbi.1012219)。它包含足底筋膜及足内在肌，原研究验证场景是站立和步行。源脚本用 MATLAB 与 CasADi，在离线端复现力学曲线，训练端自行实现。只需要骨运动时可对照 [Synergy 足模型](https://github.com/modenaxe/Synergy-Based-Foot-Model-OpenSim/tree/0015fc7ba2f08ba56eb2b7259a70a32efede52d4)，其说明仍为投稿版。

先保留踝及距下轴，拆分足弓与前足，重新分配惯量、接触点和足外在肌止点，重建足底筋膜绕趾路径和内在肌。跟、第一和第五跖骨头分区记录压力，不能把现有两个足部传感部位直接解释为三点压力。依次测轴向加压时足弓下降、被动抬趾的筋膜张紧、去掉内在肌作用的对照、宽站侧向摩擦。比较足压中心、足弓高度和地反力。独立大拇趾需要额外分趾关节与标定，四段足验收不能自动放行逐趾受力。

## 从供体到可训练环境

1. **追溯与许可。** 每个包记录来源 URL、commit、实际子模块 SHA、原文件哈希、作者和条款。上述固定版本的 musclemimic_models、myo_sim、MS-Human-700、OpenSim 核心、JAM、MyoConverter 仓库代码许可为 Apache-2.0，四段足仓库为 MIT。来源模型、网格、SimTK 下载、数据与检查点逐件核实授权，尤其[上肢与 KIT 的额外条件](01-reproduce.md)。不确定时只记录候选与核查结果，不提交外部资产。本次未导入模型。
2. **生成而非覆盖原件。** 后续在 model-training 内以版本清单记录基体和按序应用的补丁，生成单一 MJCF 和人体哈希。把每个站点按供体局部→供体世界→配准后宿主世界→宿主骨局部转换，左右分别检查手性。统一 SI、弧度、关节零位与屈伸符号。拆段核对质量、质心、平行轴后的总惯量；换肌束核对长度范围、峰力、被动张力、激活时间常数及同源束总力。改变任一依赖都使旧验收失效。
3. **转换边界。** [MyoConverter](https://github.com/MyoHub/myoconverter/blob/cadf38059367a51239e6dc28c9fbe8b8fbd5149f/docs/source/limitations.rst) 用于受支持局部树的初次转换及长度、力臂、力学曲线拟合。接触对须重建。复杂闭环、移动路径点、多变量耦合、肌腱顺应性逐项核查，不能把插件直接加载到 Warp。导出中立位和留出姿态的长度、负长度导数、固定激活等长矩、被动矩及接触合力。以约束允许方向的中心差分复核，用多档步长排除绕行跳变。跨引擎比较统一到同一虚功坐标。
4. **训练器硬约束。** [ModelInfo](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/src/muscle_supermimic/assets/robots/model_info.py) 假定单自由根、带范围的独立关节、至多一层单输入多项式关节耦合、肌肉动力学和肌腱传动。杠铃自由根放在人体实体之外。多轴闭环、韧带或压力自定义力不能靠 XML 能加载就放行。先在 CPU 解参考，再比较 Warp 与 Torch 正运动学、速度、激活和接触。复杂闭环必须改约束重建与梯度路径，或保留在离线端。无法保证梯度时用真实物理 PPO 做小规模对照。
5. **验收数据与退路。** 每模块输出覆盖表、配准误差与力臂曲线、动力学闭合、最差样本回放和运行成本。建议初筛公共姿态段非近零力臂方向一致、归一化 RMSE ≤5%（按该束参考峰值）、静态净力残差 ≤系统重量 1%、净矩残差 ≤重量×身高的 1%。零附近按绝对误差和过零位置检查，目标肌束改造区按供体或实测曲线评判。这些是拟定工程指标，不代表人体精度。逐档减半步长，检查高载荷穿透和约束残差。记录接触与约束容量溢出、显存和有效步速。异常时先缩环境数，不能删关键接触保吞吐。失败回滚到最近通过的模块组合，缺失能力仍标红。

## 里程碑

| 顺序 | 交付和决策 |
| --- | --- |
| W0 同期 | 编译 354/416，运行[迁移预检](transfer.md)，求高低杠、卧推、传统与相扑关键帧。先确定限位来自髋、膝还是碰撞 |
| W1 单模块 | 并行做握放、肩带与深屈膝台架。肩带和胸廓共用坐标接口，胸廓改动后重跑肩带。躯干、足部按研究问题逐个加入 |
| W1 全身 | 重跑承重平衡、短程传力、撤力可脱离、扰动响应和碰撞预算。比较原始与改造人体。未解决的肌束和局部组织在覆盖表保留缺口 |
| W1c–W3 | 每次改人体重新执行[权重与 WM 迁移对照](transfer.md)。先控制可行性，再收集新接触数据和做去参考训练。正式三项按各变体分别放行 |
