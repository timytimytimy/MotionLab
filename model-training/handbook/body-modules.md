# 人体完整性验收 · 六个模块的实施与复核

[专项范围](specialization.md)　深蹲与卧推从已离架承重开始。低杆腕部负荷、卧推背屈影响必测。深蹲与硬拉可简化握持，完整手适用于逐指研究。

**[CPU 22 DAS3](cpu-v22.md)**　保留 DAS3 的两处柔性接触作为比较路线。不能把投影点当骨标志，不能把弹性接触替换为两个硬等式。先对齐参考系和韧带附着，再复核压凳与低杠。

**[CPU 21 肩带复核](cpu-v21.md)**　肩带候选以起止骨段覆盖每侧 11 路直连肌束，包含肩胛提肌。旧 20 路保留对照。新增两路未进入默认控制头。胸廓到肩胛曲面与肌束绕行体要分开核验。

**[CPU 17 核查](cpu-v17.md)**　从联动模型解除约束时验证锁骨、肩胛、肱骨和手腕的世界位姿。记录肩带局部雅可比最小奇异值，不能只看坐标名和关节维数。

**[CPU 16 回顾](cpu-v16.md)**　当前编译表已有 16 路手部骨间肌参数替换。站姿联合求解剩余误差集中在 28 个手指轴，先核对路径及可用力矩，避免重复补肌。

**[CPU 15 回顾](cpu-v15.md)**　肩带配准要检查两端骨坐标和胸廓绕行。宿主三个肩锁转轴已共点，无需重复添加球铰。仅按一个标志平移会破坏原有中立位平衡。

[首项交付标准](body-acceptance.md) · [全身集成和坐标配准](body-integration.md) · [逐项运动清单](lift-coverage.md) · [路径核查结果](donor-paths.csv)

[CPU 首轮实测与复跑命令](cpu-pilot.md)　原版及完整手已编译，候选髋膝与拇指只接入几何。站立试验尚未覆盖负重和整体验收。

以下来源均为候选。已经检查文件、关节或论文；未在本项目完成移植。下文区分可映射的几何与肌腱路径、可在原引擎重跑的力学参考，以及尚须自行实现和采集数据的机制。源模型能跑步或抬臂，不能直接证明负重下的有效性。

## 供体版本与复查方法

把下表文件按本地名放在仓库外同一目录。先核对固定修订、下载条件及资产条款。原始文件和受限数据不进入项目。

| 模型 | 固定文件 → 本地名 | 复用边界 |
| --- | --- | --- |
| SNU Humanoid | [骨及站点](https://github.com/Scripter36/InstantMimic/blob/d53762ce1854dd388a3c33bf18bc6d8bc56bc731/data/snu_humanoid/mjcf/include/body.xml) → snu-body.xml，[驱动与肌腱](https://github.com/Scripter36/InstantMimic/blob/d53762ce1854dd388a3c33bf18bc6d8bc56bc731/data/snu_humanoid/mjcf/include/muscles.xml) → snu-muscles.xml | [PROVENANCE](https://github.com/Scripter36/InstantMimic/blob/d53762ce1854dd388a3c33bf18bc6d8bc56bc731/data/snu_humanoid/PROVENANCE.md)明确列出这两个文件适用 Apache-2.0。保留许可、归属、适用的 NOTICE 和修改说明。只取经配准的几何候选 |
| MS-Human-700 单手版 | [右手](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Body_Manipulation/Body_Arm_Hand_r.xml) → ms-hand.xml，[肌腱](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Tendon/Tendon_Arm_Hand_r.xml) → ms-tendon.xml，[驱动](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/Muscle/Muscle_Arm_Hand_r.xml) → ms-muscle.xml | [仓库许可](https://github.com/LNSGroup/MS-Human-700/blob/2d686957aefd5739cf4d2859a6acfd94c8f84400/LICENSE)为 Apache-2.0。仅核右手，来源手模型、网格与宿主的许可仍分别核实 |
| Seth 肩带模型的 RMR 示例 | [TSM_subject_CMC_noWeight.osim](https://github.com/ComputationalBiomechanicsLab/rmr-solver/blob/d40ebd8ba658633993e531e408c0d96df30ff367/OpenSim%20Models/for%20CMC/TSM_subject_CMC_noWeight.osim) → shoulder.osim | [求解器说明](https://github.com/ComputationalBiomechanicsLab/rmr-solver/blob/d40ebd8ba658633993e531e408c0d96df30ff367/README.md)指向 [SimTK 原模型](https://simtk.org/projects/thoracoscapular)。求解器代码许可不能代替受试者模型与数据授权，示例仅用来核对路径 |

~~~bash
python model-training/scripts/audit_donors.py "$DONOR_DIR" > /tmp/donor-paths.csv
diff -u model-training/handbook/donor-paths.csv /tmp/donor-paths.csv
~~~

[检查脚本](../scripts/audit_donors.py)对 MJCF 按执行器 → 肌腱 → 站点 → 所属骨逐项解析，对 OpenSim 读取肌肉路径点父坐标系。已复查 20 条 SNU、8 条 MS 右手和 3 条肩带路径。清单按经过顺序保留重复骨段。**31 是抽查路径数，不是净新增肌肉数。** 不证明力臂方向、独立可控性、峰力、绕行连续性或可移植性。许可不清的文件保留为外部参考，另做独立实现。

## 1　肩带与上肢传力

[CPU 14 进度](cpu-v14.md)已将每侧 10 条供体路径接入 Millard 肌肉力学，覆盖斜方肌四束、前锯肌三束、菱形肌两束和胸小肌。肩胛提肌未计入。该候选保留宿主运动链。优先核查关节闭合与姿态可达性，再在同一胸廓和肱骨目标下复测。只在一组姿态提供反向力矩不能签收。

**复用。** 在 TSM 示例中查到 Rhomboideus_S、Rhomboideus_I、PectoralisMinor，三者均由 thorax 到 scapula。上下束需按解剖附着复核，不能仅凭 S/I 后缀映成大小菱形肌。另有前锯三束、斜方肩胛三束及锁骨束、肩胛提肌。用 [Seth 研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC6856649/)及[集成手册](body-integration.md)的肩胛胸廓关节作为运动参考，MS 的多点路径作为第二几何对照。两套同名肌束不得叠加。

**实现。** 单侧先移除随抬臂变化的肩锁、胸锁及辅助补偿，再按胸廓曲面、锁骨长度及肩峰闭合解肩胛位置和转动。分别保留胸廓对肩胛、肩胛对肱骨、胸廓对肱骨变换。重建胸小肌的肋骨至喙突路径、菱形肌至肩胛内侧缘路径，检查跨肩袖、胸大和肱三头长头。补上背与凳、低杠与肩背接触。RMR 可离线比较肩关节稳定约束敏感性，其优化解不能充当真人肌电。

**验收。** 同一胸廓与肱骨目标，分别主动前伸后缩、上提下压、上下回旋及倾斜。再以相同握距及杠位对照自由肩带、压凳和旧耦合模型。记录锁骨闭合误差、肩胛三维角、肩肱力矩、凳反力及左右肌束响应。若固定抬臂角后肩胛无法改变、靠转体或凳面焊接通过，退回关节链。保留低杠后伸外旋和卧推触胸两个最差姿态。

## 2　手指、拇指、腕和前臂

[驱动矩阵](cpu-v14/free.csv)中，拇指与中、环、小指共 32 轴在零募集起点难以单独改变力矩而保持其他轴不变。允许从非零募集双向微调后局部变化可行。下一步用实际预握平衡点计算激活余量与接触负载，不凭纯单轴测试判定缺肌。

**复用。** 恢复宿主双手的 40 个关节与 62 路驱动。MS 单手版另查到 ADPt/ADPo、APB、FPB、OPP、ADM、FDM、ODM。两条拇收路径都由 capitate 到 proximal_thumb，位置不同；ODM 从 hamate 到 fifthmc。先检查宿主第五掌骨能否相对运动。若两点属于同一刚性组合，该肌束没有目标运动的有效力臂。宿主 OP 与候选 OPP 先去重。

**实现。** 建立两侧掌骨、指骨及腕骨映射，右手镜像到左手后复核旋转轴、偏移和力矩符号。对掌、拇收和小指侧包绕分开控制。保留原跨腕肌腱，核对手指动作对腕矩的贡献。增加拇指与食中指、掌根与杆、指腹与杆的接触对，记录单指法向力、切向力和杆相对滚转。握力与支撑合力分开统计。

**验收。** 固定前臂测单指、拇指夹捏和张手，再解除夹具测双手。逐级改变杆径、摩擦、载荷，测短程载荷传递、张手后的物理脱离和滑脱边界。2 秒静持和按令释放移交[策略课程](foundation.md)。停用主动指屈肌检验被动卡杆。卧推做腕角 × 掌内杠位四组并核对腕外矩；硬拉比较双正、正反左右交换和锁握。锁握必须有拇指夹持证据。没有逐指压力记录时不能报告真人逐指贡献。握力与背部联动按[配对实验](lift-coverage.md)验证，禁止在奖励里设定背阔募集方向。

## 3　腹横肌、腹压和分节躯干

**复用。** SNU 每侧 Transversus_Abdominis、2、4 三条路径均跨 Pelvis 与 Torso。这是腹壁几何参考，仅靠这几条拉索不能产生可信腔压。胸腰几何参考 [Spine Ribcage](https://simtk.org/projects/spine_ribcage)，被动刚度用 [BushingForce](https://github.com/opensim-org/opensim-core/blob/7e60ab548bd77562a78d1fdac1447a7bec64c17f/OpenSim/Simulation/Model/BushingForce.cpp)。[压力模型研究](https://pubmed.ncbi.nlm.nih.gov/40238606/)提供面力与弹簧阻尼对照。未核实可直接移植的主动膈肌、盆底、腹壁及节段载荷一体化组件。

**实现。** 先分开骨盆、腰段、胸段及头颈。锁住一段检验其余段的运动，逐一排除旧等式反力、被动元件和肌肉共同收缩的重复贡献。重建腹壁后先用实测压力驱动，逐级比较无压力、压力矩、压力相关刚度、两者耦合。按[躯干手册](trunk.md)分别辨识静态偏置与动态斜率。膈肌与盆底的等效边界必须记作代理；需要单肌结论时再建独立驱动和呼吸状态。

**验收。** 站、半蹲、底部、卧推拱桥和硬拉离地分别施加正负小力偶。固定兴奋和开放反馈分开做，留出第三档幅值、未见姿态及受试者。测胸腰分配、骨盆后倾、衰减、压力时延、压力功和节段反力。若增益来自免费做功或参数不可辨识，关闭压力控制。只有运动学只能验证整体响应；缺少独立节段参考时禁止用腰椎剪切、压缩做训练奖励。

## 4　深层髋旋转肌、耻骨肌和相扑站位

**复用。** SNU 双侧 Pectineus、Obturator_Internus、Obturator_Externus、Superior_Gemellus、Inferior_Gemellus、Quadratus_Femoris 均有骨盆至股骨的活动路径。宿主另有梨状肌和多束大收肌。SNU 中多个不同驱动使用相同的 force 和 lengthrange，不能把默认值当成人体标定。以 Gait2392 的 gem、quad_fem 做几何交叉检查，单一 gem 不能再与上下孖肌叠加。

**实现。** 用髋中心、骨盆标志点、股骨转子和股骨轴配准。保留闭孔内肌转向位置，检查绕行与穿骨。耻骨肌分别测屈伸、内收及轴转力臂，不预设所有姿势都外旋。按同一受试体段与独立测力约束校准最大等长力、松弛长度和被动张力。分别保存原版、仅加几何、重新标定后三组，防止单靠加肌束提高总力量。

**验收。** 在可达范围内取髋屈曲 0°、45°、90°和实际底部，交叉正常及宽站、不同脚尖角和髋外旋。先单束激发，再求受限兴奋下的髋三轴可行力矩。比较普通硬拉、相扑离地、过膝和低杠底部。用未参与拟合的站距检验。留存横向地反力、内收肌与臀肌分担、膝足方向、限位反力。力臂跳变、关节顶限代偿或总力矩异常上升均退回。深层肌无直接观测时只报告模型分配与敏感性。

## 5　腘肌、膝次级运动和侧向稳定

**复用。** SNU 双侧 Popliteus 为股骨两点至胫骨两点。高屈膝轨迹沿用[腿部集成方案](body-integration.md)的 2023 模型。独立侧偏与旋转采用 [OpenSim JAM 韧带](https://github.com/clnsmith/opensim-jam/blob/fb777056217ec60e8eb2eedc93fefa5a6e4885e0/src/Blankevoort1991Ligament.h)和[接触网格](https://github.com/clnsmith/opensim-jam/blob/fb777056217ec60e8eb2eedc93fefa5a6e4885e0/src/Smith2018ContactMesh.h)作离线参考，[框架代码](https://github.com/clnsmith/opensim-jam/blob/fb777056217ec60e8eb2eedc93fefa5a6e4885e0/LICENSE)为 Apache-2.0，个体网格和参数另核。JAM 提供求解组件，腘肌需另接。

**实现。** 在原等式膝和含次级自由度的离线膝上重建同一腘肌，先统一股骨、胫骨局部坐标和髌骨跟踪。六自由度参考中加入韧带、软骨接触、预应变与被动阻尼。先用无主动肌的已知载荷标定稳定性，再加腘肌。训练版若降阶，拟合依赖位姿和速度的恢复矩，保留目标旋转自由度。旧屈膝多项式会锁死独立旋转，不能以增加一条执行器代替改关节。

**验收。** 在伸膝附近、30°、60°、90°和实际底部，分别固定股骨、固定足，做正负轴向力矩、内外翻力矩与前后抽屉载荷。对照有无腘肌、被动结构和旧耦合膝；分别记录胫股相对转角、位移、反力、韧带伸长及能量。深屈膝先检查髌骨与股四力臂，防止跨区外推。只有膝盖轨迹内移，不能认定膝关节外翻或内侧压力变化。未在留出载荷复现参考曲线时仅允许报告投影运动。

## 6　足弓、足内在肌及独立拇趾

[CPU 49](cpu-v49.md)已复用上游四段足路径、韧带与筋膜力学，完成固定后足的一轴加载。该版本的中足和前足焊接，整趾只有一个自由度。未整合到全身。[CPU 50](cpu-v50.md)分离两组外在肌路径，并定位全局编译下限和关节附加惯量。禁止沿用宿主整趾张量做质量拆分。

**复用。** [四段足复现实验入口](https://github.com/Lars-DHondt-KUL/3dpredictsim/blob/e963f4a5e3224e9e176942579629f89e02245422/ReproduceResultsPaper.m)含三段与四段足对照，[仓库许可](https://github.com/Lars-DHondt-KUL/3dpredictsim/blob/e963f4a5e3224e9e176942579629f89e02245422/LICENSE)为 MIT。[论文方法](https://doi.org/10.1371/journal.pcbi.1012219)把趾短屈肌、拇展肌、足底方肌、小趾展肌的参数合成每足一条 Hill 型肌肉。适合足弓整体功能对照。独立拇短屈肌及逐趾驱动仍需重建。SNU 的 Flexor_Hallucis 路径到胫骨，不能据名字当足底内在肌。

**实现。** 先重跑四段足静态加载，迁入跗中关节、前足、跖趾与足底筋膜绕行。拆分跟骨、第一和第五跖骨头碰撞区，核对三点与全足合力矩。第二步独立第一跖趾和拇趾，分离足外在长屈肌与足内在短屈、拇展路径。替换合并驱动时按总能力重标定，禁用旧合并束。没有可靠附着与测力数据前不假设每趾同力。

**验收。** 依次测试全足加载与卸载、固定后足被动抬拇趾、关闭足内在肌、切换跟高、宽站横向加载和单侧失载。记录足弓高度、第一跖趾角、足底筋膜张力、分区法向力、足压中心及滑移。压力鞋垫对齐分区，外加测力台核对总力。用留出的负重深蹲与相扑站位复测。刚性足也可能产生相似总地反力，必须独立比较足弓形变和拇趾运动。只有合并肌时不报告单块肌肉的贡献。
