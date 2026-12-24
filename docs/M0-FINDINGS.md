# M0 逐项处置清单

[结论和实验](M0-AUDIT.md) · [实施方案](MOTIONLAB-M1-M8.md) · [逐文件行号索引](../experiments/m0/scope.tsv)

位置按 V68，冒号后的数字是源码行号。H 代表 src/biomechanics/human，S 代表 src/simulation，E 代表 packages/engine，A 代表 src/motions，F 代表 src/families。P0 影响结论或输入可信度，P1 影响泛化与跨路径一致性，P2 为工程治理。保留项标为 K。重构表示保留数学或交互意图，替换表示退出正式物理链，允许留在命名明确的历史实验里。每行末列给出负责阶段及最小验收。实验证据见 [probes](../experiments/m0/probes.jsonl)、[sweep](../experiments/m0/sweep.jsonl) 和 [ablation](../experiments/m0/ablation.jsonl)，其余按源码静态检查，具体数值没有独立来源时一律视为假设。

## 内核、接口和状态

| 编号 | 位置 | 发现与影响 | 裁决与验收 |
| --- | --- | --- | --- |
| K01 | E/index.js、pipeline.js、equilibrium.js | 不可变定义、独立会话、力和力偶换点可单独测试。 | 保留。M1 继续用无 DOM 最小任务验证。 |
| P1-01 | E/index.js:31、S/kernel.js:9 | compile 在旧适配器中只收到 studio-v1 占位人体；快照 identity 未覆盖任务实现与设置。相同 ID 和时长、不同 pose 的会话可互相恢复。 | 重构。M1 用已解析模型与控制策略版本签名，异构快照必须拒绝。 |
| P1-02 | E/pipeline.js:39、S/motor-cycle.js:33、S/timeline.js:5 | 旧轨迹 0.08 s 差分、端点钳位，募集固定 0.04 s 与 101 帧。D2 使用时间戳和单侧端点。差分窗与积分步长可以不同，但应显式。 | 重构。M4 以解析运动验证不等时采样、端点与变速收敛。 |
| K02 | native/inverse/inverse.c:18、E/light/inverse.js、E/paths.js:53 | Newton–Euler WASM、段顺序与维度检查可复用。64 刚体是实现边界。 | 保留。M4 以原生独立刚体算例、单位和旋转协变检查，超限显式拒绝或分批。 |
| K03 | packages/optimizer-clarabel、E/system.js:15、E/motor.js | 稀疏约束、共享路径索引、被动项、力矩台账和真实误差复算已具备。 | 保留。M5 将优化器状态、辅助变量和误差独立传递到 UI。 |
| P1-03 | src/tasks/lifts.js:2、S/trial.js:74、S/response.js:14 | 用 supine、gripLimit、backContact、elbow-demo 选择自由度、接触和控制。换个仰卧任务就可能继承卧推假设。 | 替换。M1/M8 用实体、接触拓扑、允许自由度及目标处理。任务换名测试必须等价。 |
| P1-04 | S/trial-worker.js:6、src/presentation/trial-runner.js:20 | Worker 只有 motionId，主线程可读 motion.task。Worker 输出裁掉接触、握力、闭合及历史等诊断。内置任务相符不保证自定义任务相符。 | 重构。M1/M7 同一可序列化定义和结果模式双跑，缺字段即失败。 |
| P0-01 | S/trial.js:25、A/bench/model.js:53、A/bench/effort.js:26 | 左右分担写成杠铃质心偏移。左右各 50% 时，横向力 0→15、左侧胸肌能力 100→40 的两组导出完全相同。外载偏心与主动施力被混用。 | 重构。M1 区分真实配重、手部观测、主动策略、肌力限制；无法支持的字段必须拒绝或显式列出。 |
| P0-02 | S/trial.js:155、H/report.js、src/presentation/trial-panel.js:108 | 失败帧清空历史，下帧按首次加载处理。UI 有缺口遮罩，但没有历史重启影响区间。路径计数仅检查下肢。 | 重构。M1/M5/M7 传播逐项有效性、状态断点和未解释分量，禁止把缺帧后瞬时恢复当疲劳消失。 |
| P2-01 | S 下的兼容导出、local-reader.js、E/adaptive.js、S/trajectory.py | 转发文件本身不是重复算法。自适应采样、失败点断开和缓存已有价值。 | 保留并收口。M8 清理反向依赖，缓存键加入模型和路径修订号，确保失败点两侧不跨域插值。 |

## 人体、路径与组织

| 编号 | 位置 | 发现与影响 | 裁决与验收 |
| --- | --- | --- | --- |
| K04 | src/human/personal.js、src/kinematics、src/human/shoulder.js | 骨长和身高归一、质量守恒、肩带变换与双连杆 IK 可作参考实现。 | 保留。M1 分离观测、先验与姿势求解，镜像和节长不变量自动检查。 |
| P0-03 | A/squat/model.js:50、F/lower-body/support.js:7、F/deadlift/balance.js:5、H/body.js:8、H/segments.js | 初始轨迹支持模型和 D2 分段质量来自不同来源。实测 97 + 130 kg 输入生成姿势时仍按 75.337 kg 人体，深蹲还使用 100 kg 杠。 | 替换多来源。M1 用一个编译对象，检查各阶段质量、质心、惯量、器械与输出来源一致。 |
| P1-05 | src/human/personal.js:35、H/body-spec.js、H/segments.js:22 | 体段按长度立方和经验体积重分配，惯性半径线性缩放。躯干固定分片、腿质心取 40% 和 45%。肩宽、骨长不能唯一决定这些量。 | 重构为可替换人体先验。M1/M7 保持总质量和正定惯量，报告参数敏感性，超域不冒充个人标定。 |
| P1-06 | H/segments.js:43、src/biomechanics/barbell.js、H/bar-support.js | 杠长、杠片和握环可作为器械定义；动态惯量采用 20 kg 杆、片中心 0.82 m，E2.2 为 12 + 88 kg 独立简化。 | 重构。M1/M4 指定轴、套筒、配片和转动惯量，不同后端对同一器械做摆动和转动对照。 |
| K05 | E/paths.js:5、27、44 | 球面、无限圆柱、虚功求导及一维一致插值可复用。存在歧义时明确失败。 | 保留。M2 增加连续分支、有限长度、经由点和多障碍，不假设已覆盖全身。 |
| P0-04 | H/leg/index.js:91、deep.js:22、scaled.js、H/motor-limbs.js:35 | 静态硬拉先截到 120°，深蹲旧入口使用躯干倾角，D2 用骨盆局部角并扩展到 145°。同姿势可以命中不同几何。 | 替换多口径。M2 单一坐标映射和路径提供者。显式上报标称、实验、绕行分支及越界。 |
| P1-07 | H/leg/index.js、deep.js:24、experiments/d13/hip.py | 肌长与力臂分别插值，110–120° 混合，股直肌末端绕行发生改变时替代邻近样本。混合长度的导数还含混合权重导数。 | 重构。M2 对长度求导或构造一致代理，绕行切换单独标记。复核 M0 的 1,100 个点及高肌力点。 |
| P1-08 | H/leg/scaled.js、fiber.js、src/human/personal.js | 人体缩放用低阶扰动，纤维曲线在归一长 3 截止。仅有体型警告无法判断单条路径误差。 | 重构。M2 存每条路径域和误差，留出组合比例，对失效路径回原生或标未知。 |
| P0-05 | H/body-spec.js:19、H/motor-limbs.js:49–105 | 等效胸肩起点、肩袖 ±22 mm 轴臂、肘 28/47/−21 mm、腕六条固定力臂；肩袖旋转力矩与轴向反力方向没有共同的几何来源。 | 替换正式路径。M2 从附着点生成作用线与力偶。逐轴虚功及肩胛、肱骨、前臂相对旋转测试。 |
| P0-06 | H/motor-limbs.js:108、H/hinge.js:30 | 髋膝踝多条肌力归到同一骨长轴，肘腕也用轴向近似。力臂小于阈值的路径可能仍承受压缩力。 | 替换为分体段肌力方向和绕行反力。M4 分别报告净关节力、约束反力与接触估计。旧值改为轴向代理。 |
| P1-09 | H/leg/fiber.js、E/system.js:6、native/opensim/native.cpp:71 | D2 的长度曲线、常应变增量柔度没有完整纤维速度和肌腱平衡状态。原生静态桥明确关闭肌腱顺应与激活动力学。 | 重构。M3 保留静态极限，新增速度、肌腱储能、缩短与拉长试验。后端必须声明能力。 |
| P1-10 | H/column.js:16、H/section-load.js:50、H/flexion.js:9 | 韧带、筋膜、肌肉、椎间盘使用 24/13/20/8 等系数和固定分配。截面模型用等效材料与几何。 | 保留研究模式，重构材料参数。M3 校核被动力矩曲线、加载卸载、应力积分，未标定只显示代理量。 |
| P0-07 | H/column.js:53、S/trial.js:99、H/motor-column.js:47 | 导入胸屈允许 30°，几何表在 18° 饱和，前 102 个采样量对 18° 和 30° 一致。被动项继续变化，几何与组织可能不同步。 | 重构。M2/M3 以共同有效域求解，18° 以上无有效模型就标出具体受限字段。 |
| P1-11 | H/spine.js:3、H/stack.js:24、H/motor-column.js:51 | 半径 0.1 m 的腹腔、固定顺应性和最大驱动力；6/12 kPa 目标、42.51 mm 力臂和随节段衰减均为假设。显示位移还含指定行程。 | 重构。M3 联立体积、压力和肌肉功，显式区分指定腹压、计算腹压、示意位移。 |
| P0-08 | H/motor-column.js:13–80、H/section-load.js:21 | 粗胸椎截面插值至 17 节段，肩带分布使用指定带宽。非矢状力矩单独记录，不参与每节段的肌肉闭合。 | 重构。M4/M5 给未建模方向单独台账。偏载 39.24 N·m 必须有来源和承担者，不能用矢状残差替代。 |
| K06 | H/rib-paths.js、experiments/d13/thorax.py | 正负束拆分保留同激活下的合力和合矩。适合继续作为降阶对照。 | 保留。M2/M5 复核不同姿势、呼吸和共收缩，不能由可解推出独立神经支配。 |

## 接触、募集、控制

| 编号 | 位置 | 发现与影响 | 裁决与验收 |
| --- | --- | --- | --- |
| P0-09 | S/trial.js:90–126、H/inverse.js:60–110、E/support.js:8 | 在固定地面、凳面和杠心直接放置支撑点，没有逐点间隙、速度与允许状态。测量支撑也可能与几何冲突。 | 替换接触生成器，保留平衡子问题。M4 通过悬空、分离、再接触及测力冲突测试。 |
| P0-10 | H/inverse.js:18–56、H/paired-contact.js:9、S/motor-cycle.js:49、S/response.js:82 | 握点补偿残余力偶，横向分量有模型限制，但 D2 未统一检查握力上限。130 kg、2× 测试单手 643.15 N 仍可解。旧 E5 另有握力停止条件。 | 重构。M4 分别限制拉力、握持力矩、滑动与脱手。550 N 仅作可配置先验。 |
| P1-12 | E/support.js、H/inverse.js:64、H/balance.js、H/paired-contact.js | 各接触面共用摩擦金字塔 0.5，每条边 5000 N，足跟/前掌 −65/+185 mm，静态反向剪力含 0.85 惩罚，横向手力限制取竖向力的 25%。 | 重构。M4 让接触材料、接触面、容量和目标函数可区分，输出摩擦余量和可行力区间。 |
| P1-13 | H/paired-contact.js:45、H/inverse.js:89 | 先解支撑，再用有限扰动和局部 QP 修正一对共线力、必要时调整落地载荷，最后重切全身。非共线或试探失败可跳过。 | 保留为初值。M4/M5 对未调整、近似、收敛、主动集切换分别记状态。用双测力台及倾斜握杠检查分配。 |
| P0-11 | H/recruitment.js:4、F/lower-body/recruit.js:6、E/static-recruit.js:23、packages/optimizer-clarabel/static.js:32、A/bench/wasm/solver.js:98 | 旧静态允许匹配负荷，下肢可放开上界再归一，卧推在特定无解状态尝试 2/4/8/16 倍。部分旧 UI 有适配提示。 | 替换默认语义。M5 个体模式绝不自动加力。仅能力反求可返回所需倍率，单独记录原始缺口。 |
| P1-14 | H/vertebral.js:9、H/motor-column.js:78、H/motor-limbs.js:45、A/bench/capacity.js | 2.5 工作参考来自模型校准，在上下肢、躯干和卧推不同入口的 F0 基底不同。统一滑块不等于统一生理力量。 | 重构。M1/M5 登记基底、组别、个体倍率和置信区间，留出负重和动作。 |
| P0-12 | S/motor-cycle.js:14、E/system.js:15、H/motor-limbs.js、H/motor-column.js | 共享 QP 已存在，实际七块共享 ID 为空。背阔、肩带与躯干等联系不能依赖优化器自动产生。 | 重构路径拓扑。M2/M5 对每条真实跨块路径验证一个张力状态、双端载荷、能量和无重复计数。 |
| P1-15 | E/motor.js:12–72、H/motor.js、E/system.js:55 | 激活上升/下降有两套时间模型。疲劳使用区域等长先验，休息另有倍率。activation floor 超出可达上界时取较小值。 | 重构。M3/M5 引入唯一时钟和生理状态，诊断不可达下界。不同步长、跨组恢复和暂停后复算。 |
| P1-16 | E/motor.js:43、S/motor-cycle.js:62、F/lower-body/compensation.js、A/bench/compensation.js | 求解代价、肌群峰值和疲劳平方、残差平方、动作变化权重分别定义。分组数和量纲会影响排名。 | 重构。M5/M7 用有量纲的硬约束和无量纲目标分层，比较多准则排序，保留无可靠推荐状态。 |
| P0-13 | S/response.js:14–95、src/tasks/lifts.js:21 | E5 以 2–4 个局部坐标、K/D、0.26–0.56 s 扰动和外加推力推进，肌肉通过历史疲劳及缺口反馈。失败筛查只选部分轴。 | 保留局部实验，替换全身预测实现。M6 驱动器必须是显式肌力或登记的外力，禁止隐性推进功。 |
| K07 | packages/backend-mujoco/index.js、packages/adapter-opensim、native/opensim、scripts/build-static.mjs | 可选运行时、WASM 和离线参考链有测试，能在浏览器内运行。 | 保留。M4/M7 对齐坐标与重力、时间步、接触归属和稳定性；同模型双后端一致仅算数值验证。 |

## 动作包与动作族

| 编号 | 位置 | 发现与影响 | 裁决与验收 |
| --- | --- | --- | --- |
| K08 | src/core/motion.js、A/*/index.js、F/deadlift/package.js | 名称、预设、教程、阶段标签、可调范围、器械和目标有合理的动作特异性。 | 保留。M8 将编辑范围与人体活动度、模型验证范围分开。 |
| P1-17 | A/squat/geometry.js:5–33、A/squat/model.js | 深度和小腿前倾按规定曲线插值，杠位使用固定偏移，按目标杠投影反解躯干。 | 保留为示范和初始猜测。M6 预测时不输入未来躯干、杠心位置。 |
| P1-18 | A/squat/upper.js:13、wasm/prepared.js、wasm/solver.js、wasm/static.js | 横移时静态上身路径受限，部分查表要求 76/82 cm；深蹲直接引用卧推肩部模型 JSON。 | 重构。M2 将肩带模型移入人体层，逐侧计算并标明未覆盖路径。换包或删除卧推 UI 后深蹲仍应可运行。 |
| P1-19 | A/squat/release.js:11、free.js:21、wasm/coupling.js、dynamic-upper.js:16、H/contacts.js | 存在定髋、平面多关节、三自由度扰动和垂直弹簧等多个降阶模型。981 N、弹簧刚度、分担系数及时间窗均与实验有关。 | 保留具名消融实验，退出通用预测。M6 同一扰动比较锁定、局部和全身响应。 |
| P1-20 | A/squat/forward/spec.js:7、forward/run.js、H/stance-scene.js、H/posture-control.js、H/bar-support.js | MuJoCo 底部模型限定对称屈伸、100 kg 和特定握距。刚体索引、控制反馈、双手弹簧、摩擦与滚动阻力是场景先验。 | 保留 E2.2 基准。M4/M6 以实体 ID 替换索引，用真实几何与左右独立控制；检验脱杠、滑移、步长。 |
| P1-21 | A/bench/solver.js:104–130、164–222、wrist.js、support.js | 固定凳面参考、脚腿朝向、触胸高度 0.259 m 和补偿范围；旧平衡诊断没有主动腿驱。 | 重构。M1/M4 凳、胸廓、背部和双脚由表面决定。握距和停顿保留为任务参数。 |
| P1-22 | A/bench/moments.js、effort.js:32、solve-queries.js、wasm/solver.js:85、fallback.js | 旧外力矩只计算杠对手的贡献，原生查询按 100 kg 工作参考，IK 可调整求解点。部分回退按深度镜像，不能表示真实离心差异。 | 分级保留。M2/M7 公布实际输入重量、IK 偏差、肌肉覆盖、缓存来源和方向。不同解不混排。 |
| P1-23 | A/bench/search.js:13、presets.js:50、compensation.js:12 | 前臂偏角 7°、推起前 80%、100 kg、能力 60% 和有限网格定义了具体优化任务。 | 保留为有条件搜索，替换无条件最优结论。M8 搜索目标和范围公开，超出约束无结论。 |
| P0-14 | F/deadlift/model.js:53–69、H/flexion-event.js:7–38 | 弯腰事件中胸屈增加 0.46 × 额外腰屈，按比例髋高最多加 3 cm、kneeStart 最多减 12 mm；屈曲上限、惯量、驱动与阻尼为经验模型。 | 从自主预测移除。M6 只施加腹压或兴奋扰动，单独验证胸、腰、髋和膝的方向及幅度，允许无代偿。 |
| P1-24 | F/deadlift/geometry.js:17–100、balance.js:5、A/deadlift/index.js、A/sumo-deadlift/index.js | 4% 相位完成杠片交接、46% 锁定、杠贴腿间隙、固定系统投影和站距分支共同塑造轨迹。传统与相扑的参数默认值合理，具体髋高缺乏个体最优证据。 | 保留两包目标与起始种子，替换交接、碰撞和预测轨迹。M4/M6 离地由接触决定，检验左右移重与宽站距。 |
| P1-25 | F/deadlift/upper.js:40–101、balance.js:38、H/balance.js | 上身旧路径用固定手臂质量、近似质心和查表；髋轴向及踝侧翻有诊断量，未全部进入 D2 的四轴腿募集。 | 重构。M2/M4 共用同一上下肢路径与三维轴集合。对相扑同时复核额状、水平和矢状分量。 |
| P1-26 | A/elbow-demo/index.js:25–50、H/hinge.js:7、S/trial.js:74 | 预览为腕点外力矩，D2 有前臂和手的自重及惯性，三条采样路径外加两条固定臂。只允许左肘。 | 保留为最小解析算例。M8 用同一任务模式声明单关节子树，支持换侧和偏移负重，无专用 ID 判断。 |
| P2-02 | src/presentation、src/render、A/bench/heat-panel.js、F/lower-body/panel.js | 视角、皮肤变形和热图服务观察，不能充当力学附着点证据。旧静态有来源标识，D2 也有部分告警，语义还未对齐。 | 保留可视化。M7 同帧同解标识贯穿表格、曲线、热图和导出。未知不补零。 |

## 参数治理规则

固定数值分为五类。单位换算、重力环境参数与数值容差允许存在，必须有量纲和收敛测试。器械尺寸和任务限制归设备或任务。解剖和材料参数必须登记来源、适用人群与误差。控制增益和优化权重属于可替换策略。为得到预期方向而写入输出的角度或肌力系数只能进入明确的示范场景。上述处置只规定正式定量链的边界，保留历史实验用于复查。
