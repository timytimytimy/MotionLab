# MotionLab Engine 技术方案

2026-12-24 · 设计基线 [V61](https://github.com/timytimytimy/MotionLab/tree/b69e60630ed6812b5bd9e5d4ac38a6f2a5ccd476) · [执行路线图](ROADMAP.md#motionlab-engine) · [已运行的后端实验](../experiments/engine-probe/README.md)

**决定把 `src/simulation` 逐步抽成可独立调用的 MotionLab Engine，OpenSim 作为可选依赖。** 用户给定人体、能力、器械、目标和环境，引擎解释指定动作的受力，也能在驱动或接触变化后推演可行策略和失败。浏览器单机运行、旧方案可重放、同一帧可追溯是兼容目标。以下是迁移设计，已完成项仅限标明的基线与实验。

## E3–E5 可选实验路径

[四动作结果、转换失败清单与边界](../experiments/e35/README.md)。人体层提供参考体段、附着点、肌腱及分区方程，动作层只映射局部自由度、设备与任务。引擎的 paths、system 和 response 分别处理几何、共享力变量及局部前向步进。控制器从已承重姿势出发，每步将实际相邻姿态传回逆动力学和募集器。独立的 E2.2 杠背接触实验仍保留。人体参数和接触验收完成前，默认继续用 V64。

## E2.2 杠背接触

[三种站姿的 V63 对照、接触力矩及失稳边界](../experiments/e22/README.md)。人体层定义杠轴、套筒、承托面及握持控制。后端积分器仍只接收模型与任务回调。动作层将接触反力投影到肩臂并将独立杠位交给主模型，页面保留 V63 和轻量模式。

## E2.1 深蹲实验

[正向积分、反馈消融和 V62 逐帧对照](../experiments/e2/README.md)。可选 MuJoCo 后端在浏览器 Worker 内运行，主引擎保持无原生依赖。当前只开放对称深蹲底部小扰动。

## E1 已交付

[独立包与会话接口](../packages/engine/README.md) · [回归结果](../experiments/e1/README.md) · [数据来源](../experiments/e1/resources.json)

- packages/engine 只导入包内模块。负责会话、时序、力矩、三维惯性、接触矩阵、静动态募集与候选比较。优化器由调用方注入。
- src/biomechanics/human 解释人体参数、骨架映射、支撑区域、解剖表和肌群。人体数据不再反向依赖动作族。src/tasks 声明节奏、扰动和候选范围。
- packages/optimizer-clarabel 提供优化器。packages/adapter-opensim 和 vendor/opensim 仅供可选原生路径使用。预计算系数独立于原生加载器。
- src/simulation 的 kernel 与 motor-cycle 负责旧接口装配，其余兼容转发文件只用于保留旧导入路径。新数值算法放进独立包，人体规则放进人体层。渲染与图表只消费结果。
- 使用 npm run build:base 构建基础版，npm run build:full 构建带两个本地 Worker 的完整版。以下各节保留 V61 的分析与后续设计，已实现范围以 E1 接口为准。

## 1. 先确定边界

| 选择 | 结论与原因 |
|---|---|
| 将全项目转成 MJCF | 暂不采用。现有肌肉路径、动态募集、腹压、脊柱和渲染语义不能无损迁移。转换丢失的力臂会直接改变受力解释 |
| 全部自研 | 保留现有 Newton–Euler 和接触分配作为轻量对照。碰撞、约束积分、刚体树和数值求解优先用成熟实现 |
| 独立内核加可选后端 | 采用。任务和状态归内核所有，每次求解为每种物理量明确唯一计算方。MuJoCo 先做并行对照，再按动作和能力独立启用 |

### 独立性分三次验证

1. **应用可分离。** 引擎包在空目录可导入，能在 Node 和 Web Worker 无界面运行。不得依赖动作包、编辑器、Three.js、DOM、项目相对资源路径或隐式全局状态。
2. **运行和构建可分离。** 基础包在没有 OpenSim、MuJoCo、Python、网络和预建动作 Worker 的环境运行。允许读取已授权、带来源的预编译解剖数据。扩展包按能力加载，继续支持已有一体化离线文件。
3. **模型来源可分离。** 用从零定义的刚体和肌腱模型，无需任何 OpenSim 衍生资源即可验证编译、求解与回放。现有人体保留来源记录。只有独立人体包通过同等级验证后，才能称四个动作的解剖数据也已独立。

独立引擎不要求所有后端功能相同。没有可用肌肉路径时可以提供净力矩，必须明确标记肌力不可用。不能用另一套模型悄悄补齐。

## 2. 现有代码怎么迁

| V61 位置 | 实际问题 | 迁移动作 |
|---|---|---|
| [kernel.js](../src/simulation/kernel.js)、[motor-cycle.js](../src/simulation/motor-cycle.js) | 常规 solve 先做旧募集再做可选逆解。动态 sequence 另走一次流程，时钟、动作名与候选姿势写在公共层 | 保留旧接口适配器。将时钟、事件和可调参数移到动作声明，公共层只编排阶段 |
| [motor-limbs.js](../src/biomechanics/human/motor-limbs.js)、[下肢募集](../src/families/lower-body/recruit.js) | 公共层反向导入动作族，混合模型、显示网格、姿势测量和求解 | 将下肢表、插值和束索引移到人体包。动作适配器提供关节坐标，网格与中文名留在显示映射表。拆掉回到 kernel 的依赖环 |
| [segments.js](../src/simulation/segments.js)、[body.js](../src/simulation/body.js)、[balance.js](../src/simulation/balance.js)、[flexion.js](../src/simulation/flexion.js) | 读取渲染骨名或 Three.js 的向量、四元数 | 在资产编译期建立骨骼、物理体、解剖中心和渲染节点映射。运行时只传数值数组，渲染骨不决定质量或力臂 |
| [inverse.js](../src/simulation/inverse.js)、[reactions.js](../src/simulation/reactions.js) | 手力、背部、头垫、杠片的特殊逻辑与平衡混合，轴向手力和头部支撑共用开关。部分支撑先验从旧募集读取 | 将先验、观测、优化变量和接触状态分开。头垫、杠背、左右手各自声明。保留分段切面守恒测试 |
| [motor.js](../src/simulation/motor.js)、[motor-column.js](../src/biomechanics/human/motor-column.js) | 下肢按四个坐标，肩肘腕有等效力臂。脊柱 17 个截面共用 89 组肌束，矢状面求解，躯干肌力按双侧均分 | 保留现有近似及残差说明。引入共享肌束 ID 和跨关节矩阵，分清真实左右解与均分值，按可用轴逐步扩充 |
| [flexion-event.js](../src/simulation/flexion-event.js)、[硬拉模型](../src/families/deadlift/model.js) | 预生成的腹压事件和肌束疲劳有独立历史，姿态可含预设髋膝响应 | 保留历史情景作对照，预测模式只输入驱动下降或扰动，不同时指定腰屈角、髋升和杠轨结果 |
| [构建入口](../scripts/build-static.mjs)、[离线构建](../build.mjs)、[wasm](../src/simulation/wasm) | 站点构建固定生成两个 OpenSim Worker，Clarabel 也放在 vendor/opensim，目录名掩盖真实依赖 | 物理拆分求解库、OpenSim 运行时、模型资产与 Worker 清单。先保留许可证与相同二进制，再改单独加载 |
| [架构测试](../tests/architecture.test.mjs) | 已防止公共层导入 motions，未拦住 families、特定动作名和传递依赖 | 对新包检查实际依赖图和打包清单。用匿名双连杆、新增一个无注册动作和无 DOM 测试验证独立性 |

**最优先修的边界**是动作输入与力学输出。若仍要求先算静态募集才能拿到接触先验，即使替换刚体后端，也会继续出现两套力学状态。

## 3. 开源能力取舍

| 项目与一手资料 | 复用方式 | 暂不承担的职责 |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) · [计算模型](https://mujoco.readthedocs.io/en/stable/computation/index.html) · [官方 WASM](https://github.com/google-deepmind/mujoco/blob/main/wasm/README.md) | 首选可选刚体后端。关节树、质量矩阵、雅可比、前向积分、逆动力学、关节限位、碰撞、接触力和器械自由度。先验证单线程包 | 软接触参数和支撑分配仍需标定。净广义力不能直接当作单肌力或椎间压力 |
| [MuJoCo 肌肉与绕行](https://mujoco.readthedocs.io/en/stable/modeling.html#muscles) · [MyoConverter 限制](https://github.com/MyoHub/myoconverter/blob/main/docs/source/limitations.rst) | 离线转关节、附着点和可表达的绕行体。逐束比较长度、力臂、主动及被动力。简单路径可走原生 tendon | MuJoCo 内置肌肉假设生物肌腱不可伸长。椭球绕行、移动点和切换路径需单独验证。不能用转档成功代替校核 |
| [OpenSim Core](https://github.com/opensim-org/opensim-core) · [MocoInverse](https://opensim-org.github.io/opensim-moco-site/docs/0.2.0/mocoinverse.html) · [MocoTrack](https://opensim-org.github.io/opensim-moco-site/docs/1.2.0/html_user/mocotrack.html) | 可选模型导入、参考路径采样、离线肌肉冗余与轨迹跟踪对照。保留已有浏览器插件支持旧实验 | 不要求每帧装载 .osim。跟踪求解与规定运动学的逆解分开比较，二者都不能取代实测 |
| [Clarabel](https://clarabel.org/stable/) | 首批保留现有 WASM。定姿下解有界 QP，按需用二阶锥表达摩擦和关节稳定约束 | 凸子问题不能独立决定接触切换和整段非线性运动 |
| [Pinocchio](https://github.com/stack-of-tasks/pinocchio/blob/devel/doc/Overview.md) | 可选离线交叉检查 RNEA、质量矩阵和雅可比。需要导数时再做小规模评测 | 暂不向网页引入第二个完整关节树库 |
| [MyoSuite](https://myosuite.readthedocs.io/en/latest/suite.html) · [疲劳模型](https://myosuite.readthedocs.io/en/latest/fatigue_validation.html) | 借用任务、肌肉控制、局部能力下降和疲劳恢复的实验设计。用三舱模型对照当前简化状态 | 已有模型和策略不能直接标定力量举运动员 |
| [MuJoCo MPC](https://github.com/google-deepmind/mujoco_mpc) | 借用滚动时域、采样式规划及 iLQG 的对照思路。先在降阶人体验证可控性 | 不将机器人代价函数直接解释成人的自然代偿 |
| [ezc3d](https://github.com/pyomeca/ezc3d) · [AddBiomechanics](https://addbiomechanics.org/download_data.html) · [GroundLink](https://arxiv.org/abs/2310.03930) | 沿用 C3D、测力台读取与对齐。按试次授权补充验证集，保留原始采样率、同步和标定 | 公开徒手数据不能校准带杠高负荷，更不能单独识别左右手和凳面受力 |
| [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) · [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | 后期离线并行跑个体比例、疲劳、接触参数与策略数据，先查所需特性覆盖 | 不进入单人单帧手机运行链。大量并行环境的吞吐不能用作前端延迟指标 |

版本与授权分别记录。MuJoCo、OpenSim Core、Clarabel、MyoConverter、MyoSuite、MuJoCo MPC 和 MuJoCo Warp 的主项目采用 Apache-2.0，Pinocchio 为 BSD-2-Clause，ezc3d 为 MIT。打包时按锁定版本审查依赖、NOTICE、模型、网格和数据集，保留原始来源与修改记录。代码许可不自动授权模型、派生表和训练数据。现有 [OpenSim 构建说明](../vendor/opensim/NOTICE.txt)还记录了自定义修改及模型来源。

### 本次实测带来的选择

在隔离目录实跑官方 `@mujoco/mujoco@4.2.0` 单线程 WASM。V60 的 808 帧自由体逆解与 Python OpenSim 一致，双连杆解析回代及圆柱绕行测试通过。100 kg 滑块从 5 cm 间隙下落，改变接触时间常数可使峰值从 5.78 kN 变到 20.78 kN，末态均为 981 N。**优先复用关节动力学和简单路径，接触保留独立校准步骤。** [脚本、条件与复现步骤](../experiments/engine-probe/README.md)中列出误差与未覆盖项。其他候选按公开资料评估，未做同等级性能测试。

## 4. 引擎契约

第一阶段留在本仓库，沿用 ESM，先写数据契约和测试。以下为目标包边界，现有目录在迁移期间充当门面。

```mermaid
flowchart TD
  Studio[编辑器和三维渲染] --> API[Engine 公共接口]
  Packs[人体包与动作包] --> Compile[模型与任务编译]
  Compile --> API
  API --> Session[会话和状态历史]
  Session --> Control[目标控制与代偿]
  Control --> Physics[刚体和接触后端]
  Physics --> Bio[肌肉与脊柱求解]
  Bio --> Check[反力和可行性检查]
  Check -->|更新驱动与下一步状态| Session
  Check --> Frame[不可变结果帧]
  Frame --> Studio
```

- `packages/engine` 放无界面会话、单位、状态、诊断与后端接口。公开 compile、createSession、analyze、step、snapshot、restore、dispose。引擎不得解析特定动作名。
- `packages/biomechanics` 放肌肉、肌腱、脊柱、腹压、关节反力与疲劳。由人体包决定哪些结构可解。
- `packages/backend-light` 封装现有逆动力学和接触优化。`backend-mujoco` 封装原生对象和接触积分。`adapter-opensim` 只按需加载。`optimizer-clarabel` 独立提供约束求解。用能力声明区分只支持逆解、支持前向积分、可提取路径或可返回接触力。
- `models` 存物理人体、器械与解剖数据。`src/motions` 输出任务与默认参数。`src/presentation` 和 `src/render` 消费结果帧。旧 `motion.createModel().solve(p,t,o)` 返回兼容的 `motionlab.frame/1`，导出方案附求解配置版本。

| 数据 | 必须包含 | 生命周期 |
|---|---|---|
| BodySpec | 刚体树、质量、质心、惯量张量与参考系、关节轴和正方向、限位、碰撞体、附着点、绕行物、肌束参数、椎间截面、模型来源及有效域 | 按体型编译，共享只读 |
| TaskSpec | 动作阶段与完成条件、器械、允许的接触对、参考姿态、硬约束、软目标、可调坐标、扰动、可观察量 | 同一任务可运行多个后端 |
| TrialInput | 实测或规定的轨迹、时间戳、力台和杠铃数据、坐标变换、测点、误差与缺失掩码 | 原始试次不可变 |
| State | 时间、q、v、激活、肌纤维与肌腱状态、疲劳、腹压边界、接触模式、延迟历史、控制器记忆、随机种子及后端积分状态 | 每个会话独有，候选独立复制 |
| ResultFrame | 时间与姿态、每个刚体的载荷、接触点与力偶、净力矩、肌束张力、组织贡献、关节和椎间反力、未解轴、能力余量、残差、来源与版本 | UI、曲线、主模型标注和导出统一读取 |

SI 制，世界坐标沿用 X 向左、Y 向上、Z 按当前场景定义。人体前向、左右与世界轴的关系随姿势变换。统一对外 xyzw，MuJoCo 适配器显式转换 wxyz。区分位置维数 nq 和切空间维数 nv。每个六维载荷记录受力体、施力体、参考点、坐标系和正方向。关节净力矩约定近端作用于远端，椎间载荷取上方自由体另标局部轴。

### 调用和失败语义

建议公开以下最小接口。签名用于讨论边界，可用 JSDoc 实现，无需先重写语言。

```ts
interface Engine {
  compile(body: BodySpec, task: TaskSpec, config: SolverConfig): Promise<CompiledModel>
  createSession(model: CompiledModel, initial: InitialState): Session
}
interface Session {
  analyze(trial: TrialInput, signal?: AbortSignal): AsyncIterable<ResultFrame>
  track(reference: TrialInput, signal?: AbortSignal): Promise<PlanResult>
  step(input: DriveAndDisturbance, dtSeconds: number): ResultFrame
  snapshot(): Checkpoint
  restore(point: Checkpoint): void
  dispose(): void
}
```

编译时按所需能力检查后端组合。禁止例如同时用内置肌肉和外部张力驱动同一肌束。analyze 与 track 从独立快照计算，不修改实时会话。step 只在本步结果有效时提交状态。取消或异常释放候选内存。restore 校验模型、版本和后端指纹，跨后端重放从公共初始状态开始。

每项输出分别记录来源 measured、prescribed、solved 或 estimated，以及有效性 ok、partial、unsupported、infeasible、nonconverged 或 outOfDomain。另列状态原因、涉及部位、残差单位、阈值与未解坐标。例如股四头肌的力臂已越过表格范围时，足底合力仍可有效，股四张力和受其影响的膝反力须一起标注。只在所有依赖量可比时给出增减百分比。

### 声明式动作

最小任务示例为设计草案，具体解法留给运行配置。深蹲的脚底可以局部卸载，约束不等于焊死双脚。

```json
{
  "schema": "motionlab.task/1",
  "body": "reference-adult/1",
  "equipment": [{"id": "bar", "massKg": 100, "free": true}],
  "phases": ["descend", "reverse", "stand"],
  "goals": [{"phase": "reverse", "quantity": "hipDepthM", "target": 0.55},
            {"phase": "stand", "quantity": "barSpeedMps", "target": 0}],
  "contacts": [["soles", "floor"], ["hands", "bar"], ["upperBack", "bar"]],
  "adjustable": ["ankles", "knees", "hips", "spine", "shoulders"],
  "perturbations": [{"phase": "reverse", "channel": "abdominalDrive", "scale": 0.5, "durationS": 0.15}]
}
```

示例中的深度和驱动是试验输入。正式任务还需由动作包声明起止容差、有效动作范围和失败条件。硬拉增加杠片与地面、可选杠腿接触和锁定目标。卧推增加头、背、臀与凳面、足地和双手握杠。传统与相扑共用同一任务图，站距、足角、握距和人体参数不同。

## 5. 求解器怎样配合

### 三种问题

| 模式 | 硬输入 | 求解结果 | 不能据此宣称 |
|---|---|---|---|
| analyze | 已知全身与杠轨，及可用实测外力 | 逆动力学、未知接触、肌肉募集和反力，或指出轨迹不相容 | 预测了输入轨迹上的粘滞点 |
| track | 动作目标、允许调整的坐标、参考轨迹、接触约束 | 在误差范围内找满足动力学的运动和驱动，保留锁姿对照 | 候选是唯一自然策略 |
| predict | 初始状态、目标、外扰、力量与控制策略 | 闭环计算下一步，加速度、接触、动作成败和时相由状态演化产生 | 仅凭可行性就能预测某个人实际会怎样做 |

### 每项载荷只记一次

对同一系统边界，采用下式作公共平衡检查。

```math
M(q)\dot v+h(q,v)=J_c^T\lambda + \tau_{ext} + R(q)F_{MT} + \tau_{other} + r
```

- 左侧含惯性、速度项和重力。右侧依次为接触、非接触外力、肌腱张力、其余被动组织及腹压、未解释的残差。肌腱张力已含同一肌束的被动力，不再写进其他组织。传动矩阵由长度相对切空间位移的负导数得到。校验虚功与机械功率符号。
- **规定轨迹**时，可先禁用对应的模拟接触和被动项取得未分配需求，再把实测外力与其余未知接触并入一个约束问题。已测载荷标记来源及误差带。缺测为未知量，零载荷为物理观测，分别编码。
- **前向或带接触逆解**时，MuJoCo 已处理的约束力、被动力不能重复扣除。记录 qfrc_constraint、qfrc_passive、qfrc_inverse 与实际施加项的明细。先在最小模型逐项核对，再将接触坐标系的力和力偶变换到统一世界系。平移力矩时加入作用点相对新原点的叉乘项。
- 人体加杠铃是整体时双手和杠背为内力。单独截取人体时只计杠对人的力，单独截取杠铃时反号。每对接触共用 ID。脊柱切面只承接同一份上方载荷。每个肌束只优化一个状态，跨关节和跨截面的贡献按路径投影。
- 若使用 MuJoCo 的拉索几何，先只读取路径和雅可比。外部肌肉模块算出的张力只通过一种途径施加。既不能同时开启内置 muscle 和外部肌力，也不能把同一条路径的力矩与末端力重复施加。仅有广义力时，局部组织反力还需要附着和绕行位置，不能从净力矩唯一恢复。

### 接触、平衡和肌肉的实际顺序

1. 读取身体状态和当前阶段，更新接触候选、局部轴、肌长和速度。体型改变时同步重算质量分布、惯量、附着点、碰撞体、器械可达域与缓存键。
2. 规定轨迹模式用多点非负法向力、摩擦锥、足底压力中心、握力和杠背稳定约束解可行分配。已知轨迹不闭合时返回残差。主动腿驱和双手对握属于可调驱动，整体合力无法单独确定，需实测或报告解的范围。
3. 固定姿势下先做可行性检查，再最小化归一化激活、跨帧变化和观测误差。把现有各区域解作为初值。跨区共享肌束、腹压、肩带支撑和接触变量，迭代到力、力矩和状态变化均收敛。对未收敛、多解、超力、缺少解剖路径分别标记。只在诊断模式引入显示的剩余力矩。
4. 从切面净载荷扣除经过该切面的路径力和已知组织力，得到关节反力。区分膝关节净力、胫股反力、髌股力和接触应力。腰椎同时报告主动、被动、腹压与剩余力矩，用局部轴分解压缩、前后剪切和侧向剪切。缺轴时返回空值。未接入独立组织模型前，盘区应力保留估算标记。
5. 预测模式让控制器在时刻 t 根据可观测状态和延迟历史产生兴奋与腹压驱动，更新激活、肌腱与疲劳，施加肌力，由唯一的前向后端解接触并积分。逆动力学只用于检查或下一时刻的参考，不用未来真实帧。显示帧与物理步长分离，用步长减半和冲量误差选取子步。V60 的对称差分限于离线解释。
6. 代偿先满足目标、安全几何和力学硬约束，再优化归一化努力、轨迹偏离、动作平滑与接触变化。保持任务和能力固定，比较锁姿、允许调姿、无扰动三组。输出多条可行策略及代价，找不到可行解时区分预算耗尽、数值失败和约束冲突。禁止自动提高肌力来消掉失败。

## 6. 技术验证与发布

### 第一批反例

| 情景 | 保留的对照 | 可推翻方案的观察 |
|---|---|---|
| 深蹲底部反弹与失压 | 同深度暂停、同轨迹改节奏、只改腹压、锁髋膝踝与允许调整 | 静止时惯性仍增加，足底未接触却有拉力，锁关节仍在动，或改变鞋底刚度后峰值不受约束 |
| 传统和相扑硬拉 | 杠片部分承重、离地、锁定、相同阶段突然失压。分别固定腰椎角和只改变腹压驱动 | 卸载时地面与手重复承重，锁定力臂缩短后仍有无法解释的超限，剪切变化无法按坐标旋转和肌肉分量追溯 |
| 卧推 | 头背臀凳接触、左右足支撑、蹬腿开关、单侧三头肌受限、同轨迹重放和自由推起 | 凳面支撑被漏算，侧间载荷不随扰动变化，放松杠水平约束仍不能倾斜，移除时钟扰动后仍靠脚本生成粘滞点 |

### 验证层级

- **工程回归。** 记录 V61 基线与已知失败，锁定模型版本、参数、接触策略和激活初值。先双跑旧新路径，迁移本身不得静默改变符号、缺失状态或可行帧。模型升级允许改变数值，需有对照与原因。加入镜像、左右不对称、零重力、静止、无接触、单脚离地、不可达、接触切换、重复拖动、候选顺序独立测试。
- **物理核对。** 解析例、OpenSim、MuJoCo 分别检查坐标、单位、力臂、虚功、碰撞冲量和功率。参考一致只验证指定假设下的实现。模型转换按姿态留出，逐束看力臂绝对误差、过零点、路径跳变和主动被动分量，禁止仅看平均相关性。
- **独立实测。** 用 ezc3d 读同步动作捕捉和测力台，记录零点、采样时钟、滤波和力台到世界系变换。优先采集杠铃六自由度、双脚独立力台、凳面和杠片接触、双手三向力。肌电只校对激活时序与相对变化。以受试者划分标定与留出，报告样本量、偏差、RMSE、峰值、时相及不确定性。缺少传感器时只验可识别量。V60 的徒手深蹲结果不能外推到负重三项。
- **敏感性。** 对肌力标定、力臂、接触柔顺性、时间滤波、募集目标、被动组织和腹压各做独立扰动。若剪切或募集趋势翻转，显示条件和区间。单条曲线不足以给出确定的技术建议。
- **发布。** 按动作、能力和设备启用。保留上一版配置与结果契约。新后端不能收敛时保留失败原因，用户可以选择重新运行旧模型，不能把两次求解的数据拼成一帧。

### 初始验收指标

下列数字作为首轮工程目标，待试验后调整并记录理由。它们不代表组织受力的实测精度。

| 对象 | 首次判据 | 失败后的处理 |
|---|---|---|
| 纯重构 | 同输入、同后端下保留全部状态和缺失值，有限值按绝对误差 1e-6 加相对误差 1e-6 核查 | 定位首个分歧帧及物理量，暂停切换 |
| 解析刚体与接触 | 无接触算例力与力矩各小于 1e-6 N 和 1e-6 N·m，滑块净冲量误差小于 1e-5 N·s | 先查参考系、单位、接触重复记账与时间对齐 |
| 转换的肌肉路径 | 按肌束报告留出姿态力臂偏差，初筛 p95 不超过 2 mm。对过零和分支另查符号与连续性，报告由此产生的力矩差 | 保留原采样或原求解器，禁止静默外推 |
| 自主控制 | 同一初始状态做无扰动、受限、恢复和锁姿对照。步长减半后必须复查成败、事件顺序与峰值变化 | 结果不稳定时报告敏感性，不给出确定动作建议 |

负重深蹲、卧推与硬拉的实测容差要按测量重复性、传感器误差和用途预先设定，在查看留出组结果前冻结。数据不足时维持实验状态。

### 客户端与版本

浏览器先采用单线程 WASM 放在专用 Worker。模型编译一次，每个会话独立持有状态、缓冲区和断点，销毁时释放原生对象。主线程只接收不可变帧或可转移数组，按任务版本丢弃过期输出。不要跨内存增长保留底层视图。多线程只在跨源隔离及设备实测通过时开启。离线 HTML 走内嵌资源或预载字节，托管版按需加载。没有服务端运行要求。

缓存键至少包括人体与任务哈希、体型、后端版本、时间步、求解参数、初始疲劳及扰动历史。拖动到中途应从同一会话检查点复算，禁用将未来帧写回过去的优化。导出记录路径来源、坐标约定、软件和资产版本，支持离线复现。

建议首轮性能目标为已缓存回放至少 30 fps，交互中主线程单个计算任务低于 50 ms，默认单次 101 帧求解在目标手机预热后 p95 小于 3 s。先在 iPhone Safari、Android Chrome 和桌面浏览器测冷启动、内存峰值、解算时间、取消延迟和持续播放温升。以上为待验证目标。达不到时先降低候选数量、分批或预计算，保留物理精度和失败状态。

## 7. 首个可交付版本

先交付一个能在 Node、Worker 单独运行的引擎包、一个无 OpenSim 的双连杆样例、四个旧动作适配器和逐帧差异报告。新后端在对照模式中运行，用户仍可选择原结果。随后先在深蹲验证接触与核心失压闭环，再扩展到杠片离地和凳面多接触。更换解剖模型、引入学习控制或面向外部发布 SDK 均在独立里程碑评审。见[路线图与验收条件](ROADMAP.md#motionlab-engine)。
