# 通用人体运动仿真内核 v1

> 本页记录 v1 初版。四个动作包的现状、复现实验与迁移顺序见[统一运动模拟层设计](SIMULATION-V2.md)。

本次交付以卧推验证公共接口，同时用屈肘示例检验不同的骨架关节、单手负载和无肌力数据的情形。离线包内双击 `dist/index.html` 进入编辑器，另开 `MotionLab-Validation.html` 查看对照。原线上站点尚未更新。

后续设计见[全身联动与代偿模拟](ROADMAP.md#全身联动与代偿模拟)，目前尚未实现通用双向求解。

## 边界

| 模块 | 输入与输出 |
| --- | --- |
| 人体与运动学 | `src/human` 和 `src/kinematics` 管理骨段、联动和闭链约束。各动作包的 pose 将参数和相位变为带世界坐标的姿态帧。 |
| 运行时 | `src/simulation/kernel.js` 接收 pose、loads、可选的 recruit 以及动作时长。每帧先解姿态，按接触路径求外力矩，再取肌肉募集结果。Node 和浏览器共用，内核不加载 DOM、Three.js、GLB 或动作名。 |
| 连续运动 | `cycle` 生成等时间隔的完整帧，包含两端。`track` 对选定世界坐标点做中心差分，输出位置、速度和加速度。端点导数为空，尖角附近的差分对采样率敏感。 |
| 离线力学 | `src/simulation/recruitment.py` 通过 Clarabel 求解任意大小的线性平衡方程，支持肌肉激活边界、自由控制量、反力方向锥和最小可行能力。只依赖 NumPy、SciPy 和 Clarabel。 |
| 卧推适配 | `src/motions/bench/model.js` 提供握杆和肩带运动；`moments.js` 指定每手一半重力及经过的关节；`experiments/scapula/recruitment.py` 负责把 OpenSim/RMR 的坐标、肌束、辅助执行器和盂肱稳定约束转为公共求解输入。网页使用已验证范围内的准静态结果表。 |
| 显示 | 兼容 `motionlab.frame/1`，沿用 `frame.moments` 和现有渲染。肌肉面板直接读取当前帧的 `simulation.recruitment`，不再独立估算一次。预设、存档、相机和对照显示维持原逻辑。 |

## 新动作包怎么接

在包内保留参数、关节目标、运动学、器械和接触条件。新包可以先只接姿态和受力，参考 `src/motions/elbow-demo/index.js`。通过 `createSimulation({duration,pose,loads,recruit})` 创建实例，将返回的 solve 和 cycle 暴露给动作包。pose 应返回本帧独立快照。loads 为每条动力链返回 points 和 contacts。不同链互不影响，共享关节必须放到同一条链中再合并贡献。调用方传入 SI 单位和同一世界坐标系。

```js
import bench from './src/motions/bench/index.js'
import {track,change} from './src/simulation/kernel.js'
const model=bench.createModel()
const params=bench.makePreset('optimal')
const frame=model.solve(params,0.82,{massKg:100})
const state=frame.simulation
console.log(state.seconds, state.chains.r.momentsNm.S)
console.log(state.recruitment.status,state.recruitment.activeN?.['胸小肌'])
const orbit=track(model.cycle(params,{steps:200,muscles:false}),
                  f=>f.simulation.chains.r.points.E)
console.log(orbit[100])
const ref=model.solve(bench.makePreset('neutralScapula'),0.82)
console.log(change(state.recruitment.activeN?.['胸小肌'],
                   ref.simulation.recruitment.activeN?.['胸小肌'],10))
```

- `frame.simulation` 的版本是 `motionlab.simulation/1`，时间为秒。每个接触给出 point、forceN、可选 coupleNm、传力路径 path 和可选来源 source。内核对各关节求带符号的三维向量和 Σ[(作用点 − 关节点) × 外力 + 外加力偶]，最后才求模长。没有载荷的点不会凭空获得力矩。
- `momentsNm` 为各关节的三维外力矩，`magnitudesNm` 为相应模长。当前网页未包含完整的惯性项、全身分段质量、真实支撑反力，也不把力矩当成关节接触压力。运动学差分目前仅供检查。
- `recruitment.status` 区分 ok、pending、unavailable、unsupported 和 skipped。成功时卧推给出 33 束单侧主动力 activeN 和 22 个区域 sums，默认 100 kg 及界面 1×。肌肉名来自该版本的标签。结果适用于双侧对称条件，不能用于估计偏载。伸肘执行器为 N·m，不能当作肱三头肌内外侧头各自的牛顿数。
- `change(current,baseline,band)` 同单位相减。缺值时方向为 null，小变化方向为 0。阈值由评测者传入，不改变现有产品显示。
- 离线 `recruit_moments(arms_m,capacity_n,passive_n,required_nm)` 适用于已知带符号肌肉力臂、沿肌腱的主动上限和被动力、内力矩需求的独立关节轴。多关节肌可出现在多行。更复杂的模型使用 `solve_equilibrium`，由适配层提供有效约束矩阵、反力映射及辅助执行器，再回到原模型复验。模型不可行或数值失败会报错。肌肉募集方式是最小努力假设，不能唯一确定真人的发力意图。

## 实测

2026-12-23，工作副本基线 b6edd83。对 13 个预设各取 101 帧。骨骼、杠铃、左右上肢轨迹和显示高亮的快照逐帧一致。六个外力矩最大绝对差约 4.3×10⁻¹⁴ N·m。867 帧可用的张力与原网页逐束一致，其余 446 帧的缺失或限制原因也一致。这是向后兼容性检查。

独立的离线复核使用 `kernel-cases.json` 中 64 组非网格输入，分别取周期 51%、58%、68%、73%、81%、88%、93%、97%。每个时相分别模拟原动态后缩和固定 0°，保留两套策略实际产生的杆路。动作是整套方案对比，不能把差值解释成孤立肌肉的因果效应。重构前后的 CPU 求解器使用同一批输入，生成的 64 份数据文件逐字节相同。

- 共 1,024 帧，1,022 帧取得直接解，916 帧同时有网页估计，22 区域逐帧平均绝对误差 21.74 N。512 对中有 510 对有完整直接解，其中 442 对还具有完整网页结果。统计仅使用相应可比样本。
- 以 10 N 为示例阈值，直接解中胸小肌变化超过阈值的 285 对，网页 245 对同向且超过阈值、9 对反向且超过阈值、31 对未超过阈值。剩余 157 对中网页有 69 对超过阈值。误报和缺失不能从分母中悄悄消失。相邻帧相关，这些指标不代表对新人体的准确率。
- 当前瓶颈在旧网页张力表插值、肩带映射和可行性边界。无需 GPU 完成内核验证。优先比较边界加密与按需 CPU 直接复算，确认速度和误差后再判断是否训练。复核集与训练集分离，此次 64 组只用作测试。

## 复现

使用 Node 24。Python 环境按 `experiments/scapula/requirements.txt` 安装。要从头做直接求解，还需要另取 [RMR Python](https://github.com/ComputationalBiomechanicsLab/rmr-solver-py) 并核对上游模型许可与版本。脚本会校验上游文件哈希。运行 npm 构建不会要求安装 OpenSim。

```sh
npm ci
npm test
npm run build
python -m unittest discover -s tests -p test_recruitment.py
```

离线压缩包在 `validation/ref` 附了本次直接解。用它重新生成验证页无需重跑 OpenSim。

```sh
node experiments/scapula/kernel_cases.mjs compare validation/ref MotionLab-Validation.html
```

如需在本机重新计算，先设置 RMR_ROOT 指向上游目录，在项目根目录执行以下命令。

```sh
mkdir -p validation/new-ref
node experiments/scapula/kernel_cases.mjs export validation/cases
python experiments/scapula/joint_grid.py "$RMR_ROOT" validation/cases validation/new-ref
node experiments/scapula/kernel_cases.mjs compare validation/new-ref validation/recomputed.html
```

本版本没有新增服务端部署或模型依赖。后续可在后端包装离线求解接口，浏览器传入有版本的姿态、人体参数和接触条件，由服务端返回求解状态、来源与结果，保留本地模式。
