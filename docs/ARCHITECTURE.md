# MotionLab 架构与协作指南

[仿真接口与离线肌肉募集求解器](SIMULATION.md) · [独立引擎技术方案](MOTIONLAB-ENGINE.md) · [迁移路线图](ROADMAP.md#motionlab-engine)

新动作作者先看 [屈肘示例](../src/motions/elbow-demo/index.js)，负责人体外观的同学先看 [人体渲染入口](../src/render/avatar.js)。两边通过同一份 [姿态帧](../src/core/frame.js) 交接。协作分支使用 Node.js 24，在项目根目录执行以下命令。

```sh
npm ci
npm run build
npm test
```

打开 `dist/index.html`。本地双击即可运行。前端源码、动作定义及模型资源统一构建进一个入口。每个非默认动作另外生成一个兼容旧路径的跳转文件，分发这些小文件时应同时分发同目录下的 `index.html`。

## 分工和依赖方向

| 负责方向 | 主目录 | 对外提供 | 建议先跑的测试 |
| --- | --- | --- | --- |
| 运动学约束 | [kinematics](../src/kinematics) | 固定长度、方向偏好与可达性检查，不读取动作名或骨骼名 | shoulder、architecture |
| 人体模型 | [human](../src/human) 和 [assets](../assets) | 骨骼层级、关节轴、骨长和人体尺寸。模型尺寸以米计 | frames、scale |
| 生物力学 | [biomechanics](../src/biomechanics) | 外力矩、双侧峰值采样和通用参数搜索。动作特有的约束、采样数据保留在包内 | moments、search、strength |
| 动作开发 | [motions](../src/motions) 下自己的目录 | 可调字段、预设、运动学与指标计算、展示配置、器械适配 | packages、architecture 和该动作的数值测试 |
| 页面交互 | [presentation](../src/presentation)、[main.js](../src/main.js)、页面模板及基础样式 | 注册与切换、时间轴、参数控件、模型拖动、曲线和方案读写 | architecture、direct、comparison |
| 三维渲染 | [render](../src/render) | 显示骨架、蒙皮、肌纤维、透明度、着色、相机交互和资源释放 | fibers、surface、frames |

[core](../src/core) 存放各层共用的协议和校验。通用目录不导入具体动作。动作定义可依赖人体、力学和协议，不能要求 DOM、场景或 GLB 才能导入。包里的可选视图适配器可以使用展示和渲染模块。求解骨架和显示骨架各持有自己的可变状态。当前求解器仍使用 Three.js 的向量、四元数和骨骼树，替换显示引擎时可保留这些计算。

## 一次调节如何传递

1. [构建入口](../build.mjs) 扫描 `src/motions/<id>/index.js`，校验预设、字段、分组和展示配置，发现可选的器械与编辑器模块。新包需要重新构建。网页只导入用户方案 JSON，不加载外来脚本。
2. [运行时](../src/presentation/runtime.js) 按地址片段选择已注册的包，例如 `#motion=elbow-demo`。未知 ID 回到默认动作。切换时终止旧监听器、动画和定时器，断开尺寸观察并释放图形资源，替换动作样式与页面内容，再挂载新包。浏览器前进和后退也走这条路径。
3. 控件将修改写入 `parameters`，左右侧分别写入 `l`、`r`。运动学接收参数和归一化进度 `t`，生成独立的 `motionlab.frame/1`。动作包可追加角度、器械变换、外力矩等字段。方案格式与帧协议单独版本化。
4. 展示层用同一帧更新表格和人体。曲线按参数缓存，移动播放指针时只更新读数和光标。缺失值保留断点。卧推额外在视图适配器中查询张力数据，将颜色映射到肌肉。
5. 预设切换只更新当前动作参数。跨动作切换按目标包的默认姿势与时间重新挂载，各动作的自定义参数按动作 ID 隔离。完整方案通过导入、导出保存。

## 任务一　新增动作

```sh
npm run new:motion -- my-curl "我的屈肘动作"
npm run build
node --test tests/packages.test.mjs tests/architecture.test.mjs
```

生成器复制 [最小模板](../templates/motion)。首次练习可将默认角度改为 80°，时长改为 5 秒。切到该动作，2.5 秒时曲线与当前读数都应为 80°。完成后在自己的包内替换运动学、预设、校验与说明。仅改名称仍会执行屈肘逻辑。新增深蹲时，足底接触、髋膝踝联动和负重数据需要独立建模与验证。

| 扩展点 | 写法和边界 |
| --- | --- |
| `fields` | 数值滑杆声明 key、group、scope、min、max、step 和 unit。全局枚举提供 options，每项有 value 和 label。预设及旧档迁移应给新字段合理初值 |
| `display.groups` | 每组声明 id、label 和可选 hint。宿主自动创建分组和左右侧按钮。自定义布局可放置同名的 `<div id="armFields">` 作为插槽 |
| `display.cameras` | 每项提供 id、label、pose。标准视图使用偏航角、俯仰角、纵向可视跨度、中心 Y、中心 Z，角度用度，长度用米。首项为初始视角 |
| `display.muscles` | 每组提供 id、label、meshes、color 和可选 visible。网格名取自动作模型的肌肉分区。静态图层不表示测得的肌肉张力 |
| `display.metrics` | 每项有 id、label 和 read(frame,side)，可选 unit、digits。启用 bilateralMetrics 时读左右两侧。可选 curve(params,t,model) 提供快速纯函数，标准视图自动生成当前与默认两条曲线。多指标可切换，缺失值返回 null |
| `display.objects` | 按 id 生成器械或轨迹开关。可选 equipment.js 导出 createEquipment(scene)，返回 update(equipment,visible,frame) 和可选 dispose()。参数依次为帧中的器械变换、开关表和完整帧 |
| `display.parts` | 控制点分组声明 name 与数值字段 keys，可选 single 和 hidden(vis)。另提供 anchor(frame,part,side,key)，返回世界坐标对象。拖动优先调用 model.geometry，缺省时调用 solve |
| `display.quick` | 卧推的快捷对比区按 key 引用现有字段，可在编辑范围内进一步收窄采样范围。特殊联动可以提供 read、set、kind。示例见 [卧推配置](../src/motions/bench/display.js) |
| `editor.js` | 特殊工作流可以导出 mount(ctx) 替代标准视图。自定义视图负责接入专属界面与计算。返回 render、dispose 等接口，所有全局事件使用 ctx.signal，观察器和外部资源在 dispose 中回收 |

[屈肘](../src/motions/elbow-demo) 仅使用标准视图。它在同一个 angleAt 函数中计算单帧和曲线。下面是其中一项指标配置。

```js
{ id: 'rotation', label: '当前旋转角', unit: '°',
  read: frame => frame.angle, curve: angleAt }
```

[卧推](../src/motions/bench) 使用专属编辑器处理双手共杠、凳下遮挡、肩胛示例和 OpenSim 采样。该包依然复用公共时间轴、参数、控制点、曲线绘制、肌肉材质和资源管理。新包要显示张力，须提供自己可验证的计算或采样数据。标准视图不会把卧推张力套用到其他动作。

## 任务二　优化肌肉纹理和显示

从 [fibers.js](../src/render/fibers.js) 的 fiberUV 和 fiberSurface 入手。前者决定纤维在静止姿态上的走向，后者生成纹理。对应 [anatomy.js](../src/render/anatomy.js) 的 applyFibers 负责材质贴图与凹凸。检查 [canvas.js](../src/render/canvas.js) 的软件渲染路径，保证没有 WebGL 时仍能辨认肌群。[palette.js](../src/render/palette.js) 管理张力色阶。若工作涉及肌腱，先读 [外观计划](ROADMAP.md) 并确认当前网格是否有足够的解剖分区。

```sh
node --test tests/fibers.test.mjs tests/surface.test.mjs tests/frames.test.mjs
```

用同一份导出方案和相同进度比较前后效果。建议保留卧推头侧、凳下、胸小肌半透明视图和屈肘侧面截图。关节位置、张力、外力矩应保持一致。检查缩放时的纹理闪烁，完整与局部视图的遮挡，以及切换后是否残留旧模型。

## 协作和验收

- 从同一个开发基线分别建功能分支。新增动作通常只改自己的包和测试。公共接口变更同时更新协议、模板、示例和兼容测试。不要手改 dist 下的生成内容。
- 只增加本动作专用算法时，保留在包中。跨动作复用前先写出输入、单位、输出、缺失值及误差范围。新增采样数据附上来源、生成脚本和适用条件。
- 合并前运行完整测试与构建。浏览器检查切换动作、切换预设、暂停与拖动、导出再导入、手机窄屏。回到卧推时检查默认 100 kg 和 1×，在肩胛示例查看胸小肌读数及曲线。
- 提交说明写清改了哪些目录、如何复现、检查结果和已知限制。更换第三方模型或素材时保留授权、署名和改动说明。

继续阅读 [接口与姿态帧](../MOTION_PACKAGE.md) 以及 [动作包构建与调优流程](../MotionLab-Build-and-Tuning.md)。

## C7 肩带求解与 C8 扩展

C7 先实现卧推需要的肩带闭合。各层的责任如下。

1. [卧推动作包](../src/motions/bench/solver.js)决定后缩随深度的变化、推起额外上提、杠铃轨迹和握点。每侧先调用肩带的 `target` 得到盂肱关节中心 GH，再按真实握点求肘腕位置。最后把肘点和跟随权重交给 `solve`，求出锁骨和肩胛骨姿态，再设置上臂的世界方向。快路径只需要 GH 和手臂几何。两条路径使用相同的 GH。
2. [人体层](../src/human/shoulder.js)定义胸锁点 SC、肩锁点 AC 和 GH。AC 来自人体绑定姿势的配对标志点。移植骨架时要标定左右 AC、骨轴和坐标变换。肩胛与锁骨共用胸廓父节点。上臂是肩胛的子节点。参考表取自右肩，镜像时分别处理位移和轴向量。基础上提 0°、上回旋 4° 时保留原 GH 路径，其他姿势叠加同一后缩量下 OpenSim 导出的相对位移。
3. [通用约束](../src/kinematics/closure.js)固定两段长度，在以 SC 和 GH 为球心的交圆上选择最接近期望 AC 的点。骨段不可达或分支不明时报告错误。锁骨绕 SC 做最短旋转，肩胛绕 GH 修正朝向并回算原点。上臂方向只影响可行姿态选择，不反向改变 GH 和握点。后缩变化幅度为零时跟随项关闭，单独设置的耸肩仍可生效。
4. [显示层](../src/render/binding.js)读取姿态帧中的局部位移和旋转。完整帧的 `frame.l.girdle` 与 `frame.r.girdle` 提供世界坐标 `ac`（米）、`closureError`（米）、`clavicleElevation`、`clavicleProtraction`（相对绑定姿势的角度差，度）和 `priorAdjustment`（最终肩胛旋转偏离参考的角度，度）。图例显示 AC 相对当前方案起点的直线位移，不累计行程。

**模型边界**　OpenSim 装配时强制匹配后缩，上提和上回旋用作初值。上臂跟随权重上限 0.08 和关节盂参考方向属于工程假设。尚未拟合真人卧推节律、求解锁骨轴向扭转或施加肩胛与胸廓的接触约束。连接误差只衡量模型内的配对点。已有主动张力表未按新姿态重算，超范围继续显示缺失。

**C8 后续**　可将新身体区域的标志点、局部轴和姿态参考放在人体层，动作包只指定任务、接触阶段和偏好。例如深蹲需要脚底支撑和杠位，硬拉还需要离地阶段与双手握杠。共用几何约束和残差检查，多个接触同时耦合时再引入全身求解器。C7 没有实现全身平衡或动力学。

### 复现与回归

日常构建直接打包 `src/human/girdle.json`，无需 Python 服务。重建时使用与 [肩部实验](../experiments/scapula/run.py) 相同的上游目录和 Python 环境。脚本校验模型版本，参考上提偏移为 −5°，按后缩、上提、上回旋依次存储 10 × 8 × 11 个样本。每行前三项为 GH 相对位移（米），后三项为肩胛相对旋转向量（弧度）。

```sh
python experiments/scapula/girdle.py "$UPSTREAM" src/human/girdle.json
python experiments/scapula/girdle.py "$UPSTREAM" --check
node --test tests/shoulder.test.mjs
npm test
npm run build
```

- `--check` 用 20 个网格单元内部的非采样点比较前端采样函数与 OpenSim 直接装配。回归阈值为 0.25 mm 和 0.1°，只检查参考表插值。
- 每个预设抽取 401 帧，在两块骨骼上独立读取 AC，检查左右闭合、骨长、握点、帧间连续性和快路径一致性。另测改变握距和开肘的响应、单侧编辑、随机跳帧和固定方案。

## 动作包如何扩展张力数据

卧推包对外保留 `sample(p, pose, kg, level, shift, strength)` 接口。示例实现见 [tension.js](../src/motions/bench/tension.js)。其它动作可以选择不同的解剖模型、离线网格、实时求解或不提供肌肉估算。不要给公共骨架和渲染层增加握距、后缩角、力量档位或求解器分支。

| 职责 | 所在位置 | 约定 |
| --- | --- | --- |
| 采样定义与求解 | 卧推包的 grid-spec.js、experiments/scapula | 定义网格、单位、姿态映射、物理约束和可行性检查。数据布局改变时升级版本并重新生成。 |
| 数据读取 | 卧推包的 grid-source.js、joint-format.js、joint-atlas.js | 管理加载、分块解析与有限缓存。数据包只承载数值，不存 UI 当前姿态。 |
| 受力分析 | 卧推包的 tension.js、comparison.js | 统一处理可行性、插值与下放映射，供当前帧、基准帧、详情和曲线共同查询。 |
| 页面接入 | 卧推包的 editor.js、compare-chart.js | 异步数据到达后按**此刻**的参数重绘。通过数据版本使曲线缓存失效。动作切换后取消订阅。 |
| 打包 | build.mjs | 默认将资源嵌入 HTML。用 `--hosted` 时，将任意动作包导入的 `*.atlas.json` 转成带内容哈希的文件地址。每个使用该约定的包都需支持数据对象和相对 URL。 |

加载中、加载失败、骨架不可达、力量不足分别传递状态。图层只接收颜色或缺失状态，不查询样本。增加动作时，先决定哪些参数真正在求解方程中独立出现。例如，卧推后缩幅度仅改变每一帧的后缩目标，可沿用同一后缩轴。力量档改变肌肉上限，可复用满足该档上限的解。场景与身体比例变化需另行验证。
