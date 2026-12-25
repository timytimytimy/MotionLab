# MotionLab 动作包开发指南 · API v1

开发带负荷对比的动作时，按 [共用面板接入说明](docs/C13.md) 声明可调参数与肌群分组。

## 先运行，再扩展

双击 `dist/index.html` 即可离线体验。开发包另外附带屈肘示例，可从顶部菜单切换。动作在构建时自动注册，运行时按地址片段在同一页切换。首次拉取开发分支后请先构建。详见[架构与协作指南](docs/ARCHITECTURE.md)。

开发使用 Node.js 24 和 npm。在项目根目录运行以下命令。第一次安装依赖需要联网。

```sh
npm ci
npm run new:motion -- my-curl "我的屈肘动作"
npm run build
npm test
```

重新打开 `dist/index.html`，从侧边栏选择新动作。窄屏点击左上角当前动作名打开。可选的 navigation.order 控制排序，navigation.icon 缺省时显示通用图标。修改 `src/motions/my-curl/` 后再构建，无须修改公共编辑器或手写注册表。生成器拒绝重名。示例只做单关节屈伸，改名不会改变运动学。要做深蹲，需要为底部深度、足底接触、髋膝踝联动等编写自己的解算逻辑。

## 用最小改动验证

在新包的 `index.js` 把 normal 的 angle 改成 80，duration 改成 5。执行 `npm run build`。进入新动作，把时间轴拖到 2.50 秒，左肘相对初始姿态的旋转角应为 80°。切回卧推，应仍显示 4 秒和杠铃外力矩。删除示例时只需把它的目录移出 `src/motions/` 并重新构建。若要更换首页，修改 `package.json` 里的 defaultMotion。

## 公共边界

- `src/core/motion.js` 定义 API、参数包校验、阶段定位、方案读写和独立存储键。
- `src/main.js` 负责公共播放器、按键、参数表单、预设、对比、重置和 JSON 导入导出。
- `src/human/` 提供人体骨架，`src/biomechanics/` 提供通用力学计算，`src/render/` 管理人体网格、纤维材质、WebGL 和 CPU 渲染，`src/presentation/` 负责交互组件。人体资源由 `assets/` 提供，保留原作者与许可证。
- `src/motions/<id>/` 是一个动作包。每个包提供独立的定义，可复用标准视图或提供专属适配器。构建器扫描直接子目录，跳过点号开头的目录。index.html 包含全部已注册动作，其他 id.html 是便于兼容旧链接的跳转入口。
- 在动作包目录放入可选的 `thumbnail.webp`（建议透明背景，336 × 240）。菜单沿用动作包名称，无截图时回退到图标。在线构建按内容散列分发，离线构建内嵌图片。更新内置动作截图时在 `scripts/render-thumbnails.mjs` 选择机位和动作进度，安装 ImageMagick 后执行 `npm run thumbnails`。
- `templates/motion/` 是生成器模板，导入路径相对于生成后的位置。源码包包含可执行代码，只安装可信来源。网页导入仅接受参数 JSON。

## 动作定义

`index.js` 默认导出 `defineMotion({...})` 的返回值，必须能在 Node 中独立导入，不能在顶层访问 DOM。

| 成员 | 约定 |
| --- | --- |
| apiVersion、id、name、version | 接口版本 1、与目录同名的小写英文 ID、界面名称、动作方案格式版本。ID 以字母开头，可含数字与短横线，最多 48 字符，保留 index |
| duration、start | 单次动作秒数和初始归一化进度 |
| phases | 每项含 name、end、target。end 递增至 1，target 在本阶段内。keyframe 为 true 时加入前后跳转 |
| fields | 每项含 key、group、label、hint、min、max、step、unit、scope。global 写入 p[key]，side 写入 p.l[key] 与 p.r[key]。全局枚举用 options 替代数值范围，分组由 display.groups 自动生成或通过同名 HTML 插槽提供 |
| initial、menu、presets | 默认预设 ID、分组列表和按 ID 索引的名称与提示。菜单组含 ids 和可选 label。保留 custom 用于最近一次编辑 |
| makePreset(key, custom) | 每次返回独立的新参数对象，不能修改预设或传入的 custom |
| validate(data) | 校验完整存档，返回新的参数对象。缺项、单位、范围和旧字段迁移由包负责，失败抛出 Error |
| createModel(body?) | 默认从独立人体配置创建模型。solve(parameters, t) 返回标准姿态帧和动作专有字段 |
| legacy、notice、readExtra | 可选。声明接受的历史版本及存储键、迁移提示和额外数据校验。卧推通过 readExtra 校验 massKg |
| analysis、search | 可选的包专属分析工具和离线结果。卧推的重力力矩模型不能直接当作其他动作的算法 |

## 展示定义

声明 `display.groups`、`display.cameras`、`display.metrics` 等数据即可使用标准展示层。见[字段和可选回调](docs/ARCHITECTURE.md)及[可运行示例](src/motions/elbow-demo/index.js)。基本动作只需一个入口文件，器械可单独提供 `equipment.js`。

## 浏览器接入

可选的 `editor.js` 导出 `mount(ctx)`。切换时宿主触发 `ctx.signal` 的中止事件并调用返回对象的 `dispose()`，替换当前动作的样式和界面。切换同一动作的预设只更新参数，不重置镜头或时间。

- ctx.motion 是动作定义，ctx.base 是默认参数。ctx.$、ctx.all、ctx.active 用于查询 DOM 和维护选中状态。
- ctx.draw() 刷新当前帧。ctx.jump(t) 暂停并定位。自定义控件使用 ctx.edit(p => { ... }) 更新参数，自动记入自定义方案。ctx.toast(text) 显示提示。
- 返回对象实现 render(p,t,side)，返回姿态帧供公共指标表读取。可实现 resize()、sync(p,side)、onSide(side)、focus(key,t)、reset()、extras() 和 restore(extra)。focus 可返回编辑后应定位的进度。extras 导出的字段需与 readExtra 和 restore 成对实现。
- 可选的 stage.html、analysis.html、sidebar.html、dialogs.html、guide.html 和 style.css 分别提供视图覆盖层、分析区、侧栏、弹窗、帮助和动作样式。不要重复使用宿主控件的 ID。双侧字段可在侧栏提供 data-side 为 l、both、r 的按钮。

## 卧推包索引

| 文件 | 职责 |
| --- | --- |
| index.js、display.js、editor.js | 参数结构、展示配置、入口和动作视图 |
| solver.js、wrist.js | 肩胛、肩、肘、腕运动学，双手共杠与落点约束 |
| dimensions.js、equipment.js、scene.js、muscles.js | 尺寸、器械、机位、肌群示意 |
| presets.js、optimize.mjs、optimum.json | 预设、离线搜索入口与发布结果 |
| moments.js、analysis.js | 单侧外力矩、全程采样、曲线与底部对照 |

### 不打开网页，直接算卧推的一帧

在项目根目录以 Node.js ES 模块运行。

```js
import bench from './src/motions/bench/index.js'
const model = bench.createModel()
const params = bench.makePreset(bench.initial)
const pose = model.solve(params, 0.51)
console.log(pose.l.inner, pose.moments.l)
```

默认左肘内角约 63.3°。力矩按肩、肘、腕输出，单位 N·m。数值只描述杠铃重力外力矩，无法用于判断关节内部压力。

## 如何更换人体模型或渲染器

新动作接入前请先读 [公共渲染与图层组件](docs/C12.md)。动作包声明肌群角色、标尺和场景锚点，颜色、材质、相机控制和通用标注由公共层维护。

v1.0 复用 human-muscle-rig 的骨架定义。求解器内部仍用 Three.js 的数学类型和骨骼树，外部调用只需要处理普通数据。模型与场景各自拥有一份骨架。修改显示骨架、机位和材质不会改写求解结果。

### 人体参数与坐标

- `assets/body.json` 保存默认人体的局部偏移、关节轴、握点、手指参考姿态与网格测量值。它来自现有开源模型，保留来源与署名。`npm run body:extract` 会重新提取并覆盖此文件，通常无须执行。
- `src/human/body.js` 从局部偏移推导上臂、前臂、大腿和小腿长度。卧推和屈肘共享 `createModel().dimensions`。肩外宽来自三角肌网格，两肩关节中心距则从当前帧读取。
- `createModel(body)` 可注入兼容的校准数据。这里只支持现有动作所需的骨名、轴和层级。修改显示尺寸不会改变骨长。任意体型编辑、网格变形和不同静止姿态的自动重定向尚未实现。
- 坐标为右手系，长度单位米。+X 指人体左侧，+Y 向上，卧推时 +Z 朝脚。进度 `t` 归一化到 0–1。向其他引擎传输时，由接收端统一转换坐标轴、手性、长度和旋转。

### 姿态帧 motionlab.frame/1

`model.solve(p,t,{massKg:100})` 输出独立快照，可用 JSON 往返。这个接口与保存用户方案的 `motionlab.bench/2` 分开版本管理。旧版调用 `createModel(parseGLB(...))` 仍接受原始模型。若旧脚本依赖 `model.bones`、`model.arms` 或向量的 `.clone()`，需改用下表中的数值字段，或在内部测试中直接使用 `createRig`。

| 字段 | 约定 |
|---|---|
| schema、motionId、bodyId、t | 帧协议、动作、人体配置和当前进度 |
| joints[name] | parent 是父骨名。position 是相对父骨的位置，rotation 是相对父骨的四元数 [x,y,z,w]。两者都是完整局部变换，根骨在世界空间。world 是关节世界坐标 [x,y,z] |
| equipment.bar | 卧推杠铃世界位置、旋转、尺寸、目标底部高度与总质量 |
| l、r | 卧推肩 S、肘 E、腕 W、握点 G、中指掌指关节 M 是世界坐标对象 {x,y,z}。角度单位为度 |
| moments.l、moments.r | 卧推左右侧肩肘腕的重力外力矩，单位 N·m |
| highlights.l、highlights.r | 肌群教学强调系数，按名称查找，未命中用 default。颜色由显示端选择，不代表肌肉受力 |
| angle | 屈肘示例的旋转角，单位为度 |

仅采样关节轨迹时用 `model.geometry(p,t)`。它跳过完整关节帧和着色信息，不可传给渲染器。

### 三种接入方式

1. **只换外观**。给 `start(motion,mount,{avatarFactory})` 传入工厂。工厂接收 Three.js 场景和可选着色规则，返回 `{layers(mode,groups,study),update(frame)}`。参考 `src/render/avatar.js`。同层级、同局部坐标和同绑定姿态的骨架可用 `bindPose(target,{目标骨名:源骨名})`，未列出的骨骼同名匹配。适配其他拓扑、绑定姿态、蒙皮权重和肌肉分区时需要专用映射。新模型的肌腱细节需由模型或材质提供。
2. **换整个网页视图**。给 `start(motion,mount,{createView})` 注入 `createView(canvas,onCamera,avatarFactory)`。卧推视图实现 `update(frame,vis,elbows)`、`layers(mode,groups,study)`、`resize()`、`setView(id)`、`zoom(factor)`。elbows 是可选的 101 个左右肘坐标对。默认编辑器已处理采样和缓存。标准视图还可接收器械适配器。用 dispose 释放资源。
3. **独立应用**。只导入动作包，在 JS 端求解，传输姿态帧给接收端。原生引擎需要数据通道或离线帧文件及接收适配器。当前没有内置 Unity 或 UE5 插件。

下面的例子在项目根目录运行，使用同一帧绘制 SVG 火柴人。SVG 模块不导入 Three.js，不需要浏览器或人体网格。

```sh
node --input-type=module <<'JS'
import { writeFileSync } from 'node:fs'
import bench from './src/motions/bench/index.js'
import { stickFigure } from './examples/stick-figure.js'
const frame = bench.createModel().solve(bench.makePreset('optimal'), 0.51)
const wire = JSON.stringify(frame)
writeFileSync('bench-frame.json', wire)
writeFileSync('bench-frame.svg', stickFigure(JSON.parse(wire)))
JS
```

## 复用搜索器

`src/biomechanics/search.js` 接受整数网格 axes、候选计算 evaluate、目标集 objectives、每个目标的候选中心数 seeds 和细搜轮数 rounds。每个轴提供 min、max、粗步长 step 和细步长 fine（默认 1）。小数先换成整数刻度。evaluate 收到循环复用的参数对象，必须返回独立结果或 null。每个目标返回按字典序最小化的数字数组或 null。没有可行解的目标返回 null。粗筛阶段完全遗漏的区域可能不会进入精搜。

卧推只在 `src/motions/bench/search.js` 定义动作特有的约束、峰值评分和完整骨架复核。新动作可以复用 `search(config,{mode:'fast'})` 与 `search(config,{mode:'full'})`，无需沿用上肢的几何与受力假设。

| 命令 | 用途 | 更新默认值 |
|---|---|---|
| `npm run optimize` | 粗搜和两轮局部精搜，打印候选及结果 | 否 |
| `npm run optimize:full` | 穷举当前整数网格，复核三组方案 | 否 |
| `npm run optimize:publish` | 全量复核后写入本地 optimum.json。随后运行测试和构建，命令本身不部署 | 是 |


## 存档与测试

新方案包含 motionId、version、parameters、time 以及包自定义数据。time 是归一化进度。存储键为 motionlab.custom.动作ID。旧卧推 /1、/2 文件可继续导入。/1 旧手掌倾角迁移为 15° 腕背伸并提示。其他动作的方案会在写入前被拒绝。

运行 `npm test` 可测试约束、旧版存档、不同动作的隔离，以及临时创建与移除动作包。为新动作添加测试时建议检查起始、底部和结束帧，覆盖左右不对称、极限参数、器械接触及导入导出。可从 tests/packages.test.mjs 开始。
