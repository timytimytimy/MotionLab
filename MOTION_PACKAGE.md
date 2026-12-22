# MotionLab 动作包开发指南 · API v1

## 先运行，再扩展

双击 `dist/index.html` 即可离线体验。开发包另外附带屈肘示例，可从顶部菜单切换。各动作页面包含自己需要的模型与脚本，切换时整页载入。公开版默认仅含杠铃卧推。

开发使用 Node.js 24 和 npm。在项目根目录运行以下命令。第一次安装依赖需要联网。

```sh
npm ci
npm run new:motion -- my-curl "我的屈肘动作"
npm run build
npm test
```

重新打开 `dist/index.html`，从左上角选择新动作。修改 `src/motions/my-curl/` 后再构建，无须修改公共编辑器或手写注册表。生成器拒绝重名。示例只做单关节屈伸，改名不会改变运动学。要做深蹲，需要为底部深度、足底接触、髋膝踝联动等编写自己的解算逻辑。

## 用最小改动验证

在新包的 `index.js` 把 normal 的 angle 改成 80，duration 改成 5。执行 `npm run build`。进入新动作，把时间轴拖到 2.50 秒，左肘相对初始姿态的旋转角应为 80°。切回卧推，应仍显示 4 秒和杠铃外力矩。删除示例时只需把它的目录移出 `src/motions/` 并重新构建。若要更换首页，修改 `package.json` 里的 defaultMotion。

## 公共边界

- `src/core/motion.js` 定义 API、参数包校验、阶段定位、方案读写和独立存储键。
- `src/main.js` 负责公共播放器、按键、参数表单、预设、对比、重置和 JSON 导入导出。
- `src/shared/` 提供骨架、人体网格、纤维材质、WebGL 和 CPU 渲染。人体资源由 `assets/` 提供，保留原作者与许可证。
- `src/motions/<id>/` 是一个动作包。每个包有独立的动作定义和浏览器适配层。构建器扫描直接子目录，跳过点号开头的目录。默认动作输出为 index.html，其余为各自的 id.html。
- `templates/motion/` 是生成器模板，导入路径相对于生成后的位置。源码包包含可执行代码，只安装可信来源。网页导入仅接受参数 JSON。

## 动作定义

`index.js` 默认导出 `defineMotion({...})` 的返回值，必须能在 Node 中独立导入，不能在顶层访问 DOM。

| 成员 | 约定 |
| --- | --- |
| apiVersion、id、name、version | 接口版本 1、与目录同名的小写英文 ID、界面名称、动作方案格式版本。ID 以字母开头，可含数字与短横线，最多 48 字符，保留 index |
| duration、start | 单次动作秒数和初始归一化进度 |
| phases | 每项含 name、end、target。end 递增至 1，target 在本阶段内。keyframe 为 true 时加入前后跳转 |
| fields | 每项含 key、group、label、hint、min、max、step、unit、scope。global 写入 p[key]，side 写入 p.l[key] 与 p.r[key]。每组需有对应的 `<div id="组名Fields"></div>` |
| initial、menu、presets | 默认预设 ID、分组列表和按 ID 索引的名称与提示。菜单组含 ids 和可选 label。保留 custom 用于最近一次编辑 |
| makePreset(key, custom) | 每次返回独立的新参数对象，不能修改预设或传入的 custom |
| validate(data) | 校验完整存档，返回新的参数对象。缺项、单位、范围和旧字段迁移由包负责，失败抛出 Error |
| createModel(asset) | 返回包含 solve(parameters, t) 的模型。t 取 0 到 1。每帧可直接定位，返回值由包定义。模型和渲染器可独立测试 |
| legacy、notice、readExtra | 可选。声明接受的历史版本及存储键、迁移提示和额外数据校验。卧推通过 readExtra 校验 massKg |
| analysis、search | 可选的包专属分析工具和离线结果。卧推的重力力矩模型不能直接当作其他动作的算法 |

## 浏览器接入

`editor.js` 导出 `mount(ctx)`。每个动作页仅挂载一次。切换不同动作时由浏览器重新加载页面并释放旧页面。切换同一动作的预设只更新参数，不重置镜头或时间。

- ctx.motion 是动作定义，ctx.base 是默认参数。ctx.$、ctx.all、ctx.active 用于查询 DOM 和维护选中状态。
- ctx.draw() 刷新当前帧。ctx.jump(t) 暂停并定位。自定义控件使用 ctx.edit(p => { ... }) 更新参数，自动记入自定义方案。ctx.toast(text) 显示提示。
- 返回对象实现 render(p,t,side)。可实现 resize()、sync(p,side)、onSide(side)、focus(key,t)、reset()、extras() 和 restore(extra)。focus 可返回编辑后应定位的进度。extras 导出的字段需与 readExtra 和 restore 成对实现。
- 可选的 stage.html、analysis.html、sidebar.html、dialogs.html、guide.html 和 style.css 分别提供视图覆盖层、分析区、侧栏、弹窗、帮助和动作样式。不要重复使用宿主控件的 ID。双侧字段可在侧栏提供 data-side 为 l、both、r 的按钮。

## 卧推包索引

| 文件 | 职责 |
| --- | --- |
| index.js、editor.js | 参数结构、入口和动作视图 |
| solver.js、wrist.js | 肩胛、肩、肘、腕运动学，双手共杠与落点约束 |
| dimensions.js、scene.js、muscles.js | 尺寸、器械、机位、肌群示意 |
| presets.js、optimize.mjs、optimum.json | 预设、离线搜索、结果。运行 npm run optimize 后重新构建 |
| moments.js、analysis.js | 单侧外力矩、全程采样、曲线与底部对照 |

### 不打开网页，直接算卧推的一帧

在项目根目录以 Node.js ES 模块运行。

```js
import { readFileSync } from 'node:fs'
import bench from './src/motions/bench/index.js'
import { parseGLB } from './src/shared/skeleton.js'

const bytes = readFileSync('assets/human-muscle-rig.glb')
const asset = parseGLB(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length))
const model = bench.createModel(asset)
const params = bench.makePreset(bench.initial)
const pose = model.solve(params, 0.51)
console.log(pose.l.inner, bench.analysis.moments(pose.l, 100))
```

默认左肘内角约 63.3°。力矩按肩、肘、腕输出，单位 N·m。数值只描述杠铃重力外力矩，无法用于判断关节内部压力。

## 存档与测试

新方案包含 motionId、version、parameters、time 以及包自定义数据。time 是归一化进度。存储键为 motionlab.custom.动作ID。旧卧推 /1、/2 文件可继续导入。/1 旧手掌倾角迁移为 15° 腕背伸并提示。其他动作的方案会在写入前被拒绝。

运行 `npm test` 可测试约束、旧版存档、不同动作的隔离，以及临时创建与移除动作包。为新动作添加测试时建议检查起始、底部和结束帧，覆盖左右不对称、极限参数、器械接触及导入导出。可从 tests/packages.test.mjs 开始。
