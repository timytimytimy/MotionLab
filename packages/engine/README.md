# MotionLab Engine 0.1 · E1

独立 ES 模块。无需安装浏览器、Three.js、Python 或数值库。根入口提供静态、动态募集，传力路径，平衡，接触，时间推进与候选比较。子入口 `@motionlab/engine/light` 首次调用时实例化内嵌的 Newton–Euler WASM。没有联网下载或全局动作注册。

## 最小任务

```js
import {compile,createSession} from '@motionlab/engine'

const model=compile({schema:'motionlab.body/1',id:'example/1',massKg:2},{
  schema:'motionlab.task/1',id:'horizontal/1',
  bindBody:body=>({
    duration:1,
    pose:(_,t)=>({armM:t}),
    loads:f=>({link:{
      points:{origin:[0,0,0]},
      contacts:[{point:[f.armM,0,0],forceN:[0,-9.81*body.massKg,0],path:['origin']}]
    }})
  })
})
const session=createSession(model)
const frame=session.solve({},.5)
console.log(frame.simulation.chains.link.momentsNm.origin) // [0, 0, -9.81]
session.dispose()
```

## 契约与所有权

| 接口 | E1 行为 |
|---|---|
| BodySpec | 纯数据，带版本的 id。坐标采用右手系，长度 m，质量 kg，时间 s，力 N，力矩 N·m。编译复制并冻结，参数由适配器解释。 |
| TaskSpec | 带版本的 id。直接提供 duration、pose 和 loads，或由 bindBody 返回它们。pose 返回可写新帧。可注入 recruit、support、advance。每条载荷只沿显式路径累计一次。 |
| compile(body,task,config) | 同步编译。后端提供版本化 id，可传 inverse、loadPath、report。任务或算法变化时须升级 id。Worker 内重新编译函数，检查点只传纯数据。 |
| State | index、seconds、history。history 由任务维护，限可复制的无环数据。advance(frame, history, dt, options) 返回下一步历史。失败不提交。 |
| ResultFrame | 保留适配器姿态字段。simulation 含 schema、动作时间、chains、有符号力矩和募集状态。未注入募集器时返回 unsupported。无逆解后端时显式请求逆解将抛错。 |
| solve / cycle | 按 0 至 1 进度采样。cycle 两端均包含。两者不改历史。 |
| step / analyze | step({parameters, progress, options}, dt) 推进会话，省略进度时按时长计算。analyze 读取带 dt 的样本流，支持 AbortSignal，从当前快照独立推演。动作时间可与推进时间不同。 |
| snapshot / restore / dispose | 校验人体数据、任务 id、时长、后端 id 及版本。只保存会话数据，外部缓存和原生句柄由适配器释放。 |
| recruitDynamic / solveSupport | 需要调用者注入矩阵优化器，疲劳系数由人体模型提供。未内置 OpenSim 或 Clarabel。 |

`replay` 供已有同步动作逐帧传递历史。每条候选轨迹重新开始。E1 沿用旧动作给定的轨迹与求解策略。预测控制、统一跨关节求解和独立人体资产包属于后续阶段。

### 按需求解

`solvePlan({level, joint})` 校验选项。每个会话持有一个 `levelCache(maxFrames)`，通过 `solveLevels(cache, plan, keys, count, stages)` 顺序消费轨迹。适配器分别提供姿态、时间差分输入、基础逆动力学、固定接触校验、可反馈的募集、组织投影和输出函数。缓存按依赖前缀复用，同一次快照只在迭代至末尾后提交。人体示例和接口见 [V81](../../docs/V81.md)。
