# MotionLab V92 · 首个正式版

2026-12-25 发布基线。V92 是项目的正式版本号。npm 私有包版本保留 1.0.0，人体资源保留 v1.1.0，已有存档和动作包协议不变。

## 本版可用

- 浏览器内通过参数调试器切换卧推、深蹲、传统硬拉、相扑硬拉和屈肘示例，逐帧回放并比较方案。
- 四个杠铃动作共用人体参数、接触、逆动力学和肌肉募集分析。屈肘示例用于检验单关节运动和负荷。
- 硬拉可检查髋部力矩分担、腘绳肌被动贡献以及椎间压力中心与合力偏心距的差别。保留超出证据范围、接触无效及募集缺口等提示。
- 开发指南集中在 [docs](ARCHITECTURE.md)。新建动作直接复用经过测试的屈肘示例，移除独立维护的旧模板。历史实验、授权、对照数据和回归样本随源码保留。

## 验证与边界

冻结 [V92 计算基线](https://github.com/timytimytimy/MotionLab/commit/944c7683e4ccc1db888ec62d768025c7d8ae1814)。本次整理未修改求解器、人体标定、负荷约束或募集目标。模型输出适合比较假设条件下的方案，不能作为个人真实肌力、组织耐受或安全重量测量。

[原 V92 验证记录](V92.md) 中的 6222 帧对照检查数值回归，包含与 Python OpenSim、MuJoCo 的实现交叉检查。见 [复现步骤](../experiments/v92/README.md)。发布前另行核验了 Node.js 24 下的全量测试、引擎独立安装、完整构建和五个动作包的 Worker 对照。对照脚本在传统硬拉第 30 帧（从 0 开始）特意注入不可能的杠片支撑，预期结果为 unsupported-load。去掉注入后该试次 61 帧均未报错。

~~~sh
npm ci
node --test --test-concurrency=3 tests/*.test.mjs
npm run test:engine
npm run build:full
node experiments/m1/worker.mjs
~~~

将 `dist/client/` 作为静态站点根目录。若只需离线预计算版，单独运行 `npm run offline`，打开 `dist/index.html`。构建产物无需提交。

## 后续工作

[路线图](ROADMAP.md) 优先推进视频复盘和个体化对比。[肌肉驱动控制研究](../model-training/README.md) 独立进行。V92 未包含强化学习权重、自动视频识别或个体诊断。
