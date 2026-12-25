# E1 · 四动作回归与独立包验收

基线为 [f3b2637](https://github.com/timytimytimy/MotionLab/tree/f3b26377fe3bc767228996de0a52e63df0349195)，其 src 与 Site V61 相同。Node 24.24.0，原版未改动时重复生成两次一致结果。每个动作使用初始预设，静态 101 帧，正常和扰动各 101 帧。动态硬拉为 180 kg、力量倍率 1.8、握力限制 1000 N。扰动为卧推粘滞节奏、深蹲底部反弹、两种硬拉失压弯腰。

| 动作 | 静态逐帧匹配 | 正常逐帧匹配 | 扰动逐帧匹配 | 正常 / 扰动满足 0.1 N·m 残差阈值 |
|---|---:|---:|---:|---:|
| 卧推 | 101 | 101 | 101 | 101 / 94 |
| 深蹲 | 101 | 101 | 101 | 76 / 62 |
| 传统硬拉 | 101 | 101 | 101 | 101 / 101 |
| 相扑硬拉 | 101 | 101 | 101 | 99 / 99 |

完整源码和物理移除 vendor/opensim 与 packages/adapter-opensim 的基础版分别通过 1,212 帧。共比较 4,976,246 个数值字段，包含同一值在多个输出中的出现。每帧对公开可序列化输出计算 SHA-256，比较姿态、器械、接触、力矩、反力、肌肉向量、椎间负荷、疲劳、缺失值和求解状态。区分负零、非有限值和 undefined，排除 ms 耗时。任何差异都会报出动作、场景、帧号。严格匹配只针对相同执行环境。浮点库或运行时升级时应另行审查差异。

单独从 Site V61 与新构建的 index.html 定位 Worker，在相同输入下比较每条回复，排除计算耗时。卧推 73 cm 握距、60° 开肘 241 帧，深蹲高杠失压 20% 扰动 161 帧，合计 402 帧一致。普通动作回放与这组真实 Worker 检查分开计数。

## 复现

```sh
npm ci
npm test
npm run test:engine
npm run test:replay
npm run build:base
npm run build:full
node scripts/check-opensim.mjs
node scripts/check-squat.mjs
node scripts/compare-workers.mjs /path/to/v61/dist/client
```

核对历史版本时用 git worktree 检出上述提交并为该目录安装相同锁文件的依赖。运行 `node scripts/compare-engine.mjs /path/to/v61 experiments/e1/v61.json`。生成新基线须用新文件名并显式传入 --record。旧文件不可覆盖。

离线安装引擎后复制 two-link.mjs 到安装目录，直接运行可与解析解比较。仅在隔离实验目录安装 @mujoco/mujoco 4.2.0 并指定 --mujoco 才执行额外对照。101 帧轻量逆解对解析解与 MuJoCo 逆解的最大差值为 6.33×10⁻⁹ N·m，将该力矩输入 MuJoCo 正解，最大加速度差值为 6.49×10⁻⁸ rad/s²。该测试不涉及接触。

## 证据边界

回归确认 V61 输出保持一致，不能由此推导个体肌力准确性。力矩残差超限帧、规定扰动与简化几何均保留。尚未将 MuJoCo 接入生产路径，也未以新实测数据标定人体。[资源清单](resources.json)记录主要解剖表与二进制来源。基础版保留预计算人体数据与 Clarabel，缺少原生运行库时卧推使用已有图表与缓存，限定原生求解的自定义实验不可用。完整站点保留两个本地 Worker。
