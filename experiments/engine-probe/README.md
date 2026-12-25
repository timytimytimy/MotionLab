# MuJoCo 4.2.0 单线程 WASM 可行性实验

2026-12-24。基线为 MotionLab V61，提交 `b69e606`。本实验不改变应用依赖、网页入口、默认后端或 Site。架构决策见 [MotionLab Engine 方案](../../docs/MOTIONLAB-ENGINE.md)。

## 复现

在已安装项目依赖的仓库根目录执行。参考环境为 Node 24.24.0，Python 3.12、OpenSim 4.6、NumPy 和 SciPy。单独的临时目录安装官方 npm 包。既有 V60 脚本产生中间输入，不向仓库写入试次数据。

```sh
set -eu
tmp="$(mktemp -d)"
node experiments/v60/poses.mjs > "$tmp/poses.jsonl"
python -B experiments/v60/check.py "$tmp/poses.jsonl" > "$tmp/ref.jsonl"
cp experiments/engine-probe/probe.mjs "$tmp/"
(
  cd "$tmp"
  npm install --prefix . --ignore-scripts --no-audit --no-fund @mujoco/mujoco@4.2.0
  node probe.mjs poses.jsonl ref.jsonl
)
```

核对包内单线程 `mujoco.wasm` 的 SHA-256 为 `669b7978dacb5b958e9dcacf5fd4b89993538122179dec818dbee8afd436f44a`。gzip -9 约 1.67 MiB，仅计 WASM 文件。用临时目录是为了让普通构建和测试不依赖 MuJoCo 或 Python。

## 结果

| 检查 | 输入与比较对象 | 本次观测 |
|---|---|---|
| 逆动力学 | 深蹲、传统与相扑硬拉、卧推各两条轨迹，每条 101 帧，每帧 22 个独立刚体。比较 Python OpenSim 的 6 分量输出 | 最大分量绝对误差 1.82e-12 N、1.86e-14 N·m |
| 双连杆 | 101 组状态，含重力、关节耦合、科氏力和离心项。解析力矩对照逆解，再施加解析力矩做前向计算 | 最大力矩误差 2.67e-15 N·m 以下，最大角加速度误差 7.43e-14 rad/s 以下 |
| 肌腱路径 | 单铰链、半径 35 mm 的圆柱、100 N 拉力、201 个角度。将长度中心差分与有符号力臂比较 | 117 个绕行点、84 个直线点，最大力臂误差 6.29e-11 m 以下，力矩误差为 0 |
| 接触与冲量 | 100 kg 竖直滑块，球形接触，初始间隙 5 cm，步长 1 ms，2 s。验证净冲量与动量变化 | 三次稳态法向力均约 981 N，冲量误差小于 7e-8 N·s |
| 接触记账 | 滑块平衡后先运行 mj_forward，再对其加速度运行 mj_inverse | qfrc_constraint 约 981 N，qfrc_inverse 约 0 N。此时若再减一次支撑会凭空增加约 981 N 的需求 |

两引擎传入同一姿态、质量、惯量、重力与差分窗口。MotionLab 的旋转顺序为 xyzw，MuJoCo 为 wxyz。用 mj_differentiatePos 在当前姿态的切空间对前后 80 ms 做差。自由关节的平动分量在世界系，转动分量需要从体坐标旋回世界系。比较按动作、条件、帧号及固定刚体顺序配对。

### 接触敏感性

仅改变双方几何的 solref 时间常数，阻尼比固定为 1。这里没有足部、鞋底、杠片或软组织。

| 时间常数 | 冲击峰值 | 末态 |
|---|---:|---:|
| 10 ms | 20.775 kN | 981 N |
| 20 ms | 10.716 kN | 981 N |
| 40 ms | 5.782 kN | 981 N |

相同的支撑和总冲量可以对应相差约 3.6 倍的峰值。接触模型要用力的时间序列、压陷量和离地时序共同校准。不能凭静止称重正确就采信深蹲反弹峰值。

## 结论的边界

第一项没有关节树、肌肉和碰撞，第二项仅有平面双连杆，第三项是理想拉索，第四项没有左右分配。上述结果验证了适配所需的若干基本量和符号，不能证明两套全身肌骨模型等效，也不能证明运动员的肌力、椎间反力或代偿策略正确。计时包括 XML 编译和校验，未测 iPhone Safari 或浏览器渲染帧率。所有输入均为模拟轨迹或合成测试。真人数据边界见 [V60](../v60/README.md)。
