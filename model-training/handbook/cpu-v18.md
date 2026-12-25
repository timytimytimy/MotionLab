# CPU 18 · 权重、迁移及真实动作输入

[总表](../PROGRESS.md) · [W0](01-reproduce.md) · [D0](02-data.md) · [参数迁移](transfer.md)

## 公开权重和受限样本分开验收

使用 [Beanpow 原档](https://huggingface.co/Beanpow/muscle-supermimic/tree/d3fdd54eedea09411f5c9750ff59a61996febc9f/myofullbody/kit_n4096_euler_sgc100) model_016000.pt。258049179 字节，核对 LFS SHA256 后用 PyTorch 2.14.1+cpu 的 weights_only 读取。网络与运动加载代码取自 [d629c12](https://github.com/kaibohex/muscle-supermimic/tree/d629c12fa18fafaa53cce051408e44c922f56bd7)。本地只用所需 Python 模块，未加载 mjlab 场景。MuJoCo 3.6.0、musclemimic-models 1.0.6，与 W0 最终 GPU 锁环境分开。

[加载证据](cpu-v18/weights.json)。按上游 runner.load 旧版兼容逻辑，未结构化 WM 缺失的 inc_norm 三项从 out_norm 复制。随后三个网络均 strict=True，检查有限值和方差。策略 10629506、WM 10170446、Critic 695553 个参数。策略观测 2141、目标 277、潜变量 32、动作 354。WM 输入 783，输出 74 个状态增量和 4 个接触预测。保存的步数是上游元数据。四个合成样本经前向、求导、保存、清除参数、重载后输出一致。这里用策略输出作为 WM 的合成激活输入，不代表真实兴奋到激活的积分，也不代表断点续训。

[迁移证据](cpu-v18/expand.json)。按两个人体的本地编译顺序迁移，旧观测不变，增加 40 个手指角列，首层新增权重为零。62 个新输出只取上游 0.1 调试初值，不施加到人体。32 组 FP32 合成输入，新增列全零或随机时共享输出最大差均为零。直接按位置复制错 112 行，左右交换和特征错位反例均触发。旧档没有证明训练时每个地址的语义，需在上游实体和正式人体各自导出接口再验。

[KIT 清单](cpu-v18/catalog.json)核对 972+108 条文件名。目录匹配，未授权的文件请求为 401。不能据此推断个人账号已获批或被拒。数据、原始轨迹、令牌、权重均不得入库。

## D0 开发回放

Zenodo 原路线的接口本次返回 403。改用项目 V59 已有的 [GroundLink](https://csr.bu.edu/groundlink/) 标定文件 s001 squat 2 与 s002 squat 1，限开发检查。其他四个旧留出试次未用，不把两人再当独立终测。ezc3d 1.7.3 读取 250 Hz 毫米标记与 2000 Hz 原始力台，保留原始帧号。只取前两台合力的 8 点均值用于时钟核对，不推断左右分配、负重、肌力或训练标签。原始授权与派生使用范围在正式训练前另核实。

每人三次，按双髋标记平均高度局部极小值分段，突出度 120 mm、间隔至少 300 帧，起止取下降幅度的上端 5% 附近。每 10 帧取样并补最低点与末帧。16 个标记检查单位、左右、缺测和尺度。尺度错误、左右互换、丢失最低帧反例触发拒绝。只重建下肢与躯干，手臂不作为有效监督。标记是关节代理点。以下误差按各自变换后目标求取，三组目标不同，不能解释成真实髋中心定位精度。

| 开发对照 | 六次平均拟合差 mm | 最大足部水平漂移 mm | 最大几何压入 mm |
|---|---:|---:|---:|
| [表面标志直接作髋](cpu-v18/surface.csv) |23.44|31.51|15.58|
| [以模型髋宽重建中心](cpu-v18/proxy.csv) |5.57|31.89|19.75|
| [再约束离线支撑脚位姿](cpu-v18/planted.csv) |16.99|<0.001|<0.001|

足部约束仅作用于离线 IK。动作仿真没有焊脚。将不规则采样的根旋转用 SLERP、关节用线性插值另存 50/100 Hz，调用上游 MotionLib 重新计算速度。用八个骨段核对 MuJoCo FK。[自由脚](cpu-v18/proxy_roundtrip.csv)和[固定支撑参考](cpu-v18/planted_roundtrip.csv)共 24 条读回，位置差均低于 0.001 mm。插值不会增加真实观测带宽。足部约束只在 IK 节点成立，重采样后出现约 1.06 mm 最大压入，且仍有多个关节到限位。全部隔离为 review，后续需按实际控制时钟解算、核对跨帧接触与速度、稳定起止段、独立体型映射及原始标记重投影。禁止直接用于追踪训练。

## 复现

沿用 W0 固定版本及本地有权使用的文件。GROUND 下仅放两份标定 C3D，目录按发布包保持。WORK 为私有工作盘。网络检查和 KIT 文件清单互不依赖。

```bash
set -eu
D="$ROOT/MotionLab/model-training/scripts"
cd "$ROOT/muscle-supermimic"
export PYTHONPATH="$PWD/src:$D"
export W0_WEIGHTS="$PWD/weights/myofullbody/kit_n4096_euler_sgc100/model_016000.pt"
export D0_GROUND="$GROUND"
export OPENBLAS_NUM_THREADS=1
python "$D/w0_weights.py" "$W0_WEIGHTS"
python "$D/w0_expand.py" "$W0_WEIGHTS"
curl -fsSL https://huggingface.co/api/datasets/amathislab/musclemimic-retargeted/revision/c3327a8013bf5213d0afe736f68b6393da10d84a > "$WORK/catalog.json"
python "$D/w0_catalog.py" "$WORK/catalog.json"
python "$D/d0_ground.py" "$GROUND" "$WORK/surface" --surface
python "$D/d0_ground.py" "$GROUND" "$WORK/proxy"
python "$D/d0_ground.py" "$GROUND" "$WORK/planted" --planted
for mode in proxy planted; do
  python "$D/d0_roundtrip.py" "$WORK/$mode" "$WORK/canonical-$mode"
done
python -m unittest discover -s "$D/../tests" -p test_preflight.py -v
```

五项新增检查均执行通过。诊断目录必须与训练加载目录隔离，文件内的 allow_training=False 不是上游加载器的强制拦截机制。
