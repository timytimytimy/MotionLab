# CPU 20 · KIT 版本根因与两个闭环

[路线图](../README.md) · [W0](01-reproduce.md) · [首条样本消融](cpu-v19.md)

## 版本判定

固定 [SuperMimic 动作说明](https://github.com/kaibohex/muscle-supermimic/blob/d629c12fa18fafaa53cce051408e44c922f56bd7/docs/motion_data.md) 已指出旧包左膝轴向旋转反号。我们直接读取 PyPI 1.0.4 与 1.0.5 两份 wheel 的 XML，逐项核对 1.0.6 编译后的左右膝 14 条耦合和轴。两份旧包与新包有 **两项** 系数全反号，轴保持一致。另一项是左膝 translation2。translation1 未改，不能按同一原因处理。

[五条训练动作、2746 帧诊断](cpu-v20/knees.csv)按复现命令顺序编号 0–4。rotation3 左侧相对旧式的 RMSE 为 0.00012–0.00020 rad，相对新式为 0.174–0.240 rad。旧 translation2 在屈膝区间要求负位移，关节下限却接近零。以相同下限比较，旧式有 2643 帧预测越界，新式 308 帧。两种公式相对存档的平移误差接近，不能用反号恢复旧位置。这里统计代数冲突，未证明当年优化器采用了哪一种限位处理。新式仍有主轴超范围、从属范围不一致与软约束误差要分开查。

**处理**　W0 固定 1.0.6 和上游 MotionLib，仅以独立坐标重建，保留原始文件不变。不把旧版从属坐标、旧版缓存的足位和地面接触混作新模型标签。后续 D0 必须重新核对支撑、足滑、参考速度和接触时序，超界动作单独报告。五条抽检不能推出全集合格。

## 策略闭环

![两条闭环的跟踪误差与逐骨段配对距离](cpu-v20/paired.svg)

用发布的 16000 检查点、上游 17 骨段顺序和观测项、5 帧前视、100 Hz。五条训练动作各从首帧重置，肌肉激活与前次动作清零，独立角在重置时按上游限制，参考轨迹不裁剪。每个控制周期用策略输出 354 路兴奋度。真实物理分支每次执行五个 2 ms Euler 子步，四处足底测量按足段与地面接触力垂直分量净值绝对值计算，逐步核对解析激活与 MuJoCo。世界模型分支只用自己的状态闭环，第三组同初值关闭主动激励。仅 CPU 短程对照，未进行梯度更新。仿真与现场人体实验须区分。

[统计明细](cpu-v20/paired.json)中 mean_mm 为该时刻五条动作 × 17 个骨段原点到重建参考的平均世界坐标距离。physical 直接读取 MuJoCo 正向运动学，imagined 使用世界模型状态重建。paired_mean_mm 先逐点相减再求距离。one_step_mm 是给定当前物理状态和动作的单步模型差，两侧均按独立轴重建。max_projection_mm 记录物理骨段与重建的最大差。零激励分支保留被动肌力及重力。

1 秒时物理、预测、零激励平均误差分别为 43.22、44.04、897.75 mm。两条闭环间平均 20.44 mm、单点峰值 71.81 mm。该对照只检验接口和短程反馈。没有执行官方 Warp、完整片段终止与回报、108 条留出集、600 轮短跑或任何自主动作验收。不得用本表放行 W0 或替换人体。

## 复现

沿用 CPU 18 的上游包、检查点与授权环境，需同时可导入原版 mdp/muscle.py。只读旧 wheel，不安装旧版本。数据与权重放在私有目录，不提交 NPZ、逐帧状态或模型文件。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1
D=model-training/scripts
W=$(mktemp -d)
export KIT_OLD_DIR="$W"
for v in 1.0.4 1.0.5; do
  python -m pip download --only-binary=:all: --no-deps -d "$W" "musclemimic-models==$v"
done
K="$KIT_PRIVATE_ROOT/MyoFullBody/gmr/KIT"
set -- "$K/10/LeftTurn01_poses.npz" "$K/11/LeftTurn05_poses.npz" "$K/12/WalkInClockwiseCircle11_poses.npz" "$K/167/turn_right03_poses.npz" "$K/3/walking_run02_poses.npz"
export KIT_DEV_FILES="$(IFS=:; echo "$*")"
python "$D/kit_version.py" "$W"/*.whl "$W" "$@"
python "$D/w0_imagine.py" "$W0_WEIGHTS" "$@" > "$W/paired.json"
PYTHONPATH="$D:$PYTHONPATH" python -m unittest discover -s model-training/tests -p test_cpu20.py -v
```
