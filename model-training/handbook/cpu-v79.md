# CPU 79–82 · 肱二头肌的移动点和绕行分支

![源模型局部突跳与三种算法压力测试](cpu-v81/wrap.svg)

## CPU 79 · 远端传动修复候选

对左右长短头，从哈希固定的 MoBL 读取桡骨移动点及其关于旋前的导数。仅在当前数据上更新站点坐标，重算 MuJoCo tendon，在路径前后两段单位方向向量之和上投影移动点速度，把该项加入稀疏长度雅可比，重算 transmission 和速度。仅用于本实验的外加肌力模式，不改变默认 Session 或原生被动肌腱。保留肘和肩原生绕行。不可把整条肌路替换成直线。

[4 条路径 × 65 帧 × 双侧两头](cpu-v79/radius.csv)，源长度绝对误差统计如下，单位 mm。

|部位|中位数 原→新|P95 原→新|新最大值|
|---|---:|---:|---:|
|短头|5.044 → 0.0010|8.712 → 0.222|2.632|
|长头|5.297 → 2.541|16.922 → 15.023|86.752|

两轴独立中心差分误差小于 1.75e-7 mm/rad，双侧速度与雅可比乘积一致。原生肘绕行未覆盖所有状态。冻结 CPU 74 最佳姿势，三步长重做全身募集和 100 ms 释放。0.25 ms 时初始十轴实际误差依次为 0.000484、3.611、9.202、12.288 Nm。[120°](cpu-v79/rerun_120_0.25.csv)仍越界。几何修复不能用残差变小作为唯一判据。[回归](cpu-v79/regression.csv)74 模块 262 项，无跳过。

## CPU 80 · OpenSim 自身的异常

[逐帧历史](cpu-v80/history.csv)中，固定随机路径 1 的第 7 帧，正扫、反扫、重建模型与细分均得到 482.356 mm。二分 24 次定位至 7.0848749506474 和 7.0848749518394。前后都是 12 个点，两个绕行点都在肱骨，弧长 104.307 → 19.324 mm，总长 482.378 → 397.436 mm，短头长度在输出精度内相同。判为同一椭球的不同绕行分支。这里没有通过删点、截断或滤波修复。

## CPU 81 · 上游算法对照

按 [OpenSim 官方说明](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53090145)，仅在临时副本改变长头肩部 PathWrap 的 hybrid、axial、midpoint，肘部不变。对 16 条相同路径各 65 帧，正反扫后对每条最大步差二分 22 次。[结果](cpu-v81/methods.csv)显示后两者在原边界已连续，但三种方法各有 5 条细分后仍超过 1 mm，最大 109.22、108.03、109.09 mm。1 mm 仅为统计分箱。原位置变好不足以放行。

## CPU 82 · 与实际失败隔离

[相同七维主坐标](cpu-v82/domain_stress.csv)，联动和独立肩带分别测。两种模式下宿主各 4 条超过 1 mm，最大 40.391 mm，源模型各 5 条，最大 109.220 mm。直接跨肩胛和肱骨的局部相对运动是关键。随机路径不等同于真实力量举。

四次 0.25 ms 释放，逐个物理步读右侧姿势，在源模型重新计算长头。总计 1600 帧，宿主最大步差 0.0051 mm，源模型 0.0074 mm，最大配对差 2.494 mm。[90°](cpu-v82/domain_90.csv)和[120°](cpu-v82/domain_120.csv)均未观察到大跳。大跳不能解释这些起点的静态失败。仍需对连续目标路径验证绕行侧、骨穿透和力臂，再独立复核。禁止用 RL 学会避开坏分支作为验收依据。

## 复现

沿用 [CPU 74](cpu-v74.md) 的 out74、环境和目录。

```bash
set -eu
mkdir -p out{79..82}
python scripts/radius_check.py "$TSM_DIR" out79 4
python scripts/source_history.py "$TSM_DIR" out80
python scripts/wrap_methods.py "$TSM_DIR" out81
python scripts/wrap_plot.py out80 out81 >out81/wrap.svg
set -- "$TSM_DIR" "$DN_PROBE" handbook/cpu-v71 out74
for d in 30 60 90 120; do
  for ms in 1 0.5 0.25; do python scripts/radius_release.py "$@" out79 "$d" "$ms"; done
  python scripts/wrap_domain.py "$@" out82 "$d"
done
python scripts/wrap_domain.py "$@" out82 stress
```
