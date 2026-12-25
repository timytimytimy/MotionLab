# CPU 38 · 指段惯量如何影响接触力

**在这套落地杠台架上，改变惯量还改变了接触的力与压入深度关系。** [CPU 31](cpu-v31.md) 的大穿透能在保留原质量矩阵、单独交换接触参考量时复现。不能把原版提离表现视为物理通过，也不能把参考量交换当作生产修复。

## 双向交换

[MuJoCo 3.6.0 源码](https://github.com/google-deepmind/mujoco/blob/3.6.0/src/engine/engine_core_constraint.c#L1596-L1610)使用 body_invweight0 构造接触对角近似。只在临时模型交叉替换该缓存，保留各自动力学、关节限位权重、默认求解器和原激励。下表为抬升前 300 ms 的杆手峰值穿透，步长 0.25 ms。几何组沿用均匀胶囊近似并去除指轴附加惯量，真实惯量未定。

|动力学|接触参考量|右 mm|左 mm|
|---|---|---:|---:|
|原版|原版|1.905|1.909|
|原版|几何组|22.494|22.494|
|几何组|原版|4.207|4.231|
|几何组|几何组|22.493|22.496|

[右手事件](cpu-v38/onset_r.csv)与[左手事件](cpu-v38/onset_l.csv)包含 0.5、0.25、0.125 ms 及另两组反例。几何组右手 0.25 ms 在 5 ms 首次测到杆接触正压力，39.5 ms 已穿透 2 mm，126.5 ms 首次出现限位约束，此时已穿透 9.29 mm。零激励下无穿透，换 implicitfast 仍达到约 22.5 mm。步长减小未恢复几何，但事件时间和限位偏差没有完全收敛。

按步前手指与腕速度积分功率，排除滑台和杆速度。用约束雅可比乘速度后逐行乘约束力，总和与广义约束力点积核对。功累计到事件步之前，限位超角取步后，深度取碰撞计算时刻。muscle_J 包含执行器被动项，passive_J 为引擎广义被动力。两者不等于代谢能。joint 列为当前越界最大或离边界最近的关节。

## 固定姿势下独立压入

四根中节指骨、两侧、四种惯量组合和六个压入深度共 192 项。让杆轴与胶囊轴在两者中点处沿公法线分离，零速度、零加速度下用 mj_inverse 和 mj_contactForce 取该接触的力，不计其余接触。法向公式为 KD × (margin − distance) / R，本试验 margin 为 1 mm，因此几何刚好相切时已有力。该条件不代表无载起点。

[右手](cpu-v38/indent_r.csv)中指压入 2 mm，原版 22.895 N，仅移除附加惯量 14.500 N，仅替换几何惯量 9.760 N，双替换 1.128 N。[左手](cpu-v38/indent_l.csv)单列。KD 保持一致，R 从 0.345 增至 6.997。由此可把静态差异与动作策略、积分器、瞬时加速度分开。

[Pérez-González 等](https://pubmed.ncbi.nlm.nih.gov/24063886/)测了 20 人、39 个位置、1 至 6 N 的非线性刚度。摘要的全手范围不适合作为某一中节的拟合值，更不能外推到穿过指骨。下一步需要分区域、接触头几何与力域明确的压入曲线，用独立深度及加载速度验证，并检查骨表面不可越过。不能用原版 R、硬锁或提高手指惯量通过验收。

## 复现

在 model-training 目录运行。12 项手部回归含预期失败的负对照，测试通过只说明能复现。

```bash
mkdir -p out38
python scripts/indent.py out38
for side in r l; do python scripts/contact_onset.py out38 "$side"; done
diff -ru handbook/cpu-v38 out38
PYTHONPATH=scripts:tests python -m unittest test_hand_load test_hand_axes test_intrinsic_map test_digits
```
