# CPU 16 · 肌肉来源、变长对照与全身联合募集

[上轮](cpu-v15.md) · [路线图](../README.md) · [原始汇总](cpu-v16/)

19 个模块 93 个回归测试通过，包含已知异常的复现。没有变更训练资产、限位、摩擦或肌力。以下均为无杠诊断，不能作为负重验收。

## 先核对曲线来源

[逐路配置](cpu-v16/map.csv)核对 M416.dnmodel 的 _conversion.model_swap、m0_current_body.interossei_override、最终 muscles 和 M416C-SRC 编译槽。早期转换记录有 226 路源自 Thelen。后续 16 路手部骨间肌改用 ARMS 手部参数，脚本逐字段核验覆盖记录。实际运行 210 路使用名为 thelen2003 的 Millard 拟合曲线。该组按上游记录仅在满激活下拟合力速曲线。不能当成原生 Thelen 方程。

与本地独立模型配对，326 路仅确认曲线家族相符，72 路无对应源，18 路腹斜肌不同。转换记录中的 Lumbar_C_210 为 Thelen，本地 RT-model 是这 18 路的 Millard 参照。未取得同版源文件，暂不能定性为转换器误标。

## 相同输入的三种参照

[18 路结果](cpu-v16/families.csv)与[EO4 时序](cpu-v16/eo4.csv)由 OpenSim 滑动关节台架生成。分别克隆本地 Millard、采用默认 Thelen、克隆同供体腹直肌的 Thelen 曲线。后两项为敏感性对照，均不冒充原始文件。统一采用宿主五项结构与速度参数。仅对照台架统一激活时间常数为 10/40 ms，驱动 0.1 至 0.9 正弦兴奋，500 ms 一周期。每毫秒核对三组长度与激活。DN 在 0.25 和 1 ms 下读取实测激活。定长取供体初始总长，变长额外增加 0 至 0.1 倍最优纤维长。该应力测试不代表人体动作。

| 0.25 ms 下参考族 | 定长 EO4_r 峰值差 / Fmax | 变长 EO4_r 峰值差 / Fmax | 变长 18 路 RMS 中位数 / Fmax |
|---|---:|---:|---:|
| 本地 Millard |0.6143|1.0128|0.0481|
| 默认 Thelen |0.1120|0.2327|0.0207|
| 腹直肌 Thelen 对照 |0.0390|0.1864|0.0365|

不同对照对误差排序有影响。不能因某条曲线更接近就改用其参数。

## 实际站姿暴露范围

[1 ms](cpu-v16/host1.csv)和[0.25 ms](cpu-v16/host0.25.csv)在原生动力学施力点记录全部 416 路。与 CPU 14 的同条件加肩带组每毫秒 qpos 最大差均为零。EO4_r 实际总长约 98.84–99.11 mm，归一化纤维长约 1.341–1.348，明显低于上轮台架 1.621。峰值力约 19.2 N。

[宿主实测长度回放](cpu-v16/observed.csv)以 1 ms 样本构建 OpenSim SimmSpline。单向回放中，为兼容 Thelen 的最低激活，双方统一用 max(原激活, 0.01)，另列相对原始动力学的变化。EO4_r 原激活约 0.000031，控制对照使 DN 力变化最多 0.78 N。相同控制下与本地 Millard 的峰值差为 0.00745 Fmax。不能据高拉伸结果认定当前站姿的胸腰失稳来自该束，也不能据此放行深蹲或硬拉。

## 436 路在同一力矩方程中求解

复用原站姿、支撑分配和重力项。对每路静态端点力构造力区间，BVLS 最小化非根轴残差范数。把最优残差单位向量投影到力区间得到下界，检查是否存在遗漏的更优解。这个证明限定在该姿态、固定支撑、独立区间近似下。再逐路二分 18 次重放真实肌力。

[残差与下界](cpu-v16/allocation.csv) · [逐轴](cpu-v16/axes.csv) · [两套分配](cpu-v16/bounds.csv)

- 416 路最小残差 13.3663 N·m，最大单轴为左胸锁 r3。加 20 路后同一求解器得到 0.14494 N·m，下界与其相差不到 1e-7。超过 1e-6 的残差仅在双手 28 个轴，最大为左 md4_flexion，约 0.06477 N·m。
- 46 路力区间比例接近上界。用 HiGHS 保持各轴力矩相同并最小化最大比例，可将上限降至 0.7609。比例按端点力线性归一化，不能解释成神经激活。另用 Clarabel 最小化比例平方和，不改模型参数。

![四种募集解的原生仿真轨迹](cpu-v16/standing.svg)

[三种步长对照](cpu-v16/dynamic.csv) · [位移与耦合历史](cpu-v16/history.csv)

1 ms 下，分步募集、联合 BVLS、最小最大比例、最小平方和四组肩带限位角冲量绝对值之和分别为 0.737、0.746、0.117、2.830 N·m·s。最小最大比例组根节点 500 ms 下移 9.47 mm，联合 BVLS 组下移 1.65 mm。半步和四分之一步保留趋势。固定激活响应说明静力等价不能保证动态等价。保留所有候选，暂不切换默认方案。下一步拆分手指残差、核查肩带限位初态及载荷来源，保留控制策略学习空间。

## 复现

沿用 CPU 15 依赖、重编的 DN_PROBE、W 工作目录与 CPU 14 三份 pair14_*。原始 NPZ 和 JSON 仅本地保存。不要将这里的诊断配置注入训练。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MECHANICS_DIR=donors
D=model-training/scripts
E="$W/evidence16"
mkdir -p "$E"
python "$D/curve_map.py" donors "$E"
python "$D/family_replay.py" donors "$DN_PROBE" "$E"
for ms in 1 0.25; do
  python "$D/host_fibers.py" donors "$DN_PROBE" "$E" "$ms"
done
python "$D/host_reference.py" donors "$DN_PROBE" "$W/fibers16_1.npz" "$E"
for ms in 1 0.5 0.25; do
  python "$D/joint_start.py" donors "$DN_PROBE" "$E" "$ms" > "$W/joint$ms"
  python "$D/joint_start.py" donors "$DN_PROBE" "$E" "$ms" --reserve > "$W/reserve$ms"
  python "$D/joint_start.py" donors "$DN_PROBE" "$E" "$ms" --economy > "$W/economy$ms"
done
python "$D/compare_start.py" "$W" "$E"
python "$D/plot_start.py" "$E"
python -m unittest discover -s model-training/tests -v
```
