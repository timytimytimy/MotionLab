# CPU 127 · 用实测深蹲底部检查双脚支撑与全身力矩

[总验收](pre-rl-review.md) · [逐模块回归](cpu-v127/regression.csv) · [检查结果](cpu-v127/review.json)

![五次回放的平均支撑与静力缺口](cpu-v127/support.svg)

## 可以复现的结论

沿用 [CPU 126](cpu-v126.md) 的 [Capital University of Physical Education and Sports 数据](https://zenodo.org/records/18399031)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。仅同一人 5 次，120 Hz，982 帧。这里发布重建和仿真派生统计。底部取原始帧号 240、654、1080、1496、1911。无杠铃，初速清零，结果不能外推到负重或独立受试者。

1. **重建误差会转移。** 前胸 CLAV/STRN 与背部 C7/T10 轮流留出，拟合簇还使用 RBAK。每次首帧定向后共评估 977 帧。[前胸拟合降低背部方向误差](cpu-v127/cross.csv)，但肩部目标偏差峰值约 190 mm。反向方案峰值超过 220 mm。[补肩中点](cpu-v127/mid.csv)也没有独立证明准确性。原地面和足部拟合保留作对照。
2. **不能只看六维平衡残差。** 原先可收敛到单脚离地的解。现在按胶囊端点初始化底面，逐个倾角求解垂直平衡，再检查六个自由基残差各不超过 1e-6、双侧后足正载且前足非负。[默认手臂](cpu-v127/bottom_0.5.csv)仅 3/5 通过。按光学肩肘、肘腕方向[重建上肢](cpu-v127/arms.csv)，肩带节律只用于初始化，不锁肩。方向拟合是样本内指标，不证明腕、肩胛或抓握精度。
3. **双脚有压力仍会下沉。** 用 438 路静态募集初始化，恒定开环控制，无追踪，无外加辅助力。原生 MuJoCo 椭圆摩擦锥，[1](cpu-v127/arm_bottom_1.csv)、[0.5](cpu-v127/arm_bottom_0.5.csv)、[0.25 ms](cpu-v127/arm_bottom_0.25.csv) 共 15/15 次均维持双后足正载 100 ms，平均总支撑约体重的 80%，根部下沉约 13–15 mm。此控制方案不能维持静止。不能据此判定其他控制也必然失败。
4. **静力可行性单独检查。** 固定 0.5 ms 初态，在各通道两端力之间独立取值，根部六式严格相等，最小化关节最大绝对残差。先用法向，再用接触摩擦内接菱形与外接方形。优化解不回灌模拟器。[下肢 14 轴](cpu-v127/arm_capacity.csv)内接域可平衡。全部 84 轴即使用外接域仍差 10.13–11.43 N·m。并列最大残差的 one_peak_axis 不负责归因。[对偶证据](cpu-v127/arm_witness.csv)逐例校验接触极锥、关节权重一范数及原对偶间隙，五次均只有 T12_L1_FE 非零。默认手臂时的[左肩带瓶颈](cpu-v127/witness.csv)不能直接当作缺肌证据。
5. **限位必须前置。** 开放三条胸腰轴拟合胸廓和肩中点，[五次均使 Abs_r3 越界](cpu-v127/ranges.csv)。从模型读取主坐标到 L5 的尺度 0.125，再乘腹部等式斜率约 5.142856。将腹部 ±0.7 rad 的逆像与源域相交，源屈伸下界由约 −1.222 变为 −1.089 rad。只改变离线拟合域，保留所有物理参数、限位及等式。[重算后没有越界](cpu-v127/constrained_ranges.csv)，但[五次均抵住边界](cpu-v127/constrained_spine.csv)，且[静力残差异常放大](cpu-v127/constrained_witness.csv)。这是应拒绝的形态。主坐标是局部 L5 角，其广义力矩不可直接当作总腰椎力矩。下一步拆解被动力和路径导数，先查骨段配准与主从映射，禁止将此组用作教师或训练重置。

[独立数值复核](cpu-v127/torque.csv)保留移动路径，分别以 1e-5、1e-6 rad 中心差分各段质心重力势能及 438 路长度。最大力臂差 3.13e-9 m。重力需求 61.99–63.36 N·m，端点模型可提供约 51.8–51.9 N·m。两套算法共用人体几何与力端点，尚不能排除两者本身有偏差。

## 复验

在 model-training 下沿用 CPU 126 的私有 P、A 和供体环境，另建三个空输出目录 O、M、U。只上传汇总。下列诊断的结果不计入正式同版人体证据包。

```bash
set -eu
mkdir -p "$O" "$M" "$U"
for s in front back; do
  python scripts/trc_thorax.py "$TSM_DIR" "$A" "$P/pelvis" "$P/$s" "$O" "$s"
  python scripts/trc_thorax.py "$TSM_DIR" "$A" "$P/pelvis" "$P/${s}_mid" "$O" "$s" --midpoint
done
python scripts/trc_cross.py "$TSM_DIR" "$A" "$O" "$P/feet" "$P/front" "$P/back"
python scripts/trc_cross.py "$TSM_DIR" "$A" "$M" "$P/feet" "$P/front_mid" "$P/back_mid"
cp "$M/cross.csv" "$O/mid.csv"
python scripts/trc_arm_start.py "$TSM_DIR" "$A" "$P/feet" "$P/upper" "$O"
python scripts/trc_spine.py "$TSM_DIR" "$A" "$P/pelvis" "$P/spine" "$O"
python scripts/trc_ranges.py "$TSM_DIR" "$O" "$P/feet" "$P/upper" "$P/spine/centers" "$P/spine/arms"
for h in 1 0.5 0.25; do
  python scripts/trc_native.py "$TSM_DIR" "$DN_PROBE" "$P/feet" "$O" "$h" 5
  python scripts/trc_native.py "$TSM_DIR" "$DN_PROBE" "$P/upper" "$U" "$h" 5
done
python scripts/trc_capacity.py "$TSM_DIR" "$DN_PROBE" "$P/feet" "$O"
python scripts/trc_capacity.py "$TSM_DIR" "$DN_PROBE" "$P/upper" "$U"
for f in "$U"/*.csv; do cp "$f" "$O/arm_$(basename "$f")"; done
python scripts/trc_review.py "$O" > "$O/support.svg"
C="$M/constrained"
mkdir -p "$C"
python scripts/trc_spine.py "$TSM_DIR" "$A" "$P/pelvis" "$P/constrained" "$C" --constrained
python scripts/trc_ranges.py "$TSM_DIR" "$C" "$P/feet" "$P/upper" "$P/constrained/centers" "$P/constrained/arms"
python scripts/trc_capacity.py "$TSM_DIR" "$DN_PROBE" "$P/constrained/arms" "$C"
for f in "$C"/*.csv; do cp "$f" "$O/constrained_$(basename "$f")"; done
python scripts/trc_torque.py "$TSM_DIR" "$DN_PROBE" "$P/upper" "$O"
```
