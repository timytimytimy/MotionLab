# 支撑冲量与全身动量

对[上轮](cpu-v47.md)的相同激活积分、不同取样时刻做五档步长复测。[30 行结果](cpu-v48/impulse.csv)覆盖三个 10 ms 窗口。

| 步长 ms | 起点首窗 N | 中点首窗 N | 差 N |
|---:|---:|---:|---:|
|1|883.220|906.287|23.068|
|0.5|889.094|899.938|10.845|
|0.25|891.552|896.747|5.195|
|0.125|892.661|895.195|2.534|
|0.0625|893.183|894.433|1.250|

1 ms 时两种方案的支撑冲量差为 0.230675 N·s，全身竖直动量变化差为 0.230406 N·s。差异主要来自驱动力时序对模拟运动的影响。右膝主坐标上的外加肌肉广义冲量从 −0.56231 到 −0.60508 N·m·s，仅作时序诊断，未折算从属轴。更细步长使差距缩小，不能据此签收任一方案。

## 独立检查

每子步用接触坐标变换复算地面冲量，按双足统计再核对。用子树质心雅可比及子树速度两条路径复算动量。步后在独立数据对象上从新姿态重算运动学，避免混用上一步雅可比。记 J 为质量乘质心雅可比，v 为广义速度，b 为平动根的偏置力，W 为重力，G 为地面反力，U 为根部施加与被动力，h 为物理步长。逐步核对

```text
Δp − h(G+W) = hU + h(Ja+b−G−U) + J(Δv−ha) + [(J_new−J)v_new−h(b+W)]
```

四项依次为额外根力、加速度方程残差、速度更新修正和姿态变化项。竖直方向未见额外根力，加速度方程残差每窗小于 2e−9 N·s。剩余偏差主要在姿态变化项，1 ms 中点方案第三窗为 0.0220 N·s。未改写速度或施加补偿。只检查自由站立平动，不覆盖角动量、自由杠或能量。

## 复现

```bash
mkdir -p out48
for h in 1 0.5 0.25 0.125 0.0625; do
  for method in left_half split; do
    OPENBLAS_NUM_THREADS=1 python scripts/impulse_audit.py "$TSM_DIR" "$DN_PROBE" out48 "$h" "$method"
  done
done
python scripts/impulse_summary.py out48 | diff handbook/cpu-v48/impulse.csv -
PYTHONPATH=scripts python -m unittest discover -s tests -p test_impulse_audit.py
```
