# CPU 63 · 修正初值后重新采样与动量复核

![静态初始化的方向检查](cpu-v63/wm.svg)

[CPU 62](cpu-v62.md)的 static 同时改变募集与纤维。沿用 [CPU 61](cpu-v61.md) 的随机种子和网络，重新生成输入，不能当作完全相同动作的单因素实验。三条轨迹各 320 ms，同一站立姿态。第三条只隔离兴奋随机种子。

- [梯度](cpu-v63/stability.csv)在 1、0.5、0.25 ms 以及 1 ms 扰动减半时，16 个物理方向均保持同号，网络只对 8 个。臀大肌 80 ms 冲量导数从 −0.208 到 −0.700，方向稳定不意味着幅值收敛。接触点切换仍可能引起非光滑响应。
- [32 步](cpu-v63/centered.csv)根位置误差 2.72 mm，转轴 0.0266 rad，滑轴 15.18 mm。最大单脚累计冲量误差 0.758 N·s，训练均值基线为 0.505。没有超过简单基线。
- [每 10 ms 动量](cpu-v63/momentum.csv)用 MuJoCo 全身质心雅可比与子树速度两条路径交叉核对。孤立人体无其他外力时，支撑冲量应等于竖直动量增量减重力冲量。物理回放与该推算的绝对残差均值 0.000523 N·s，模型两种输出之间为 0.08228。以物理冲量为真值，直接预测误差均值 0.12224，模型状态反推 0.09833。反推只给双侧之和，不能代替逐脚监督或修改仿真真值。
- [67 模块 242 项](cpu-v63/regression.csv)为分进程测试合计。通过软件测试不代表 WM 或人体过关。

下一步先覆盖多个物理可行起点和不同接触状态。对照真实微扰与自动微分，保留动量残差与简单基线，禁止把此单起点试验用于策略学习。

## 复现

使用新的 PRIVATE 目录。设 ML_FIBER_START=static 并导出，out=out63，按 CPU 61 从创建目录起执行，跳过仅针对旧基准的 wm_probe 循环。之后执行以下命令。

```bash
set -e
export ML_FIBER_START=static
for g in quadriceps glutes calf shoulder; do
  for pair in "0.5 0.001" "0.25 0.001" "1 0.0005"; do
    read -r ms h <<< "$pair"
    python scripts/wm_stability.py "$PRIVATE" "$out" "$TSM_DIR" "$DN_PROBE" "$g" "$ms" "$h"
  done
done
python scripts/wm_stability.py "$out"
python scripts/wm_momentum.py "$TSM_DIR" "$DN_PROBE" "$PRIVATE" "$out"
PYTHONPATH=scripts:tests python -m unittest test_wm_balance -v
```
