# CPU 67 · 用原生逆动力学统一承重起点

![前向传力](cpu-v67/transfer.svg)

[CPU 66](cpu-v66.md)暴露静态与前向接触不一致。候选 loaded_start 在实际步长、椭圆摩擦锥和禁用原执行器配置下调用 mj_inverse，固定内部关节角与零速度、零加速度，仅解自由基座高度、横滚和俯仰，验证全部六个根残差。对齐后重算运动学与肌路，再做一次性静态募集。未锁定基座，未增加支撑弹簧，未覆盖原生接触。历史默认重置保留作对照，新入口只用于本实验。

- [1 ms 起点](cpu-v67/loaded_midpoint_1.csv)相对原拟合姿态提高 0.442 mm、横滚 −0.028°、俯仰 +0.294°。根所需补力从 49.89 N 降到 4.03e-11 N 以内，补矩从 11.39 N·m 降到 6e-12 N·m 以内。静态和前向均为 8 点。软接触最大深度 1.20 mm 未做人体软组织标定。仅证明根部平衡，不能推断所有关节静止。
- [差分](cpu-v67/delta.csv)每个步长只对比同一重置。18 个前 10 ms 横向响应均同号，最大增量误差 1.112 N，最大绝对力偏差 14.895 N。90–100 ms 最大增量误差 13.957 N。不同重置会重新分配肌肉及支撑，不能把两轮之差归为单一接触点效应。
- [逆动力学原值](cpu-v67/loaded_inverse_1.csv)另作对照。静止时所求切向支撑为零，但实际前向 10 ms 右脚已有 11.94 N 横向力。全身静态残差仍有 15.32，中点方案仍有 12.42。后者 [0.25 ms](cpu-v67/loaded_midpoint_0.25.csv) 的骨盆 100 ms 下降 8.98 mm。不能当作稳定站立、真实摩擦标定或专项动作验收。

```bash
set -e
mkdir -p out67
for ms in 1 0.5 0.25; do
  for mode in inverse fixed shear midpoint reserve; do
    python scripts/loaded_start.py "$TSM_DIR" "$DN_PROBE" out67 "$mode" "$ms"
  done
done
python scripts/transfer_summary.py out67 loaded
python scripts/transfer_plot.py out67 >out67/transfer.svg
PYTHONPATH=scripts:tests python -m unittest test_loaded_start -v
```
