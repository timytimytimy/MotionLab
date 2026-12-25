# 激活积分与肌力取样时刻

![激活与支撑](cpu-v47/activation.svg)

[36 个窗口的实测对照](cpu-v47/activation.csv)覆盖四种数值方案，物理步长 1、0.5、0.25 ms。每次从同一站姿连续执行全开、关断和按列从 0.05 到 0.95 的分级激励，各 10 ms。激烈输入只用于数值压力测试。

## 两个独立问题

1. 将 416 路 MuJoCo 和 20 路 OpenSim 的原生激活导数送入 SciPy DOP853，在每个指令断点重启，容差分别为 1e-11、1e-13。所有误差均为绝对激活差。该对照检验数值积分，不能验证激活方程的生理真实性。
2. 在相同指令下，left_half 与 split 都用两次半步 RK4。前者在计算肌力后推进两次激活，后者在肌力计算前后各推进半步。固定时间步长时两者应有相同的窗口末激活，区别在于驱动力用起点还是中点。关节和接触求解仍由原物理循环完成。未变更肌肉参数、求解器设置或支撑阈值。

1 ms 首窗口最大激活误差从欧拉的 0.0308968 降至整步 RK4 的 0.00004725。但三步长下支撑力极差从 2.06 N 增至 8.33 N。不能只用支撑力极差挑选激活积分器。

两种半步方案的九组末端激活误差摘要完全一致。1 ms 时仅改变取样时刻，首窗口双脚平均总支撑力从 883.22 N 变成 906.29 N，差 23.07 N。中点方案三个窗口的极差分别为 9.54、6.53、5.92 N，均未优于起点。说明激活数值误差和驱动力时序影响叠加，不能用中点方案宣称已解决接触。下一步拆分肌纤维、广义冲量、支撑冲量，并用更细时间步独立检验。

[Session](cpu-v46.md) 的 method 参数可选上述四种，默认保留 euler 以复现旧台架。尚未选择训练版本。17 项定向测试通过，含解析衰减、收敛阶、双半步时钟、肩带与原生接触。

```bash
mkdir -p out47
OPENBLAS_NUM_THREADS=1 python scripts/activation_check.py "$TSM_DIR" "$DN_PROBE" out47
python scripts/plot_activation.py out47/activation.csv > out47/activation.svg
diff -ru handbook/cpu-v47 out47
PYTHONPATH=scripts:tests python -m unittest test_activation_step test_combined_drive test_body_session test_excitation test_native
```
