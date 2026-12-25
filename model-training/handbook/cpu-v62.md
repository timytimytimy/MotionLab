# CPU 62 · 臀大肌为什么不响应

![双向替换实验](cpu-v62/fiber.svg)

[逐路核对](cpu-v62/init.csv)发现，旧初始化从最佳长度开始固定跑 250 个 1 ms 步。低激活下肌腱松弛，短时间内并未达到平衡。147 路纤维差超过 1 mm，最大为左背阔肌 LAT2 的 82.49 mm。臀大肌六束平均从 156.99 mm 改为 132.59 mm。没有改变最大肌力、肌腱松弛长度、接触、关节或阻尼。

候选方案在纤维下界与几何上界之间二分求原隐式步的不动点，保留刚性分支。再单独读取原曲线，在零速下按肌腱力减去主动与被动纤维力的羽状角投影复核。404 路弹性肌腱最大绝对残差从 21.09 N 降到 6.20e-9 N。12 路刚性肌腱不套用此式。无下界命中，0.25 ms 再步进最大漂移 7.94e-12 mm。该复核共享原力学曲线，不能代替外部生物力学校准，也未证明所有姿态下解唯一。

沿用 CPU 61 第三组指令，首步对六束等权归一化方向施加 ±0.001。每组分别模拟 80 ms。只修六束恢复响应，只修其余 410 路仍为零。全量只修末次求解时初始激活逐项不变。连同募集一起重算时最大激活变化 0.0374。1 ms 下只修六束的 10 ms 冲量导数为 +1.935，80 ms 累计值为 −1.334。不能用固定正号作奖励。

历史接口默认 legacy 仅供旧证据复现。新实验显式指定 Session 的 fiber_start 为 static。final 及局部替换只作归因。初始化方式纳入检查点标识。禁止混用重置数据。尚需复测其他起点、力矩可行性、接触及受载运动。

```bash
set -e
mkdir -p out62
python scripts/fiber_start.py "$TSM_DIR" "$DN_PROBE" out62
for mode in legacy only except final static; do
  for ms in 1 0.5 0.25; do
    python scripts/glute_response.py "$TSM_DIR" "$DN_PROBE" "$PRIVATE" out62 "$mode" "$ms"
  done
done
python scripts/fiber_plot.py out62 >out62/fiber.svg
PYTHONPATH=scripts:tests python -m unittest test_fiber_fixedpoint -v
```
