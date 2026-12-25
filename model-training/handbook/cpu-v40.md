# CPU 40 · 436 路同钟控制与肩胛双侧响应

[416 路基准](cpu-v39.md)与肩带 20 路共同接收每 10 ms 一条的按名称排列的激励。基础通道继续使用原 MuJoCo 激活动力学。新增通道使用各自 OpenSim Millard 肌肉的 activation model、激活下限和现有纤维状态。脉冲时不重新求静力平衡。输入没有修改几何、接触、肌力或关节限位。原 354 路预训练策略不能直接输出 436 路。

## 验证

- 单测对 20 路分别输入不同的值，用 OpenSim 模型级 setControls 和 getActivationDerivative 计算独立的单步对照，误差小于 1e-14。显式检查控制读回。若在设置状态后直接逐肌写 excitation 而未正确处理控制缓存，曾出现读回全零，因此不能只看写入调用是否成功。
- 30 ms 浮基原生回放，前 10 ms 保持联合募集，中间 10 ms 仅改变右或左 TrapeziusScapula_M，最后恢复原输入。逆序输入，保持组姿态与无指令版本逐值一致。两种脉冲的激活差均只在指定通道，416 路均保持。第一次广义力矩变化只出现在对应侧。
- 下表取右侧脉冲与保持组的差。力矩按同侧两条胸锁和三条肩锁坐标的施加广义力差取二范数，不是肩关节合力矩。肩胛转角按相对躯干的旋转矩阵求差，位移为骨体系原点在躯干系的变化。各指标独立取峰值。

|步长|首次力矩变化|右肩胛角差|左肩胛角差|右肩胛位移|左肩胛位移|
|---|---:|---:|---:|---:|---:|
|[1 ms](cpu-v40/shoulder_1.csv)|11 ms|0.431°|0.389°|1.085 mm|0.883 mm|
|[0.5 ms](cpu-v40/shoulder_0.5.csv)|10.5 ms|0.410°|0.373°|1.044 mm|0.847 mm|
|[0.25 ms](cpu-v40/shoulder_0.25.csv)|10.25 ms|0.401°|0.365°|1.026 mm|0.832 mm|

对侧肩胛运动明显，但不能归为直接指令泄漏。还需分解躯干惯性、耦合反力和后续肌肉力矩，复核肩带几何及主动稳定余量。这里只证实激励可传递。20 路单步均核对，动态单路只做左右各一条。当前为开环台架，不是可训练的闭环环境。

## 复现

沿用 CPU 39 环境与私有数据，TSM_DIR 指向同一份肩带供体所在目录。每个模块用独立进程，日志目录必须是新建的私有空目录。最小步长并行回放曾被系统中止，已单独复跑，建议串行。只保留[逐模块通过数](cpu-v40/regression.csv)，不收集测试日志、权重和轨迹。统计脚本拒绝缺项、空日志、跳过、失败、零测试和重复汇总。回归并不代替物理签收。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="model-training/scripts:model-training/tests:${PYTHONPATH:-}"
D=model-training/scripts
L=$(mktemp -d)
mkdir -p out40
for ms in 1 0.5 0.25; do
  python "$D/shoulder_pulse.py" "$MECHANICS_DIR" "$DN_PROBE" out40 "$ms"
done
for p in model-training/tests/test*.py; do
  n=$(basename "$p" .py)
  python -m unittest "$n" -v >"$L/$n" 2>&1
done
python "$D/regression_receipt.py" "$L" > out40/regression.csv
diff -ru model-training/handbook/cpu-v40 out40
```
