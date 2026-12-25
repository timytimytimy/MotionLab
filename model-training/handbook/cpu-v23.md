# CPU 23 · 原生接触、恢复与腕膝做功

[进度](../PROGRESS.md) · [物理环境](03-body.md)

## 10 ms 控制窗内发生了什么

![末子步与时间均值的最大差值](cpu-v23/windows.svg)

[21 次台架](cpu-v23/windows.csv)将 10 kg 短杠从七档高度释放，500 ms 内逐子步读 MuJoCo 接触。100 mm、0.25 ms 档竖直冲量为 49.05 N·s，末帧抽样仅约 46.04 N·s。所有试验按动量变化和重力独立核算，绝对误差小于 3e−12 N·s。最大单窗差 562.27 N，随落高非单调，受碰撞时刻相对采样窗位置影响。

contact_ports 按几何对分组，接触系转世界系，统一受力方向和固定力矩原点，含直接力偶及力臂项。记录冲量、平均六维力和子步峰值。[偏心载荷](cpu-v23/offset.csv) 98.1 N 下 Mx、My 为 −8.829、−16.677 N·m，水平面 COP 为 (0.17, −0.09) m。只验证读数，摩擦、材料和人体接触参数仍需独立实测。

[五条训练片段](cpu-v23/replay.json)各跑 100 步。原 5 子步批调用与拆分记录的轨迹一致。第 50 步恢复积分状态、上一动作、观测状态和帧索引，续跑 50 步，最终积分状态逐位一致。四路足部读数末帧与均值平均绝对差 16.22 N，最大 524.44 N。保留 W0 原输入，新增汇总供物理诊断。尚未覆盖跨进程采样器、优化器和随机流恢复。

## 约束做功

CPU 14 历史姿态与激活，416+20 路。三个步长下每档 501 个 qpos 快照与原回放逐元素相同。按每行求解力乘以约束相对速度再积分，另用同一雅可比配合步前后平均速度复核。

| 步长 | 18 行步前净功 | 局部消元 |
|---|---:|---|
| [1 ms](cpu-v23/work1.csv) | −1.21374 J | [复核](cpu-v23/local1.csv) |
| [0.5 ms](cpu-v23/work0.5.csv) | −1.21361 J | [复核](cpu-v23/local0.5.csv) |
| [0.25 ms](cpu-v23/work0.25.csv) | −1.21355 J | [复核](cpu-v23/local0.25.csv) |

腕仅约 −0.011 J。不能由这个量断言永久能量损失。每 10 ms 和末子步冻结其余反力，剔除目标等式反力，按源样条导数和二阶项构造切空间质量矩阵及加速度偏置，用独立 KKT 方程核验。初始腕、膝主坐标加速度差约 48.62、0.58 rad/s²。理想切向速度上零功属于代数性质。下一步须让接触、限位、摩擦与新惯性共同演化并重新比较轨迹，不能据此签收或逐步覆盖 qpos。

## 复现

使用 [CPU 20](cpu-v20.md) 的上游包、权重与同序五条本地训练文件，依次作为位置参数。按 CPU 14 构建 DN_PROBE。仓库根执行，W 指向本地临时目录。

```bash
export PYTHONPATH=model-training/scripts:$PYTHONPATH OPENBLAS_NUM_THREADS=1
mkdir -p "$W/out"
python model-training/scripts/port_check.py "$W/out"
python model-training/scripts/port_replay.py "$W0_WEIGHTS" "$@" > "$W/out/replay.json"
for t in 1 0.5 0.25; do
  python model-training/scripts/native_pair.py donors "$DN_PROBE" "$t" > "$W/pair14_$t"
  python model-training/scripts/coupling_work.py donors "$DN_PROBE" "$W/out" "$t" "$W/pair14_$t"
done
python -m unittest discover -s model-training/tests -p test_ports.py
```
