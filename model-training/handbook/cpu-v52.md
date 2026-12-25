# 手指静态标定与原生接触系数换算

参照 [MuJoCo 3.6 模型文档](https://mujoco.readthedocs.io/en/3.6.0/modeling.html#solver-parameters)及[同版求解源码](https://github.com/google-deepmind/mujoco/blob/3.6.0/src/engine/engine_core_constraint.c)。仅处理单点、正法向、无切向耦合场景。不接管接触求解。

## 线性定律的解析验证

取正的压入量 x、闭合速度 v 和法向广义加速度项 a = −J qacc。这里的 a 不包括 −J̇ qvel，不能无条件当作几何压入二阶导数。法向作用力 F = max(0, Kx + Cv + Ma)。M 为求解器加速度项的等效系数，不能解释成实测组织质量。

给定正的 diagApprox D，选常数阻抗 d = MD/(1+MD)，于是 R = D(1−d)/d = 1/M。直接格式 solref 两项为 −Kd/M 和 −Cd/M。拒绝会触及求解器截断的输入。在零重力单轴球面与平面接触中 D 按引擎实际值读取，不能直接假设为物体质量倒数。[40 例](cpu-v52/normal.csv)包括原生默认值对照。合成标准 K=1000 N/m、C=4 N·s/m、M=0.02 kg，四种质量从 0.05 到 50 kg，全程不改质量和参考权重。20 个换算样例对照逆动力学力及前向加速度，覆盖卸载失接触。2 mm 静止压入均为 2 N，释放后的加速度仍按质量变化。

## 独立检查与失败范围

使用[CPU45 数据](cpu-v45.md)，只用于 3.8 mm 平头静态台架。以下误差按实际可评估样本合并。改变材料定律时使用几何相切零点，去除压头和目标胶囊的数值 margin。原始组仍保留原始 margin，故差值不能全归因于刚度。公开数据没有确定速度和加速度系数。

- [留出实验](cpu-v52/holdout.csv)以其余测量点的单调分段三次插值预测。仅在测量范围内计算。逐指留出单个力级时 16/24 可测，RMSE 0.039 N，过原点线性基线 0.985 N。整指留出时只用其他三指的平均位移曲线，17/24 可测，RMSE 1.491 N，劣于线性 1.344 N。所有测点来自同一组受试者，未实现按人留出。每点由预测力取割线刚度送入独立逆解，只用来核对单位换算，不能作为运行中的接触模型。
- [固定参数对照](cpu-v52/anchor.csv)只取每指 1 N 和 6 N 对应的位移。用高端割线刚度确定直接格式，以低端的刚度比反解起始阻抗。沿用原生中点 0.5、幂 2 的形状，沿用原宿主末端速度与加速度项作静态占位。每指每配置只设置一次，整段不再修改。端点复现不计成绩。原宿主 2–5 N 共 16 个中间点的 RMSE 为 0.629 N。四种惯量组合中间点均有正偏，说明只匹配两端不能消除整条曲线的惯性依赖。
- 以上两种留出的已知数据量不同。没有将插值表现当作固定参数模型成绩。禁止从小压头外推到 29 mm 杠、足底或高速碰撞。未修改训练默认接触。下一步需要不同加载面积与速度的独立证据，以及有切向力、多点接触的回测。

## 复现

沿用 CPU45 的 PAPER。10 项相关测试通过。

```bash
mkdir -p out52
python scripts/normal_material.py out52
python scripts/probe_material.py "$PAPER" out52
python scripts/impedance_curve.py "$PAPER" out52
diff -ru handbook/cpu-v52 out52
PYTHONPATH=scripts:tests python -m unittest test_normal_material test_probe_mp test_pad_depth
```
