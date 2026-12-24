## P0–P2 验收

先用 Python OpenSim 原生 PinJoint 链验证刚性骨长、肩带末端闭合与转动方向。检验预备、承压、恢复和深屈时不同控制量。浏览器回代对照各关节位置误差上限 0.1 mm，手杠约束和旧测试维持原限值。独立腹腔压力回代误差 <0.001 kPa，显示形变与驱动单调，验证几何和等效力，不视作个体生理测量。

### 方法与复现

在仓库根目录安装前端依赖，使用含 OpenSim 4.6、NumPy 和 SciPy 的 Python 环境。

```sh
node experiments/stack/poses.mjs > /tmp/stack-input.json
python experiments/stack/reference.py < /tmp/stack-input.json > /tmp/stack-output.json
node experiments/stack/check.mjs < /tmp/stack-output.json
node --test tests/stack.test.mjs
```

- P0 使用模型绑定骨长和五段矢状面转角，约束髋中心到肩带的向量。Python 优化后在 OpenSim 六刚体链回代。前端使用离线角度表和雅可比投影，复用现有本地 WASM 募集管线。脊柱投影本身运行在 JS。
- P1 由骨盆、胸廓和头部的朝向表达三腔对位。中立参考取决于动作进度。三个角是模型参考轴相对竖直方向的角度，不能当作影像学角度。改变曲度时保留上胸端朝向和双手位置。
- P2 在原有体积约束下计算腹壁、膈肌和盆底等效驱动。Python 用独立矩阵求解压力，用三条理想化 OpenSim 路径核对行程。显示行程为归一化驱动分别乘 12、24、8 mm，再加弹性位移。腹横肌沿用原网格，膈肌和盆底使用参数曲面。预紧控制同时缩放三项驱动或目标压力，退出透视恢复默认值。

高杠、低杠、传统硬拉和相扑硬拉各 101 帧。默认曲线控制点最大差 0.01635 mm 以内，9 组腹腔工况压力差小于 1e-12 kPa。以上验证针对同一假设下的数值一致性。曲度先验和行程未经个体影像标定，腹壁环向力不能解读为单侧腹横肌张力。曲度对照暂不改变外部力臂，也未求解椎间载荷。
