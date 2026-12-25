# CPU 30 · 骨盆装配与腕部惯性

**结论**　现有肌长验收对整段刚体错位不敏感。腕部路径辅助体参与了惯量推断。两项均会影响负重解释，继续冻结 W0，单独验证改造分支。

## 装配对照

[历史 MyoTorso](https://github.com/MyoHub/myo_sim/tree/cd6efca02dfb4d6b72bfcfd0e4402ae9c1730408/back/assets) 与 ch9 默认位均给出骶骨低于骨盆 49 mm。当前三个骨网格哈希相同，两个原点重合。历史骨盆 116 个点现挂在骶骨，按旧偏移反变换，111 个误差低于 0.01 mm。余下为双侧腹直肌及右 IO1–3，参见[逐点](cpu-v30/anchors.csv)。这支持核查合并过程，但不能证明旧装配准确。现状、旧位、另一腰椎供体平移均有[网格相交](cpu-v30/geometry.csv)，需要独立骨标志配准。

仅平移骶骨及后代。[65 姿态](cpu-v30/shift.csv)下足跟不动、右手头状骨移 49 mm、质心移 27.007 mm，416 路肌长最大差 2.33e−11 mm 以下。另将中立模型整体绕世界 Y 轴倾斜，双手头状骨各放一半点负荷，比较两版合质心力矩并用雅可比复算。

|倾角|自重差 Nm|加 20 kg|加 100 kg|
|---|---:|---:|---:|
|0°|0.018|0.025|0.056|
|15°|5.761|8.242|18.165|
|30°|11.148|15.948|35.149|
|45°|15.774|22.567|49.737|
|60°|19.326|27.648|60.936|

[原始结果](cpu-v30/tilt.csv)是基座重力矩差。无地面接触，不能解释为腰椎负荷或真实深蹲。内部广义重力变化接近零。焊接根组 18.447 kg，暂不判定为重复计重。[DN 逐名核查](cpu-v30/mass.csv)取最后同名节点，比对局部量，另列 54 个中间节点，不能忽略其 54 g 和惯量。

## 腕部

参考 [MyoSuite 上游胸部辅助球修复](https://github.com/MyoHub/myo_sim/commit/88e6cd713c407de16b3e52251ae8f9117459f429)。当前没有 chest_r。对 354 和 416 分别清除引用中的绕行体质量，均只有月骨质量改变，但[结果不同](cpu-v30/guard.csv)。清点全部几何后发现两者都含每侧 [14 个非碰撞辅助体](cpu-v30/wrist.csv)，部分未被引用。每侧共 162.580 g，月骨所在刚体原重 163.758 g。仅去这些辅助质量使单手子树由 444.496 降至 281.916 g，不能视为合理人体值。

按密度 1000 kg/m³ 加总球柱、旋转张量及平行轴项，在无惯量下限的独立编译副本验证，[张量误差](cpu-v30/closure.csv) ≤1.53e−11 kg·m²，重用原生特征分解后 ≤1.36e−20。无下限副本不步进。[24 个刚体的 70 个主惯量](cpu-v30/floor.csv)被编译器抬升，另有手指直接写死同一数值。

[65 次压力对照](cpu-v30/motions.csv)沿用原下限，按腕、前臂、肘、肩单轴范围抽样后投影，不代表生理可达。几何与 site 位置、肌长逐值一致，速度与力臂差小于 3e−15，广义肌力差小于 2e−12。腕重力矩差峰值 0.0153 Nm，肩抬升原坐标 0.879 Nm，腕质量矩阵对角最大相对降幅 0.405%。不据此解释抓握失败。下一步逐指比对几何界与原始惯量，复核约束投影和接触响应。

## 复现

沿用 CPU 29 依赖及供体，另备上述提交 back/assets/myoTorso_{body,assets}.xml 与 meshes 下 r_pelvis、l_pelvis、sacrum 三个 STL，平放 OLD_TORSO 目录。脚本校验散列。自 model-training 运行

```bash
python scripts/pelvis_assembly.py "$MECHANICS_DIR" "$OLD_TORSO" out30
python scripts/pelvis_load.py "$MECHANICS_DIR" "$OLD_TORSO" out30
python scripts/wrist_mass.py out30
PYTHONPATH=scripts python -m unittest discover -s tests -p test_assembly.py -v
```
