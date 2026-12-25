# CPU 28 · 腹直肌与腰髂肋肌路径的几何和做功

[轨迹](cpu-v28/trace.csv) · [骨面扫描](cpu-v28/paths.csv) · [失败姿态](cpu-v28/spine.csv)

![右腹直肌，控制变量下的实际仿真输出](cpu-v28/trace.svg)

## 先验证原始反例

CPU 26 中两个腹直肌、三个腰髂肋肌窗口分别沿原线段每秒走 0.05 个线段长度，切换前后各 100 ms。按原坐标重建速度，MuJoCo 返回路径长度及瞬时速度。按名称交给 416 路 DiffNeuSim 纤维台架，固定激活 0.3，起点静置迭代 500 次。无外加关节力，不拟合肌力。运动是规定输入，未做动力学闭环。右腹直肌结果如下。

| 步长 | 原峰值 N | 候选峰值 N | 原做功差 J | 候选做功差绝对值 J |
|---|---:|---:|---:|---:|
| [1 ms](cpu-v28/work.001.csv) | 285.39 | 65.55 | 3.668 | 5.21e−12 以下 |
| [0.5 ms](cpu-v28/work.0005.csv) | 443.73 | 65.55 | 5.350 | 1.29e−12 以下 |
| [0.25 ms](cpu-v28/work.00025.csv) | 719.22 | 65.55 | 8.278 | 3.04e−13 以下 |

原路径沿用 CPU 25 六路无指定侧，腹直肌仍用胸廓圆柱。比较梯形积分的 ∫F dL 与 ∫F v dt，正方向为肌腱单元伸长。切换时位置相差约 21 mm，速度积分没有相应变化，时间步缩小后张力跳变反而增大。差值只诊断传动不连续，不能当作人体组织实际耗散。候选改变了姿态对应长度，峰值变小本身不能证明正确。

## 候选与否决

保留原始附着、关节范围、惯量、肌力和长度参数。原地编译副本，不修改上游模型。

- 腰髂肋肌六路试验直连。端点都在骶骨与腰椎上，移去随胸廓旋转的圆柱后，独立胸腰交界三轴直接力臂归零。2,049 个姿态、每侧每路均未检测到与所查 21 片骨网格的交叉，仍需独立姿态、软组织几何和真实力臂验证。
- 独立 RT-model 的两条腹直肌没有 PathWrap。[直连](cpu-v28/direct.csv)与原胸廓圆柱都在右 32、左 39 个姿态穿过腰椎或骨盆网格。[单个腹部引导点](cpu-v28/abdomen.csv)消除了这些交叉，但右侧沿路径从上端至最远肋骨交点仍达 80.63 mm。
- [五段腰椎引导](cpu-v28/segment.csv)在中立位取原始两点连线与各腰椎原点等高平面的交点，转成各椎局部固定点。MuJoCo 原生空间肌腱负责长度及力臂。它是几何假设，不能解释成腹直肌实际附着在腰椎。中立位 416 路长度不变。开发序列和[新种子](cpu-v28/heldout.csv)各 2,048 个随机姿态加中立位，均无腰椎或骨盆交叉，六轴长度导数抽查最大误差小于 5.1e−10 m/rad。左侧仍有距离上端 12.74 mm 的肋骨交点。相交距离不是穿透深度。左侧中立位自上端起有 0.245、1.530、10.330 mm 三个交点，右侧只有 0.245 mm 一个，不能按左右镜像自行抹除。

原生网格双向射线，圆柱路径按切线与螺旋展开，2 mm 与 1 mm 分段结果一致。另用独立双面三角形求交核验中立和第 19 姿态的八路直线。网格是显示模型，未证明闭合或个体适配。筛查未覆盖软组织厚度。下一步须复核肋骨网格、胸廓侧附着与引导点的骨段归属，再查力臂、静态和闭环负荷。未更换默认训练资产。

## 复现

沿用 CPU 26 供体包、CPU 15 的 DN_PROBE。W 为临时目录。

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=model-training/scripts:$PYTHONPATH MECHANICS_DIR=donors
mkdir -p "$W/out" "$W/heldout"
for t in .002 .001; do python model-training/scripts/trunk_paths.py donors "$W/$t" "$t"; done
diff -r "$W/.002" "$W/.001"
for k in direct abdomen segment; do python model-training/scripts/rect_guides.py donors "$W/out" "$k"; done
python model-training/scripts/rect_guides.py donors "$W/heldout" segment 2801
for t in .001 .0005 .00025; do
  python model-training/scripts/trunk_witness.py donors "$DN_PROBE" model-training/handbook/cpu-v26/candidate.csv "$W/out" "$t"
done
python -m unittest discover -s model-training/tests -p test_trunk_paths.py
```
