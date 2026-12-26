# CPU 130 · 无杠深蹲底部的静态平衡与原生自由响应

[总验收](pre-rl-review.md) · [99 模块 334 项回归](cpu-v130/regression.csv) · [验收输出](cpu-v130/review.json)

**五次都有全身静态解，十五次自由响应均越界。训练重置不通过。** 同一人的五次动作不能代表五种力量举变体。按 [CPU 127](cpu-v127.md) 选取第 240、654、1080、1496、1911 帧。原始光学数据来自 [Capital University of Physical Education and Sports](https://zenodo.org/records/18399031)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。本文为拟合、调整初态和仿真后的派生统计。手指、肩带内部自由度与肌力并非实测。所有中间包保持 allow_training=False。

![五次骨盆下沉和从属平移偏差](cpu-v130/reset.svg)

## 先修可重复性

[加载顺序对照](cpu-v130/registry.csv)发现，先加载手臂时 OpenSim 全局 Thelen 默认值的六项中五项改变。中立位 LTpT_T12_l 同一输入算出的力从 0.670935 N 到 0.690730 N。腰椎文件读取前临时注册构造器默认实例，finally 恢复原注册项，隔离后复得 0.670935 N。限定独立单线程进程，Python 锁不能隔离其他库的并发操作。该检查固定解释方式，不证明供体参数符合本人体。

## 恢复缺失驱动与静态回算

沿用 [CPU 129](cpu-v129.md) 的 358 路宿主、22 路肩带和 40 路伸肌。双手各接入 APB、FPB、ADPt、ADPo 的原有路径与力长力速参数，右侧来源镜像到左侧。使用 [MS-Human-700 固定版本](https://github.com/LNSGroup/MS-Human-700/tree/2d686957aefd5739cf4d2859a6acfd94c8f84400) 的 Muscle/Muscle_Arm_Hand_r.xml，核对本地 ms-muscle.xml 摘要及顶层默认类。以三个速度对照 MuJoCo 原生执行器。428 路仅为候选，旧权重不得按下标直接套用。

[同姿态消融](cpu-v130/relax.csv)中每指四轴取 127 个 Sobol 样本，检查主动列互不共享，再选择可行解。每侧拇指可行数从 0 到 97。这是有限样本，不能推断真实握力。五次中两次需改变胸锁和肩锁角，最大 0.353°，盂肱反解保持上臂方向。之后整体平衡另有 0.63–1.20° 根旋转。去掉八路后，同姿态仍有约 0.025 N·m 缺口。

[全身回算](cpu-v130/static.csv)在摩擦圆内接菱形中满足自由基六式及全部 84 条独立关节等式，最小化肌腱力可用区间的峰值占比。逐通道反解激活再同步非线性回算，肌力最大误差 3.56e-8 N，关节最大残差 1.95e-9 N·m。各次最高激活 0.818–0.993，部分通道余量很小。

## 为什么静态解放开后会动

[三档步长](cpu-v130/dynamic.csv)共 3500 步，零速起步，固定激活，逐步更新纤维，不跟踪姿态、不回放地面力、不增加关节锁。0.25、0.5、1 ms 下 100 ms 后均下沉 10.41–11.03 mm。每次双膝从属平移越界，部分踝也越界。[每 10 ms 抽样](cpu-v130/trace.csv)的根位移为步末，力与曲线偏差为步初。供体按 18 个单位速度计算 40 路力臂，每步检查虚功，每 50 步对照直接力臂。[独立逐步直接计算](cpu-v130/direct.csv)的 1000 步在 CSV 输出精度内位移、支撑和越界记录一致。

1. [足底切向力](cpu-v130/shear.csv)在放宽到外接方形后，按各接触点切向力无穷范数之和求下界，五次为 119.91–133.72 N。仅给法向力，优化所有肌力后仍差 15.93–19.62 N·m。原生零速零加速度反算切向力为零。正向首步已产生 207–262 N，力的方向与分布仍有影响。[NoSlip 对照](cpu-v130/slip.csv)单独启用 20 次迭代，五次峰值切向速度都下降，下沉反而多 0.035–0.078 mm。保留原配置。
2. [双膝反力](cpu-v130/reaction.csv)用完整广义力减去肌力和地面力，按原生等式雅可比转置解回被投影消去的反力。核验满行秩、雅可比乘独立速度基接近零和完整残差小于 6e-12。当前解中两侧 knee_angle_translation2 的反力绝对值为 3.61–6.81 kN。即使重新分配全部肌力、允许其他等式自由承载、摩擦圆扩大到外接方形，每次左右较大值的下界仍为 3.66–4.36 kN，原始和对偶解均复核。原生在精确曲线、零速、零加速度反算时该项接近零。该量是模型坐标的约束反力，不能当作实测膝关节接触力。

下一关先核对源模型膝平移曲线导数、力臂和反力分项，用独立坐标动力学作对照，再测承重起步和卸载。不能把反力注入人体、修改关节刚度或逐帧覆写位置。上述证据证明该静态解不等于原生平衡，尚未分离各机制对下沉的因果贡献。固定激活下的平衡技能仍归 RL。

## 复验

执行目录 model-training。沿用 CPU 127 的 P、TSM_DIR、DN_PROBE。H、S、D、REF 指向四个新私有目录，O 指向新统计目录。

```bash
set -eu
U="$P/upper"
mkdir -p "$H" "$S" "$D" "$REF" "$O"
python scripts/trc_defaults.py "$TSM_DIR" "$O"
python scripts/trc_relax.py "$TSM_DIR" "$DN_PROBE" "$U" "$H" "$O"
python scripts/trc_static.py "$TSM_DIR" "$DN_PROBE" "$U" "$H" "$S" "$O"
for k in shear reaction slip; do
  python "scripts/trc_$k.py" "$TSM_DIR" "$DN_PROBE" "$U" "$S" "$O"
done
python scripts/trc_dynamic.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" "$D" 100 5 0.5 1 0.25
python scripts/trc_dynamic.py "$TSM_DIR" "$DN_PROBE" "$U" "$S" "$REF" 100 5 0.5 --direct
python scripts/trc_report.py "$D" "$O" "$REF"
```
