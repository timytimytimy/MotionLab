# CPU 22 · DAS3 肩带替代方案的独立复核

[主线](../README.md) · [上一轮](cpu-v21.md) · [固定版源码](https://github.com/dasproject/DAS3/tree/d6f2ff0d49ada37bd6c3c1edbacc101ea8d9af92/model)

## 选择与边界

[原项目说明](https://github.com/dasproject/DAS3/blob/d6f2ff0d49ada37bd6c3c1edbacc101ea8d9af92/README.md)注明该分支为 OpenSim 4 移植中的版本。[另一份可视化模型](https://github.com/AbdnBiomechEng/arm-model)也明确提示不可直接用于肩胛动态仿真。参考 [DSEM 主动控制研究](https://doi.org/10.1007/s10439-025-03915-8)，核查柔性接触思路。单独读取 OpenSim 模型会漏掉外置的被动力。这里读取原始 XML，按同一提交的 das3_readosim.m 和 build/das3.al 复算两个投影点的接触力及锥状韧带力，未调用 MATLAB/MEX，也未复现完整 DAS3 求解器。仅供体右侧，不改变宿主。

## 肩胛能否独立运动

锁定肱骨相对胸廓的位置及方向，胸锁、肩锁、盂肱各三轴。取默认姿势、只改 GH_z 至 15–75° 的五个姿势和原坐标范围内随机六个姿势。后六个是压力测试，未认定为生理可达。下表来自[72 个条件](cpu-v22/mobility.csv)，12 个姿势的局部秩结果一致。双点指肩胛冈内侧与下角附近的胸廓投影点。固定法向仅用于反事实。

| 固定法向数 | 胸锁轴转开放时零空间维数 | 关闭时维数 | 两种情况下的肩胛实际运动秩 |
|---|---:|---:|---:|
| 0 | 3 | 2 | 2 |
| 1 | 2 | 1 | 1 |
| 2 | 1 | 0 | 0 |

锁骨的额外自旋没有增加肩胛刚体的独立运动。双点法向都硬锁后，即使能调整关节角也不再有局部肩胛运动。软接触需要验证形变与载荷。不能用两条等式假装通过。

## 为什么拒绝直接搬用原力学

原模型锥状韧带参考长度 17.4 mm。肩锁三轴共心，在锁骨系内用 YZX 旋转求附着点距离，并用 32 个随机姿势与 OpenSim 比较。将三维范围各分成 n 等份，网格中心最小长度给出上界。任一角度的距离导数绝对值不超过肩胛插入点到肩锁中心的距离，乘各维半格宽度后相加，从上界扣除得到保守下界。[三档网格](cpu-v22/bracket.csv)中 n=128 时最短长度在 24.160–24.621 mm 之间。按源码平滑力长式，整个标称范围内张力至少约 544 N。该数值只描述这组文件的组合，不能据此推断真人韧带，也不能断言所有 DAS3 版本有相同问题。

另从原 XML 编译只有 9 个转轴的 MuJoCo 运动链，虚拟惯量仅用于编译，不执行积分。用点雅可比直接计算接触和韧带矩，对照 OpenSim 两点间距与椭球函数差分得到的虚功。[12 个姿势](cpu-v22/work.csv)最大位置差小于 1e-10 m，广义力矩差小于 1e-5 N·m。两套算法共同依赖同一附着数据，不能代替外部测量。

[138 路肌束筛查](cpu-v22/capacity.csv)以两档差分计算长度梯度，OpenSim 平衡后 0.01 和 1 激活的腱力为端点。min_increment 是在两个肩胛可见切向方向上，另一投影保持零时四个有向增量容量的最小值，不代表完整平衡。加入重力、双点和韧带后，九轴有界静态残差在 109–1135 N·m 左右。这里只比较列明的力项，不含关节限位和额外被动力，肘及前臂固定。不能把这个残差解释为人的实际负荷。不得调松韧带、缩放刚度或关闭接触换取通过。

## 复现

沿用 CPU 21 Python 环境。源模型取自上游，脚本核验 SHA-256。仓库仅保存验证脚本及统计。

```bash
set -eu
D=model-training/scripts
W=$(mktemp -d)
curl -fL https://raw.githubusercontent.com/dasproject/DAS3/d6f2ff0d49ada37bd6c3c1edbacc101ea8d9af92/model/das3.osim -o "$W/das3.osim"
export MECHANICS_DIR="$W" OPENBLAS_NUM_THREADS=1
for script in das_source das_work das_capacity; do
  python "$D/$script.py" "$W/das3.osim" "$W"
done
PYTHONPATH="$D" python -m unittest discover -s model-training/tests -p test_das.py -v
```
