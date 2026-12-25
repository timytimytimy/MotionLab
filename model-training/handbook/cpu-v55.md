# CPU 55 · 双手预握与肩胛骨联合几何检查

**勘误**　原文将宿主的肩旋转范围误称为源模型范围。[按共同角域重算](cpu-v105.md)后只有七组取得几何解。下文八组仅保留作历史复现。

**八组后侧几何解可复现。仍未证明能承重。** 这是同一人体的四组肩带输入 × 两个截面。没有把 T2、T4 直接标成高低杠，也没有把头状骨上的预握坐标当作抓稳。胸前 T7 仅作定位对照。

![回放比较](cpu-v55/reach.svg)

## 发现与处理

- 从两侧独立手部夹具移入预握线段，在头状骨系记录两端，保留腕部耦合。取左右中心间隔 780 mm 作工程探针，绝非个体处方。双臂各调七个坐标，按当时的宿主范围求解。锁住与放开抬臂的[两组结果](cpu-v55/reach.csv)说明，固定胸锁和肩锁输入后，随抬臂变化的补偿旋转仍能改变肩胛姿态。必须在最终姿态重算骨杠距离。
- [分别定位](cpu-v55/reset_replay.csv)在 60° 输入、T2 出现近 79 mm 手部偏差，双侧第二掌骨顶点越界超过 14 mm。[从同一高度的上一组初始化并向外投影](cpu-v55/continuation_replay.csv)消除了该例掌骨穿透，最大手部偏差仍达 4.02 mm。迭代耗尽及极小负间隙均保留。
- 用 SciPy SLSQP 同时求 14 个角和一个共同杠位。每手限制一个三维端点及另一端的两个横截面坐标。复验重算完整双端点，避免方向翻转。肩胛凸包最近点对杠轴的距离导数由 MuJoCo 点雅可比投影。目标为相对初值的坐标平方改变量，单位用 rad 和 m，仅选择局部几何解。[只限制不相交](cpu-v55/joint_replay.csv)会留下最大 20.97 mm 间隙。
- [双侧相切对照](cpu-v55/tangent.csv)增加两侧同时相切的几何条件，四至七次迭代收敛。相对胸廓切点向后 26.599–38.732 mm。只在保存时将后移量向外取整到整微米。[重建回放](cpu-v55/tangent_replay.csv)重新加载角度，逐侧检查 32 个骨网格，共 512 次。双手最大偏差 0.000905 mm 以内，双侧肩胛间隙均在 0–0.001 mm，其余上肢骨凸包离杠至少 4.813 mm。图中轴在凸包内部时记作负一根半径，实际顶点距离另列。

这里的 0.001 mm 是文件输出分辨率检查。它不表示解剖精度。骨凸包与肌肉表面不同，不能把后移量写死到真实杠位。两侧相切仅是检验几何解是否存在的离线条件，不能变成仿真约束。未验证自碰撞、全身落脚、肌力或软组织压力。下一步用带独立肩带传力的接触层在实际姿态中验证，另查胸前杠与凳同时存在的情况。

## 复现

在 model-training 下使用 CPU 54 同一批供体。四类解全部保留。

```bash
set -e
mkdir -p out55
python scripts/upper_reach.py "$TSM_DIR" out55
for mode in reset continuation joint tangent
do
  case "$mode" in
    reset|continuation) solver=upper_reset ;;
    *) solver=upper_joint ;;
  esac
  python "scripts/$solver.py" "$TSM_DIR" out55 "$mode"
  python scripts/upper_replay.py "$TSM_DIR" out55 "$mode"
done
python scripts/upper_plot.py out55 >out55/reach.svg
PYTHONPATH=scripts:tests python -m unittest test_upper_reach -v
```

两项新增测试覆盖投影边、轴端以及左右手 7 个自变量的端点雅可比中心差分。图表入口拒绝缺侧、非有限值、相切求解失败与超出序列化精度的重建结果。
