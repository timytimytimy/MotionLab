# CPU 37 · 指关节旋转顺序和负重回放

![候选轴心导致杠片重新接地](cpu-v37/pivot.svg)

## 轴线与顺序各自改变什么

[Hollister 等](https://pubmed.ncbi.nlm.nih.gov/1569508/)的七个离体拇指测量支持掌腕屈伸与外展轴异面。[Lee 等](https://pmc.ncbi.nlm.nih.gov/articles/PMC4390324/)说明了拇指实测轴与食指关节面拟合轴的来源。文献支持测试这一结构，无法据此指定当前个体的确切轴线。候选轴间最短距离 9.106 mm，与[上一轮](cpu-v36.md)两个模型屈伸锚点的距离 9.341 mm 含义不同。

食指掌指关节在宿主先屈伸再外展，供体顺序相反。在共同角域取 19 × 13 网格，固定双头候选路径，独立按 Rodrigues 旋转和末段单位拉力对轴取矩。两端分别与原生肌腱雅可比比较，绝对误差小于 1e-10 mm。[第一掌骨头对食指的峰值力臂误差](cpu-v37/order.csv)如下。

|操作|屈伸 mm|外展 mm|
|---|---:|---:|
|宿主轴和顺序|2.473|4.918|
|仅换顺序|1.355|0.857|
|仅换轴|1.665|5.522|
|两者同时换|< 1e-10|< 1e-10|

这解释了双头候选接入宿主后的食指差异。宿主原单头的绕行与止点未包含在这个比较中。禁止只覆盖轴向量或按数组位置交换动作通道。

## 回到 5 kg 短杠

按 [CPU 31](cpu-v31.md) 复跑原版左右各 12 组，CSV 均逐字节一致。新实验仅移拇指掌腕屈伸轴心，不安装双头、不改食指、保留原角域。左侧按局部平面镜像，属于对称性对照。原开环 0.15、规定滑台、原生椭圆摩擦锥。预握同角下两侧拇指远节体原点移动 6.331 mm，初始杆重叠为零。相同输入并不保证相同的预握空间位置。

- [右手](cpu-v37/pivot_r.csv)与[左手](cpu-v37/pivot_l.csv)各三步长。0.25 ms 时原惯量末 500 ms 平均向上手力从 49.00 / 47.91 N 降到 32.28 / 32.46 N。右手[每 20 ms 采样](cpu-v37/trace.csv)在 1.80 s 再见地面支撑。曲线表示杠片低点估计与合力，无法单独区分滚动、滑动和腕姿改变。
- 按胶囊近似指段惯量并移除附加转动惯量时，峰值穿透仍约 22.5 mm，尾段手力为零。拇指轴心不是该失效的充分解释。
- 此处不以保持 5 kg 作为验收条件。下一步用首次接触前的自由响应、关节限位和杆接触做功区分驱动与碰撞贡献，预握与调整时序归入策略。原训练资产保持冻结。

## 复现

沿用 CPU 36 的目录，以下在 model-training 运行。右手回放单独重跑生成图。指段惯量、逐轴和镜像三组共九项测试通过。

```bash
mkdir -p out37
python scripts/index_order.py "$MECHANICS_DIR" out37
for side in r l; do
  python scripts/thumb_pivot.py "$MECHANICS_DIR" "$side" out37
done
python scripts/pivot_plot.py "$MECHANICS_DIR" out37
diff -ru handbook/cpu-v37 out37
PYTHONPATH=scripts:tests python -m unittest test_hand_axes test_intrinsic_map test_digits
```
