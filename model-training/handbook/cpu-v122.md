# CPU 122–123 · 手指惯量如何影响握把接触

[CPU 53](cpu-v53.md) 的右手固定圆柱台架，保留腕和手指运动、控制、碰撞几何、摩擦与原生求解。用相同手型测试直径 29、30、40、48 mm。手指惯量会同时改变刚体运动和 MuJoCo 的接触参考量，不能把力的变化全部解读成肌肉无力。

![冻结姿势和自由运动](cpu-v123/handle.svg)

## 分离两个因素

用 host 为原基线。raw 只把 15 个指骨的主惯量改成去掉编译下限的值，质量和质心不变。no_rotor 只去这些骨段的关节附加惯量。both 同时改变两者。每组用 mj_setConst 重算常量。两组 cross 只在 host 与 both 间交换这些骨段的 body_invweight0，故意破坏物理一致性以查因，严禁成为训练配置。旧测试已显示原始惯量也有超界，raw 不是标定真值。

1. 运行原基线，取最大受力接触压入时的步前姿势及 290 ms 姿势。固定同一姿势，将速度、加速度置零，用 mj_inverse 读取接触力。四直径、三步长、两姿势共 24 组配对、144 条记录。核对接触几何编号、间隙、法向力之和、合力模长和最大法向正则量。两种交叉组逐次复现参考量来源组。只去附加惯量时法向力和为基线的 68.95%–76.03%，只去编译下限时为 94.90%–97.17%。
2. [29 mm](cpu-v122/fixed_29.csv)、0.25 ms 下，116.25 ms 取姿，重算静止法向力和从 63.68 降至 41.72 N。仅交换参考量时得到相同变化。此处力是固定姿势反算，不能当作运动中峰值，也不能当作剖分握力。
3. 同一 29 mm 初态在各组独立运行 300 ms，逐步检查 15 块骨网格与有限圆柱。[1](cpu-v123/dynamic_1.csv)、[0.5](cpu-v123/dynamic_0.5.csv)、[0.25 ms](cpu-v123/dynamic_0.25.csv) 共 18 次回放。最细步长时 host 和 both 末段法向力和均值分别为 74.34、75.43 N，最大外层压入却从 1.68 变到 3.39 mm。host 换参考量得到 3.45 mm，both 换回后为 1.71 mm。粗步长时 both 达 4.34 mm。全部已采样点分离下界为正，最小仅 0.00028 mm，不能外推为帧间无穿透。
4. 保留固定握把实验作为物理回归。下一步用独立惯量和指腹压入数据核对模型，再重复同姿势逆算和同输入动态试验。不得通过抬高附加惯量、减小时间步或替换接触参考量来宣称握持通过。自由杠、双手、滑脱和策略纠偏仍须分项验收。

## 复现

```bash
set -eu
mkdir -p out122 out123
for mm in 29 30 40 48
do
  python scripts/handle_inertia.py out122 "$mm"
done
for ms in 1 0.5 0.25
do
  python scripts/handle_forward.py out123 "$ms"
done
python scripts/handle_review.py out122 out123 >out123/handle.svg
PYTHONPATH=scripts:tests python -m unittest -v test_handle_inertia test_handle_meter test_handle_reset test_digits
```

10 项定向测试通过，未改动 W0 模型。
