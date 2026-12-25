# CPU 31 · 手指惯量与接触失效

![5 kg 台架四种配置](cpu-v31/grip.svg)

**结论**　原版能提起短杠的结果依赖未经物理验证的惯量。替换之后暴露严重穿透和关节越界。所有组都是诊断，不能拿表现较好的组签收。未改变 W0、控制器、摩擦或接触参数。

## 先做几何反证

设全部质量在以声明质心为球心、半径 R 的球内，必有 trace(I) ≤ 2mR²。用指骨网格全部顶点和原始碰撞、显示几何的保守外包球取上界，排除路径辅助体。双手 30 个活动刚体均超界，最小 5.26 倍，最大 246.23 倍。仅关闭编译惯量下限后六个拇指段不再超界，其余 24 个仍超界。[逐段比值](cpu-v31/bounds.csv)。证明的是与现有几何不相容，皮肤包络仍需实测。

[Mirakhorlo 等表 1](https://pure.tudelft.nl/ws/portalfiles/portal/4755868/Anatomical_parameters_for_musculoskeletal_modeling_of_the_hand_and_wrist.pdf#page=6)采用标志点和圆柱估计，缺食指末节。单位 g·mm² 转 kg·m² 要乘 1e−9，表中若按主惯量解读，部分行如 PP2 不满足三角不等式。不能直接移植。

## 分离三种影响

- 指段质量分布实验保持各段质量，以其原接触胶囊作为均匀体，重算质心、主轴和惯量。圆柱加两个半球解析积分，另用独立 MuJoCo 胶囊逐段核对。只作为几何对照。
- 关节 armature 单独计入，不包含在刚体惯量内。只对手指做有无附加惯量的交叉实验。月骨、腕部、其余身体和质量保持不变。
- 固定浮基，投影原耦合，逐刚体雅可比加附加惯量重建质量矩阵。17 个姿态、双手十个末节，取远端胶囊轴端点沿末节屈曲速度的方向，计算 1/(J M⁻¹ Jᵀ)。[有效质量](cpu-v31/response.csv)中位数依次为 123.79、80.31、34.64、0.407 g。此处未加环境约束，不代表法向接触质量。

## 同控制落地实验

原生 MuJoCo 3.6.0 椭圆摩擦锥，29 mm、5 kg 自由短杠，两片触地。单手、腕可动，竖直滑台规定抬升，原开环 0.15，持续 2 s。两侧各 4 组 × 3 步长。[右手](cpu-v31/native_r.csv)与[左手](cpu-v31/native_l.csv)。原版 0.25 ms 时最后 500 ms 平均向上力右 49.00 N、左 47.91 N，但穿透约 1.91 mm。两项替换时 1/0.5/0.25 ms 下均穿透约 22.5 mm，越界约 50°，尾段手力为零。不能把滑台或静态平衡解当成自主动作。

[右手峰值](cpu-v31/peak_r.csv)和[左手峰值](cpu-v31/peak_l.csv)复算了 [MuJoCo 软约束](https://mujoco.readthedocs.io/en/3.6.0/computation/index.html)的参考加速度、正则项、实际法向加速度与方向逆质量。0.25 ms 时左手原版与双替换峰值都在中指中节。R 从 0.345 增至 6.997 kg⁻¹，后者约 9.67 N 就对应 67.65 m/s² 正则项。活动法向满足 Jq̈ − a_ref + R f ≈ 0。右手双替换峰值法向力为零、残差为正，属于单边约束释放。重叠时仍可出现零力。步长减小未恢复不穿透，原生求解方程成立也不能保证几何可行。

下一步检验独立指段数据、接触柔度与限位物理依据，按接触前后区分驱动、限位及接触做功。不得以附加惯量、调硬接触或硬锁手腕解决。握法和募集时序留给 RL。

## 复现

在 model-training 目录沿用 CPU 30 环境执行

```bash
python scripts/digit_inertia.py out31
for side in r l; do
  python scripts/digit_native.py out31 "$side"
  python scripts/digit_contact.py out31 "$side"
done
PYTHONPATH=scripts python -m unittest discover -s tests -p test_digits.py -v
```
